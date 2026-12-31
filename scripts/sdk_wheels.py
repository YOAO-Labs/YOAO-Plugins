"""Stage verified plugin dependencies. Only third-party SDK test wheels may be shared."""

from __future__ import annotations

import argparse
import errno
import hashlib
from html.parser import HTMLParser
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import urlopen

try:
    from packaging.requirements import Requirement
    from packaging.tags import sys_tags
    from packaging.utils import (
        InvalidSdistFilename,
        InvalidWheelFilename,
        canonicalize_name,
        parse_sdist_filename,
        parse_wheel_filename,
    )
except ModuleNotFoundError:
    # A freshly created image venv has pip but not yet its pinned build tools.
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import (
        InvalidSdistFilename,
        InvalidWheelFilename,
        canonicalize_name,
        parse_sdist_filename,
        parse_wheel_filename,
    )


SDK = {"yoao-sdk", "yoao-plugin-sdk"}
PYPI = (
    "https://mirrors.tuna.tsinghua.edu.cn/pypi/web",
    "https://mirrors.aliyun.com/pypi",
)
TORCH = "https://mirror.nju.edu.cn/pytorch"
MIRROR_HOSTS = {urlsplit(base).hostname for base in (*PYPI, TORCH)}
TAGS = {tag: rank for rank, tag in enumerate(sys_tags())}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a" and (href := dict(attrs).get("href")):
            self.links.append(href)


def _enabled(name):
    return os.getenv(name, "").lower() in {"1", "yes", "true", "on"}


def _mirrors():
    return os.getenv("YOAO_AUTO_PIP_MIRROR", "1").lower() not in {"0", "false", "off", "no"}


def _custom_indexes():
    return tuple(
        base.rstrip("/")
        for key in (
            "UV_INDEX",
            "UV_DEFAULT_INDEX",
            "UV_INDEX_URL",
            "UV_EXTRA_INDEX_URL",
            "PIP_INDEX_URL",
            "PIP_EXTRA_INDEX_URL",
        )
        for base in os.getenv(key, "").split()
        if base.rstrip("/") != "https://pypi.org/simple"
    )


def _choice(requirement, files, *, allow_sdist=False):
    choices = []
    for url, digest in files:
        filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
        if "/" in filename or "\\" in filename:
            continue
        try:
            if filename.endswith(".whl"):
                name, version, _, tags = parse_wheel_filename(filename)
                rank = min((TAGS[tag] for tag in tags if tag in TAGS), default=None)
            elif allow_sdist:
                name, version = parse_sdist_filename(filename)
                rank = len(TAGS)
            else:
                continue
        except (InvalidWheelFilename, InvalidSdistFilename):
            continue
        if (
            name != canonicalize_name(requirement.name)
            or version not in requirement.specifier
        ):
            continue
        if rank is not None:
            choices.append((rank, filename, digest, url))
    return min(choices, default=None)


def _sources(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.query or parts.fragment:
        raise ValueError("Expected a public HTTPS wheel URL")
    if parts.netloc == "files.pythonhosted.org" and parts.path.startswith("/packages/"):
        if _mirrors():
            yield from (base + parts.path for base in PYPI)
    elif parts.netloc in {
        "download.pytorch.org",
        "download-r2.pytorch.org",
    } and re.fullmatch(r"/whl/cu[0-9]+/[^/]+\.whl", parts.path):
        if _mirrors():
            yield TORCH + parts.path
    else:
        raise ValueError(f"Unexpected wheel origin: {parts.hostname}")
    yield url


def _indexes(packages):
    # Standalone pins can differ from uv.lock, including Triton from the CUDA index.
    if _mirrors():
        yield from (f"{base}/simple" for base in PYPI)
    cuda = []
    for package in packages:
        registry = package.get("source", {}).get("registry", "")
        if package.get("name") == "torch" and re.fullmatch(
            r"https://download\.pytorch\.org/whl/cu[0-9]+", registry
        ):
            cuda.append(registry)
            if _mirrors():
                yield TORCH + urlsplit(registry).path
    yield "https://pypi.org/simple"
    yield from cuda


def _index_choice(base, requirement, hashes, *, allow_sdist=False):
    index = f"{base}/{canonicalize_name(requirement.name)}/"
    origin = urlsplit(base).netloc
    hosts = {origin}
    if origin == "pypi.org":
        hosts.add("files.pythonhosted.org")
    elif origin == "download.pytorch.org":
        hosts.add("download-r2.pytorch.org")
    links = Links()
    with urlopen(index, timeout=10) as response:
        links.feed(response.read().decode())
    files = []
    for href in links.links:
        url, _, fragment = urljoin(index, href).partition("#")
        digest = fragment.removeprefix("sha256=")
        parsed = urlsplit(url)
        if digest in hashes and parsed.scheme == "https" and parsed.netloc in hosts:
            files.append((url, digest))
    return _choice(requirement, files, allow_sdist=allow_sdist)


def _report(filename, source, count, status):
    print(
        json.dumps(
            {
                "wheel": filename,
                "source": source,
                "downloaded_bytes": count,
                "cache_hit": status == "hit",
                "status": status,
            }
        ),
        flush=True,
    )


def _verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Cached wheel SHA-256 mismatch: {path}")


def _fetch(url, path, expected):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    status = "error"
    source = urlsplit(url).hostname
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / path.name
        try:
            with urlopen(url, timeout=20) as response, partial.open("xb") as stream:
                source = urlsplit(response.url).hostname
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    count += len(block)
                    digest.update(block)
                    stream.write(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"Wheel SHA-256 mismatch from {source}: {path.name}")
            partial.chmod(0o444)
            partial.replace(path)
            status = "stored"
        finally:
            _report(path.name, source, count, status)


def _obtain(cache, requirement, hashes, choice, indexes, unavailable, *, ephemeral=False):
    if choice:
        _, filename, digest, official = choice
        sources = tuple(_sources(official))
        cached = choice
    elif ephemeral:
        cached = None
        sources = indexes
    else:
        candidates = (
            (p.as_uri(), digest)
            for digest in hashes
            for p in (cache / digest).glob("*.whl")
        )
        cached = _choice(requirement, candidates)
        sources = indexes
    if cached and not ephemeral:
        _, filename, digest, _ = cached
        path = cache / digest / filename
        if path.is_file() and not path.is_symlink():
            _verify(path, digest)
            _report(path.name, "cache", 0, "hit")
            return path
    if _enabled("UV_OFFLINE") or _enabled("PIP_NO_INDEX") or _enabled("UV_NO_INDEX") or (
        not ephemeral and _enabled("YOAO_SDK_WHEEL_OFFLINE")
    ):
        raise FileNotFoundError(f"No verified offline wheel for {requirement}")
    error = None
    for source in sources:
        host = urlsplit(source).hostname
        if host in unavailable:
            continue
        try:
            if choice:
                url = source
            else:
                found = _index_choice(source, requirement, hashes, allow_sdist=ephemeral)
                if not found:
                    continue
                _, filename, digest, url = found
            path = (cache if ephemeral else cache / digest) / filename
            _fetch(url, path, digest)
            return path
        except (URLError, TimeoutError, ConnectionError, HTTPException) as exc:
            error = exc
            if not isinstance(exc, HTTPError) and host in MIRROR_HOSTS:
                unavailable.add(host)
            print(f"{requirement.name}: {host} unavailable: {exc}", file=sys.stderr)
    raise RuntimeError(f"No compatible locked wheel for {requirement}") from error


def stage(project, pins, cache, dest, *, exported=False):
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    lock = tomllib.loads((project / "uv.lock").read_text())
    private = _custom_indexes()
    indexes = private or tuple(_indexes(lock["package"]))
    unavailable = set()
    urls = {
        w["hash"].removeprefix("sha256:"): w["url"]
        for package in lock["package"]
        for w in package.get("wheels", [])
    }
    selected = []
    for line in pins.replace("\\\n", " ").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        spec, *options = line.split("--hash=sha256:")
        req = Requirement(spec.strip())
        if req.marker and not req.marker.evaluate():
            continue
        name = canonicalize_name(req.name)
        if exported and (name in SDK or req.url):
            continue
        hashes = {value.strip() for value in options}
        if (
            name in SDK
            or not re.fullmatch(r"==[\w.+-]+", str(req.specifier))
            or not hashes
            or any(not re.fullmatch("[a-f0-9]{64}", h) for h in hashes)
        ):
            raise ValueError(f"Expected a hashed third-party pin: {spec}")
        choice = _choice(req, ((urls[h], h) for h in hashes if h in urls))
        if not choice and exported:
            # Source distributions and local builds remain uv's responsibility.
            continue
        path = _obtain(cache, req, hashes, None if private else choice, indexes, unavailable)
        target = dest / path.name
        try:
            os.link(path, target)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copyfile(path, target)
        selected.append(f"{name}{req.specifier} --hash=sha256:{path.parent.name}\n")
    return selected


def _pip_sources():
    """Leave private indexes and wheelhouses to pip, including pip.conf settings."""
    custom = False
    offline = _enabled("UV_OFFLINE") or _enabled("UV_NO_INDEX")
    config = subprocess.check_output([sys.executable, "-m", "pip", "config", "list"], text=True)
    for line in config.splitlines():
        key, _, value = line.partition("=")
        key = key.split(".")[-1]
        value = value.strip("'\"")
        if key == "no-index" and value.lower() in {"true", "yes", "1", "on"}:
            offline = True
        if key in {"index-url", "extra-index-url", "find-links"} and value:
            custom |= value.rstrip("/") != "https://pypi.org/simple"
    return custom, offline


def _pip_pins(pins, directory, *, fetch):
    # pip's --no-index does not block direct URLs. Resolve these exact filenames
    # to CUDA-qualified pins, retaining the hashes for pip's independent check.
    indexes = tuple(_indexes([]))
    unavailable = set()
    resolved = []
    for line in pins.read_text().replace("\\\n", " ").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        spec, *options = line.split("--hash=sha256:")
        hashes = {value.strip() for value in options}
        if not hashes or any(not re.fullmatch("[a-f0-9]{64}", h) for h in hashes):
            raise ValueError(f"Expected a SHA-256 pin in {pins}")
        choice = None
        if spec.startswith("https://"):
            url = spec.strip()
            filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
            if "/" in filename or "\\" in filename:
                raise ValueError(f"Invalid wheel filename in {pins}")
            name, version, _, _ = parse_wheel_filename(filename)
            (digest,) = hashes
            choice = (0, filename, digest, url)
            spec = f"{name}=={version} "
            line = f"{spec}--hash=sha256:{digest}"
        req = Requirement(spec.strip())
        if req.url or not re.fullmatch(r"==[\w.+-]+", str(req.specifier)):
            raise ValueError(f"Expected a pinned package in {pins}")
        if req.marker and not req.marker.evaluate():
            continue
        if fetch:
            _obtain(directory, req, hashes, choice, indexes, unavailable, ephemeral=True)
        resolved.append(line)
    locked = directory / "requirements.txt"
    locked.write_text("\n".join(resolved) + "\n")
    return locked


def _pip(args):
    """Retry only downloads. Run the requested pip operation exactly once."""
    if args[-2] != "-r" or "--require-hashes" not in args or "--no-deps" not in args:
        raise ValueError("Expected a --require-hashes --no-deps operation with one lock")
    custom, offline = _pip_sources()
    pip = [sys.executable, "-m", "pip", *args[:-2]]
    pins = Path(args[-1])
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if custom or offline:
            # The isolated candidate builder otherwise discards explicit pip settings.
            if "--isolated" in pip:
                pip.remove("--isolated")
            if offline:
                pins = _pip_pins(pins, directory, fetch=False)
                pip.append("--no-index")
        elif _mirrors():
            pins = _pip_pins(pins, directory, fetch=True)
            pip.extend(["--no-index", "--find-links", str(directory)])
        subprocess.run([*pip, "-r", pins], check=True)


def prepare(project, python, args, cache, pins=None):
    if pins is None:
        requirements = subprocess.check_output(
            [
                "uv",
                "export",
                "--project",
                project,
                "--python",
                sys.executable,
                "--locked",
                "--no-emit-local",
                "--no-header",
                "--no-annotate",
                *args,
            ],
            text=True,
        )
    else:
        requirements = pins.read_text()
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        directory = Path(tmp)
        selected = stage(project, requirements, cache, directory, exported=pins is None)
        if not selected:
            return
        locked = directory / "wheels.txt"
        locked.write_text("".join(selected))
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                python,
                "--offline",
                "--no-index",
                "--no-cache",
                "--find-links",
                directory,
                "--no-deps",
                "--require-hashes",
                "-r",
                locked,
            ],
            check=True,
        )


if __name__ == "__main__":
    if sys.argv[1:2] == ["pip"]:
        _pip(sys.argv[2:])
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--pins", type=Path)
    parser.add_argument("--extra")
    parser.add_argument("--no-dev", action="store_true")
    options = parser.parse_args()
    flags = ["--extra", options.extra] if options.extra else []
    if options.no_dev:
        flags.append("--no-dev")
    prepare(
        options.project, options.python, flags, options.cache.resolve(), options.pins
    )
