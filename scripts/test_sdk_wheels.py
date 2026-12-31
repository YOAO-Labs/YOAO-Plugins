"""Offline tests for the third-party wheel boundary of SDK integration."""

import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import URLError
from zipfile import ZipFile

import pytest

import sdk_wheels as wheels


FILENAME = "fixture_pkg-1.0-py3-none-any.whl"
OFFICIAL = "https://files.pythonhosted.org/packages/aa/" + FILENAME


@pytest.fixture
def sources(monkeypatch):
    # No external requests, including when exercising the last fallback.
    files = {}
    requests = []

    def open_artifact(url, timeout):
        requests.append(url)
        if url not in files:
            raise URLError("unavailable")
        stream = BytesIO(files[url])
        stream.url = url
        return stream

    monkeypatch.setattr(wheels, "urlopen", open_artifact)
    for key in list(os.environ):
        if key.startswith(("PIP_", "UV_", "YOAO_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("PIP_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    return files, requests


def wheel_bytes(name="fixture_pkg", version="1.0"):
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr(name + ".py", "value = 42\n")
        prefix = f"{name}-{version}.dist-info/"
        archive.writestr(
            prefix + "METADATA",
            f"Metadata-Version: 2.1\nName: {name.replace('_', '-')}\nVersion: {version}\n",
        )
        archive.writestr(
            prefix + "WHEEL",
            "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        archive.writestr(prefix + "RECORD", name + ".py,,\n")
    return output.getvalue()


def project(root, digest):
    (root / "pyproject.toml").write_text(
        '[project]\nname="host"\nversion="0.1"\nrequires-python=">=3.10"\n'
        '[project.optional-dependencies]\ndev=["fixture-pkg==1.0"]\n'
    )
    (root / "uv.lock").write_text(
        'version = 1\nrevision = 3\nrequires-python = ">=3.10"\n'
        '[[package]]\nname="fixture-pkg"\nversion="1.0"\n'
        'source={registry="https://pypi.org/simple"}\n'
        f'wheels=[{{url="{OFFICIAL}",hash="sha256:{digest}"}}]\n'
        '[[package]]\nname="host"\nversion="0.1"\nsource={virtual="."}\n'
        '[package.optional-dependencies]\ndev=[{name="fixture-pkg"}]\n'
        '[package.metadata]\nrequires-dist=[{name="fixture-pkg",marker="extra == \'dev\'",specifier="==1.0"}]\n'
        'provides-extras=["dev"]\n'
    )


def test_two_clean_venvs_share_only_verified_payload(
    tmp_path, monkeypatch, capsys, sources
):
    files, requests = sources
    payload = wheel_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    project(tmp_path, digest)
    cache = tmp_path / "shared"
    cache.mkdir()
    primary = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/aa/" + FILENAME
    files[primary] = payload
    wheels.stage(tmp_path, f"fixture-pkg==1.0 --hash=sha256:{digest}", cache, tmp_path)
    files.clear()
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    for track in ("candidate", "released"):
        target = tmp_path / track
        python = target / "bin/python"
        monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / (track + "-uv")))
        monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(target))
        subprocess.run(["uv", "venv", "--python", sys.executable, target], check=True)
        wheels.prepare(tmp_path, python, ["--extra", "dev"], cache)
        subprocess.run(
            [
                "uv",
                "sync",
                "--offline",
                "--locked",
                "--project",
                tmp_path,
                "--python",
                sys.executable,
                "--no-install-project",
                "--extra",
                "dev",
            ],
            check=True,
        )
        assert (
            subprocess.check_output(
                [python, "-I", "-c", "import fixture_pkg; print(fixture_pkg.value)"]
            )
            == b"42\n"
        )
    assert requests == [primary]
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(event["cache_hit"], event["downloaded_bytes"]) for event in events] == [
        (False, len(payload)),
        (True, 0),
        (True, 0),
    ]


@pytest.mark.parametrize("cuda", ["cu121", "cu128", "cu132"])
def test_cuda_fallback_preserves_abi_and_build(tmp_path, sources, cuda):
    files, requests = sources
    filename = f"torch-1.0+{cuda}-py3-none-any.whl"
    path = f"/whl/{cuda}/" + filename.replace("+", "%2B")
    official = "https://download-r2.pytorch.org" + path
    files[official] = b"cuda wheel"
    digest = hashlib.sha256(files[official]).hexdigest()
    (tmp_path / "uv.lock").write_text(
        f'[[package]]\nwheels=[{{url="{official}", hash="sha256:{digest}"}}]\n'
    )
    pins = f"torch==1.0+{cuda} --hash=sha256:{digest}"
    wheels.stage(tmp_path, pins, tmp_path / "cache", tmp_path)
    assert (tmp_path / filename).read_bytes() == files[official]
    assert requests == ["https://mirror.nju.edu.cn/pytorch" + path, official]


def test_image_pip_download_mixes_mirrored_and_missing_cuda_wheels(tmp_path, sources):
    files, requests = sources
    pins = tmp_path / "pins.lock"
    lines = []
    expected = []
    for name, domain in (("torch", "download-r2"), ("torchvision", "download")):
        body = wheel_bytes(name, "1.0+cu128")
        digest = hashlib.sha256(body).hexdigest()
        path = f"/whl/cu128/{name}-1.0%2Bcu128-py3-none-any.whl"
        url = f"https://{domain}.pytorch.org{path}"
        mirror = "https://mirror.nju.edu.cn/pytorch" + path
        expected.append(mirror)
        if name == "torchvision":
            expected.append(url)
        files[expected[-1]] = body
        lines.append(f"{url} --hash=sha256:{digest}\n")
    pins.write_text("".join(lines))
    wheels._pip(["download", "--no-deps", "--require-hashes", "--dest", tmp_path, "-r", pins])
    assert requests == expected
    assert pins.read_text() == "".join(lines)
    for name, url in (("torch", expected[0]), ("torchvision", expected[-1])):
        assert (tmp_path / f"{name}-1.0+cu128-py3-none-any.whl").read_bytes() == files[url]


def test_image_pip_falls_back_per_missing_distribution(tmp_path, sources):
    files, requests = sources
    payload = wheel_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    index = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple/fixture-pkg/"
    link = f'<a href="../../packages/{FILENAME}#sha256={digest}">wheel</a>'.encode()
    files[index] = link
    files["https://pypi.org/simple/fixture-pkg/"] = (
        f'<a href="{OFFICIAL}#sha256={digest}">wheel</a>'
    ).encode()
    files[OFFICIAL] = payload
    pins = tmp_path / "pins.lock"
    pins.write_text(f"fixture-pkg==1.0 \\\n    --hash=sha256:{digest}\n")
    wheels._pip(["download", "--no-deps", "--require-hashes", "--dest", tmp_path, "-r", pins])
    assert requests == [
        index,
        "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/" + FILENAME,
        "https://mirrors.aliyun.com/pypi/simple/fixture-pkg/",
        "https://pypi.org/simple/fixture-pkg/",
        OFFICIAL,
    ]
    assert (tmp_path / FILENAME).read_bytes() == payload


def test_source_installation_is_not_retried_on_build_failure(tmp_path, sources, monkeypatch):
    files, requests = sources
    digest = hashlib.sha256(b"source").hexdigest()
    index = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple/fixture-pkg/"
    url = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/fixture-pkg-1.0.tar.gz"
    files[index] = f'<a href="{url}#sha256={digest}">source</a>'.encode()
    files[url] = b"source"
    pins = tmp_path / "pins.lock"
    pins.write_text(f"fixture-pkg==1.0 --hash=sha256:{digest}\n")
    attempts = []

    def build(cmd, check):
        attempts.append(cmd)
        assert check and "--no-index" in cmd and "--require-hashes" in cmd
        assert "--no-build-isolation" in cmd and "--no-deps" in cmd
        assert (Path(cmd[cmd.index("--find-links") + 1]) / "fixture-pkg-1.0.tar.gz").read_bytes() == b"source"
        raise subprocess.CalledProcessError(3, cmd)

    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "")
    monkeypatch.setattr(subprocess, "run", build)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        wheels._pip(["install", "--no-deps", "--no-build-isolation", "--require-hashes", "-r", pins])
    assert exc.value.returncode == 3 and len(attempts) == 1
    assert requests == [index, url]


@pytest.mark.parametrize("setting", ["PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS"])
def test_custom_online_source_preserves_direct_cuda_pins(tmp_path, sources, monkeypatch, setting):
    _, requests = sources
    index = tmp_path / "simple"
    index.mkdir()
    monkeypatch.setenv(setting, index.as_uri())
    origin = tmp_path / "cu128"
    origin.mkdir()
    pins = tmp_path / "cuda-requirements.lock"
    expected = {}
    lines = []
    for name, version in (("torch", "2.7.1+cu128"), ("torchvision", "0.22.1+cu128")):
        payload = wheel_bytes(name, version)
        wheel = origin / f"{name}-{version}-py3-none-any.whl"
        wheel.write_bytes(payload)
        expected[wheel.name] = payload
        lines.append(f"{wheel.as_uri()} --hash=sha256:{hashlib.sha256(payload).hexdigest()}\n")
    pins.write_text("".join(lines))
    out = tmp_path / "out"
    wheels._pip([
        "download", "--no-deps", "--require-hashes", "--index-url", index.as_uri(),
        "--dest", out, "-r", pins,
    ])
    assert {p.name: p.read_bytes() for p in out.glob("*.whl")} == expected
    assert requests == []


@pytest.mark.parametrize("setting", ["PIP_NO_INDEX", "UV_OFFLINE"])
def test_image_offline_direct_pins_use_only_supplied_wheelhouse(tmp_path, sources, monkeypatch, setting):
    _, requests = sources
    payload = wheel_bytes("torch", "1.0+cu128")
    digest = hashlib.sha256(payload).hexdigest()
    filename = "torch-1.0+cu128-py3-none-any.whl"
    (tmp_path / filename).write_bytes(payload)
    pins = tmp_path / "pins.lock"
    pins.write_text(f"https://download.pytorch.org/whl/cu128/{filename} --hash=sha256:{digest}\n")
    monkeypatch.setenv(setting, "1")
    monkeypatch.setenv("PIP_FIND_LINKS", str(tmp_path))
    out = tmp_path / "out"
    wheels._pip(["download", "--no-deps", "--require-hashes", "--dest", out, "-r", pins])
    assert (out / filename).read_bytes() == payload
    assert requests == []


def test_private_index_and_opt_out_bypass_automatic_mirrors(tmp_path, sources, monkeypatch):
    files, requests = sources
    payload = wheel_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    project(tmp_path, digest)
    files[OFFICIAL] = payload
    pin = f"fixture-pkg==1.0 --hash=sha256:{digest}"
    monkeypatch.setenv("YOAO_AUTO_PIP_MIRROR", "0")
    wheels.stage(tmp_path, pin, tmp_path / "cache", tmp_path)
    assert requests == [OFFICIAL]
    monkeypatch.delenv("YOAO_AUTO_PIP_MIRROR")
    private = "https://packages.example.org/simple"
    monkeypatch.setenv("PIP_INDEX_URL", private)
    assert wheels._pip_sources() == (True, False)
    with pytest.raises(RuntimeError, match="No compatible"):
        wheels.stage(tmp_path, pin, tmp_path / "other", tmp_path)
    assert requests == [OFFICIAL, private + "/fixture-pkg/"]


def test_mirror_corruption_does_not_trigger_official_retry(tmp_path, sources):
    files, requests = sources
    path = "/whl/cu128/torch-1.0%2Bcu128-py3-none-any.whl"
    mirror = "https://mirror.nju.edu.cn/pytorch" + path
    official = "https://download-r2.pytorch.org" + path
    files[mirror] = b"corrupt"
    files[official] = b"valid"
    digest = hashlib.sha256(files[official]).hexdigest()
    pins = tmp_path / "pins.lock"
    pins.write_text(f"{official} --hash=sha256:{digest}\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        wheels._pip_pins(pins, tmp_path, fetch=True)
    assert requests == [mirror]
    assert not list(tmp_path.rglob("*.whl"))


def test_standalone_hash_pin_can_differ_from_uv_version(tmp_path, sources, monkeypatch):
    files, requests = sources
    (tmp_path / "uv.lock").write_text("package=[]")
    digest = hashlib.sha256(b"other version").hexdigest()
    index = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple/fixture-pkg/"
    files[index] = (
        f'<a href="/bad/{FILENAME}#sha256={"a" * 64}">wrong</a>'
        f'<a href="../../packages/{FILENAME}#sha256={digest}">right</a>'
    ).encode()
    url = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/" + FILENAME
    files[url] = b"other version"
    pins = f"fixture-pkg==1.0 \\\n    --hash=sha256:{digest}\n"
    cache = tmp_path / "cache"
    wheels.stage(tmp_path, pins, cache, tmp_path)
    monkeypatch.setenv("YOAO_SDK_WHEEL_OFFLINE", "1")
    second = tmp_path / "second"
    second.mkdir()
    wheels.stage(tmp_path, pins, cache, second)
    assert requests == [index, url]
    assert (second / FILENAME).read_bytes() == b"other version"


def test_standalone_pin_can_require_an_alternate_cuda_distribution(tmp_path, sources):
    files, requests = sources
    (tmp_path / "uv.lock").write_text(
        '[[package]]\nname="torch"\nsource={registry="https://download.pytorch.org/whl/cu132"}\n'
    )
    wheel = "https://download-r2.pytorch.org/whl/triton-3.8.0-py3-none-any.whl"
    digest = hashlib.sha256(b"cuda triton").hexdigest()
    files["https://download.pytorch.org/whl/cu132/triton/"] = (
        f'<a href="{wheel}#sha256={digest}">triton</a>'
    ).encode()
    files[wheel] = b"cuda triton"
    wheels.stage(
        tmp_path, f"triton==3.8.0 --hash=sha256:{digest}", tmp_path / "cache", tmp_path
    )
    assert "https://mirror.nju.edu.cn/pytorch/whl/cu132/triton/" in requests
    assert (tmp_path / "triton-3.8.0-py3-none-any.whl").read_bytes() == b"cuda triton"


def test_bad_bytes_do_not_enter_cache_or_fall_back(tmp_path, sources):
    files, requests = sources
    digest = hashlib.sha256(b"expected").hexdigest()
    project(tmp_path, digest)
    files[OFFICIAL] = b"truncated"
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        wheels.stage(
            tmp_path, f"fixture-pkg==1.0 --hash=sha256:{digest}", cache, tmp_path
        )
    assert requests == [
        "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/packages/aa/" + FILENAME,
        "https://mirrors.aliyun.com/pypi/packages/aa/" + FILENAME,
        OFFICIAL,
    ]
    assert not list(tmp_path.rglob("*.whl"))


def test_offline_miss_and_corrupt_hit_do_not_access_any_index(
    tmp_path, sources, monkeypatch
):
    _, requests = sources
    monkeypatch.setenv("YOAO_SDK_WHEEL_OFFLINE", "1")
    digest = hashlib.sha256(b"valid").hexdigest()
    project(tmp_path, digest)
    cache = tmp_path / "cache"
    pins = f"fixture-pkg==1.0 --hash=sha256:{digest}"
    with pytest.raises(FileNotFoundError):
        wheels.stage(tmp_path, pins, cache, tmp_path)
    (cache / digest).mkdir(parents=True)
    (cache / digest / FILENAME).write_bytes(b"stale")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        wheels.stage(tmp_path, pins, cache, tmp_path)
    assert not requests
    assert not (tmp_path / FILENAME).exists()


@pytest.mark.parametrize("name", ["yoao-sdk", "Yoao_Plugin_SDK"])
def test_official_sdks_cannot_enter_shared_cache(tmp_path, sources, name):
    _, requests = sources
    project(tmp_path, "a" * 64)
    pin = f"{name}==1.0 --hash=sha256:{'a' * 64}"
    cache = tmp_path / "cache"
    assert wheels.stage(tmp_path, pin, cache, tmp_path, exported=True) == []
    with pytest.raises(ValueError, match="third-party"):
        wheels.stage(tmp_path, pin, cache, tmp_path)
    assert not requests and not cache.exists()
