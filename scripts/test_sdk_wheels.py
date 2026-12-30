"""Offline tests for the third-party wheel boundary of SDK integration."""

import hashlib
from io import BytesIO
import json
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
    monkeypatch.delenv("YOAO_SDK_WHEEL_OFFLINE", raising=False)
    monkeypatch.delenv("UV_OFFLINE", raising=False)
    return files, requests


def wheel_bytes():
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr("fixture_pkg.py", "value = 42\n")
        prefix = "fixture_pkg-1.0.dist-info/"
        archive.writestr(
            prefix + "METADATA",
            "Metadata-Version: 2.1\nName: fixture-pkg\nVersion: 1.0\n",
        )
        archive.writestr(
            prefix + "WHEEL",
            "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        archive.writestr(prefix + "RECORD", "fixture_pkg.py,,\n")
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
