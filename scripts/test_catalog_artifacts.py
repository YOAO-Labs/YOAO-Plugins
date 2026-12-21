"""Tests for official YOAO-Plugins catalog index, target matrices, and lockfile digests."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = ROOT / "scripts" / "validate-catalog.py"


def _load_validator():
    spec = importlib.util.spec_from_file_location("validate_catalog", VALIDATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalog_index_and_all_manifests_are_valid_and_in_sync() -> None:
    validator = _load_validator()
    index = validator.build_catalog_index(ROOT)
    assert index["schema_version"] == 1
    by_id = {item["plugin_id"]: item for item in index["plugins"]}

    for required in ("rapidocr", "yolo", "yoao.trainer.ultralytics", "yoao.trainer.libreyolo"):
        assert required in by_id, f"missing {required} in catalog index"
        entry = by_id[required]
        assert entry.get("target_artifacts"), f"{required} missing target_artifacts"
        assert entry.get("lockfile") and entry.get("lockfile_sha256")

    rapidocr = by_id["rapidocr"]
    assert len(rapidocr["weights"]) == 13
    assert all(w["license"] == "Apache-2.0" and w["auth_scope"] == "public" for w in rapidocr["weights"])
    assert {Path(w["path"]).name for w in rapidocr["weights"] if w["redistributable"]} == {
        "PP-OCRv6_det_small.onnx",
        "PP-OCRv6_rec_small.onnx",
    }
    assert {t["execution_mode"] for t in rapidocr["target_artifacts"]} == {"container", "uv_venv"}

    yolo = by_id["yolo"]
    assert len(yolo["weights"]) >= 2
    assert all(
        w["redistributable"] is False and w["auth_scope"] == "license:agpl-3.0" for w in yolo["weights"]
    )
    assert {t["execution_mode"] for t in yolo["target_artifacts"]} == {"container", "uv_venv"}

    # Trainers publish yoao-trainer/v1 entrypoint digests and target matrices.
    # LibreYOLO's requirements.lock omits torch/torchvision/cuda (supplied by Docker base), so only container is advertised.
    assert len(by_id["yoao.trainer.ultralytics"]["entrypoint_digest"]) == 64
    assert len(by_id["yoao.trainer.libreyolo"]["entrypoint_digest"]) == 64
    assert {t["execution_mode"] for t in by_id["yoao.trainer.libreyolo"]["target_artifacts"]} == {"container"}

    # On-disk catalog-index.json matches freshly built index.
    assert (ROOT / "catalog-index.json").is_file()
    on_disk = json.loads((ROOT / "catalog-index.json").read_text(encoding="utf-8"))
    assert on_disk == index


@pytest.mark.skipif("UV_RELEASE_DIR" not in os.environ, reason="requires built release archives")
def test_catalog_resolves_complete_portable_packages():
    release = Path(os.environ["UV_RELEASE_DIR"])
    index = json.loads((ROOT / "catalog-index.json").read_bytes())
    packages = set()
    for plugin in index["plugins"]:
        if plugin["extension_point"] != "inference":
            continue
        for target in plugin.get("target_artifacts", []):
            if target["execution_mode"] != "uv_venv":
                continue
            url = urlsplit(target["package_url"])
            assert url.scheme == "https" and url.netloc == "github.com"
            assert url.path.startswith("/YOAO-Labs/YOAO-Plugins/releases/download/uv-")
            archive = release / Path(url.path).name
            assert hashlib.sha256(archive.read_bytes()).hexdigest() == target["package_sha256"]
            with zipfile.ZipFile(archive) as package:
                manifest = json.loads(package.read("yoao-plugin.json"))
                lock = package.read("requirements.lock")
                assert lock == (ROOT / plugin["repo_path"] / target["lockfile"]).read_bytes()
                assert (
                    hashlib.sha256(lock).hexdigest()
                    == manifest["lockfile_sha256"]
                    == target["lockfile_sha256"]
                )
                assert manifest["plugin_id"] == plugin["plugin_id"]
                assert manifest["version"] == plugin["version"]
                assert manifest["entrypoint"] == target["entrypoint"]
                assert manifest["resource"]["device"] == target["device"]
                assert (manifest["resource"]["gpu_memory_mb"] > 0) == (target["device"] == "cuda")
                (inner,) = manifest["target_artifacts"]
                for key in ("os", "arch", "device", "execution_mode", "python_version"):
                    assert inner[key] == target[key]
                assert "package_url" not in inner and "package_sha256" not in inner
                assert b"../" not in lock and b"file:" not in lock
                wheels = {
                    line.split()[0][2:] for line in lock.decode().splitlines() if line.startswith("./wheels/")
                }
                assert set(package.namelist()) == {"requirements.lock", "yoao-plugin.json", *wheels}
                assert all(name.endswith(".whl") for name in wheels)
                for name in wheels:
                    assert hashlib.sha256(package.read(name)).hexdigest().encode() in lock
                (sdk,) = [name for name in wheels if name.startswith("wheels/yoao_plugin_sdk-")]
                with zipfile.ZipFile(io.BytesIO(package.read(sdk))) as wheel:
                    for module in ("uv_cuda", "uv_qualification"):
                        assert f"yoao_plugin_sdk/inference/runtime/{module}.py" in wheel.namelist()
                plan = manifest["weight_plan"]
                assert plan["weights"] == plugin["weights"]
                assert "weights" not in manifest
                assert {s["model_id"] for s in plan["selections"]} == {m["id"] for m in manifest["models"]}
                assert {asset["path"] for s in plan["selections"] for asset in s["assets"]} == {
                    w["path"] for w in plugin["weights"]
                }
                if plugin["plugin_id"] == "rapidocr":
                    assert b"rapidocr==" not in lock
                    (runtime,) = [name for name in wheels if name.startswith("wheels/rapidocr-")]
                    with zipfile.ZipFile(io.BytesIO(package.read(runtime))) as wheel:
                        assert not any(name.endswith(".onnx") for name in wheel.namelist())
                        assert any(name.endswith("licenses/LICENSE") for name in wheel.namelist())
                    assert all(len(s["assets"]) == 3 for s in plan["selections"])
                    assert (b"onnxruntime-gpu==" in lock) == (target["device"] == "cuda")
                    for dep in (b"nvidia-cuda-runtime-cu12", b"nvidia-cufft-cu12", b"nvidia-curand-cu12"):
                        assert (dep + b"==" in lock) == (target["device"] == "cuda")
                    assert (b"onnxruntime==" in lock) == (target["device"] == "cpu")
                else:
                    assert len(plan["selections"]) == 4
                    assert all(len(s["assets"]) == 1 for s in plan["selections"])
            packages.add(archive)
    assert packages == set(release.glob("*.zip"))
    assert packages
