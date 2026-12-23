"""Tests for official YOAO-Plugins catalog index, target matrices, and lockfile digests."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit
import zipfile

import pytest
from yoao_plugin_sdk.manifest import validate_manifest_dict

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

    for entry in index["plugins"]:
        assert entry.get("manifest_file") == "manifest.json"
        assert "uv_manifest_file" not in entry

    for inference_id in ("yolo", "rapidocr", "sam3", "grounded-sam2", "onnxtools", "libreyolo"):
        assert inference_id in by_id, f"missing {inference_id} in catalog index"
        assert by_id[inference_id]["extension_point"] == "inference"
        assert by_id[inference_id]["protocol_version"] == "yoao-inference/v2"

    for required in ("rapidocr", "yolo", "libreyolo", "yoao.trainer.ultralytics"):
        assert required in by_id, f"missing {required} in catalog index"
        entry = by_id[required]
        assert entry.get("target_artifacts"), f"{required} missing target_artifacts"
        assert entry.get("lockfile") and entry.get("lockfile_sha256")
    assert by_id["yoao.trainer.libreyolo"].get("lockfile") and by_id["yoao.trainer.libreyolo"].get("lockfile_sha256")

    rapidocr = by_id["rapidocr"]
    assert len(rapidocr["weights"]) == 13
    assert all(w["license"] == "Apache-2.0" and w["auth_scope"] == "public" for w in rapidocr["weights"])
    assert {Path(w["path"]).name for w in rapidocr["weights"] if w["redistributable"]} == {
        "PP-OCRv6_det_small.onnx",
        "PP-OCRv6_rec_small.onnx",
    }
    assert {t["execution_mode"] for t in rapidocr["target_artifacts"]} == {"uv_venv"}

    yolo = by_id["yolo"]
    assert len(yolo["weights"]) >= 2
    assert all(
        w["redistributable"] is False and w["auth_scope"] == "license:agpl-3.0" for w in yolo["weights"]
    )
    assert {t["execution_mode"] for t in yolo["target_artifacts"]} == {"uv_venv"}

    libreyolo = by_id["libreyolo"]
    assert len(libreyolo["weights"]) == 4
    assert all(
        w["license"] == "MIT" and w["redistributable"] is False and w["auth_scope"] == "public"
        for w in libreyolo["weights"]
    )
    assert {t["execution_mode"] for t in libreyolo["target_artifacts"]} == {"uv_venv"}

    assert len(by_id["yoao.trainer.ultralytics"]["entrypoint_digest"]) == 64
    assert {t["execution_mode"] for t in by_id["yoao.trainer.ultralytics"]["target_artifacts"]} == {"uv_venv"}
    assert len(by_id["yoao.trainer.libreyolo"]["entrypoint_digest"]) == 64
    assert "target_artifacts" not in by_id["yoao.trainer.libreyolo"]
    assert "ghcr.io/yoao-labs/" not in json.dumps(index)

    assert (ROOT / "catalog-index.json").is_file()
    on_disk = json.loads((ROOT / "catalog-index.json").read_text(encoding="utf-8"))
    assert on_disk == index


def test_inference_dockerfiles_stamp_valid_v1_manifest_labels() -> None:
    inference_root = ROOT / "plugins" / "inference"
    dockerfiles = sorted(
        p for p in inference_root.glob("*/Dockerfile*") if p.name in {"Dockerfile", "Dockerfile.cpu"}
    )
    assert len(dockerfiles) == 6
    for df in dockerfiles:
        text = df.read_text(encoding="utf-8")
        match = re.search(r"^LABEL\s+io\.yoao\.plugin\.manifest='([^']+)'\s*$", text, re.MULTILINE)
        assert match is not None, f"{df} missing io.yoao.plugin.manifest label"
        embedded = json.loads(match.group(1))
        parsed = validate_manifest_dict(embedded)
        assert parsed.manifest_schema == "yoao-extension-manifest/v1"
        assert parsed.extension_point == "inference"
        assert parsed.extension["execution_mode"] == "container"


@pytest.mark.skipif("UV_RELEASE_DIR" not in os.environ, reason="requires built release archives")
def test_catalog_resolves_complete_portable_packages():
    release = Path(os.environ["UV_RELEASE_DIR"])
    pin = json.loads((ROOT / ".github/actions/stage-inference-wheels/manifest.json").read_bytes())
    assert {item["name"] for item in pin["files"]} == {"yoao-plugin-sdk", "yoao-sdk"}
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
                manifest = json.loads(package.read("manifest.json"))
                validate_manifest_dict(manifest)
                assert manifest["extension"]["execution_mode"] == "uv_venv"
                assert manifest["extension"]["lockfile"] == "requirements.lock"
                for item in pin["files"]:
                    wheel = package.read(f"wheels/{item['file']}")
                    assert hashlib.sha256(wheel).hexdigest() == item["sha256"]
                ext = manifest["extension"]
                lock = package.read("requirements.lock")
                assert lock == (ROOT / plugin["repo_path"] / target["lockfile"]).read_bytes()
                assert (
                    hashlib.sha256(lock).hexdigest()
                    == ext["lockfile_sha256"]
                    == target["lockfile_sha256"]
                )
                assert manifest["manifest_schema"] == "yoao-extension-manifest/v1"
                assert manifest["extension_point"] == "inference"
                assert manifest["plugin_id"] == plugin["plugin_id"]
                assert manifest["version"] == plugin["version"]
                assert manifest["entrypoint"] == target["entrypoint"]
                assert ext["compute"]["device"] == target["device"]
                assert (ext["compute"]["gpu_memory_mb"] > 0) == (target["device"] == "cuda")
                (inner,) = ext["target_artifacts"]
                for key in ("os", "arch", "device", "execution_mode", "python_version"):
                    assert inner[key] == target[key]
                assert "package_url" not in inner and "package_sha256" not in inner
                assert b"../" not in lock and b"file:" not in lock
                wheels = {
                    line.split()[0][2:] for line in lock.decode().splitlines() if line.startswith("./wheels/")
                }
                assert set(package.namelist()) == {"requirements.lock", "manifest.json", *wheels}
                assert all(name.endswith(".whl") for name in wheels)
                for name in wheels:
                    assert hashlib.sha256(package.read(name)).hexdigest().encode() in lock
                (sdk,) = [name for name in wheels if name.startswith("wheels/yoao_plugin_sdk-")]
                with zipfile.ZipFile(io.BytesIO(package.read(sdk))) as wheel:
                    for module in ("uv_cuda", "uv_qualification"):
                        assert f"yoao_plugin_sdk/inference/runtime/{module}.py" in wheel.namelist()
                plan = ext["weight_plan"]
                assert plan["weights"] == plugin["weights"]
                assert "weights" not in ext
                assert {s["model_id"] for s in plan["selections"]} == {m["id"] for m in ext["models"]}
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
                elif plugin["plugin_id"] == "libreyolo":
                    assert any(name.startswith("wheels/yoao_libreyolo_native-") for name in wheels)
                    assert ext["managed_model_compatibility"] == []
                    assert "managed_models" not in manifest["capabilities"]
                    assert len(plan["selections"]) == 4
                    assert all(len(s["assets"]) == 1 for s in plan["selections"])
                else:
                    assert len(plan["selections"]) == 4
                    assert all(len(s["assets"]) == 1 for s in plan["selections"])
            packages.add(archive)
    assert packages == set(release.glob("*.zip"))
    assert packages
