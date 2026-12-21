"""Managed uv service boundaries, without acquiring upstream model files."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from yoao_protocol_v2 import PROTOCOL_VERSION
from yoao_protocol_v2.lifecycle import (
    GPU_HEALTH_CHALLENGE_HEADER,
    GPU_HEALTH_CHALLENGE_QUERY_PARAM,
)

import main
import predictor
import pretrained_manifest

REGISTRY = "12345678-1234-4234-8234-123456789abc"
TOKEN = "rapidocr-test-credential-" + "x" * 48
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def uv_service(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text(TOKEN)
    for name in (
        "YOAO_PLUGIN_GPU_UUID", "YOAO_PLUGIN_GPU_RESOURCE_ID",
        "YOAO_PLUGIN_IMAGE_ID", "YOAO_PLUGIN_OCI_ARTIFACT",
        "YOAO_PLUGIN_QUALIFICATION_FILE", "YOAO_PLUGIN_QUALIFICATION_SHA256",
        "ROUTE_CONTROL_TOKEN", "ROUTE_CONTROL_TOKEN_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "YOAO_PLUGIN_TOKEN_FILE": str(token),
        "YOAO_PLUGIN_REGISTRY_ID": REGISTRY,
        "ROUTE_REGISTRY_ID": REGISTRY,
        "YOAO_PLUGIN_DEVICE": "cpu",
        "YOAO_PLUGIN_ID": "rapidocr",
        "YOAO_PLUGIN_VERSION": "0.1.0",
        "YOAO_PLUGIN_EXECUTION_MODE": "uv_venv",
        "YOAO_PLUGIN_DATA_DIR": str(tmp_path),
        "YOAO_PLUGIN_ASSET_MANIFEST_SHA256": "a" * 64,
        "YOAO_PLUGIN_MANAGED_MODEL_COMPATIBILITY": "[]",
        "RAPIDOCR_DEVICE": "gpu",
        "RAPIDOCR_MANAGED_LIFECYCLE_VERIFIED": "1",
    }.items():
        monkeypatch.setenv(name, value)
    # Install the SDK's import-time authentication and lifecycle routes on a fresh app.
    monkeypatch.delitem(sys.modules, main.__name__)
    return importlib.import_module(main.__name__)


def test_empty_uv_install_advertises_manifest_without_loading_weights(uv_service, tmp_path):
    manifest = json.loads(Path(uv_service.__file__).with_name("yoao-plugin.json").read_bytes())
    with TestClient(uv_service.app, headers=AUTH) as client:
        assert client.get("/setup", headers={"Authorization": "Bearer wrong"}).status_code == 403
        setup = client.get("/setup").json()
        assert setup["protocol_version"] == PROTOCOL_VERSION
        assert setup["plugin_identity"] == {key: manifest[key] for key in ("plugin_id", "version")}
        assert setup["registry_id"] == REGISTRY
        assert setup["runtime_info"]["device"] == manifest["resource"]["device"] == "cpu"
        assert setup["managed_model_compatibility"] == []
        assert setup["terminal_lifecycle"] == {"terminal_drain_endpoint": "/lifecycle/terminal-drain"}
        assert "managed_lifecycle" not in setup
        models = {model["id"]: model for model in setup["models"]}
        assert set(models) == {model["id"] for model in manifest["models"]}
        for expected in manifest["models"]:
            model = models[expected["id"]]
            assert {key: model[key] for key in expected} == expected
            assert model["resource_profile"]["device"] == "cpu"
        challenge = "ce" * 32
        response = client.get(
            "/health",
            headers={GPU_HEALTH_CHALLENGE_HEADER: challenge},
            params={GPU_HEALTH_CHALLENGE_QUERY_PARAM: challenge},
        )
        assert response.status_code == 200
        assert response.headers[GPU_HEALTH_CHALLENGE_HEADER] == challenge
        health = response.json()
        assert health["pool_topology"] == setup["pool_topology"] == manifest["pools"]
        assert health["compute"]["configured_device"] == "cpu"
        assert health["compute"]["cpu_fallback_supported"] is False
        assert health["gpu_info"] is None
        assert health["loaded"] is False
        assert health["residency"]["gpu_loaded"] is False
        assert set(health["residency"]["pools"]) == {"engines"}
        assert client.post("/warmup", json={"model_id": "ocr-det"}).status_code == 422
        assert not (tmp_path / "models").exists()


def test_prepared_variant_is_verified_before_warmup_and_prediction(uv_service, tmp_path, monkeypatch):
    root = tmp_path / "models"
    payloads = {
        "PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx": b"local detector",
        "PP-OCRv5/cls/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx": b"local classifier",
        "PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx": b"local recognizer",
    }
    published = pretrained_manifest.descriptor()
    for asset in published["assets"]:
        if asset["path"] in payloads:
            data = payloads[asset["path"]]
            asset.update(size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(pretrained_manifest, "descriptor", lambda: published)
    builds = []

    def construct(*, params):
        builds.append(params)
        component = SimpleNamespace(session=SimpleNamespace(
            session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
        ))
        return SimpleNamespace(text_det=component, text_cls=component, text_rec=component)

    monkeypatch.setattr(predictor, "RapidOCR", construct)
    context = {"model_id": "ocr-rec", "model_variants": {"version": "v5", "size": "mobile", "lang": "en"}}
    request = {"tasks": [{"id": "t1", "file_path": "crop.png"}], "context": context}
    with TestClient(uv_service.app, headers=AUTH) as client:
        boot = client.get("/health").json()["residency"]["boot_id"]
        assert client.post("/predict", json=request).status_code == 422
        for path, data in payloads.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        rec = root / "PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx"
        rec.write_bytes(b"wrong recognizer")
        assert client.post("/warmup", json=context).status_code == 422
        assert not builds
        rec.write_bytes(b"local recognizer")
        assert client.post("/warmup", json=context).status_code == 200
        assert len(builds) == 1
        assert [builds[0][f"{part}.model_path"] for part in ("Det", "Cls", "Rec")] == [
            str(root / path) for path in payloads
        ]
        assert builds[0]["EngineConfig.onnxruntime.use_cuda"] is False
        assert client.get("/health").json()["residency"]["boot_id"] == boot
        # Never substitute the installed English selection for the advertised default.
        assert client.post("/warmup", json={"model_id": "ocr-rec"}).status_code == 422
        replacement = tmp_path / "other.onnx"
        replacement.write_bytes(b"other recognizer")
        replacement.replace(rec)
        assert client.post("/predict", json=request).status_code == 422
        rec.unlink()
        replacement.write_bytes(b"local recognizer")
        rec.symlink_to(replacement)
        assert client.post("/warmup", json=context).status_code == 422
        replacement.replace(rec)
        assert client.post("/warmup", json=context).json()["cache_hit"] is True

    with TestClient(uv_service.app, headers=AUTH) as restarted:
        assert restarted.get("/health").json()["residency"]["boot_id"] != boot
        assert restarted.post("/warmup", json=context).json()["cache_hit"] is False
        assert len(builds) == 2


@pytest.mark.parametrize("digest", ["", "bad", "g" * 64])
def test_uv_requires_valid_plan_binding(uv_service, monkeypatch, digest):
    monkeypatch.setenv("YOAO_PLUGIN_ASSET_MANIFEST_SHA256", digest)
    with pytest.raises(RuntimeError, match="weight plan"):
        with TestClient(uv_service.app):
            pytest.fail("started without a valid uv plan")


def test_non_uv_still_requires_approved_inventory(uv_service, monkeypatch):
    monkeypatch.setenv("YOAO_PLUGIN_EXECUTION_MODE", "container")
    with pytest.raises(FileNotFoundError, match="assets.json"):
        with TestClient(uv_service.app):
            pytest.fail("started without an OCI inventory")


def test_uv_cuda_refuses_to_start_without_admission_keys(uv_service, monkeypatch):
    gpu = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    monkeypatch.setenv("YOAO_PLUGIN_DEVICE", "cuda:0")
    monkeypatch.setenv("YOAO_PLUGIN_GPU_RESOURCE_ID", "node-a/gpu")
    monkeypatch.setenv("YOAO_PLUGIN_GPU_UUID", gpu)
    monkeypatch.delenv("YOAO_PLUGIN_GPU_KEYRING_FILE", raising=False)
    monkeypatch.delenv("GPU_LIFECYCLE_VERIFY_KEYS_JSON", raising=False)
    with pytest.raises(RuntimeError, match="keyring"):
        with TestClient(uv_service.app):
            pytest.fail("CUDA started without signed admission")
