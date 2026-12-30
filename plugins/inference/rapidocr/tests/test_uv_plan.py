"""Managed uv service boundaries, without acquiring upstream model files."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from yoao.contracts.protocol_v2 import PROTOCOL_VERSION
from yoao.contracts.protocol_v2.lifecycle import (
    GPU_HEALTH_CHALLENGE_HEADER,
    GPU_HEALTH_CHALLENGE_QUERY_PARAM,
)

import main
import predictor
import pretrained_manifest

REGISTRY = "12345678-1234-4234-8234-123456789abc"
TOKEN = "rapidocr-test-credential-" + "x" * 48
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ENGLISH = {"model_id": "ocr-rec", "model_variants": {"version": "v5", "size": "mobile", "lang": "en"}}


@pytest.mark.parametrize("supervised", [False, True])
def test_direct_cpu_uses_operator_models_without_registry(tmp_path, monkeypatch, supervised):
    manifest = json.loads((Path(__file__).resolve().parents[1] / "manifest.json").read_bytes())
    monkeypatch.chdir(tmp_path)
    (tmp_path / "manifest.json").write_text('{"plugin_id":"spoofed","version":"9.9.9"}')
    models_dir = tmp_path / "operator-models"
    for name in main.catalog.required_assets("v5", "mobile", "universal"):
        target = models_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    for key in tuple(os.environ):
        if key.startswith(("YOAO_PLUGIN_", "GPU_LIFECYCLE_")) or key == "ROUTE_REGISTRY_ID":
            monkeypatch.delenv(key)
    monkeypatch.setenv("RAPIDOCR_MODEL_DIR", str(models_dir))
    monkeypatch.setenv("RAPIDOCR_DEVICE", "cpu")
    monkeypatch.setenv("RAPIDOCR_POOL_CAP", "2")
    monkeypatch.setenv("YOAO_PLUGIN_ID", "spoofed")
    monkeypatch.setenv("YOAO_PLUGIN_VERSION", "9.9.9")
    if supervised:
        monkeypatch.setenv("YOAO_PLUGIN_EXECUTION_MODE", "uv_venv")
        monkeypatch.setenv("YOAO_PLUGIN_HOST", "127.0.0.1")
        monkeypatch.setenv("YOAO_PLUGIN_INSTALLATION_ID", "24975bc2-74b7-491d-8011-02553472cb5b")
    else:
        token = tmp_path / "token"
        token.write_text(TOKEN)
        monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(token))
    monkeypatch.delitem(sys.modules, main.__name__)
    direct = importlib.import_module(main.__name__)
    with TestClient(direct.app) as client:
        challenge = "d8" * 32
        response = client.get(
            "/health",
            headers={GPU_HEALTH_CHALLENGE_HEADER: challenge},
            params={GPU_HEALTH_CHALLENGE_QUERY_PARAM: challenge},
        )
        assert response.status_code == 200
        assert response.headers[GPU_HEALTH_CHALLENGE_HEADER] == challenge
        health = response.json()
        if not supervised:
            for headers in ({}, {"Authorization": "Bearer wrong"}):
                assert client.get("/setup", headers=headers).status_code == 403
                assert client.post("/predict", json={}, headers=headers).status_code == 403
            client.headers.update(AUTH)
        setup = client.get("/setup").json()
        assert setup["plugin_identity"] == {key: manifest[key] for key in ("plugin_id", "version")}
        assert setup["runtime_info"]["device"] == health["compute"]["configured_device"] == "cpu"
        assert setup["runtime_info"]["runtime_versions"]["onnxruntime"]
        assert setup["pool_topology"] == health["pool_topology"] == {"engines": {"cap": 2}}
        assert set(health["residency"]["pools"]) == {"engines"}
        assert health["residency"]["boot_id"]
        assert health["residency"]["control_epoch"] is None
        assert health["gpu_info"] is None
        assert not {"registry_id", "gpu_resource_id", "physical_gpu_uuid", "terminal_lifecycle"} & setup.keys()
        models = {model["id"]: model for model in setup["models"]}
        assert models["ocr-e2e"]["variant_combinations"] == [["v5", "mobile", "universal"]]
        uninstalled = {"tasks": [{"id": "t1", "file_path": "crop.png"}], "context": ENGLISH}
        assert client.post("/predict", json=uninstalled).status_code == 422
        assert client.post("/lifecycle/terminal-drain", json={}).status_code == 404


@pytest.fixture
def uv_service(tmp_path, monkeypatch):
    monkeypatch.delenv("YOAO_PLUGIN_TOKEN_FILE", raising=False)
    for name in (
        "YOAO_PLUGIN_GPU_UUID", "YOAO_PLUGIN_GPU_RESOURCE_ID",
        "YOAO_PLUGIN_IMAGE_ID", "YOAO_PLUGIN_OCI_ARTIFACT",
        "YOAO_PLUGIN_QUALIFICATION_FILE", "YOAO_PLUGIN_QUALIFICATION_SHA256",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "YOAO_PLUGIN_REGISTRY_ID": REGISTRY,
        "ROUTE_REGISTRY_ID": REGISTRY,
        "YOAO_PLUGIN_DEVICE": "cpu",
        "YOAO_PLUGIN_ID": "rapidocr",
        "YOAO_PLUGIN_VERSION": main.BACKEND_VERSION,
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


def test_explicit_credential_still_secures_supervised_loopback(uv_service, tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text(TOKEN)
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(token))
    monkeypatch.delitem(sys.modules, main.__name__)
    secured = importlib.import_module(main.__name__)
    with TestClient(secured.app) as client:
        assert client.get("/setup").status_code == 403
        assert client.get("/setup", headers={"Authorization": "Bearer wrong"}).status_code == 403
        assert client.get("/setup", headers=AUTH).status_code == 200
        assert client.post("/warmup", headers=AUTH, json=ENGLISH).status_code == 503


def test_empty_uv_install_advertises_manifest_without_loading_weights(uv_service, tmp_path):
    manifest = json.loads((Path(__file__).resolve().parents[1] / "manifest.json").read_bytes())
    ext = manifest["extension"]
    with TestClient(uv_service.app) as client:
        setup = client.get("/setup").json()
        assert setup["protocol_version"] == PROTOCOL_VERSION
        assert setup["plugin_identity"] == {key: manifest[key] for key in ("plugin_id", "version")}
        assert setup["registry_id"] == REGISTRY
        assert setup["runtime_info"]["device"] == ext["compute"]["device"] == "cpu"
        assert setup["managed_model_compatibility"] == []
        assert setup["terminal_lifecycle"] == {"terminal_drain_endpoint": "/lifecycle/terminal-drain"}
        assert "managed_lifecycle" not in setup
        models = {model["id"]: model for model in setup["models"]}
        assert set(models) == {model["id"] for model in ext["models"]}
        for expected in ext["models"]:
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
        assert health["pool_topology"] == setup["pool_topology"] == ext["pools"]
        assert health["compute"]["configured_device"] == "cpu"
        assert health["compute"]["cpu_fallback_supported"] is False
        assert health["gpu_info"] is None
        assert health["loaded"] is False
        assert health["residency"]["gpu_loaded"] is False
        assert set(health["residency"]["pools"]) == {"engines"}
        assert client.post("/warmup", json={"model_id": "ocr-det"}).status_code == 422
        assert not (tmp_path / "models").exists()


@pytest.fixture
def pinned_models(tmp_path, monkeypatch):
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
    return {tmp_path / "models" / path: data for path, data in payloads.items()}


def install_models(models):
    for target, data in models.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def test_prepared_variant_is_verified_before_warmup_and_prediction(
    uv_service, tmp_path, monkeypatch, pinned_models
):
    builds = []

    def construct(*, params):
        builds.append(params)
        component = SimpleNamespace(session=SimpleNamespace(
            session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
        ))
        return SimpleNamespace(text_det=component, text_cls=component, text_rec=component)

    monkeypatch.setattr(predictor, "RapidOCR", construct)
    context = ENGLISH
    request = {"tasks": [{"id": "t1", "file_path": "crop.png"}], "context": context}
    with TestClient(uv_service.app) as client:
        boot = client.get("/health").json()["residency"]["boot_id"]
        assert client.post("/predict", json=request).status_code == 422
        install_models(pinned_models)
        rec = tmp_path / "models/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx"
        rec.write_bytes(b"wrong recognizer")
        assert client.post("/warmup", json=context).status_code == 422
        assert not builds
        rec.write_bytes(b"local recognizer")
        assert client.post("/warmup", json=context).status_code == 200
        assert len(builds) == 1
        paths = [Path(builds[0][f"{part}.model_path"]) for part in ("Det", "Cls", "Rec")]
        assert [path.name for path in paths] == [path.name for path in pinned_models]
        assert not any(path.exists() for path in paths)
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

    with TestClient(uv_service.app) as restarted:
        assert restarted.get("/health").json()["residency"]["boot_id"] != boot
        assert restarted.post("/warmup", json=context).json()["cache_hit"] is False
        assert len(builds) == 2


@pytest.mark.parametrize("fail_build", [False, True])
def test_uv_construction_reads_verified_bytes_after_source_replacement(
    uv_service, tmp_path, monkeypatch, pinned_models, fail_build
):
    install_models(pinned_models)
    det, cls, rec = pinned_models
    paths = []
    loaded = []

    def construct(*, params):
        if not loaded:
            replacement = tmp_path / "replacement.onnx"
            replacement.write_bytes(b"other detector")
            replacement.replace(det)
            cls.write_bytes(b"other classifier")
            rec.write_bytes(b"other recognizer")
        files = [Path(params[f"{part}.model_path"]) for part in ("Det", "Cls", "Rec")]
        paths.extend(files)
        loaded.append([path.read_bytes() for path in files])
        if fail_build:
            raise RuntimeError("engine initialization failed")
        session = SimpleNamespace(
            get_providers=lambda: ["CUDAExecutionProvider"],
            get_provider_options=lambda: {"CUDAExecutionProvider": {"device_id": "0"}},
            disable_fallback=lambda: None,
        )
        component = SimpleNamespace(session=SimpleNamespace(session=session))
        return SimpleNamespace(text_det=component, text_cls=component, text_rec=component)

    def verify_model(key, build):
        assert key == "|".join(path.name for path in pinned_models)
        build()

    monkeypatch.setattr(predictor, "RapidOCR", construct)
    with TestClient(uv_service.app) as client:
        uv_service.app.state.runtime.uv_gpu = SimpleNamespace(verify_model=verify_model)
        response = client.post("/warmup", json=ENGLISH)
        assert response.status_code == (503 if fail_build else 200), response.text
        assert loaded == [list(pinned_models.values())] * (1 if fail_build else 2)
        assert not any(path.exists() for path in paths)


def test_uv_cold_build_rejects_source_changed_after_resolution(
    uv_service, tmp_path, monkeypatch, pinned_models
):
    install_models(pinned_models)
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(snapshots))
    builds = []
    with TestClient(uv_service.app) as client:
        assets = uv_service.app.state.runtime.on_demand_assets
        resolve = assets.resolve

        def replace_after_resolution(*args):
            resolved = resolve(*args)
            Path(resolved.rec_path).write_bytes(b"other recognizer")
            return resolved

        monkeypatch.setattr(assets, "resolve", replace_after_resolution)
        monkeypatch.setattr(predictor, "RapidOCR", lambda **kw: builds.append(kw))
        response = client.post("/warmup", json=ENGLISH)
        assert not builds
        assert response.status_code == 422, response.text
        assert not list(snapshots.iterdir())


def test_uv_plan_cannot_run_unregistered(uv_service, monkeypatch):
    monkeypatch.delenv("YOAO_PLUGIN_REGISTRY_ID")
    monkeypatch.delenv("ROUTE_REGISTRY_ID")
    with pytest.raises(RuntimeError, match="weight plans require a registered"):
        with TestClient(uv_service.app):
            pytest.fail("started an unbound weight plan")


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
