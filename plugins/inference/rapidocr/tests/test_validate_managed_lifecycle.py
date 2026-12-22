from __future__ import annotations

import hashlib
import json

import pytest

from scripts import validate_managed_lifecycle as validator


def test_rapidocr_version_uses_distribution_metadata(monkeypatch) -> None:
    monkeypatch.setattr(validator, "distribution_version", lambda name: f"{name}-3.9.0")

    assert validator._rapidocr_version() == "rapidocr-3.9.0"


def test_approved_weights_require_exact_hash_manifest(tmp_path, monkeypatch) -> None:
    relative_paths = ["v5/det.onnx", "v5/cls.onnx", "v5/rec.onnx"]
    manifest = {}
    for relative_path in relative_paths:
        target = tmp_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        content = relative_path.encode()
        target.write_bytes(content)
        manifest[relative_path] = hashlib.sha256(content).hexdigest()
    monkeypatch.setenv("VALIDATION_WEIGHT_SHA256_JSON", json.dumps(manifest))

    records = validator._approved_weights(
        model_dir=tmp_path,
        relative_paths=relative_paths,
        approval_ref="models:approved",
    )

    assert {record["name"] for record in records} == {
        "det.onnx",
        "cls.onnx",
        "rec.onnx",
    }
    assert all(record["approval_ref"] == "models:approved" for record in records)
    assert str(tmp_path) not in str(records)


def test_approved_weights_reject_hash_drift(tmp_path, monkeypatch) -> None:
    weight = tmp_path / "v5/det.onnx"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"candidate")
    monkeypatch.setenv(
        "VALIDATION_WEIGHT_SHA256_JSON",
        json.dumps({"v5/det.onnx": "0" * 64}),
    )

    with pytest.raises(RuntimeError, match="approved SHA-256"):
        validator._approved_weights(
            model_dir=tmp_path,
            relative_paths=["v5/det.onnx"],
            approval_ref="models:approved",
        )


def test_full_pool_requires_nine_cuda_sessions() -> None:
    sessions = {
        component: ["CUDAExecutionProvider", "CPUExecutionProvider"]
        for component in ("det", "cls", "rec")
    }
    snapshot = {
        "cap": 3,
        "current_size": 3,
        "session_count": 9,
        "gpu_resident": True,
        "device": "cuda",
        "provider": "CUDAExecutionProvider",
        "engines": {
            key: {
                "resident": True,
                "device": "cuda",
                "provider": "CUDAExecutionProvider",
                "sessions": {
                    component: list(providers)
                    for component, providers in sessions.items()
                },
            }
            for key in ("mobile", "server", "medium")
        },
    }

    validator._assert_full_gpu_pool(snapshot)

    snapshot["engines"]["medium"]["sessions"]["rec"] = ["CPUExecutionProvider"]
    with pytest.raises(AssertionError, match="runtime provider fallback.*medium.*rec"):
        validator._assert_full_gpu_pool(snapshot)


def test_failure_path_emits_strict_nonpassing_evidence() -> None:
    evidence = validator._failed_evidence(RuntimeError("local path must not leak"))

    assert evidence["schema_version"] == "1"
    assert evidence["passed"] is False
    assert "local path" not in str(evidence)


@pytest.fixture
def qualification_identity(monkeypatch, tmp_path):
    values = {
        "VALIDATION_BACKEND_REGISTRY_ID": "12345678-1234-4234-8234-123456789abc",
        "VALIDATION_GPU_RESOURCE_ID": "resource-1",
        "VALIDATION_GPU_UUID": "GPU-test",
        "VALIDATION_IMAGE_ID": "sha256:" + "a" * 64,
        "YOAO_PLUGIN_OCI_ARTIFACT": "local/rapidocr@sha256:" + "b" * 64,
        "YOAO_PLUGIN_ASSET_MANIFEST_SHA256": "c" * 64,
        "YOAO_PLUGIN_REGISTRY_ID": "12345678-1234-4234-8234-123456789abc",
        "ROUTE_REGISTRY_ID": "12345678-1234-4234-8234-123456789abc",
        "YOAO_PLUGIN_GPU_RESOURCE_ID": "resource-1",
        "YOAO_PLUGIN_GPU_UUID": "GPU-test",
        "YOAO_PLUGIN_DEVICE": "cuda:0",
        "YOAO_PLUGIN_IMAGE_ID": "sha256:" + "a" * 64,
        "YOAO_PLUGIN_ID": "rapidocr",
        "YOAO_PLUGIN_VERSION": "0.1.0",
        "YOAO_PLUGIN_TOKEN_FILE": str(tmp_path / "token"),
        "YOAO_PLUGIN_DATA_DIR": str(tmp_path),
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("YOAO_PLUGIN_QUALIFICATION_FILE", raising=False)
    monkeypatch.delenv("YOAO_PLUGIN_QUALIFICATION_SHA256", raising=False)
    return values


@pytest.mark.parametrize("name", ["VALIDATION_BACKEND_REGISTRY_ID", "VALIDATION_GPU_RESOURCE_ID"])
def test_qualification_rejects_missing_registered_identity(qualification_identity, monkeypatch, name):
    monkeypatch.delenv(name)
    with pytest.raises(RuntimeError, match=name):
        validator._deployment_identity()


@pytest.mark.parametrize("name", [
    "YOAO_PLUGIN_REGISTRY_ID", "ROUTE_REGISTRY_ID", "YOAO_PLUGIN_GPU_RESOURCE_ID",
    "YOAO_PLUGIN_GPU_UUID", "YOAO_PLUGIN_DEVICE", "YOAO_PLUGIN_IMAGE_ID",
])
def test_qualification_rejects_mismatched_deployment_identity(qualification_identity, monkeypatch, name):
    monkeypatch.setenv(name, "different")
    with pytest.raises(RuntimeError, match="identities differ"):
        validator._deployment_identity()


@pytest.mark.asyncio
async def test_operator_route_binding_enforces_real_admission(tmp_path, monkeypatch):
    import httpx
    from fastapi import FastAPI
    from yoao_plugin_sdk.inference.runtime.plugin_service import install_plugin_service

    registry = "12345678-1234-4234-8234-123456789abc"
    secret = "route-test-secret-" + "x" * 32
    token_file = tmp_path / "token"
    token_file.write_text(secret, encoding="utf-8")
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("YOAO_PLUGIN_DEVICE", "cpu")
    monkeypatch.setenv("YOAO_PLUGIN_REGISTRY_ID", registry)
    monkeypatch.setenv("ROUTE_REGISTRY_ID", registry)
    app = FastAPI()
    install_plugin_service(app, lambda: None)

    @app.post("/predict")
    async def predict():
        return {"accepted": True}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {secret}"},
    ) as client:
        assert (await client.post("/predict")).status_code == 503
        await validator._bind_operator_routes(client, registry_id=registry, route_secret=secret)
        assert (await client.post("/predict")).json() == {"accepted": True}
        client.event_hooks["request"].clear()
        assert (await client.post("/predict")).status_code == 401


def test_generated_fixture_must_match_approved_digest(tmp_path):
    with pytest.raises(RuntimeError, match="generated fixture does not match"):
        validator._approved_fixture(tmp_path, "0" * 64, "fixture:approved")

    expected = validator.artifact_evidence(
        validator._make_fixture(tmp_path / "expected"),
        kind="fixture",
        approval_ref="fixture:approved",
    )["sha256"]
    path, record = validator._approved_fixture(tmp_path, expected, "fixture:approved")
    assert path.is_file()
    assert record["sha256"] == expected
    assert record["approval_ref"] == "fixture:approved"


def test_produced_runtime_evidence_binds_observed_driver_to_native_plugin(qualification_identity, monkeypatch, tmp_path):
    from yoao_plugin_sdk.inference.runtime.plugin_service import plugin_verified_lifecycle
    from yoao_lifecycle_contract import REQUIRED_CONTRACT_CHECKS, memory_cycle_evidence

    registry = qualification_identity["VALIDATION_BACKEND_REGISTRY_ID"]
    resource = qualification_identity["VALIDATION_GPU_RESOURCE_ID"]
    gpu_uuid = qualification_identity["VALIDATION_GPU_UUID"]
    runtime = {"python": "3.10.12", "onnxruntime": "1.23.2", "cuda": "12.8.0"}
    gpu = {"device_uuid": gpu_uuid, "driver_version": "595.99.02", "total_memory_mb": 24576}
    weights = [{"sha256": "d" * 64, "size_bytes": 31}]
    topology = {"engines": {"cap": 3}}
    counts = {"engines": 9}
    cycles = []
    for index in (1, 2):
        cycle = memory_cycle_evidence(
            cycle=index, generation=str(index),
            context_samples_mb=[100] * 5, loaded_samples_mb=[1100] * 3,
            unloaded_samples_mb=[100] * 5,
        )
        cycle["session_observations"] = {"engines": [["CUDAExecutionProvider"]] * 9}
        cycles.append(cycle)
    report = {
        "schema_version": "1", "backend_name": "rapidocr",
        "generated_at": "2026-10-30T12:00:00Z", "passed": True, "blockers": [],
        "deployment": {
            "git_commit": "e" * 40,
            "image_id": qualification_identity["VALIDATION_IMAGE_ID"],
            "runtime_versions": validator._deployment_runtime_versions(runtime, gpu, registry_id=registry, resource_id=resource),
            "pool_topology": {"registry_id": registry, "gpu_resource_id": resource, "pools": topology, "session_counts": counts},
        },
        "artifacts": [
            {"kind": "weight", "name": "model.onnx", **weights[0], "approval_ref": "internal"},
            {"kind": "fixture", "name": "fixture.png", "sha256": "f" * 64, "size_bytes": 10, "approval_ref": "internal"},
        ],
        "gpu": {"uuid": gpu_uuid, "total_memory_mb": gpu["total_memory_mb"], "driver_version": gpu["driver_version"], "runtime_version": runtime["cuda"], "visible_device_count": 1},
        "cycles": cycles,
        "contract_checks": {name: True for name in REQUIRED_CONTRACT_CHECKS},
        "final_residency": {
            "state": "unloaded", "gpu_loaded": False, "evictable": False,
            "active_requests": 0, "builders": 0, "borrowers": 0,
            "pools": {"engines": {"resident": False}},
            "identity": {"backend_registry_id": registry, "gpu_resource_id": resource},
        },
        "runtime_ephemera_clean": True,
    }

    def save():
        raw = json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        path = tmp_path / "qualification.json"
        path.write_bytes(raw)
        monkeypatch.setenv("YOAO_PLUGIN_QUALIFICATION_FILE", str(path))
        monkeypatch.setenv("YOAO_PLUGIN_QUALIFICATION_SHA256", hashlib.sha256(raw).hexdigest())

    save()
    args = {"pool_topology": topology, "runtime_versions": runtime, "gpu_facts": gpu, "expected_weights": weights, "session_counts": counts}
    assert plugin_verified_lifecycle(**args) is True
    gpu["driver_version"] = "different"
    with pytest.raises(ValueError, match="measured"):
        plugin_verified_lifecycle(**args)
