"""ORT provider 探测与 /health 语义回归测试。"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import sys
import time
import types
import weakref
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from yoao_inference_contract.plugin import InferenceExtensionManifestV1
from yoao_plugin_sdk.inference.runtime import uv_qualification
from yoao_protocol_v2.lifecycle import (
    AdmissionScope,
    AdmissionTokenClaims,
    GPU_ADMISSION_TOKEN_HEADER,
    GPU_GENERATION_HEADER,
    encode_ed25519_public_key,
    sign_admission_token,
)

# Provider 测试不触发图像解码；允许在未安装 OpenCV 的 API 虚拟环境里导入 main。
try:
    import cv2  # noqa: F401
except ImportError:
    sys.modules["cv2"] = types.ModuleType("cv2")

import main as backend_main


class _FakeSession:
    def __init__(self, providers):
        self.providers = list(providers)

    def get_providers(self):
        return list(self.providers)


def _install_ort(monkeypatch, *, available, actual=None, error=None):
    module = types.ModuleType("onnxruntime")
    module.get_available_providers = lambda: list(available)
    calls = []

    def inference_session(path, providers):
        calls.append((path, providers))
        if error is not None:
            raise error
        return _FakeSession(actual or [])

    module.InferenceSession = inference_session
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return calls


def _reset_probe(monkeypatch) -> None:
    monkeypatch.setattr(
        backend_main.app.state,
        "runtime",
        backend_main.AppRuntime(state=backend_main.AppState.STARTING),
        raising=False,
    )


def test_probe_uses_cpu_when_cuda_is_not_listed(monkeypatch):
    _reset_probe(monkeypatch)
    calls = _install_ort(
        monkeypatch,
        available=["CPUExecutionProvider"],
    )

    assert backend_main._probe_providers() == ["CPUExecutionProvider"]
    assert calls == []


def test_probe_detects_silent_cpu_fallback(monkeypatch):
    _reset_probe(monkeypatch)
    monkeypatch.setattr(backend_main.os.path, "exists", lambda _path: True)
    calls = _install_ort(
        monkeypatch,
        available=["CUDAExecutionProvider", "CPUExecutionProvider"],
        actual=["CPUExecutionProvider"],
    )

    assert backend_main._probe_providers() == ["CPUExecutionProvider"]
    assert len(calls) == 1


def test_probe_keeps_cuda_preference_only_after_cuda_session(monkeypatch):
    _reset_probe(monkeypatch)
    monkeypatch.setattr(backend_main.os.path, "exists", lambda _path: True)
    _install_ort(
        monkeypatch,
        available=["CUDAExecutionProvider", "CPUExecutionProvider"],
        actual=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    assert backend_main._probe_providers() == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_missing_model_keeps_preference_without_claiming_effective(monkeypatch):
    from fastapi import Response

    _reset_probe(monkeypatch)
    monkeypatch.setattr(backend_main.os.path, "exists", lambda _path: False)
    calls = _install_ort(
        monkeypatch,
        available=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        backend_main,
        "_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    assert backend_main._probe_providers()[0] == "CUDAExecutionProvider"
    assert calls == []
    # Missing weights must not latch optimistic CUDA preference.
    assert backend_main.app.state.runtime.provider_preference is None
    resp = Response()
    health_payload = asyncio.run(backend_main.health(resp))
    assert resp.status_code == 503
    assert health_payload["ready"] is False
    assert health_payload["ok"] is False
    assert health_payload["compute"] == {
        "configured_device": "cuda",
        "effective_provider": None,
        "cpu_fallback_supported": True,
    }

    # Once weights appear on disk, a subsequent probe runs and latches real CPU fallback.
    monkeypatch.setattr(backend_main.os.path, "exists", lambda _path: True)
    probe_calls = _install_ort(
        monkeypatch,
        available=["CUDAExecutionProvider", "CPUExecutionProvider"],
        actual=["CPUExecutionProvider"],
    )
    assert backend_main._probe_providers() == ["CPUExecutionProvider"]
    assert len(probe_calls) == 1
    assert backend_main.app.state.runtime.provider_preference == ["CPUExecutionProvider"]


def test_composite_routes_cpu_preference_to_both_business_sessions(monkeypatch):
    calls = []
    probe_calls = []

    def create_detector(**kwargs):
        calls.append(("detector", kwargs["providers"]))
        return SimpleNamespace(class_names={0: "car"})

    def create_va(_path, **kwargs):
        calls.append(("va", kwargs["providers"]))
        return object()

    class FakePipeline:
        def _resolve_class_names(self, _config):
            return [self.detector.class_names[0]]

    package = types.ModuleType("onnxtools")
    package.create_detector = create_detector
    package.VehicleAttributeORT = create_va
    pipeline_module = types.ModuleType("onnxtools.pipeline")
    pipeline_module.VehicleAttributePipeline = FakePipeline
    monkeypatch.setitem(sys.modules, "onnxtools", package)
    monkeypatch.setitem(sys.modules, "onnxtools.pipeline", pipeline_module)

    def probe_providers():
        probe_calls.append(True)
        return ["CPUExecutionProvider"]

    monkeypatch.setattr(backend_main, "_probe_providers", probe_providers)

    pipeline = backend_main._make_pipeline()

    assert calls == [
        ("detector", ["CPUExecutionProvider"]),
        ("va", ["CPUExecutionProvider"]),
    ]
    assert len(probe_calls) == 1
    assert pipeline.class_names == ["car"]


def test_partial_composite_failure_releases_constructed_detector(monkeypatch):
    references = []

    class Detector:
        pass

    def make_detector(_providers):
        detector = Detector()
        references.append(weakref.ref(detector))
        return detector

    def fail_classifier(_providers):
        raise RuntimeError("classifier construction failed")

    class FakePipeline:
        pass

    pipeline_module = types.ModuleType("onnxtools.pipeline")
    pipeline_module.VehicleAttributePipeline = FakePipeline
    monkeypatch.setitem(sys.modules, "onnxtools.pipeline", pipeline_module)
    monkeypatch.setattr(
        backend_main, "_probe_providers", lambda: ["CPUExecutionProvider"]
    )
    monkeypatch.setattr(backend_main, "_make_detector", make_detector)
    monkeypatch.setattr(backend_main, "_make_va_classifier", fail_classifier)
    with pytest.raises(RuntimeError, match="classifier construction failed"):
        backend_main._make_pipeline()
    assert references[0]() is None


def test_upstream_pipeline_shim_contract():
    onnxtools = pytest.importorskip("onnxtools")
    pipeline_module = pytest.importorskip("onnxtools.pipeline")

    detector_params = inspect.signature(onnxtools.create_detector).parameters.values()
    assert any(param.kind is inspect.Parameter.VAR_KEYWORD for param in detector_params)
    assert "providers" in inspect.signature(onnxtools.VehicleAttributeORT).parameters
    assert hasattr(pipeline_module.VehicleAttributePipeline, "_resolve_class_names")
    pipeline_module.VehicleAttributePipeline.__new__(
        pipeline_module.VehicleAttributePipeline
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.asyncio
async def test_plugin_profile_reports_factory_topology_and_enforces_device(
    monkeypatch, tmp_path, device
):
    registry = "bf7fcc5e-3be5-4ab0-a1d8-d009b4b2baaa"
    gpu_uuid = "GPU-78f02e07-08db-42cc-8758-68942a54443f"
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(tmp_path / "token"))
    monkeypatch.setenv("YOAO_PLUGIN_REGISTRY_ID", registry)
    monkeypatch.setenv("ROUTE_REGISTRY_ID", registry)
    monkeypatch.setenv("YOAO_PLUGIN_DEVICE", device)
    monkeypatch.setenv("YOAO_PLUGIN_ID", "test")
    monkeypatch.setenv("YOAO_PLUGIN_VERSION", "test")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "none")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.delenv("YOAO_PLUGIN_GPU_RESOURCE_ID", raising=False)
    monkeypatch.delenv("YOAO_PLUGIN_GPU_UUID", raising=False)
    monkeypatch.delenv("YOAO_PLUGIN_QUALIFICATION_FILE", raising=False)
    monkeypatch.setattr(backend_main, "MANAGED_LIFECYCLE_VERIFIED", True)

    def unexpected_probe(*_args, **_kwargs):
        pytest.fail("plugin startup must not construct an untracked ORT session")

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            __version__="test",
            get_available_providers=lambda: [
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ],
            InferenceSession=unexpected_probe,
        ),
    )
    monkeypatch.setattr(
        backend_main,
        "_make_detector",
        lambda: SimpleNamespace(_onnx_session=_FakeSession(["CPUExecutionProvider"])),
    )
    monkeypatch.setattr(
        backend_main.app.state,
        "runtime",
        backend_main.AppRuntime(state=backend_main.AppState.STARTING),
        raising=False,
    )

    if device == "cuda:0":
        monkeypatch.delenv("YOAO_PLUGIN_EXECUTION_MODE", raising=False)
        key = Ed25519PrivateKey.generate()
        keyring = tmp_path / "keyring.json"
        keyring.write_text(
            '{"test": "' + encode_ed25519_public_key(key.public_key()) + '"}'
        )
        monkeypatch.setenv("YOAO_PLUGIN_GPU_KEYRING_FILE", str(keyring))
        monkeypatch.setenv("YOAO_PLUGIN_GPU_RESOURCE_ID", "test-resource")
        monkeypatch.setenv("YOAO_PLUGIN_GPU_UUID", gpu_uuid)
        monkeypatch.setenv("CUDA_VERSION", "12.8.1")
        monkeypatch.setattr(
            backend_main, "observed_cuda_runtime_version", lambda: "12.8.0"
        )
        monkeypatch.setattr(
            backend_main,
            "observed_single_nvidia_gpu",
            lambda _uuid, *, query_by_uuid: {
                "device_uuid": gpu_uuid,
                "driver_version": "test-driver",
                "total_memory_mb": 1000,
            },
        )

    from fastapi import Response

    async with backend_main.lifespan(backend_main.app):
        health = await backend_main.health(Response())
        setup = backend_main.setup()
        counts = {"pipeline": 2, "detector": 1, "va": 1}
        assert "managed_lifecycle" not in setup
        assert "uv_gpu_qualification" not in setup
        if device == "cuda:0":
            assert setup["runtime_info"]["runtime_versions"]["cuda_image"] == "12.8.1"
        assert health["residency"]["evictable"] is False
        assert health["compute"]["configured_device"] == device
        assert health["compute"]["cpu_fallback_supported"] is (device == "cpu")
        assert (
            health["ort_session_counts"]
            == setup["runtime_info"]["ort_session_counts"]
            == counts
        )
        pool = backend_main.app.state.runtime.handle_pool
        if device == "cuda:0":
            with pytest.raises(backend_main.HandleDeviceError):
                async with pool.borrow("detector"):
                    pytest.fail("CPU session must not be published in a CUDA plugin")
            assert (await pool.snapshot())["current_size"] == 0
        else:
            async with pool.borrow("detector"):
                pass
            assert (await backend_main.health(Response()))["compute"]["effective_device"] == "cpu"

    # After lifespan exit, /health must return HTTP 503 with ready=False and ok=False.
    stopped_response = Response()
    stopped_health = await backend_main.health(stopped_response)
    assert stopped_response.status_code == 503
    assert stopped_health["ready"] is False
    assert stopped_health["ok"] is False
    assert stopped_health["runtime_state"] == "stopped"


class _MemoryProbe:
    def __init__(self, uuid, library):
        self.used = 0

    def probe_working_set(self):
        self.used += 32 * 1024**2
        return self

    def close(self):
        self.used = 0

    def used_bytes(self):
        return self.used


@pytest.fixture
def admission_key():
    return Ed25519PrivateKey.generate()


@pytest.fixture
def uv_cuda(monkeypatch, tmp_path, admission_key):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    manifest = InferenceExtensionManifestV1.model_validate_json(
        (root / "manifest.json").read_bytes()
    )
    target = manifest.resolve_runtime_manifest(
        execution_mode="uv_venv", device="cuda",
        lockfile_sha256=sha256((root / "uv.lock").read_bytes()).hexdigest(),
    )
    registry = "bf7fcc5e-3be5-4ab0-a1d8-d009b4b2baaa"
    gpu = "GPU-78f02e07-08db-42cc-8758-68942a54443f"
    keyring = tmp_path / "keys.json"
    keyring.write_text(
        json.dumps({"test": encode_ed25519_public_key(admission_key.public_key())})
    )
    for key, value in {
        "YOAO_PLUGIN_EXECUTION_MODE": "uv_venv",
        "YOAO_PLUGIN_INSTALLATION_ID": "75e280c4-f1aa-4707-b2ba-84430e886003",
        "YOAO_PLUGIN_ID": target.plugin_id,
        "YOAO_PLUGIN_VERSION": target.version,
        "YOAO_PLUGIN_DEVICE": "cuda:0",
        "YOAO_PLUGIN_REGISTRY_ID": registry,
        "ROUTE_REGISTRY_ID": registry,
        "YOAO_PLUGIN_GPU_RESOURCE_ID": "node/" + gpu,
        "YOAO_PLUGIN_GPU_UUID": gpu,
        "CUDA_VISIBLE_DEVICES": gpu,
        "NVIDIA_VISIBLE_DEVICES": "void",
        "YOAO_PLUGIN_DATA_DIR": str(tmp_path),
        "YOAO_PLUGIN_GPU_KEYRING_FILE": str(keyring),
        "YOAO_PLUGIN_LOCKFILE": "uv.lock",
        "YOAO_PLUGIN_ASSET_MANIFEST_SHA256": target.asset_manifest_sha256,
    }.items():
        monkeypatch.setenv(key, value)
    for key in (
        "CUDA_VERSION", "YOAO_PLUGIN_OCI_ARTIFACT", "YOAO_PLUGIN_IMAGE_ID",
        "YOAO_PLUGIN_QUALIFICATION_FILE", "YOAO_PLUGIN_QUALIFICATION_SHA256",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(backend_main.app.state, "runtime", None)
    monkeypatch.setattr(uv_qualification, "CudaMemoryProbe", _MemoryProbe)
    monkeypatch.setattr(backend_main, "_preload_uv_cuda", lambda: None)
    monkeypatch.setattr(backend_main, "observed_cuda_runtime_version", lambda: "12.8.0")

    def observed_gpu(uuid, *, query_by_uuid):
        assert query_by_uuid and uuid == gpu
        return {"device_uuid": uuid, "driver_version": "570.0", "total_memory_mb": 8192}

    monkeypatch.setattr(backend_main, "observed_single_nvidia_gpu", observed_gpu)
    monkeypatch.setitem(
        sys.modules, "onnxruntime",
        SimpleNamespace(
            __version__="1.22.0",
            get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ),
    )
    return target


def test_uv_cuda_startup_binds_qualification_to_running_service(uv_cuda):
    with TestClient(backend_main.app) as client:
        setup = client.get("/setup").raise_for_status().json()
        health = client.get("/health").raise_for_status().json()
        report = setup["uv_gpu_qualification"]
        assert report["asset_manifest_sha256"] == uv_cuda.asset_manifest_sha256
        assert report["lockfile_sha256"] == uv_cuda.lockfile_sha256
        assert report["pid"] == os.getpid()
        assert report["boot_id"] == health["residency"]["boot_id"]
        assert report["gpu_uuid"] == health["gpu_info"]["device_uuid"]
        assert report["driver_version"] == setup["runtime_info"]["driver_version"]
        assert report["cycles"] == [[0, 32 * 1024**2, 0]] * 2
        assert "cuda_image" not in setup["runtime_info"]["runtime_versions"]
        assert setup["runtime_info"]["cuda_build"] == "12.8.0"
        assert setup["managed_lifecycle"]["protocol_version"] == "1"
        assert health["compute"]["cpu_fallback_supported"] is False
        assert health["loaded_handles"] == 0
        assert client.post("/warmup").status_code == 403


@pytest.mark.parametrize("provider", ["CUDAExecutionProvider", "CPUExecutionProvider"])
def test_uv_model_must_qualify_after_signed_admission(
    uv_cuda, admission_key, monkeypatch, provider
):
    sessions = weakref.WeakSet()

    class Session:
        def get_providers(self):
            return [provider]

        def get_provider_options(self):
            return {"CUDAExecutionProvider": {"device_id": "0"}}

        def disable_fallback(self):
            sessions.add(self)

    monkeypatch.setattr(
        _MemoryProbe, "used_bytes", lambda self: self.used + len(sessions) * 1024**2
    )
    monkeypatch.setattr(
        backend_main, "_make_detector", lambda: SimpleNamespace(_onnx_session=Session())
    )
    with TestClient(backend_main.app) as client:
        setup = client.get("/setup").raise_for_status().json()
        report = setup["uv_gpu_qualification"]
        assert setup["uv_model_cycles"] == {}

        def token(scope):
            control = scope == AdmissionScope.MODE
            claims = AdmissionTokenClaims(
                backend_registry_id=report["registry_id"],
                gpu_resource_id=report["resource_id"],
                boot_id=report["boot_id"],
                control_epoch="1",
                scope=scope,
                generation=None if control else "1",
                owner="platform" if control else None,
                operation="mode" if control else None,
                jti=scope.value,
                exp=int(time.time()) + 60,
            )
            return sign_admission_token(claims, private_key=admission_key, kid="test")

        client.post(
            "/lifecycle/mode",
            headers={GPU_ADMISSION_TOKEN_HEADER: token(AdmissionScope.MODE)},
            json={"gate": "enforce", "control_epoch": "1"},
        ).raise_for_status()
        response = client.post(
            "/warmup",
            headers={
                GPU_ADMISSION_TOKEN_HEADER: token(AdmissionScope.WARMUP),
                GPU_GENERATION_HEADER: "1",
            },
            json={"model_id": "vehicle-detect"},
        )
        setup = client.get("/setup").raise_for_status().json()
        health = client.get("/health").raise_for_status().json()
        if provider == "CUDAExecutionProvider":
            response.raise_for_status()
            assert setup["uv_model_cycles"] == {"detector": [[0, 1024**2, 0]] * 2}
            assert health["compute"]["effective_device"] == "cuda:0"
        else:
            assert response.status_code == 503
            assert setup["uv_model_cycles"] == {}
            assert health["loaded_handles"] == 0
    assert not sessions


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("YOAO_PLUGIN_EXECUTION_MODE", "container", "CUDA image version"),
        ("YOAO_PLUGIN_GPU_KEYRING_FILE", "", "keyring"),
        ("YOAO_PLUGIN_ASSET_MANIFEST_SHA256", "b" * 64, "asset manifest"),
        ("YOAO_PLUGIN_ASSET_MANIFEST_SHA256", "", "asset manifest"),
        ("YOAO_PLUGIN_ID", "other", "installation binding"),
        ("YOAO_PLUGIN_INSTALLATION_ID", "", "installation binding"),
        ("YOAO_PLUGIN_DATA_DIR", "relative", "installation binding"),
        ("YOAO_PLUGIN_LOCKFILE", "missing.lock", "YOAO_PLUGIN_LOCKFILE"),
        ("CUDA_VISIBLE_DEVICES", "0", "qualification binding"),
        ("YOAO_PLUGIN_OCI_ARTIFACT", "example/onnxtools@sha256:" + "a" * 64, "qualification binding"),
        ("YOAO_PLUGIN_QUALIFICATION_FILE", "container.json", "qualification binding"),
    ],
)
def test_cuda_startup_rejects_unverified_deployment(uv_cuda, monkeypatch, key, value, error):
    monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match=error):
        with TestClient(backend_main.app):
            pytest.fail("unverified CUDA deployment started")


def test_uv_cuda_startup_requires_working_set_release(uv_cuda, monkeypatch):
    monkeypatch.setattr(_MemoryProbe, "close", lambda self: None)
    with pytest.raises(RuntimeError, match="working set"):
        with TestClient(backend_main.app):
            pytest.fail("an unreleased allocation qualified for managed unload")


@pytest.mark.asyncio
async def test_cuda_plugin_fails_closed_when_ort_has_no_cuda_provider(monkeypatch):
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", "/test/token")
    monkeypatch.setenv("YOAO_PLUGIN_REGISTRY_ID", "registry")
    monkeypatch.setenv("ROUTE_REGISTRY_ID", "registry")
    monkeypatch.setenv("YOAO_PLUGIN_DEVICE", "cuda:0")
    monkeypatch.setenv("YOAO_PLUGIN_GPU_RESOURCE_ID", "resource")
    monkeypatch.setenv("YOAO_PLUGIN_GPU_UUID", "GPU-test")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "none")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            __version__="test", get_available_providers=lambda: ["CPUExecutionProvider"]
        ),
    )
    with pytest.raises(RuntimeError, match="requires the ONNX Runtime CUDA provider"):
        async with backend_main.lifespan(backend_main.app):
            pytest.fail("a CPU-only ORT must not start a CUDA plugin")
