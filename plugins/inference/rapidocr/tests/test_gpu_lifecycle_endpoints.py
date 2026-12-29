"""HTTP wiring tests for the RapidOCR managed lifecycle contract."""

from __future__ import annotations

import asyncio
import importlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from yoao.contracts.protocol_v2.lifecycle import (
    AdmissionScope,
    AdmissionTokenClaims,
    GPU_ADMISSION_TOKEN_HEADER,
    GPU_GENERATION_HEADER,
    GPU_HEALTH_CHALLENGE_HEADER,
    GPU_HEALTH_CHALLENGE_QUERY_PARAM,
    encode_ed25519_public_key,
    sign_admission_token,
)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from starlette.datastructures import Headers


class _Session:
    def get_providers(self) -> list[str]:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]


class _Component:
    def __init__(self) -> None:
        self.session = SimpleNamespace(session=_Session())


class _Engine:
    def __init__(self) -> None:
        self.text_det = _Component()
        self.text_cls = _Component()
        self.text_rec = _Component()


class _Factory:
    def __init__(self, **_kwargs) -> None:
        pass

    def build(self, _resolved) -> _Engine:
        return _Engine()

    @staticmethod
    def configured_device() -> str:
        return "cuda"


@pytest.fixture()
def managed_client(monkeypatch):
    private_key = Ed25519PrivateKey.generate()
    keyring = json.dumps(
        {"current": encode_ed25519_public_key(private_key.public_key())}
    )
    monkeypatch.setenv("GPU_LIFECYCLE_VERIFY_KEYS_JSON", keyring)
    monkeypatch.setenv("GPU_LIFECYCLE_REGISTRY_ID", "backend-rapidocr")
    monkeypatch.setenv("GPU_LIFECYCLE_RESOURCE_ID", "node-a/GPU-1")
    monkeypatch.setenv("RAPIDOCR_MANAGED_LIFECYCLE_VERIFIED", "1")

    import main

    main = importlib.reload(main)
    monkeypatch.delenv("YOAO_PLUGIN_EXECUTION_MODE")
    monkeypatch.setattr(main, "RapidOCREngineFactory", _Factory)
    from fastapi.testclient import TestClient

    with TestClient(main.app) as client:
        yield main, client, private_key


def _token(
    private_key: Ed25519PrivateKey,
    boot_id: str,
    scope: AdmissionScope,
    *,
    jti: str,
    generation: str | None = None,
    control_epoch: str = "1",
    owner: str = "platform-1",
    operation: str = "operation-1",
) -> str:
    control = scope in {
        AdmissionScope.DRAIN,
        AdmissionScope.UNLOAD,
        AdmissionScope.RESUME,
        AdmissionScope.MODE,
        AdmissionScope.RESET,
    }
    claims = AdmissionTokenClaims(
        backend_registry_id="backend-rapidocr",
        gpu_resource_id="node-a/GPU-1",
        boot_id=boot_id,
        generation=generation,
        control_epoch=control_epoch,
        scope=scope,
        jti=jti,
        exp=int(time.time()) + 60,
        owner=owner if control else None,
        operation=operation if control else None,
    )
    return sign_admission_token(claims, private_key=private_key, kid="current")


def _promote(client, private_key: Ed25519PrivateKey) -> str:
    boot_id = client.get("/health").json()["residency"]["boot_id"]
    response = client.post(
        "/lifecycle/mode",
        headers={
            "X-YOAO-GPU-Admission-Token": _token(
                private_key,
                boot_id,
                AdmissionScope.MODE,
                jti="mode-1",
                operation="mode-1",
            )
        },
        json={"gate": "enforce", "control_epoch": "1"},
    )
    assert response.status_code == 200, response.text
    return boot_id


def test_health_echoes_only_exact_gpu_challenge(managed_client) -> None:
    _, client, _ = managed_client
    challenge = "ab" * 32
    response = client.get(
        "/health",
        headers={GPU_HEALTH_CHALLENGE_HEADER: challenge},
        params={GPU_HEALTH_CHALLENGE_QUERY_PARAM: challenge},
    )
    assert response.status_code == 200
    assert response.headers[GPU_HEALTH_CHALLENGE_HEADER] == challenge
    assert response.headers["cache-control"] == "no-store"

    ordinary = client.get("/health")
    assert GPU_HEALTH_CHALLENGE_HEADER not in ordinary.headers
    mismatch = client.get(
        "/health",
        headers={GPU_HEALTH_CHALLENGE_HEADER: challenge},
        params={GPU_HEALTH_CHALLENGE_QUERY_PARAM: "cd" * 32},
    )
    assert mismatch.status_code == 200
    assert GPU_HEALTH_CHALLENGE_HEADER not in mismatch.headers


def test_health_reports_physical_gpu_selection(managed_client, monkeypatch) -> None:
    _, client, _ = managed_client
    monkeypatch.setenv("GPU_PHYSICAL_DEVICE_TOKEN", "index:1")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "void")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    assert client.get("/health").json()["gpu_info"] == {
        "physical_device_token": "index:1",
        "device_index": 1,
    }


def test_health_marks_managed_hardware_facts_as_observed(managed_client, monkeypatch) -> None:
    main, client, _ = managed_client
    monkeypatch.setenv("GPU_PHYSICAL_DEVICE_TOKEN", "MIG-configured")
    monkeypatch.setenv("YOAO_PLUGIN_DEVICE", "cuda:0")
    runtime = main.app.state.runtime
    runtime.device_policy = main.DevicePolicy.resolve({"terminal_cpu_enabled": False})
    runtime.plugin_gpu_facts = {"device_uuid": "GPU-measured", "driver_version": "600", "total_memory_mb": 512}

    assert client.get("/health").json()["gpu_info"] == {
        "physical_device_token": "MIG-configured",
        "device_uuid": "GPU-measured",
        "uuid_source": "observed",
        "driver_version": "600",
        "total_memory_mb": 512,
    }


@pytest.mark.parametrize(("device", "allowed"), [("cpu", False), ("gpu", True)])
def test_perfhud_limits_smi_fallback_to_gpu_profiles(monkeypatch, device, allowed) -> None:
    import main
    from fastapi.testclient import TestClient

    collector = main.NvmlPerfHudCollector

    def make_collector(*, allow_nvidia_smi_fallback, **kwargs):
        assert allow_nvidia_smi_fallback is allowed
        return collector(**kwargs)

    monkeypatch.setenv("RAPIDOCR_DEVICE", device)
    monkeypatch.delenv("YOAO_PLUGIN_EXECUTION_MODE")
    monkeypatch.setattr(main, "NvmlPerfHudCollector", make_collector)
    with TestClient(main.app):
        assert isinstance(main.app.state.runtime.perf_hud, collector)


def test_health_does_not_certify_echoed_uuid_or_report_host_as_container(monkeypatch) -> None:
    import main
    from fastapi.testclient import TestClient

    monkeypatch.delenv("YOAO_PLUGIN_EXECUTION_MODE")
    monkeypatch.setenv("YOAO_PLUGIN_GPU_UUID", "MIG-selected")
    monkeypatch.setattr(main, "physical_gpu_identity", lambda: {})
    with TestClient(main.app) as client:
        collector = main.app.state.runtime.perf_hud
        assert collector.target_gpu_uuid == "MIG-selected"
        sample = main.PerfHudSample(
            gpu_uuid=collector.target_gpu_uuid,
            gpu_mem_used_mb=32,
            gpu_temp_c=53,
            gpu_power_w=42.5,
            cpu_percent=91,
            ram_percent=82,
        )
        monkeypatch.setattr(collector, "sample_snapshot", lambda: sample)
        body = client.get("/health").json()
        assert body["gpu_info"] == {"memory_used_mb": 32}
        assert body["host"] is None


def test_health_includes_perfhud_gpu_and_container_metrics(managed_client, monkeypatch) -> None:
    main, client, _ = managed_client
    gpu_uuid = "GPU-58863733-f399-e302-3980-de3a0ead6df1"
    monkeypatch.setenv("YOAO_PLUGIN_GPU_UUID", gpu_uuid)
    monkeypatch.setenv("YOAO_PLUGIN_DEVICE", "cuda:0")
    runtime = main.app.state.runtime
    runtime.device_policy = main.DevicePolicy.resolve({"terminal_cpu_enabled": False})
    runtime.plugin_gpu_facts = {
        "device_uuid": gpu_uuid,
        "driver_version": "580.196.07",
        "total_memory_mb": 8188,
    }

    # Exercise the extended sample fields even when CI installs the older SDK.
    sample = SimpleNamespace(
        gpu_device_name="NVIDIA GeForce RTX 4060 Laptop GPU",
        gpu_uuid=gpu_uuid,
        observed_device_uuid=gpu_uuid,
        observed_mig_uuid=None,
        gpu_util_pct=37.0,
        gpu_mem_used_mb=191,
        gpu_mem_total_mb=8188,
        gpu_mem_free_mb=7615,
        gpu_temp_c=56,
        gpu_power_w=3.62,
        container_cpu_percent=1.24,
        container_memory_percent=3.17,
    )
    monkeypatch.setattr(runtime.perf_hud, "sample_snapshot", lambda: sample)
    body = client.get("/health").json()
    assert body["gpu_info"]["device_name"] == "NVIDIA GeForce RTX 4060 Laptop GPU"
    assert body["gpu_info"]["gpu_utilization_percent"] == 37
    assert body["gpu_info"]["memory_used_mb"] == 191
    assert body["gpu_info"]["memory_total_mb"] == 8188
    assert body["gpu_info"]["gpu_temperature_celsius"] == 56
    assert body["gpu_info"]["gpu_power_watts"] == 3.6
    assert body["host"] == {
        "container_cpu_percent": 1.2,
        "container_memory_percent": 3.2,
    }
    assert body["loaded"] is False

    sample.observed_device_uuid = "GPU-other"
    assert "gpu_utilization_percent" not in client.get("/health").json()["gpu_info"]


def _workload_headers(
    private_key: Ed25519PrivateKey,
    boot_id: str,
    scope: AdmissionScope,
    *,
    generation: str,
    jti: str,
) -> dict[str, str]:
    return {
        "X-YOAO-GPU-Generation": generation,
        "X-YOAO-GPU-Admission-Token": _token(
            private_key,
            boot_id,
            scope,
            generation=generation,
            jti=jti,
        ),
    }


def test_qualifier_priming_workload_uses_active_control_epoch(managed_client) -> None:
    from scripts.validate_managed_lifecycle import _workload_headers

    _main, client, private_key = managed_client
    boot_id = _promote(client, private_key)

    def token(scope, *, generation, control_epoch):
        return _token(
            private_key, boot_id, scope, generation=generation,
            control_epoch=control_epoch, jti=f"priming-epoch-{control_epoch}",
        )

    rejected = client.post(
        "/warmup",
        headers=_workload_headers(token, AdmissionScope.WARMUP, "1", control_epoch="5"),
        json={"model_id": "ocr-det"},
    )
    assert rejected.status_code == 403
    accepted = client.post(
        "/warmup",
        headers=_workload_headers(token, AdmissionScope.WARMUP, "1", control_epoch="1"),
        json={"model_id": "ocr-det"},
    )
    assert accepted.status_code == 200, accepted.text


def test_setup_and_health_publish_verified_managed_lifecycle(managed_client) -> None:
    _main, client, _private_key = managed_client

    setup = client.get("/setup").json()
    health = client.get("/health").json()

    assert setup["managed_lifecycle"]["protocol_version"] == "1"
    assert "plugin_identity" not in setup
    assert health["residency"]["state"] == "unloaded"
    assert health["residency"]["gpu_loaded"] is False
    assert set(health["residency"]["pools"]) == {"engines"}
    assert all(
        pool["resident"] is False for pool in health["residency"]["pools"].values()
    )


def test_legacy_wire_rejects_partial_duplicate_and_bodyless_managed_headers(
    managed_client,
) -> None:
    _main, client, private_key = managed_client
    boot_id = client.get("/health").json()["residency"]["boot_id"]
    token = _token(
        private_key,
        boot_id,
        AdmissionScope.WARMUP,
        generation="1",
        jti="legacy-header-guard",
    )
    workload_headers = [
        [(GPU_GENERATION_HEADER, "1")],
        [(GPU_ADMISSION_TOKEN_HEADER, token)],
        [
            (GPU_GENERATION_HEADER, "1"),
            (GPU_GENERATION_HEADER, "1"),
            (GPU_ADMISSION_TOKEN_HEADER, token),
        ],
        [
            (GPU_GENERATION_HEADER, "1"),
            (GPU_ADMISSION_TOKEN_HEADER, token),
            (GPU_ADMISSION_TOKEN_HEADER, token),
        ],
    ]

    for headers in workload_headers:
        response = client.post("/warmup", headers=headers, content=b"{")
        assert response.status_code == 403
        assert response.json()["detail"]["error_code"] == "gpu_admission_denied"

    unload = client.post(
        "/unload",
        headers={
            GPU_GENERATION_HEADER: "1",
            GPU_ADMISSION_TOKEN_HEADER: token,
        },
    )
    assert unload.status_code == 403
    assert unload.json()["detail"]["error_code"] == "gpu_admission_denied"


def test_legacy_wire_still_warms_and_bodyless_unloads(managed_client) -> None:
    _main, client, _private_key = managed_client

    warmup = client.post("/warmup")
    unload = client.post("/unload")

    assert warmup.status_code == 200, warmup.text
    assert unload.status_code == 200, unload.text
    assert unload.json() == {"ok": True, "unloaded": 1}
    assert client.get("/health").json()["residency"]["gpu_loaded"] is False


def test_warmup_accepts_legacy_context_and_model_market_flat_variants(
    managed_client,
) -> None:
    _main, client, _private_key = managed_client

    legacy = client.post(
        "/warmup",
        json={
            "tasks": [],
            "context": {
                "model_id": "ocr-e2e",
                "model_variants": {
                    "version": "v6",
                    "size": "small",
                    "lang": "universal",
                },
            },
        },
    )
    flat = client.post(
        "/warmup",
        json={
            "task": "ocr",
            "variants": {
                "version": "v5",
                "size": "mobile",
                "lang": "en",
            },
        },
    )

    assert legacy.status_code == 200, legacy.text
    assert flat.status_code == 200, flat.text
    assert client.get("/health").json()["pool"]["current_size"] == 2


def test_predict_rejects_non_object_model_variants(managed_client) -> None:
    _main, client, _private_key = managed_client

    response = client.post(
        "/predict",
        json={"tasks": [], "context": {"model_variants": ["bad"]}},
    )

    assert response.status_code == 422


def test_enforce_rejects_headerless_loading_and_bodyless_unload(managed_client) -> None:
    _main, client, private_key = managed_client
    _promote(client, private_key)

    predict = client.post("/predict", json={"tasks": [], "context": {}})
    warmup = client.post("/warmup", json={"model_id": "ocr-det"})
    unload = client.post("/unload")

    assert predict.status_code == 403
    assert warmup.status_code == 403
    assert unload.status_code == 403
    assert predict.json()["detail"]["error_code"] == "gpu_admission_denied"


def test_invalid_body_consumes_workload_jti_before_validation(managed_client) -> None:
    _main, client, private_key = managed_client
    boot_id = _promote(client, private_key)
    headers = _workload_headers(
        private_key,
        boot_id,
        AdmissionScope.PREDICT,
        generation="1",
        jti="predict-once",
    )

    invalid = client.post("/predict", headers=headers, json={"tasks": "bad"})
    replay = client.post(
        "/predict",
        headers=headers,
        json={"tasks": [], "context": {}},
    )

    assert invalid.status_code == 422
    assert replay.status_code == 403
    assert replay.json()["detail"]["error_code"] == "gpu_admission_denied"


def test_warmup_drain_unload_and_generation_tombstone(managed_client) -> None:
    _main, client, private_key = managed_client
    boot_id = _promote(client, private_key)
    warmup = client.post(
        "/warmup",
        headers=_workload_headers(
            private_key,
            boot_id,
            AdmissionScope.WARMUP,
            generation="1",
            jti="warmup-1",
        ),
        json={"model_id": "ocr-det"},
    )
    assert warmup.status_code == 200, warmup.text
    residency = client.get("/health").json()["residency"]
    assert residency["gpu_loaded"] is True
    assert residency["evictable"] is True

    owner = "evictor-1"
    operation = "drain-unload-1"
    drain = client.post(
        "/drain",
        headers={
            "X-YOAO-GPU-Generation": "2",
            "X-YOAO-GPU-Admission-Token": _token(
                private_key,
                boot_id,
                AdmissionScope.DRAIN,
                generation="2",
                jti="drain-1",
                owner=owner,
                operation=operation,
            ),
        },
        json={"generation": "2"},
    )
    assert drain.status_code == 200, drain.text
    assert drain.json()["ready_to_unload"] is True

    unloaded = client.post(
        "/unload",
        headers={
            "X-YOAO-GPU-Generation": "2",
            "X-YOAO-GPU-Admission-Token": _token(
                private_key,
                boot_id,
                AdmissionScope.UNLOAD,
                generation="2",
                jti="unload-1",
                owner=owner,
                operation=operation,
            ),
        },
        json={"generation": "2"},
    )
    assert unloaded.status_code == 200, unloaded.text
    assert unloaded.json()["residency"]["gpu_loaded"] is False
    assert unloaded.json()["residency"]["generation"] == "2"

    stale = client.post(
        "/warmup",
        headers=_workload_headers(
            private_key,
            boot_id,
            AdmissionScope.WARMUP,
            generation="2",
            jti="warmup-stale",
        ),
        json={"model_id": "ocr-det"},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["error_code"] == "gpu_generation_conflict"


def test_warmup_timeout_keeps_active_until_real_builder_finishes(
    managed_client,
    monkeypatch,
) -> None:
    main, client, private_key = managed_client
    boot_id = _promote(client, private_key)
    started = threading.Event()
    release = threading.Event()
    tracked = threading.Event()
    track_future = main.WorkloadOperation.track_future

    def observe_future(operation, future) -> None:
        track_future(operation, future)
        if future is not None:
            tracked.set()

    monkeypatch.setattr(main.WorkloadOperation, "track_future", observe_future)

    def build(_resolved) -> _Engine:
        started.set()
        release.wait()
        return _Engine()

    runtime = main.app.state.runtime
    assert runtime.engine_pool is not None
    runtime.engine_pool._build_engine = build  # noqa: SLF001
    runtime.engine_pool.build_timeout = 0.02
    with ThreadPoolExecutor(max_workers=1) as executor:
        response_future = executor.submit(
            client.post,
            "/warmup",
            headers=_workload_headers(
                private_key,
                boot_id,
                AdmissionScope.WARMUP,
                generation="1",
                jti="warmup-timeout",
            ),
            json={"model_id": "ocr-det"},
        )
        try:
            assert started.wait(timeout=1)
            assert tracked.wait(timeout=1)
            assert not response_future.done()
            residency = client.get("/health").json()["residency"]
            assert residency["active_requests"] == 1
            assert residency["builders"] == 1
        finally:
            release.set()
        response = response_future.result(timeout=5)
        assert response.status_code == 503, response.text
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            residency = client.get("/health").json()["residency"]
            if residency["active_requests"] == 0 and residency["builders"] == 0:
                break
            time.sleep(0.01)
        assert residency["active_requests"] == 0
        assert residency["builders"] == 0


@pytest.mark.asyncio
async def test_repeated_cancel_keeps_warmup_active_until_real_builder_finishes(
    monkeypatch,
) -> None:
    import main
    from yoao_plugin_sdk.inference.runtime import ManagedGpuLifecycle
    from engine_pool import EnginePool

    started = threading.Event()
    release = threading.Event()

    def build_engine(_resolved) -> _Engine:
        started.set()
        assert release.wait(timeout=2)
        return _Engine()

    pool = EnginePool(
        3,
        build_engine,
        main.inspect_engine_providers,
        build_timeout=1.0,
    )
    lifecycle = ManagedGpuLifecycle(
        pool,
        verify_keyring={},
        pool_id="engines",
        boot_id="boot-cancel",
    )
    runtime = main.AppRuntime(
        state=main.AppState.READY,
        engine_pool=pool,
        predictor=main.RapidOCRPredictor(pool),
        gpu_lifecycle=lifecycle,
    )
    monkeypatch.setattr(main.app.state, "runtime", runtime, raising=False)

    async def forbidden_builder_lookup(_resolved):
        raise AssertionError(
            "cancel handling must carry the real builder synchronously"
        )

    monkeypatch.setattr(pool, "builder_for", forbidden_builder_lookup)

    class _Request:
        headers = Headers()
        app = main.app

        async def body(self) -> bytes:
            return b'{"model_id":"ocr-det"}'

        async def json(self) -> dict[str, str]:
            return {"model_id": "ocr-det"}

    task = asyncio.create_task(main.warmup(_Request()))  # type: ignore[arg-type]
    try:
        assert await asyncio.to_thread(started.wait, 1)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        residency = await lifecycle.residency()
        assert residency.active_requests == 1
        assert residency.builders == 1

        release.set()
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            residency = await lifecycle.residency()
            if residency.active_requests == 0 and residency.builders == 0:
                break
            await asyncio.sleep(0.01)
        assert residency.active_requests == 0
        assert residency.builders == 0
    finally:
        release.set()
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await lifecycle.shutdown()


def test_unverified_deployment_does_not_advertise_managed_lifecycle(
    monkeypatch,
) -> None:
    monkeypatch.setenv("RAPIDOCR_MANAGED_LIFECYCLE_VERIFIED", "0")
    import main

    main = importlib.reload(main)

    assert "managed_lifecycle" not in main.setup()


def test_invalid_deployment_gate_fails_import(monkeypatch) -> None:
    monkeypatch.setenv("RAPIDOCR_MANAGED_LIFECYCLE_VERIFIED", "true")
    import main

    try:
        with pytest.raises(ValueError, match="exactly 0 or 1"):
            importlib.reload(main)
    finally:
        monkeypatch.setenv("RAPIDOCR_MANAGED_LIFECYCLE_VERIFIED", "0")
        importlib.reload(main)


def test_invalid_nonempty_keyring_fails_startup(monkeypatch) -> None:
    monkeypatch.setenv("GPU_LIFECYCLE_VERIFY_KEYS_JSON", "not-json")
    import main

    main = importlib.reload(main)
    from fastapi.testclient import TestClient

    monkeypatch.delenv("YOAO_PLUGIN_EXECUTION_MODE")
    with pytest.raises(ValueError, match="verify keyring"):
        with TestClient(main.app):
            pass


@pytest.mark.parametrize(
    "payload", [{"task": "aap"}, {"task": "segment", "model_id": "ocr-det"}]
)
def test_warmup_rejects_unknown_or_conflicting_task(managed_client, payload):
    _main, client, _private_key = managed_client
    response = client.post("/warmup", json=payload)
    assert response.status_code == 422
