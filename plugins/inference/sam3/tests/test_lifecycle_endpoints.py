"""SAM3 admission ordering and legacy wire compatibility."""

from __future__ import annotations

import asyncio
import sys
import threading
from types import ModuleType
from unittest.mock import MagicMock

import httpx
import pytest
from yoao_protocol_v2.errors import LifecycleErrorCode, LifecycleHTTPError
from yoao_protocol_v2.lifecycle import (
    GPU_ADMISSION_TOKEN_HEADER,
    GPU_GENERATION_HEADER,
    GPU_HEALTH_CHALLENGE_HEADER,
    GPU_HEALTH_CHALLENGE_QUERY_PARAM,
)


def _load_main():
    sys.modules.setdefault(
        "torch",
        MagicMock(cuda=MagicMock(is_available=MagicMock(return_value=False))),
    )
    sys.modules.setdefault("cv2", MagicMock())
    import main

    return main


def _mount_runtime(
    main,
    monkeypatch,
    *,
    lifecycle=None,
    image_pool=None,
    multiplex_pool=None,
    pvs_pool=None,
    pvs_sessions=None,
    state=None,
):
    monkeypatch.setattr(
        main.app.state,
        "runtime",
        main.AppRuntime(
            state=state or main.AppState.READY,
            device_policy=main.DevicePolicy(configured_device="cuda:0"),
            image_pool=image_pool if image_pool is not None else _Pool(),
            multiplex_pool=multiplex_pool if multiplex_pool is not None else _Pool(),
            pvs_pool=pvs_pool if pvs_pool is not None else _Pool(),
            pvs_sessions=pvs_sessions,
            gpu_lifecycle=lifecycle if lifecycle is not None else _Lifecycle(),
        ),
        raising=False,
    )


class _Operation:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.futures = []

    def track_future(self, future) -> None:
        if future is not None:
            self.futures.append(future)

    async def close(self) -> None:
        self.events.append("close")


class _Lifecycle:
    def __init__(self, *, deny: bool = False) -> None:
        self.deny = deny
        self._allow_legacy_workloads = True
        self.events: list[str] = []

    async def begin_workload(self, scope, **_headers):
        self.events.append(f"begin:{scope.value}")
        if self.deny:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        return _Operation(self.events)

    async def legacy_unload(self):
        return {
            "ok": True,
            "unloaded": True,
            "loaded": False,
            "video_loaded": False,
        }

    async def snapshot_and_residency(self):
        from types import SimpleNamespace

        empty = {
            "cap": 1,
            "current_size": 0,
            "loaded_keys": [],
            "last_evict": None,
            "device": None,
            "active_sessions": 0,
        }
        return (
            {
                "current_size": 0,
                "pools": {
                    "image": empty,
                    "multiplex_video": empty,
                    "pvs_video": empty,
                },
            },
            SimpleNamespace(model_dump=lambda mode="json": {}),
        )


class _Pool:
    async def warmup(self, _key):
        return False, 12, None

    def builder_for_now(self, _key):
        return None


async def _request(method: str, path: str, **kwargs):
    main = _load_main()
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.request(method, path, **kwargs)


def _run(coro):
    return asyncio.run(coro)


def test_health_echoes_only_exact_gpu_challenge(monkeypatch) -> None:
    main = _load_main()
    _mount_runtime(main, monkeypatch)
    challenge = "ab" * 32
    response = _run(
        _request(
            "GET",
            "/health",
            headers={GPU_HEALTH_CHALLENGE_HEADER: challenge},
            params={GPU_HEALTH_CHALLENGE_QUERY_PARAM: challenge},
        )
    )
    assert response.status_code == 200
    assert response.headers[GPU_HEALTH_CHALLENGE_HEADER] == challenge
    assert response.headers["cache-control"] == "no-store"

    ordinary = _run(_request("GET", "/health"))
    assert GPU_HEALTH_CHALLENGE_HEADER not in ordinary.headers
    mismatch = _run(
        _request(
            "GET",
            "/health",
            headers={GPU_HEALTH_CHALLENGE_HEADER: challenge},
            params={GPU_HEALTH_CHALLENGE_QUERY_PARAM: "cd" * 32},
        )
    )
    assert mismatch.status_code == 200
    assert GPU_HEALTH_CHALLENGE_HEADER not in mismatch.headers


def test_typed_warmup_admits_before_malformed_json(monkeypatch) -> None:
    main = _load_main()
    lifecycle = _Lifecycle()
    _mount_runtime(main, monkeypatch, lifecycle=lifecycle)
    response = _run(
        _request(
            "POST",
            "/warmup",
            content=b"{",
            headers={"content-type": "application/json"},
        )
    )
    assert response.status_code == 422
    assert lifecycle.events == ["begin:warmup", "close"]


def test_admission_denial_wins_over_invalid_body(monkeypatch) -> None:
    main = _load_main()
    lifecycle = _Lifecycle(deny=True)
    _mount_runtime(main, monkeypatch, lifecycle=lifecycle)
    response = _run(
        _request(
            "POST",
            "/warmup",
            content=b"{",
            headers={"content-type": "application/json"},
        )
    )
    assert response.status_code == 403
    assert response.json()["detail"]["error_code"] == "gpu_admission_denied"
    assert lifecycle.events == ["begin:warmup"]


def test_legacy_wire_rejects_partial_duplicate_and_bodyless_managed_headers(
    monkeypatch,
) -> None:
    main = _load_main()
    lifecycle = _Lifecycle()
    _mount_runtime(main, monkeypatch, lifecycle=lifecycle)
    workload_headers = [
        [(GPU_GENERATION_HEADER, "1")],
        [(GPU_ADMISSION_TOKEN_HEADER, "signed-token")],
        [
            (GPU_GENERATION_HEADER, "1"),
            (GPU_GENERATION_HEADER, "1"),
            (GPU_ADMISSION_TOKEN_HEADER, "signed-token"),
        ],
        [
            (GPU_GENERATION_HEADER, "1"),
            (GPU_ADMISSION_TOKEN_HEADER, "signed-token"),
            (GPU_ADMISSION_TOKEN_HEADER, "signed-token"),
        ],
    ]

    for headers in workload_headers:
        response = _run(_request("POST", "/warmup", headers=headers, content=b"{"))
        assert response.status_code == 403
        assert response.json()["detail"]["error_code"] == "gpu_admission_denied"

    unload = _run(
        _request(
            "POST",
            "/unload",
            headers={
                GPU_GENERATION_HEADER: "1",
                GPU_ADMISSION_TOKEN_HEADER: "signed-token",
            },
        )
    )
    assert unload.status_code == 403
    assert unload.json()["detail"]["error_code"] == "gpu_admission_denied"


def test_predict_keeps_legacy_malformed_json_400(monkeypatch) -> None:
    main = _load_main()
    lifecycle = _Lifecycle()
    _mount_runtime(main, monkeypatch, lifecycle=lifecycle)
    response = _run(
        _request(
            "POST",
            "/predict",
            content=b"{",
            headers={"content-type": "application/json"},
        )
    )
    assert response.status_code == 400
    assert lifecycle.events == ["begin:predict", "close"]


def test_predict_rejects_oversized_body_before_gpu_admission(monkeypatch) -> None:
    main = _load_main()
    lifecycle = _Lifecycle()
    _mount_runtime(main, monkeypatch, lifecycle=lifecycle)

    response = _run(
        _request(
            "POST",
            "/predict",
            content=b"",
            headers={
                "content-type": "application/json",
                "content-length": str(main.MAX_PREDICT_REQUEST_BYTES + 1),
            },
        )
    )

    assert response.status_code == 413
    assert lifecycle.events == []


def test_reload_success_wire_is_unchanged(monkeypatch) -> None:
    main = _load_main()
    lifecycle = _Lifecycle()
    _mount_runtime(main, monkeypatch, lifecycle=lifecycle)
    response = _run(_request("POST", "/reload"))
    assert response.status_code == 200
    assert response.json() == {"ok": True, "loaded": True, "reloaded": True}
    assert lifecycle.events == ["begin:reload", "close"]


def test_bodyless_unload_keeps_full_pool_legacy_wire(monkeypatch) -> None:
    main = _load_main()
    lifecycle = _Lifecycle()
    _mount_runtime(main, monkeypatch, lifecycle=lifecycle)
    response = _run(_request("POST", "/unload"))
    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "unloaded": True,
        "loaded": False,
        "video_loaded": False,
    }


def test_cancelled_image_inference_holds_lease_until_thread_finishes(
    monkeypatch,
) -> None:
    main = _load_main()
    from yoao_plugin_sdk.inference.runtime import BuildArtifact, ManagedLruPool, ManagedPoolBusyError

    started = threading.Event()
    release = threading.Event()

    class _Predictor:
        device = "cuda:0"
        cleanup_uncertain = False

        def predict_interactive(self, *_args, **_kwargs):
            started.set()
            release.wait(timeout=5)
            return [], False, None

    async def scenario() -> None:
        pool = ManagedLruPool(
            1,
            lambda _key: BuildArtifact(_Predictor()),
            str,
            lambda: None,
        )
        _mount_runtime(main, monkeypatch, image_pool=pool)
        monkeypatch.setattr(main, "fetch_image", lambda *_args, **_kwargs: object())
        main._cache.clear()
        operation = _Operation([])
        task = asyncio.create_task(
            main._run_prompt(
                "image.jpg",
                {"type": "point", "points": [[0.5, 0.5]]},
                operation,
            )
        )
        while not started.is_set():
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        with pytest.raises(ManagedPoolBusyError):
            await pool.unload_all(reason="manual")
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert all(future.done() for future in operation.futures)
        assert await pool.unload_all(reason="manual") == 1
        await pool.shutdown()

    _run(scenario())


@pytest.mark.parametrize("kind", ["multiplex", "pvs"])
def test_cancelled_video_keeps_source_and_borrower_until_thread_finishes(
    monkeypatch,
    tmp_path,
    kind: str,
) -> None:
    main = _load_main()
    from yoao_plugin_sdk.inference.runtime import BuildArtifact, ManagedLruPool, ManagedPoolBusyError

    started = threading.Event()
    release = threading.Event()
    local_path = tmp_path / f"{kind}.mp4"
    local_path.write_bytes(b"video")

    class _Tracker:
        device = "cuda:0"
        active_sessions = 0
        cleanup_uncertain = False

        def propagate(self, *_args, **_kwargs):
            assert local_path.exists()
            started.set()
            release.wait(timeout=5)
            assert local_path.exists()
            return []

    async def scenario() -> None:
        pool = ManagedLruPool(
            1,
            lambda _key: BuildArtifact(_Tracker()),
            str,
            lambda: None,
        )
        monkeypatch.setattr(main, "_video_local_path", lambda _path: str(local_path))
        operation = _Operation([])
        if kind == "multiplex":
            _mount_runtime(main, monkeypatch, multiplex_pool=pool)
            target = main._run_video_tracker
            ctx = {
                "from_frame": 0,
                "to_frame": 1,
                "text": "car",
            }
        else:
            _mount_runtime(main, monkeypatch, pvs_pool=pool)
            target = main._run_pvs_video_tracker
            ctx = {
                "from_frame": 0,
                "to_frame": 1,
                "seeds": [{"obj_id": 1, "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}],
            }
        task = asyncio.create_task(
            target("https://example.invalid/video.mp4", ctx, operation)
        )
        while not started.is_set():
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert local_path.exists()
        assert not task.done()
        with pytest.raises(ManagedPoolBusyError):
            await pool.unload_all(reason="manual")
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not local_path.exists()
        assert await pool.unload_all(reason="manual") == 1
        await pool.shutdown()

    _run(scenario())


def test_deployment_gate_controls_declaration_and_rejects_invalid_value(
    monkeypatch,
) -> None:
    try:
        monkeypatch.setenv("SAM3_MANAGED_LIFECYCLE_VERIFIED", "0")
        sys.modules.pop("main", None)
        assert "managed_lifecycle" not in _load_main().setup()

        monkeypatch.setenv("SAM3_MANAGED_LIFECYCLE_VERIFIED", "1")
        sys.modules.pop("main", None)
        assert "managed_lifecycle" in _load_main().setup()

        monkeypatch.setenv("SAM3_MANAGED_LIFECYCLE_VERIFIED", "true")
        sys.modules.pop("main", None)
        with pytest.raises(ValueError, match="exactly 0 or 1"):
            _load_main()
    finally:
        sys.modules.pop("main", None)


@pytest.mark.parametrize("evict", [False, True])
def test_pvs_session_windows_release_borrow_and_retire_state(monkeypatch, evict):
    from yoao_plugin_sdk.inference.runtime import BuildArtifact, ManagedLruPool, TrackerSessionManager
    from fastapi import HTTPException

    main = _load_main()
    trackers = []

    class Tracker:
        device = "cpu"
        cleanup_uncertain = False

        def __init__(self):
            self.active_sessions = 0
            self.closed = 0
            trackers.append(self)

        def start_session(self, _path, _start, _end, _direction, _seeds):
            self.active_sessions += 1
            return {"windows": 0}

        def continue_session(self, state, start, end, output_geometry):
            state["windows"] += 1
            return [{"window": [start, end], "sequence": state["windows"], "geometry": output_geometry}]

        def close_session(self, _state):
            self.active_sessions -= 1
            self.closed += 1

    async def scenario():
        pool = ManagedLruPool(1, lambda _key: BuildArtifact(Tracker()), str, lambda: None)
        sessions = TrackerSessionManager(ttl_seconds=300)
        _mount_runtime(main, monkeypatch, pvs_pool=pool, pvs_sessions=sessions)
        monkeypatch.setattr(main, "_video_local_path", lambda path: path)
        control = {"action": "start", "job_id": "job", "direction": "forward",
                   "span_start_frame": 0, "span_end_frame": 9}
        context = {"from_frame": 0, "to_frame": 4, "direction": "forward",
                   "output_geometry": "polygon", "tracker_context": control,
                   "seeds": [{"obj_id": 1, "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}]}
        first, meta = await main._run_pvs_video_tracker("source.mp4", context)
        assert first == [{"window": [0, 4], "sequence": 1, "geometry": "polygon"}]
        token = meta["tracker_context"]["token"]
        assert (await pool.snapshot())["borrowers"] == 0
        assert (await pool.snapshot())["active_sessions"] == 1
        control = {"action": "continue", "job_id": "job", "direction": "forward", "token": token}
        context.update(from_frame=5, to_frame=9, tracker_context=control)
        second, _ = await main._run_pvs_video_tracker("source.mp4", context)
        assert second == [{"window": [5, 9], "sequence": 2, "geometry": "polygon"}]
        assert (await pool.snapshot())["borrowers"] == 0
        original = trackers[0]
        if evict:
            async with pool.borrow("other"):
                pass
            async with pool.borrow(main._PVS_KEY):
                pass
            with pytest.raises(HTTPException) as exc:
                await main._run_pvs_video_tracker("source.mp4", context)
            assert exc.value.status_code == 409
            assert exc.value.detail == {"reason": "tracker_context_lost"}
        else:
            control["action"] = "close"
            result, meta = await main._run_pvs_video_tracker("source.mp4", context)
            assert result == [] and meta["tracker_context"]["closed"] is True
        assert original.closed == 1 and original.active_sessions == 0
        assert (await pool.snapshot())["borrowers"] == 0
        await sessions.shutdown()
        await pool.shutdown()

    _run(scenario())


def test_lifespan_health_503_after_shutdown_and_independent_session_ttl(monkeypatch) -> None:
    from fastapi.responses import Response

    main = _load_main()
    monkeypatch.setattr(main, "IDLE_UNLOAD_SECONDS", 0.0)
    monkeypatch.setattr(main, "init_perfhud_collectors", lambda: None)
    monkeypatch.setattr(main, "shutdown_perfhud_collectors", lambda: None)

    async def scenario() -> None:
        async with main.lifespan(main.app):
            runtime = main.app.state.runtime
            assert runtime.state is main.AppState.READY
            assert runtime.idle_task is None
            # Independent 300s PVS session TTL expiry loop must still be running!
            assert runtime.pvs_sessions is not None
            assert runtime.pvs_sessions._expiry_task is not None  # noqa: SLF001
            assert not runtime.pvs_sessions._expiry_task.done()  # noqa: SLF001

            ok_resp = Response()
            ok_payload = await main.health(ok_resp)
            assert ok_resp.status_code == 200
            assert ok_payload["ok"] is True
            assert ok_payload["ready"] is True
            assert ok_payload["loaded"] is False

        stopped_resp = Response()
        stopped_payload = await main.health(stopped_resp)
        assert stopped_resp.status_code == 503
        assert stopped_payload["ok"] is False
        assert stopped_payload["ready"] is False
        assert stopped_payload["runtime_state"] == "stopped"

    _run(scenario())


def test_nvml_perfhud_rolls_back_shutdown_on_handle_failure() -> None:
    from yoao_plugin_sdk.inference.runtime import CollectorState, NvmlPerfHudCollector

    events: list[str] = []

    class _FailingNvml:
        def nvmlInit(self) -> None:
            events.append("init")

        def nvmlDeviceGetHandleByIndex(self, _idx: int):
            events.append("handle")
            raise RuntimeError("no device")

        def nvmlShutdown(self) -> None:
            events.append("shutdown")

    collector = NvmlPerfHudCollector(
        gpu_index=0, include_system=False, environ={}, nvml_module=_FailingNvml()
    )
    collector.sample_snapshot()
    assert collector.state is CollectorState.UNAVAILABLE
    assert events == ["init", "handle", "shutdown"]
    collector.close()
    assert events == ["init", "handle", "shutdown"]
