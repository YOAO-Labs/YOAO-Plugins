"""Admission ordering and legacy workload wire compatibility."""

from __future__ import annotations

import asyncio
import sys
import threading
from types import ModuleType
from unittest.mock import MagicMock

import httpx
import pytest
from yoao.contracts.protocol_v2.errors import LifecycleErrorCode, LifecycleHTTPError
from yoao.contracts.protocol_v2.lifecycle import (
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
    pool=None,
    video_pool=None,
    video_sessions=None,
    state=None,
):
    monkeypatch.setattr(
        main.app.state,
        "runtime",
        main.AppRuntime(
            state=state or main.AppState.READY,
            device_policy=main.DevicePolicy(configured_device="cuda", strict_cuda=False),
            pool=pool if pool is not None else _ImagePool(),
            video_pool=video_pool if video_pool is not None else _VideoPool(),
            video_sessions=video_sessions,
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
        return {"ok": True, "unloaded": True, "loaded": False}

    async def snapshot_and_residency(self):
        from types import SimpleNamespace

        return (
            {
                "current_size": 0,
                "pools": {
                    "image": {"cap": 1, "current_size": 0, "loaded_keys": [], "last_evict": None, "device": None},
                    "video": {"cap": 1, "current_size": 0, "loaded_keys": [], "last_evict": None, "active_sessions": 0, "idle_seconds": 0.0, "idle_unload_seconds": 600.0, "device": None},
                },
            },
            SimpleNamespace(model_dump=lambda mode="json": {}),
        )


class _ImagePool:
    async def warmup(self, _sv, _dv):
        return False, 12, None

    def builder_for_now(self, _sv, _dv):
        return None

    async def aggregate_cache_stats(self):
        return {"size": 0, "hits": 0, "misses": 0, "hit_rate": 0.0, "buckets": {}}

    async def snapshot(self):
        return {"current_size": 0}


class _VideoPool:
    async def warmup(self, _sv):
        return False, 13, None

    def builder_for_now(self, _sv):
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


@pytest.mark.parametrize("path", ["/warmup", "/reload"])
def test_typed_workload_admits_before_malformed_json(
    monkeypatch,
    path: str,
) -> None:
    main = _load_main()
    lifecycle = _Lifecycle()
    _mount_runtime(main, monkeypatch, lifecycle=lifecycle)
    response = _run(
        _request(
            "POST",
            path,
            content=b"{",
            headers={"content-type": "application/json"},
        )
    )
    assert response.status_code == 422
    assert lifecycle.events == [f"begin:{path[1:]}", "close"]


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


@pytest.mark.parametrize(
    ("body", "expected_task"),
    [(None, "image"), ({"task_type": "video"}, "video")],
)
def test_reload_accepts_legacy_input_and_returns_modality(
    monkeypatch,
    body,
    expected_task: str,
) -> None:
    main = _load_main()
    lifecycle = _Lifecycle()
    _mount_runtime(main, monkeypatch, lifecycle=lifecycle)
    kwargs = {} if body is None else {"json": body}
    response = _run(_request("POST", "/reload", **kwargs))
    assert response.status_code == 200
    payload = response.json()
    assert payload["modality"] == expected_task
    assert payload["loaded"] is True
    assert payload["reloaded"] is True
    if expected_task == "image":
        assert set(payload) == {
            "ok",
            "loaded",
            "reloaded",
            "sam_variant",
            "dino_variant",
            "modality",
        }
    else:
        assert set(payload) == {
            "ok",
            "loaded",
            "reloaded",
            "sam_variant",
            "modality",
        }


def test_bodyless_unload_keeps_image_only_legacy_wire(monkeypatch) -> None:
    main = _load_main()
    lifecycle = _Lifecycle()
    _mount_runtime(main, monkeypatch, lifecycle=lifecycle)
    response = _run(_request("POST", "/unload"))
    assert response.status_code == 200
    assert response.json() == {"ok": True, "unloaded": True, "loaded": False}


def test_cancelled_image_inference_holds_lease_until_thread_finishes(
    monkeypatch,
) -> None:
    main = _load_main()
    from model_pool import ModelPool, ModelPoolBusyError

    started = threading.Event()
    release = threading.Event()

    class _Predictor:
        device = "cpu"
        cleanup_uncertain = False

        def predict_point(self, *_args, **_kwargs):
            started.set()
            release.wait(timeout=5)
            return [], False, None

    async def scenario() -> None:
        pool = ModelPool(
            1,
            lambda _sv, _dv, _cache: _Predictor(),
            lambda: None,
        )
        _mount_runtime(main, monkeypatch, pool=pool)
        monkeypatch.setattr(main, "fetch_image", lambda *_args, **_kwargs: object())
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
        with pytest.raises(ModelPoolBusyError):
            await pool.unload_all(reason="manual")
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert all(future.done() for future in operation.futures)
        assert await pool.unload_all(reason="manual") == 1
        await pool.shutdown()

    _run(scenario())


def test_deployment_gate_controls_declaration_and_rejects_invalid_value(
    monkeypatch,
) -> None:
    try:
        monkeypatch.setenv("GROUNDED_SAM2_MANAGED_LIFECYCLE_VERIFIED", "0")
        sys.modules.pop("main", None)
        assert "managed_lifecycle" not in _load_main().setup()

        monkeypatch.setenv("GROUNDED_SAM2_MANAGED_LIFECYCLE_VERIFIED", "1")
        sys.modules.pop("main", None)
        assert "managed_lifecycle" in _load_main().setup()

        monkeypatch.setenv("GROUNDED_SAM2_MANAGED_LIFECYCLE_VERIFIED", "true")
        sys.modules.pop("main", None)
        with pytest.raises(ValueError, match="exactly 0 or 1"):
            _load_main()
    finally:
        sys.modules.pop("main", None)


@pytest.mark.parametrize("evict", [False, True])
def test_video_session_windows_release_borrow_and_retire_state(monkeypatch, evict):
    from yoao_plugin_sdk.inference.runtime import TrackerSessionManager
    from fastapi import HTTPException
    from video_pool import VideoPool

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

        def continue_session(self, state, start, end, *, output_geometry):
            state["windows"] += 1
            return [{"window": [start, end], "sequence": state["windows"], "geometry": output_geometry}]

        def close_session(self, _state):
            self.active_sessions -= 1
            self.closed += 1

    async def scenario():
        pool = VideoPool(1, lambda _variant: Tracker(), lambda: None)
        sessions = TrackerSessionManager(ttl_seconds=300)
        _mount_runtime(main, monkeypatch, video_pool=pool, video_sessions=sessions)
        monkeypatch.setattr(main, "_video_local_path", lambda path: path)
        control = {"action": "start", "job_id": "job", "direction": "forward",
                   "span_start_frame": 0, "span_end_frame": 9}
        context = {"from_frame": 0, "to_frame": 4, "direction": "forward",
                   "output_geometry": "mask", "tracker_context": control,
                   "seeds": [{"obj_id": 1, "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}]}
        first, variant, meta = await main._run_video_tracker("source.mp4", context)
        assert first == [{"window": [0, 4], "sequence": 1, "geometry": "mask"}]
        token = meta["tracker_context"]["token"]
        assert (await pool.snapshot())["borrowers"] == 0
        assert (await pool.snapshot())["active_sessions"] == 1
        control = {"action": "continue", "job_id": "job", "direction": "forward", "token": token}
        context.update(from_frame=5, to_frame=9, tracker_context=control)
        second, _, _ = await main._run_video_tracker("source.mp4", context)
        assert second == [{"window": [5, 9], "sequence": 2, "geometry": "mask"}]
        assert (await pool.snapshot())["borrowers"] == 0
        original = trackers[0]
        if evict:
            async with pool.borrow("other-variant"):
                pass
            async with pool.borrow(variant):
                pass
            with pytest.raises(HTTPException) as exc:
                await main._run_video_tracker("source.mp4", context)
            assert exc.value.status_code == 409
            assert exc.value.detail == {"reason": "tracker_context_lost"}
        else:
            control["action"] = "close"
            result, _, meta = await main._run_video_tracker("source.mp4", context)
            assert result == [] and meta["tracker_context"]["closed"] is True
        assert original.closed == 1 and original.active_sessions == 0
        assert (await pool.snapshot())["borrowers"] == 0
        await sessions.shutdown()
        await pool.shutdown()

    _run(scenario())


def test_cancelled_session_window_holds_borrow_until_thread_finishes(monkeypatch):
    from yoao_plugin_sdk.inference.runtime import TrackerSessionManager
    from video_pool import VideoPool

    main = _load_main()
    started, release = threading.Event(), threading.Event()

    class Tracker:
        device = "cpu"
        cleanup_uncertain = False

        def __init__(self):
            self.active_sessions = 0
            self.block = False

        def start_session(self, *_args):
            self.active_sessions += 1
            return object()

        def continue_session(self, _state, _start, _end, *, output_geometry):
            if self.block:
                started.set()
                release.wait(timeout=5)
            return []

        def close_session(self, _state):
            self.active_sessions -= 1

    async def scenario():
        tracker = Tracker()
        pool = VideoPool(1, lambda _variant: tracker, lambda: None)
        sessions = TrackerSessionManager(ttl_seconds=300)
        _mount_runtime(main, monkeypatch, video_pool=pool, video_sessions=sessions)
        monkeypatch.setattr(main, "_video_local_path", lambda path: path)
        context = {
            "from_frame": 0, "to_frame": 4, "direction": "forward",
            "seeds": [{"bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}],
            "tracker_context": {"action": "start", "job_id": "job", "direction": "forward",
                                "span_start_frame": 0, "span_end_frame": 9},
        }
        _, _, meta = await main._run_video_tracker("source.mp4", context)
        context["tracker_context"] = {
            "action": "continue", "job_id": "job", "direction": "forward",
            "token": meta["tracker_context"]["token"],
        }
        tracker.block = True
        task = asyncio.create_task(main._run_video_tracker("source.mp4", context))
        try:
            while not started.is_set():
                await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert (await pool.snapshot())["borrowers"] == 1
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await pool.snapshot())["borrowers"] == 0
        await sessions.shutdown()
        await pool.shutdown()

    _run(scenario())


def test_lifespan_health_503_after_shutdown_and_independent_session_ttl(monkeypatch) -> None:
    from fastapi.responses import Response

    main = _load_main()
    monkeypatch.setattr(main, "IDLE_UNLOAD_SECONDS", 0.0)
    monkeypatch.setattr(main, "VIDEO_IDLE_UNLOAD_SECONDS", 0.0)
    monkeypatch.setattr(main, "init_perfhud_collectors", lambda: None)
    monkeypatch.setattr(main, "shutdown_perfhud_collectors", lambda: None)

    async def scenario() -> None:
        async with main.lifespan(main.app):
            runtime = main.app.state.runtime
            assert runtime.state is main.AppState.READY
            assert runtime.idle_task is None
            assert runtime.video_idle_task is None
            # Independent 300s session TTL expiry loop must still be running!
            assert runtime.video_sessions is not None
            assert runtime.video_sessions._expiry_task is not None  # noqa: SLF001
            assert not runtime.video_sessions._expiry_task.done()  # noqa: SLF001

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
