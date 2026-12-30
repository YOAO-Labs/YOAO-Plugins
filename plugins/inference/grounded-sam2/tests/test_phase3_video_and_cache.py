"""Phase 3 tests: SAM2 video session state machine, atomic embedding reload, and lock."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import main
from embedding_cache import CacheEntry, EmbeddingCache
from predictor import GroundedSAM2Predictor
from video_pool import VideoBuildTimeout
from video_predictor import SAM2VideoSession, SAM2VideoTracker, SessionState
from yoao.contracts.protocol_v2 import ModelUnavailableError


def _fake_sam2_tracker(propagate_fn):
    tracker = SAM2VideoTracker.__new__(SAM2VideoTracker)
    tracker.sam_variant = "tiny"
    tracker.max_window_frames = 30
    tracker.max_context_frames = 60
    tracker.device = "cuda:0"
    tracker.cleanup_uncertain = False
    tracker.active_sessions = 1
    tracker._predictor = SimpleNamespace(
        propagate_in_video=propagate_fn,
        reset_state=lambda _state: None,
    )
    return tracker


def test_sam2_session_close_is_idempotent_and_rejects_continue_after_close(tmp_path):
    tracker = _fake_sam2_tracker(lambda *_a, **_kw: iter(()))
    session = SAM2VideoSession(
        lo=0,
        hi=2,
        direction="forward",
        tmp_dir=str(tmp_path / "s1"),
        state={"ok": True},
        frame_w=8,
        frame_h=8,
        local_count=3,
        status=SessionState.OPEN_READY,
    )

    tracker.close_session(session)
    assert session.status is SessionState.CLOSED
    assert tracker.active_sessions == 0

    # Second close must be a no-op and never decrement again.
    tracker.active_sessions = 1
    tracker.close_session(session)
    assert tracker.active_sessions == 1

    with pytest.raises(RuntimeError, match="closed"):
        tracker.continue_session(session, 0, 1)


def test_sam2_session_marks_failed_and_cleanup_uncertain_on_cuda_error(tmp_path):
    def _oom(*_args, **_kwargs):
        raise RuntimeError("CUDA error: out of memory")

    tracker = _fake_sam2_tracker(_oom)
    session = SAM2VideoSession(
        lo=0,
        hi=2,
        direction="forward",
        tmp_dir=str(tmp_path / "s2"),
        state={"ok": True},
        frame_w=8,
        frame_h=8,
        local_count=3,
        status=SessionState.OPEN_READY,
    )

    with pytest.raises(RuntimeError, match="CUDA error"):
        tracker.continue_session(session, 0, 1)

    assert session.status is SessionState.FAILED
    assert tracker.cleanup_uncertain is True
    with pytest.raises(RuntimeError, match="failed"):
        tracker.continue_session(session, 0, 1)


def test_grounded_sam2_atomic_image_loader_recovers_from_lru_eviction():
    cache = EmbeddingCache(capacity=1, sam_variant="tiny")
    pred = GroundedSAM2Predictor.__new__(GroundedSAM2Predictor)
    pred.embedding_cache = cache
    pred.device = "cpu"
    pred._lock = threading.Lock()

    set_calls = 0

    class _FakeSam:
        _features = {"feat": 1}
        _orig_hw = [(8, 8)]
        _is_batch = False
        _is_image_set = False

        def set_image(self, arr):
            nonlocal set_calls
            set_calls += 1
            self._features = {"shape": arr.shape}
            self._orig_hw = [arr.shape[:2]]
            self._is_image_set = True

        def predict(self, **_kwargs):
            mask = np.ones((1, 8, 8), dtype=np.float32)
            return mask, np.array([0.9], dtype=np.float32), None

    pred._sam_predictor = _FakeSam()

    loads = 0

    def loader():
        nonlocal loads
        loads += 1
        return Image.new("RGB", (8, 8), color=(255, 0, 0))

    # Populate key A, then evict key A by inserting key B (capacity=1).
    cache.put("key-a", CacheEntry({"old": 1}, (8, 8), False, (8, 8)))
    cache.put("key-b", CacheEntry({"other": 2}, (8, 8), False, (8, 8)))
    assert cache.peek("key-a") is False

    # Passing image=None with image_loader atomically reloads on cache miss.
    results, hit, _ = pred.predict_point(
        None,
        [[0.5, 0.5]],
        [1],
        image_loader=loader,
        cache_key="key-a",
    )
    assert hit is False
    assert loads == 1
    assert set_calls == 1
    assert results

    # Subsequent hit uses cache and never invokes image_loader again.
    results2, hit2, _ = pred.predict_point(
        None,
        [[0.5, 0.5]],
        [1],
        image_loader=loader,
        cache_key="key-a",
    )
    assert hit2 is True
    assert loads == 1
    assert set_calls == 1
    assert results2


def test_grounded_sam2_predictor_lock_serializes_concurrent_predicts():
    pred = GroundedSAM2Predictor.__new__(GroundedSAM2Predictor)
    pred.embedding_cache = None
    pred.device = "cpu"
    pred._lock = threading.Lock()

    in_flight = 0
    max_in_flight = 0
    guard = threading.Lock()

    class _SlowSam:
        def set_image(self, _arr):
            nonlocal in_flight, max_in_flight
            with guard:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            time.sleep(0.03)

        def predict(self, **_kwargs):
            nonlocal in_flight
            time.sleep(0.02)
            with guard:
                in_flight -= 1
            return np.ones((1, 8, 8), dtype=np.float32), np.array([0.9]), None

    pred._sam_predictor = _SlowSam()
    img = Image.new("RGB", (8, 8))

    errors: list[BaseException] = []

    def worker():
        try:
            pred.predict_point(img, [[0.5, 0.5]], [1])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert not errors
    assert max_in_flight == 1


def test_video_session_start_offloads_download_and_tracks_cold_build_timeout(
    monkeypatch, tmp_path
):
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake")

    loop_thread = threading.get_ident()
    download_threads: list[int] = []

    def fake_video_local_path(_path: str) -> str:
        download_threads.append(threading.get_ident())
        return str(video_file)

    async def scenario():
        builder_future = asyncio.get_running_loop().create_future()
        tracked: list[object] = []

        class _Op:
            def track_future(self, fut):
                tracked.append(fut)

        class _Sessions:
            async def start(self, **_kwargs):
                raise VideoBuildTimeout("video build timed out", builder=builder_future)

        runtime = main.AppRuntime(
            state=main.AppState.READY,
            device_policy=main.DevicePolicy(configured_device="cpu", strict_cuda=False),
            video_pool=SimpleNamespace(
                borrow_session=lambda _sv: None,
                builder_for_now=lambda _sv: builder_future,
            ),
            video_sessions=_Sessions(),
        )
        monkeypatch.setattr(main.app.state, "runtime", runtime, raising=False)
        monkeypatch.setattr(main, "_video_local_path", fake_video_local_path)

        ctx = {
            "type": "video_tracker",
            "from_frame": 0,
            "to_frame": 2,
            "direction": "forward",
            "seeds": [{"obj_id": 1, "bbox": {"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}}],
            "tracker_context": {
                "action": "start",
                "job_id": "job-1",
                "direction": "forward",
                "span_start_frame": 0,
                "span_end_frame": 5,
            },
        }
        with pytest.raises(ModelUnavailableError):
            await main._run_video_tracker("https://example.com/clip.mp4", ctx, _Op())

        assert len(download_threads) == 1
        assert download_threads[0] != loop_thread
        assert builder_future in tracked

    asyncio.run(scenario())
