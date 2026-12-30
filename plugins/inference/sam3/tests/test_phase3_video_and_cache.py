"""Phase 3 tests: SAM3 session states, atomic cache reload, reset_all_prompts, lock."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import main
import pvs_video_predictor as pvs_mod
import video_predictor as multiplex_mod
from embedding_cache import CacheEntry, EmbeddingCache
from predictor import SAM3Predictor
from pvs_video_predictor import SAM3PVSSession, SAM3PVSVideoTracker, SessionState
from yoao_plugin_sdk.inference.runtime import (
    DeviceUnavailableError,
    ManagedBuildTimeout,
    ManagedLruPool,
)
from yoao.contracts.protocol_v2 import ModelUnavailableError


def test_pvs_session_first_round_failure_marks_failed_and_close_is_idempotent(tmp_path):
    calls: list[bool] = []

    def _failing_propagate(_state, **kwargs):
        calls.append(bool(kwargs.get("propagate_preflight")))
        raise RuntimeError("CUDA error: device-side assert triggered")

    tracker = SAM3PVSVideoTracker.__new__(SAM3PVSVideoTracker)
    tracker.device = "cpu"
    tracker.cleanup_uncertain = False
    tracker.active_sessions = 1
    tracker._predictor = SimpleNamespace(propagate_in_video=_failing_propagate)

    session = SAM3PVSSession(
        lo=0,
        hi=3,
        direction="forward",
        tmp_dir=str(tmp_path / "pvs"),
        state={"temp_output_dict_per_obj": {}},
        local_count=4,
    )
    assert session.status is SessionState.OPEN_PENDING_PREFLIGHT
    assert session.started is False

    with pytest.raises(RuntimeError, match="CUDA error"):
        tracker.continue_session(session, 0, 2)

    assert calls == [True]
    assert session.status is SessionState.FAILED
    assert tracker.cleanup_uncertain is True

    # Dirty session refuses continuation.
    with pytest.raises(RuntimeError, match="failed"):
        tracker.continue_session(session, 0, 2)
    assert len(calls) == 1

    # close_session is idempotent and never double-decrements active_sessions.
    tracker.close_session(session)
    assert session.status is SessionState.CLOSED
    assert tracker.active_sessions == 0

    tracker.active_sessions = 1
    tracker.close_session(session)
    assert tracker.active_sessions == 1


def test_sam3_video_trackers_mark_cleanup_uncertain_on_cuda_load_error(
    monkeypatch, tmp_path
):
    ckpt = tmp_path / "sam3.pt"
    ckpt.write_bytes(b"weights")
    monkeypatch.setattr(pvs_mod, "_IMAGE_CKPT", str(ckpt))
    monkeypatch.setattr(multiplex_mod, "_VIDEO_CKPT", str(ckpt))

    def _raise_cuda(*_args, **_kwargs):
        raise RuntimeError("CUDA error: unknown error")

    from contextlib import nullcontext

    monkeypatch.setattr(pvs_mod.torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(multiplex_mod.torch.cuda, "device", lambda _dev: nullcontext())

    import sys
    import types

    fake_sam3 = types.ModuleType("sam3")
    fake_mb = types.ModuleType("sam3.model_builder")
    fake_mb.build_sam3_video_model = _raise_cuda
    fake_mb.build_sam3_multiplex_video_predictor = _raise_cuda
    monkeypatch.setitem(sys.modules, "sam3", fake_sam3)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", fake_mb)

    pvs = SAM3PVSVideoTracker.__new__(SAM3PVSVideoTracker)
    pvs.device = "cuda:0"
    pvs.cleanup_uncertain = False
    with pytest.raises(DeviceUnavailableError) as pvs_exc:
        pvs._load_predictor()
    assert pvs.cleanup_uncertain is True
    assert getattr(pvs_exc.value, "cleanup_uncertain", False) is True

    mpx = multiplex_mod.SAM3MultiplexVideoTracker.__new__(
        multiplex_mod.SAM3MultiplexVideoTracker
    )
    mpx.device = "cuda:0"
    mpx.cleanup_uncertain = False
    with pytest.raises(DeviceUnavailableError) as mpx_exc:
        mpx._load_predictor(False)
    assert mpx.cleanup_uncertain is True
    assert getattr(mpx_exc.value, "cleanup_uncertain", False) is True


def test_sam3_atomic_image_loader_recovers_after_lru_eviction():
    cache = EmbeddingCache(capacity=1, sam_variant="sam3")
    pred = SAM3Predictor.__new__(SAM3Predictor)
    pred.device = "cpu"
    pred.embedding_cache = cache
    pred.score_threshold = 0.5
    pred._mask_input_size = (256, 256)
    pred._lock = threading.Lock()

    set_image_calls = 0

    class _FakeProcessor:
        confidence_threshold = 0.5

        def set_image(self, image):
            nonlocal set_image_calls
            set_image_calls += 1
            return {
                "backbone_out": {"vision": "clean"},
                "original_height": image.height,
                "original_width": image.width,
            }

        def reset_all_prompts(self, state):
            state.pop("language_features", None)

        def set_text_prompt(self, _text, state):
            state["boxes"] = torch.tensor([[0.0, 0.0, 8.0, 8.0]])
            state["masks"] = torch.ones((1, 1, 8, 8), dtype=torch.bool)
            state["scores"] = torch.tensor([0.9])
            return state

    pred._processor = _FakeProcessor()

    loads = 0

    def loader():
        nonlocal loads
        loads += 1
        return Image.new("RGB", (8, 8))

    cache.put("key-a", CacheEntry({"vision": "a"}, (8, 8), False, (8, 8)))
    cache.put("key-b", CacheEntry({"vision": "b"}, (8, 8), False, (8, 8)))
    assert cache.peek("key-a") is False

    results, hit = pred.predict_text(
        None, "cat", image_loader=loader, cache_key="key-a"
    )
    assert hit is False
    assert loads == 1
    assert set_image_calls == 1
    assert results

    results2, hit2 = pred.predict_text(
        None, "cat", image_loader=loader, cache_key="key-a"
    )
    assert hit2 is True
    assert loads == 1
    assert set_image_calls == 1
    assert results2


def test_sam3_reset_all_prompts_runs_in_finally_on_prompt_exception():
    cache = EmbeddingCache(capacity=4, sam_variant="sam3")
    pred = SAM3Predictor.__new__(SAM3Predictor)
    pred.device = "cpu"
    pred.embedding_cache = cache
    pred.score_threshold = 0.5
    pred._lock = threading.Lock()

    shared_backbone = {"vision": "ok", "mutated": []}
    cache.put("k1", CacheEntry(shared_backbone, (8, 8), False, (8, 8)))
    reset_calls = 0

    class _ExplodingProcessor:
        confidence_threshold = 0.5

        def reset_all_prompts(self, state):
            nonlocal reset_calls
            reset_calls += 1
            state["backbone_out"]["mutated"].clear()

        def set_text_prompt(self, _text, state):
            state["backbone_out"]["mutated"].append("dirty")
            raise RuntimeError("boom during text prompt")

        def add_geometric_prompt(self, _box, _label, state):
            state["backbone_out"]["mutated"].append("dirty-ex")
            raise RuntimeError("boom during exemplar prompt")

    pred._processor = _ExplodingProcessor()

    with pytest.raises(RuntimeError, match="boom during text prompt"):
        pred.predict_text(None, "cat", cache_key="k1")
    assert shared_backbone["mutated"] == []
    assert reset_calls == 2

    with pytest.raises(RuntimeError, match="boom during exemplar prompt"):
        pred.predict_exemplars(
            None, [{"bbox": [0.1, 0.1, 0.5, 0.5], "label": True}], cache_key="k1"
        )
    assert shared_backbone["mutated"] == []
    assert reset_calls == 4


def test_sam3_has_no_module_global_cache_and_pool_owns_cache_attachment(monkeypatch):
    assert not hasattr(main, "_cache")

    class _FakePredictor:
        device = "cuda:0"
        cleanup_uncertain = False

        def __init__(self, embedding_cache=None):
            self.embedding_cache = embedding_cache

    monkeypatch.setattr(
        main,
        "_build_predictor",
        lambda _key, cache=None: _FakePredictor(embedding_cache=cache),
    )

    async def scenario():
        pool = ManagedLruPool(
            cap=1,
            build_resource=main._image_artifact,
            key_to_str=str,
            strict_cleanup=lambda: None,
            cleanup_attachments=main._cleanup_image_attachments,
        )
        runtime = main.AppRuntime(
            state=main.AppState.READY,
            device_policy=main.DevicePolicy(configured_device="cuda:0"),
            image_pool=pool,
        )
        monkeypatch.setattr(main.app.state, "runtime", runtime, raising=False)

        async with pool.borrow(main._POOL_KEY) as lease:
            cache = lease.resource.embedding_cache
            assert isinstance(cache, EmbeddingCache)
            cache.put("img1", CacheEntry({}, (8, 8), False, (8, 8)))

        stats = await main.cache_stats()
        assert stats["size"] == 1
        assert await pool.unload_all(reason="manual") == 1
        assert cache.size() == 0
        assert (await main.cache_stats())["size"] == 0
        await pool.shutdown()

    asyncio.run(scenario())


def test_sam3_predictor_lock_serializes_concurrent_calls():
    pred = SAM3Predictor.__new__(SAM3Predictor)
    pred.device = "cpu"
    pred.embedding_cache = None
    pred.score_threshold = 0.5
    pred._lock = threading.Lock()

    in_flight = 0
    max_in_flight = 0
    guard = threading.Lock()

    class _SlowProcessor:
        confidence_threshold = 0.5

        def set_image(self, image):
            nonlocal in_flight, max_in_flight
            with guard:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            time.sleep(0.03)
            return {
                "backbone_out": {},
                "original_height": image.height,
                "original_width": image.width,
            }

        def reset_all_prompts(self, _state):
            pass

        def set_text_prompt(self, _text, state):
            nonlocal in_flight
            time.sleep(0.02)
            with guard:
                in_flight -= 1
            state["boxes"] = torch.zeros((0, 4))
            state["masks"] = torch.zeros((0, 1, 8, 8), dtype=torch.bool)
            state["scores"] = torch.zeros((0,))
            return state

    pred._processor = _SlowProcessor()
    img = Image.new("RGB", (8, 8))
    errors: list[BaseException] = []

    def worker():
        try:
            pred.predict_text(img, "dog")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert not errors
    assert max_in_flight == 1


def test_pvs_session_start_offloads_download_and_tracks_cold_build_timeout(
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
                raise ManagedBuildTimeout("pvs build timed out", builder=builder_future)

        runtime = main.AppRuntime(
            state=main.AppState.READY,
            device_policy=main.DevicePolicy(configured_device="cuda:0"),
            pvs_pool=SimpleNamespace(
                borrow=lambda _k: None,
                builder_for_now=lambda _k: builder_future,
            ),
            pvs_sessions=_Sessions(),
        )
        monkeypatch.setattr(main.app.state, "runtime", runtime, raising=False)
        monkeypatch.setattr(main, "_video_local_path", fake_video_local_path)

        ctx = {
            "type": "video_tracker",
            "model_key": "sam3_video_interactive",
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
            await main._run_pvs_video_tracker("https://example.com/clip.mp4", ctx, _Op())

        assert len(download_threads) == 1
        assert download_threads[0] != loop_thread
        assert builder_future in tracked

    asyncio.run(scenario())
