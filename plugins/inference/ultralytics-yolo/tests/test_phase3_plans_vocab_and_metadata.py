"""Phase 3 tests: YOLO open-vocab state, async receipt store, immutable plans, metadata."""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import main
from class_names import COCO80
from managed_models import _validate_installed_receipt, digest
from model_metadata import ModelMetadataStore
from predictor import OpenVocabBindingState, _ensure_open_classes
from sample_evaluations import EvaluationRequest, EvaluationRequestStore, EvaluationSeal
from schemas import (
    ClosedBuiltinPlan,
    Context,
    OpenTextPlan,
    VisualPromptPlan,
    resolve_predict_plan,
)


def test_open_vocab_oom_marks_dirty_and_forces_rebind_on_same_classes():
    calls: list[list[str]] = []
    should_fail = False

    class _FakeWorldModel:
        def set_classes(self, classes):
            calls.append(list(classes))
            if should_fail:
                raise RuntimeError("CUDA out of memory")

    model = _FakeWorldModel()
    _ensure_open_classes(model, ["cat", "dog"], "world")
    assert model._aap_open_vocab_state is OpenVocabBindingState.BOUND
    assert model._aap_classes == ("cat", "dog")
    assert calls == [["cat", "dog"]]

    # Same classes hit cache when BOUND.
    _ensure_open_classes(model, ["cat", "dog"], "world")
    assert len(calls) == 1

    # Switch classes and hit CUDA OOM mid-way: state must remain DIRTY, _aap_classes cleared.
    should_fail = True
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        _ensure_open_classes(model, ["car"], "world")
    assert model._aap_open_vocab_state is OpenVocabBindingState.DIRTY
    assert model._aap_classes is None

    # Retrying even the PREVIOUS classes must re-run set_classes (no silent reuse).
    should_fail = False
    _ensure_open_classes(model, ["cat", "dog"], "world")
    assert model._aap_open_vocab_state is OpenVocabBindingState.BOUND
    assert model._aap_classes == ("cat", "dog")
    assert calls == [["cat", "dog"], ["car"], ["cat", "dog"]]


def test_context_has_no_private_attrs_and_rejects_illegal_combinations():
    assert not Context.__private_attributes__

    # builtin_model_ref + frozen_model_ref cannot coexist.
    uid = uuid.uuid4()
    with pytest.raises(ValidationError, match="builtin_model_ref and frozen_model_ref"):
        Context.model_validate(
            {
                "task": "detect",
                "model_id": f"trained:{uid}",
                "frozen_model_ref": {
                    "model_version_id": str(uid),
                    "sha256": "a" * 64,
                    "classes_digest": "b" * 64,
                },
                "builtin_model_ref": {
                    "artifact_sha256": "c" * 64,
                    "classes_digest": "d" * 64,
                    "loader_version": "8.4.183",
                },
            }
        )

    # type="exemplar" + yolo-worldv2 must be rejected at schema boundary (422).
    with pytest.raises(ValidationError, match="YOLOE"):
        Context.model_validate(
            {
                "type": "exemplar",
                "exemplars": [{"bbox": [0.1, 0.1, 0.5, 0.5], "label": True}],
                "model_variants": {"series": "yolo-worldv2", "size": "s"},
            }
        )

    # Valid plans resolve to immutable discriminated union variants.
    closed = resolve_predict_plan(
        Context.model_validate(
            {"task": "detect", "variants": {"series": "yolo11", "size": "s"}}
        )
    )
    assert isinstance(closed, ClosedBuiltinPlan)
    assert closed.kind == "closed_builtin"
    with pytest.raises(AttributeError):
        closed.task = "segment"  # type: ignore[misc]

    text_plan = resolve_predict_plan(
        Context.model_validate(
            {
                "type": "text",
                "text": "cat",
                "model_variants": {"series": "yoloe-11", "size": "s"},
            }
        )
    )
    assert isinstance(text_plan, OpenTextPlan)
    assert text_plan.kind == "open_text"

    vp_plan = resolve_predict_plan(
        Context.model_validate(
            {
                "type": "exemplar",
                "exemplars": [{"bbox": [0.1, 0.1, 0.5, 0.5], "label": True}],
                "model_variants": {"series": "yoloe-11", "size": "s"},
            }
        )
    )
    assert isinstance(vp_plan, VisualPromptPlan)
    assert vp_plan.kind == "visual_prompt"


def test_predict_interactive_rejects_sample_evaluation_with_422(monkeypatch, tmp_path):
    monkeypatch.setenv("YOLO_DEVICE", "cpu")
    monkeypatch.setenv("YOLO_IDLE_UNLOAD_SECONDS", "0")
    monkeypatch.setattr(main, "DEVICE", "cpu")
    monkeypatch.setattr(main, "IDLE_UNLOAD_SECONDS", 0)
    monkeypatch.setattr(main, "CHECKPOINTS_DIR", tmp_path / "checkpoints")
    uid = uuid.uuid4()
    issued = int(time.time())
    payload = {
        "task": {"id": "sample-1", "file_path": "data:image/png;base64,abc"},
        "context": {
            "task": "segment",
            "model_id": f"trained:{uid}",
            "frozen_model_ref": {
                "model_version_id": str(uid),
                "sha256": "a" * 64,
                "classes_digest": "b" * 64,
            },
            "params": {"max_det": 100},
            "sample_evaluation": {
                "request_id": str(uuid.uuid4()),
                "binding_digest": "c" * 64,
                "profile_digest": "d" * 64,
                "storage_identity": str(uuid.uuid4()),
                "input_sha256": "e" * 64,
                "issued_at": issued,
                "expires_at": issued + 86400,
            },
        },
    }
    with TestClient(main.app) as client:
        response = client.post("/predict/interactive", json=payload)
    assert response.status_code == 422
    assert "Sample evaluation" in response.json()["detail"]


def test_evaluation_store_async_methods_offload_disk_io_off_event_loop(
    tmp_path, monkeypatch
):
    store = EvaluationRequestStore(tmp_path / "evals")
    loop_thread = threading.get_ident()
    io_threads: list[int] = []

    orig_write = store._write

    def tracked_write(request_id, record):
        io_threads.append(threading.get_ident())
        return orig_write(request_id, record)

    monkeypatch.setattr(store, "_write", tracked_write)

    async def scenario():
        storage_id = await store.storage_identity_async()
        issued = int(time.time())
        req = EvaluationRequest(
            request_id=uuid.uuid4(),
            binding_digest="a" * 64,
            profile_digest="b" * 64,
            storage_identity=storage_id,
            input_sha256="c" * 64,
            issued_at=issued,
            expires_at=issued + 86400,
        )
        async with store.execution_async(req) as record:
            assert record["state"] == "bound"
            await store.publish_async(
                req,
                record,
                {"results": [{"task": "t1", "result": []}]},
            )
        fetched = await store.receipt_async(
            req.request_id,
            binding_digest=req.binding_digest,
            storage_identity=storage_id,
        )
        assert fetched["state"] == "completed"

        seal_id = uuid.uuid4()
        sealed = await store.seal_async(
            seal_id,
            EvaluationSeal(
                binding_digest="d" * 64,
                profile_digest="e" * 64,
                storage_identity=storage_id,
                issued_at=issued,
                expires_at=issued + 86400,
            ),
        )
        assert sealed["state"] == "sealed"

    asyncio.run(scenario())
    assert io_threads
    assert all(tid != loop_thread for tid in io_threads)


def test_model_metadata_writes_disk_before_memory_and_reports_missing_artifact_unavailable(
    tmp_path, monkeypatch
):
    store = ModelMetadataStore(tmp_path)
    weight = tmp_path / "yolo11s.pt"
    weight.write_bytes(b"fake-yolo-weight")
    model = SimpleNamespace(
        task="detect",
        names={i: name for i, name in enumerate(COCO80)},
    )

    # Simulate write failure: in-memory _aap_class_metadata must NOT be populated.
    def _fail_write(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(ModelMetadataStore, "_write", staticmethod(_fail_write))
    with pytest.raises(OSError, match="disk full"):
        store.observe(weight, model, series="yolo11", size="s", loader_version="8.4.183")
    assert not hasattr(model, "_aap_class_metadata")

    # Restore real write: observe succeeds, then delete artifact file while index remains.
    monkeypatch.undo()
    item = store.observe(
        weight, model, series="yolo11", size="s", loader_version="8.4.183"
    )
    assert item.verification_status == "verified"
    assert hasattr(model, "_aap_class_metadata")

    index_path = store._index("yolo11", "s")
    artifact_name = json.loads(index_path.read_text())["artifact"]
    (store.root / artifact_name).unlink()

    observed = store.read("yolo11", "s", loader_version="8.4.183")
    assert observed.verification_status == "unavailable"


def test_managed_models_read_receipt_validation_aligns_with_install_validation(tmp_path):
    base_receipt = {
        "model_version_id": str(uuid.uuid4()),
        "sha256": hashlib.sha256(b"x").hexdigest(),
        "classes": ["car", "person"],
        "classes_digest": digest(["car", "person"]),
        "framework": "ultralytics",
        "framework_version": "8.4.177",
        "task": "detection",
    }
    _validate_installed_receipt(base_receipt, tmp_path / "weights.pt")

    # Detection class digest mismatch must be rejected on read.
    bad_classes = {**base_receipt, "classes": ["person", "car"]}
    with pytest.raises(ValueError, match="class identity"):
        _validate_installed_receipt(bad_classes, tmp_path / "weights.pt")

    # Legacy 8.4.177 detection receipt with unexpected qualification fields must be rejected.
    bad_legacy = {**base_receipt, "model_family": "yolo11"}
    with pytest.raises(ValueError, match="legacy install"):
        _validate_installed_receipt(bad_legacy, tmp_path / "weights.pt")

    # Unknown task must be rejected.
    bad_task = {**base_receipt, "task": "pose"}
    with pytest.raises(ValueError, match="Unsupported managed model task"):
        _validate_installed_receipt(bad_task, tmp_path / "weights.pt")
