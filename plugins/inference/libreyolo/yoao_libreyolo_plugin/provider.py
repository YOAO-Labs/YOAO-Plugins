"""Native detection provider; authorization and pooling belong to the SDK."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import threading
from typing import Any

from libreyolo_native import LibreDetectionModel
from yoao_inference_plugin import Detection
from training_contract.inference_runtime import inference_runtime
from training_contract.model_return import libre_identity


def validate_receipt(receipt):
    size = receipt.get("model_size")
    if size not in {"t", "s", "m", "c"}:
        raise ValueError("Unsupported LibreYOLO model size")
    identity = libre_identity(f"LibreYOLO9{size}")
    if (receipt.get("framework") != "libreyolo"
        or receipt.get("framework_version") != "1.6.0"
        or receipt.get("task") != "detection"
        or ("size_bytes" in receipt and receipt.get("artifact_size_bytes") != receipt["size_bytes"])
        or any(receipt.get(key) != value for key, value in identity.items())):
        raise ValueError("Unqualified LibreYOLO receipt")


    classes = receipt.get("classes")
    if (not isinstance(classes, list) or not classes
        or any(not isinstance(name, str) or not name or len(name) > 120 for name in classes)):
        raise ValueError("Invalid native classes")
    digest = hashlib.sha256(json.dumps(
        classes, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    if digest != receipt.get("classes_digest"):
        raise ValueError("Class identity mismatch")

@dataclass(frozen=True, slots=True)
class ExecutionStatus:
    """Per-model execution facts isolated across concurrent/sequential instances."""

    facts: dict[str, Any]


class Model:
    def __init__(self, native, provider):
        self.native = native
        self.provider = provider
        self.classes = list(native.names.values())
        self._closed = False

    def predict(self, image, parameters):
        if self._closed:
            raise RuntimeError("Model is closed")
        self.provider.record_execution(None, owner=self)
        result = self.native.predict(
            image, conf=parameters.get("conf", 0.25), iou=parameters.get("iou", 0.45),
            max_det=parameters.get("max_det", 300), classes=parameters.get("classes"),
            device=str(self.native._device),
        )[0]
        self.provider.record_execution(self.native.execution_facts, owner=self)
        boxes = result.boxes
        def values(value):
            if hasattr(value, "detach"):
                value = value.detach().cpu()
            return value.tolist()
        xyxy = values(boxes.xyxy)
        scores = values(boxes.conf)
        indexes = values(boxes.cls)
        return [Detection(*box, int(index), float(score))
                for box, index, score in zip(xyxy, indexes, scores, strict=True)]

    def close(self):
        self._closed = True
        try:
            self.native.close()
        finally:
            self.provider.record_execution(None, owner=self)


class Provider:
    def __init__(self):
        self._lock = threading.Lock()
        self._statuses: dict[int, ExecutionStatus] = {}
        self._latest_owner_id: int | None = None
        self._unscoped_status: ExecutionStatus | None = None

    def record_execution(self, facts, *, owner=None):
        with self._lock:
            if owner is None:
                self._unscoped_status = (
                    ExecutionStatus(dict(facts)) if facts is not None else None
                )
                if facts is not None:
                    self._latest_owner_id = None
                return
            owner_id = id(owner)
            if facts is None:
                self._statuses.pop(owner_id, None)
                if self._latest_owner_id == owner_id:
                    self._latest_owner_id = (
                        next(reversed(self._statuses)) if self._statuses else None
                    )
                return
            self._statuses.pop(owner_id, None)
            self._statuses[owner_id] = ExecutionStatus(dict(facts))
            self._latest_owner_id = owner_id

    def execution_facts(self):
        with self._lock:
            if self._latest_owner_id is not None and self._latest_owner_id in self._statuses:
                return dict(self._statuses[self._latest_owner_id].facts)
            if self._unscoped_status is not None:
                return dict(self._unscoped_status.facts)
            if self._statuses:
                return dict(next(reversed(self._statuses.values())).facts)
            return {}

    def load(self, model_id, device, config):
        if not model_id.startswith("trained:"):
            from .assets import assets, verify

            item = assets().get(model_id)
            if item is None:
                raise ValueError("Unsupported pretrained model size")
            path = verify(config["path"], item)
            expected = {"framework": "libreyolo", "framework_version": "1.6.0",
                        **libre_identity(f"LibreYOLO9{model_id}")}
            return Model(LibreDetectionModel(path, expected, device=device, pretrained_size=model_id), self)
        receipt = config["receipt"]
        validate_receipt(receipt)
        if model_id != f"trained:{receipt['model_version_id']}":
            raise ValueError("Trained model identity differs from receipt")
        frozen = config["frozen_model_ref"]
        for field in ("model_version_id", "sha256", "classes_digest"):
            if frozen.get(field) != receipt.get(field):
                raise ValueError(f"Frozen {field} differs from receipt")
        runtime = inference_runtime(receipt, "1.6.0", device="cuda" if device.startswith("cuda:") else "cpu")
        frozen_runtime = frozen.get("inference_runtime")
        if frozen_runtime != runtime and not (device == "cpu" and frozen_runtime is None):
            raise ValueError("Frozen inference runtime differs from deployment")
        return Model(LibreDetectionModel(config["path"], receipt, device=device), self)
