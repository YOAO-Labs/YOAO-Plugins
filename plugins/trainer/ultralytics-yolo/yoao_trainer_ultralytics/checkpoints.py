"""Ultralytics checkpoints carrying verified historical best weights across resumes."""

from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from yoao_plugin_sdk.trainer import (
    CheckpointSlotStore,
    atomic_write_bytes,
)

from . import FRAMEWORK_VERSION, InputMismatchError
from .native_identity import validate_architecture
from .policies import SEGMENTATION


def _is_finite_metric_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float, np.floating)):
        return False
    return math.isfinite(float(value))


def _default_torch_io() -> tuple[Callable[..., Any], Callable[..., Any]]:
    import torch

    def load_fn(source: Any) -> Any:
        return torch.load(source, map_location="cpu", weights_only=False)

    def save_fn(obj: Any, stream: Any) -> None:
        torch.save(obj, stream)

    return load_fn, save_fn


class UltralyticsCheckpoints:
    """Carry clean historical best.pt inside aap_resume alongside full optimizer checkpoint."""

    def __init__(
        self,
        *,
        output_dir: Path,
        architecture_id: str,
        task: str,
        classes: list[str],
        epochs: int,
        config_digest: str,
        resume_checkpoint_path: str | Path | None = None,
        framework_version: str = FRAMEWORK_VERSION,
        torch_load: Callable[[Any], Any] | None = None,
        torch_save: Callable[[Any, Any], None] | None = None,
        architecture_validator: Callable[..., Any] | None = validate_architecture,
    ) -> None:
        self.output = output_dir
        self._store = CheckpointSlotStore(output_dir, extension=".pt")
        self.architecture_id = architecture_id
        self.task = task
        self.classes = list(classes)
        self.epochs = int(epochs)
        self.config_digest = config_digest
        self.framework_version = framework_version
        self._torch_load = torch_load
        self._torch_save = torch_save
        self._validate_architecture = architecture_validator
        self.resumed_checkpoint: dict[str, Any] | None = None
        self.latest_new_checkpoint: dict[str, Any] | None = None
        self.checkpoint: dict[str, Any] | None = None
        self.best_bytes: bytes | None = None
        self.started_called: bool = False

        if resume_checkpoint_path:
            resume_path = Path(resume_checkpoint_path)
            full = self._load(resume_path)
            self.validate_identity(full)
            epoch = full.get("epoch", -1) + 1
            if not full.get("optimizer") or not 0 < epoch < self.epochs:
                raise InputMismatchError(
                    "A complete unfinished native optimizer checkpoint is required"
                )
            state = full.get("aap_resume")
            if state is None:
                raise InputMismatchError(
                    "Resume checkpoint lacks verified aap_resume historical best weights"
                )
            if not isinstance(state, dict):
                raise InputMismatchError("Historical best receipt is invalid")
            best = state.get("best_weights")
            if (
                state.get("schema") != 1
                or state.get("config_digest") != self.config_digest
                or not isinstance(best, bytes)
                or not best
                or hashlib.sha256(best).hexdigest() != state.get("best_sha256")
            ):
                raise InputMismatchError(
                    "Historical best weights do not match the frozen resume checkpoint"
                )
            self.best_bytes = best
            selected = self._load(io.BytesIO(best))
            self.validate_identity(selected)
            selected_fitness = selected.get("train_metrics", {}).get("fitness")
            if (
                selected["epoch"] > full["epoch"]
                or not _is_finite_metric_number(selected_fitness)
                or float(selected_fitness) != float(full["best_fitness"])
            ):
                raise InputMismatchError(
                    "Historical best fitness or epoch does not match the resume checkpoint"
                )
            self.resumed_checkpoint = self._store.commit_file(resume_path, epoch)
            self.checkpoint = self.resumed_checkpoint

    def _load(self, source: Any) -> Any:
        if self._torch_load is not None:
            return self._torch_load(source)
        load_fn, _ = _default_torch_io()
        return load_fn(source)

    def _save(self, obj: Any, stream: Any) -> None:
        if self._torch_save is not None:
            self._torch_save(obj, stream)
            return
        _, save_fn = _default_torch_io()
        save_fn(obj, stream)

    def validate_identity(self, blob: dict[str, Any]) -> None:
        model = blob.get("ema")
        names = getattr(model, "names", None)
        if isinstance(names, dict) and set(names) == set(range(len(names))):
            names = [names[index] for index in range(len(names))]
        expected_task = "segment" if self.task == SEGMENTATION else "detect"
        if (
            blob.get("version") != self.framework_version
            or blob.get("train_args", {}).get("task") != expected_task
            or names != self.classes
            or type(blob.get("epoch")) is not int
            or blob["epoch"] < 0
            or not _is_finite_metric_number(blob.get("best_fitness"))
        ):
            raise InputMismatchError(
                "Native checkpoint version, task, class or epoch identity mismatch"
            )
        if self._validate_architecture is not None:
            try:
                self._validate_architecture(
                    model, self.architecture_id, classes=len(names)
                )
            except (ValueError, AttributeError, KeyError, TypeError) as exc:
                raise InputMismatchError("Unqualified checkpoint architecture") from exc

    def started(self, trainer: Any) -> None:
        self.started_called = True
        if self.best_bytes is not None:
            atomic_write_bytes(Path(trainer.best), self.best_bytes)

    def saved(self, trainer: Any) -> None:
        epoch = trainer.epoch + 1
        full = self._load(trainer.last)
        self.validate_identity(full)
        if full.get("epoch") != trainer.epoch or not full.get("optimizer"):
            raise RuntimeError("Full training checkpoint was not saved")
        best = Path(trainer.best)
        if best.is_file():
            best_bytes = best.read_bytes()
        elif self.best_bytes is not None:
            best_bytes = self.best_bytes
        else:
            raise RuntimeError(
                "Native best weights (best.pt) are missing; refusing to commit unresumable checkpoint"
            )
        selected = self._load(io.BytesIO(best_bytes))
        self.validate_identity(selected)
        selected_fitness = selected.get("train_metrics", {}).get("fitness")
        if (
            selected["epoch"] > full["epoch"]
            or not _is_finite_metric_number(selected_fitness)
            or float(selected_fitness) != float(full["best_fitness"])
        ):
            raise ValueError(
                "Native best weights do not match the checkpoint selection"
            )
        self.best_bytes = best_bytes
        full["aap_resume"] = {
            "schema": 1,
            "config_digest": self.config_digest,
            "best_weights": best_bytes,
            "best_sha256": hashlib.sha256(best_bytes).hexdigest(),
        }
        committed = self._store.commit_via_writer(
            epoch, lambda stream: self._save(full, stream)
        )
        self.latest_new_checkpoint = committed
        self.checkpoint = committed
