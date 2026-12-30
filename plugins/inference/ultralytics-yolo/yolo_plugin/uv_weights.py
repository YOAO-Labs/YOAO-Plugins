"""The official uv release exposes only the pinned nano detector and segmenter pairs."""

from __future__ import annotations

import hashlib
import os
import stat
import tempfile
from dataclasses import dataclass
from functools import cache
from importlib.resources import as_file
from pathlib import Path
from typing import BinaryIO

from yoao.contracts.training.assets import AssetReference, read_manifest

from model_registry import UnsupportedVariantError, resolve_weight_filename
from .catalog import catalog_resource

DEFAULT_SIZE = "n"
MODEL_MATRIX = {
    task: {series: (DEFAULT_SIZE,) for series in ("yolov8", "yolo11")}
    for task in ("detect", "segment")
}


@cache
def _catalog() -> dict[str, AssetReference]:
    with as_file(catalog_resource()) as path:
        return {entry.filename: entry for entry in read_manifest(path)}


def _open_weight(path: Path) -> int:
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        return os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)


@dataclass(frozen=True, slots=True)
class VerifiedCheckpoint:
    path: Path
    source_stat: os.stat_result
    sha256: str
    snapshot: BinaryIO


def verified_checkpoint(
    directory: Path, task: str, series: str, size: str
) -> VerifiedCheckpoint:
    """Pin exactly the bytes Ultralytics will reopen, even if the runner replaces the source."""
    if size not in MODEL_MATRIX.get(task, {}).get(series, ()):
        raise UnsupportedVariantError("Weight is not in the installed uv release")
    path = directory / resolve_weight_filename(task, series, size)
    reference = _catalog()[path.name]
    try:
        source = os.fdopen(_open_weight(path), "rb")
    except OSError as exc:
        raise FileNotFoundError(f"Weight models/{path.name} unavailable") from exc
    with source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != reference.size_bytes:
            raise FileNotFoundError(f"Invalid weight size for {path.name}")
        snapshot = tempfile.NamedTemporaryFile(suffix=".pt")
        try:
            digest = hashlib.sha256()
            while chunk := source.read(1024 * 1024):
                if snapshot.tell() + len(chunk) > info.st_size:
                    raise FileNotFoundError(f"Weight changed while reading {path.name}")
                digest.update(chunk)
                snapshot.write(chunk)
            if digest.hexdigest() != reference.sha256:
                raise FileNotFoundError(f"Invalid weight SHA-256 for {path.name}")
            snapshot.flush()
            return VerifiedCheckpoint(path, info, reference.sha256, snapshot)
        except BaseException:
            snapshot.close()
            raise
