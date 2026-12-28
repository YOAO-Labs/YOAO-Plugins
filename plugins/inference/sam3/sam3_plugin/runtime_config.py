"""Resolve the native plugin's approved data root and CUDA device."""
from __future__ import annotations

import os


def uv_runtime() -> bool:
    return os.environ.get("YOAO_PLUGIN_EXECUTION_MODE") == "uv_venv"


def checkpoint_dir() -> str:
    data_dir = os.environ.get("YOAO_PLUGIN_DATA_DIR")
    if data_dir:
        return os.path.join(data_dir, "models" if uv_runtime() else "checkpoints")
    return os.environ.get("CHECKPOINT_DIR", "/app/checkpoints")


def configured_device() -> str:
    device = os.environ.get("YOAO_PLUGIN_DEVICE", "cuda:0")
    if device != "cuda:0":
        raise RuntimeError(
            "SAM3 requires the plugin CUDA device cuda:0; CPU inference is unsupported"
        )
    return device
