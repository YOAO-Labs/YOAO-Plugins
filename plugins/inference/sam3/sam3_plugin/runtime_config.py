"""Resolve the native plugin's approved data root and CUDA device."""
from __future__ import annotations

import os

from yoao_plugin_sdk.inference.runtime.environment import migrated_value


def checkpoint_dir() -> str:
    token_file = migrated_value(
        os.environ, "YOAO_PLUGIN_TOKEN_FILE", "AAP_PLUGIN_TOKEN_FILE"
    )
    data_dir = migrated_value(
        os.environ, "YOAO_PLUGIN_DATA_DIR", "AAP_PLUGIN_DATA_DIR"
    )
    if token_file:
        if data_dir is None:
            raise KeyError("YOAO_PLUGIN_DATA_DIR")
        return os.path.join(data_dir, "checkpoints")
    if data_dir:
        return os.path.join(data_dir, "checkpoints")
    return os.environ.get("CHECKPOINT_DIR", "/app/checkpoints")


def configured_device() -> str:
    token_file = migrated_value(
        os.environ, "YOAO_PLUGIN_TOKEN_FILE", "AAP_PLUGIN_TOKEN_FILE"
    )
    if token_file:
        device = migrated_value(
            os.environ, "YOAO_PLUGIN_DEVICE", "AAP_PLUGIN_DEVICE"
        )
        if device is None:
            raise KeyError("YOAO_PLUGIN_DEVICE")
    else:
        device = "cuda:0"
    if device != "cuda:0":
        raise RuntimeError(
            "SAM3 requires the plugin CUDA device cuda:0; CPU inference is unsupported"
        )
    return device
