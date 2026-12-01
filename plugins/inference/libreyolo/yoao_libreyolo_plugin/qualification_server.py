"""Loopback-only process used by local-exclusive qualification."""

from __future__ import annotations

import uvicorn
from yoao_inference_plugin.app import create_detection_app
from yoao_inference_plugin.types import DetectionConfig
from yoao_protocol_v2.lifecycle import load_verify_keyring

from .assets import assets, verify
from .device import verify_device
from .provider import Provider


def run(args, provider_factory=Provider):
    if not str(args.device).startswith("cuda:"):
        raise ValueError("Qualification server requires an explicit CUDA ordinal")
    if not args.registry or not args.resource:
        raise ValueError(
            "Qualification server requires registry and GPU resource bindings"
        )
    if not 1 <= int(args.port) <= 65535:
        raise ValueError("Qualification server requires a valid TCP port")
    token = args.token_file.read_text().strip()
    if len(token) < 32:
        raise ValueError("Plugin token must contain at least 32 characters")
    verify_keyring = load_verify_keyring(args.keyring_file.read_text())
    if not verify_keyring:
        raise ValueError("Qualification server requires at least one verification key")
    actual_uuid = verify_device(args.device, args.gpu_uuid)
    if not actual_uuid:
        raise ValueError("Qualification server requires a verified physical GPU UUID")
    item = assets()["t"]
    path = verify(args.asset_dir / item["filename"], item)
    config = DetectionConfig(
        token=token,
        device=args.device,
        series="yolov9",
        physical_gpu_uuid=actual_uuid,
        catalog={"t": {"path": str(path), "asset": item}},
        default_model="t",
        verify_keyring=verify_keyring,
        expected_registry_id=args.registry,
        expected_gpu_resource_id=args.resource,
        # The preceding local GPU release probe is not platform qualification.
        evictable_verified=True,
        allow_legacy_workloads=True,
    )
    app = create_detection_app(provider_factory(), config)

    @app.get("/_local/gpu-memory")
    def gpu_memory():
        import torch

        selected = torch.device(args.device)
        torch.cuda.synchronize(selected)
        free, total = torch.cuda.mem_get_info(selected)
        return {
            "allocated_bytes": torch.cuda.memory_allocated(selected),
            "reserved_bytes": torch.cuda.memory_reserved(selected),
            "free_bytes": free,
            "total_bytes": total,
        }

    @app.get("/_local/gpu-exclusivity")
    def gpu_exclusivity():
        from .probe import require_exclusive_gpu

        require_exclusive_gpu(actual_uuid)
        return {"exclusive_sample": True}

    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
