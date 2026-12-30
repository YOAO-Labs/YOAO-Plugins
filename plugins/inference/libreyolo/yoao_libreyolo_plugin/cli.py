"""Explicit asset preparation and service composition."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import os
from pathlib import Path
import re
import sysconfig

from .assets import assets, prepare, verify
from .device import verify_device
from .provider import Provider, inference_runtime


class _UvAssetPreflightMiddleware:
    """Verify on-demand uv_venv weights before entering the managed pool builder."""

    def __init__(self, app, *, catalog):
        self.app = app
        self.catalog = catalog

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") != "POST" or scope.get("path") not in {"/warmup", "/predict"}:
            await self.app(scope, receive, send)
            return
        chunks = []
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break
        raw = b"".join(chunks)
        try:
            import json as _json

            payload = _json.loads(raw)
        except Exception:
            payload = None
        if isinstance(payload, dict):
            context = payload.get("context", {}) if scope["path"] == "/predict" else payload
            if (
                isinstance(context, dict)
                and context.get("frozen_model_ref") is None
                and context.get("model_id") in (None, "detect")
            ):
                variants = context.get("model_variants") or context.get("variants") or {}
                if isinstance(variants, dict):
                    size = variants.get("size", "t")
                    entry = self.catalog.get(size) if isinstance(size, str) else None
                    if entry is not None and entry.get("on_demand"):
                        try:
                            verify(entry["path"], entry["asset"])
                        except (FileNotFoundError, OSError, ValueError) as exc:
                            from starlette.responses import JSONResponse

                            response = JSONResponse(status_code=422, content={"detail": str(exc)})
                            await response(scope, receive, send)
                            return

        delivered = False

        async def replay_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)


def _preload_uv_cuda() -> None:
    try:
        ctypes.CDLL("libcudart.so.13")
        return
    except OSError:
        pass
    root = Path(sysconfig.get_path("purelib")) / "nvidia"
    candidate = root / "cuda_runtime" / "lib" / "libcudart.so.13"
    if candidate.is_file():
        ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)


def csv(name):
    return tuple(
        part.strip() for part in os.environ.get(name, "").split(",") if part.strip()
    )


def serve(args, provider_factory=Provider):
    from importlib.metadata import version
    import torch
    import uvicorn
    from yoao_plugin_sdk.inference.runtime import plugin_manifest_identity
    from yoao_plugin_sdk.inference.runtime.managed_models import ManagedModelStore
    from yoao_plugin_sdk.inference import DetectionConfig, create_detection_app
    from yoao.contracts.protocol_v2.lifecycle import load_verify_keyring
    from .install import inspect, install_request_model, validate_installed_receipt
    from libreyolo_native import LIBRE_FORMAT, LIBRE_RUNTIME
    from .qualification import current_gpu, verify_qualification

    data = Path(os.environ.get("YOAO_PLUGIN_DATA_DIR", "/var/lib/yoao-libreyolo"))
    registry = os.environ.get("YOAO_PLUGIN_REGISTRY_ID") or None
    resource = os.environ.get("YOAO_PLUGIN_GPU_RESOURCE_ID") or None
    keyring_file = os.environ.get("YOAO_PLUGIN_GPU_KEYRING_FILE")
    uv_mode = os.environ.get("YOAO_PLUGIN_EXECUTION_MODE") == "uv_venv"
    asset_sha = os.environ.get("YOAO_PLUGIN_ASSET_MANIFEST_SHA256") or ""
    uv_plan = uv_mode and bool(asset_sha)
    local = args.local
    if uv_plan and (not registry or local):
        raise ValueError("LibreYOLO uv weight plans require a registered plugin instance")
    if uv_plan and (
        not re.fullmatch(r"[0-9a-f]{64}", asset_sha)
        or not data.is_absolute()
        or os.environ.get("YOAO_PLUGIN_ID") != "libreyolo"
        or os.environ.get("YOAO_PLUGIN_OCI_ARTIFACT")
        or os.environ.get("YOAO_PLUGIN_IMAGE_ID")
        or os.environ.get("YOAO_PLUGIN_QUALIFICATION_FILE")
        or os.environ.get("YOAO_PLUGIN_QUALIFICATION_SHA256")
    ):
        raise ValueError("Invalid LibreYOLO uv weight plan binding")
    if local and (
        args.host != "127.0.0.1"
        or registry
        or resource
        or keyring_file
        or os.environ.get("YOAO_PLUGIN_QUALIFICATION_FILE")
        or os.environ.get("YOAO_PLUGIN_QUALIFICATION_SHA256")
    ):
        raise ValueError(
            "Local development is loopback-only and cannot use platform bindings or qualification"
        )
    gpu_uuid = os.environ.get("YOAO_PLUGIN_GPU_UUID")
    physical_gpu_uuid = verify_device(args.device, gpu_uuid, local_exclusive=local)
    if local and physical_gpu_uuid:
        from .probe import require_exclusive_gpu

        require_exclusive_gpu(physical_gpu_uuid)
    actual_versions = {
        name: version(name) for name in ("libreyolo", "torch", "torchvision")
    }
    if any(actual_versions[name] != LIBRE_RUNTIME[name] for name in actual_versions):
        raise ValueError("Installed model runtime differs from qualification baseline")
    if args.device != "cpu":
        if not local and torch.cuda.device_count() != 1:
            raise ValueError(
                "A managed plugin instance must expose exactly one CUDA device"
            )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    gpu_facts = current_gpu(physical_gpu_uuid) if physical_gpu_uuid else None
    provider = provider_factory()
    execution_scope = "managed" if registry else "direct"

    def runtime_info():
        facts = {
            key: value
            for key, value in provider.execution_facts().items()
            if key != "tf32"
        }
        live_tf32 = (
            bool(
                torch.backends.cuda.matmul.allow_tf32
                or torch.backends.cudnn.allow_tf32
            )
            if gpu_facts
            else None
        )
        return {
            **actual_versions,
            "cuda_build": torch.version.cuda,
            "device": "cpu" if args.device == "cpu" else "cuda",
            "execution_scope": "local" if local else execution_scope,
            "precision": None,
            "half": None,
            "amp": None,
            "driver_version": gpu_facts[0] if gpu_facts else None,
            "total_memory_mb": gpu_facts[1] if gpu_facts else None,
            **facts,
            "tf32": live_tf32,
        }

    if (
        args.device != "cpu"
        and not local
        and not (registry and resource and keyring_file)
    ):
        raise ValueError(
            "CUDA requires registry, resource and verification keyring bindings"
        )
    keyring = (
        load_verify_keyring(Path(keyring_file).read_text()) if keyring_file else {}
    )
    available = {}
    if uv_plan:
        models_dir = data / "models"
        for size, item in assets().items():
            available[size] = {
                "path": str(models_dir / item["filename"]),
                "asset": item,
                "on_demand": True,
            }
    else:
        for size, item in assets().items():
            path = Path(args.asset_dir) / item["filename"]
            if path.exists():
                available[size] = {"path": str(verify(path, item)), "asset": item}
        if "t" not in available:
            raise ValueError("Prepare the pinned YOLOv9t asset before starting the service")
    origins = csv("YOAO_PLUGIN_ASSET_ORIGINS")
    managed = bool(origins) if uv_plan else bool(registry or origins)
    store = (
        ManagedModelStore(
            data / "managed",
            inspect=inspect,
            validate_receipt=validate_installed_receipt,
        )
        if managed
        else None
    )
    kind = "cpu" if args.device == "cpu" else "cuda"

    def runtime_receipt(receipt):
        return {
            **receipt,
            "inference_runtime": inference_runtime(kind),
        }

    qualification_path = os.environ.get("YOAO_PLUGIN_QUALIFICATION_FILE")
    qualification_sha = os.environ.get("YOAO_PLUGIN_QUALIFICATION_SHA256")
    if bool(qualification_path) != bool(qualification_sha):
        raise ValueError(
            "Qualification report and approved digest must be supplied together"
        )
    qualified = False
    if uv_plan and kind == "cuda":
        if not keyring:
            raise ValueError("CUDA plugin lifecycle keyring is unavailable")
        _preload_uv_cuda()
        from yoao_plugin_sdk.inference.runtime.uv_qualification import qualify_uv_gpu

        uv_gpu = asyncio.run(
            qualify_uv_gpu(
                library_name="libcudart.so.13",
                gpu_facts={
                    "device_uuid": physical_gpu_uuid,
                    "driver_version": gpu_facts[0],
                    "total_memory_mb": gpu_facts[1],
                },
            )
        )
        if hasattr(provider, "attach_uv_gpu"):
            provider.attach_uv_gpu(uv_gpu)
        qualified = True
    elif qualification_path:
        if kind != "cuda":
            raise ValueError("GPU lifecycle evidence cannot qualify a CPU deployment")
        profile = inference_runtime("cuda")["qualification"]
        qualified = verify_qualification(
            qualification_path,
            report_sha256=qualification_sha,
            artifact=os.environ.get("YOAO_PLUGIN_OCI_ARTIFACT"),
            image_id=os.environ.get("YOAO_PLUGIN_IMAGE_ID"),
            registry_id=registry,
            gpu_resource_id=resource,
            gpu_uuid=physical_gpu_uuid,
            runtime_qualification=profile,
            expected_weight=assets()["t"],
            gpu_facts=gpu_facts,
        )

    config = DetectionConfig(
        device=args.device,
        catalog=available,
        default_model="t",
        series="yolov9",
        versions=actual_versions,
        managed_store=store,
        runtime_receipt=runtime_receipt if managed else None,
        install_request_model=install_request_model(origins) if managed else None,
        managed_model_compatibility=(
            (
                {
                    "framework": "libreyolo",
                    "format": LIBRE_FORMAT,
                    "runtime_device": kind,
                },
            )
            if managed
            else ()
        ),
        verify_keyring=keyring,
        expected_registry_id=registry,
        expected_gpu_resource_id=resource,
        physical_gpu_uuid=physical_gpu_uuid,
        plugin_identity=plugin_manifest_identity(
            "yoao-libreyolo-plugin", source_root=Path(__file__).resolve().parents[1]
        ),
        runtime_info=runtime_info,
        allowed_image_hosts=csv("YOAO_PLUGIN_IMAGE_HOSTS"),
        evictable_verified=qualified,
        allow_legacy_workloads=args.local,
    )
    app = create_detection_app(provider, config, bind_host=args.host)
    if uv_plan:
        from starlette.middleware import Middleware

        # Append innermost so plugin auth and routing-control middleware always run first.
        app.user_middleware.append(
            Middleware(_UvAssetPreflightMiddleware, catalog=available)
        )
        app.middleware_stack = None
    uvicorn.run(app, host=args.host, port=args.port)


def main(provider_factory=Provider):
    parser = argparse.ArgumentParser(prog="yoao-libreyolo")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-assets", "serve"):
        command = sub.add_parser(name)
        command.add_argument(
            "--asset-dir",
            default=os.environ.get(
                "YOAO_PLUGIN_ASSET_DIR", "/var/lib/yoao-libreyolo/assets"
            ),
        )
        if name == "prepare-assets":
            command.add_argument("--size", choices=("t", "s", "m", "c"), default="t")
        else:
            command.add_argument(
                "--device", default=os.environ.get("YOAO_PLUGIN_DEVICE", "cpu")
            )
            command.add_argument("--host", default="127.0.0.1")
            command.add_argument("--port", type=int, default=8000)
            command.add_argument(
                "--local",
                action="store_true",
                help="Loopback-only development; CUDA requires an exclusive card and is not platform-qualified",
            )
    probe = sub.add_parser("probe")
    probe.add_argument("--device", required=True)
    probe.add_argument("--gpu-uuid", required=True)
    probe.add_argument("--asset-dir", required=True)
    probe.add_argument("--multi-image", required=True)
    probe.add_argument("--empty-image", required=True)
    probe.add_argument("--output", required=True)
    qualification = sub.add_parser("qualification-server")
    qualification.add_argument("--device", required=True)
    qualification.add_argument("--gpu-uuid", required=True)
    qualification.add_argument("--asset-dir", type=Path, required=True)
    qualification.add_argument("--keyring-file", type=Path, required=True)
    qualification.add_argument("--registry", required=True)
    qualification.add_argument("--resource", required=True)
    qualification.add_argument("--port", type=int, required=True)
    from .manifest import add_arguments as manifest_arguments

    manifest_arguments(sub.add_parser("manifest"))
    args = parser.parse_args()
    if args.command == "prepare-assets":
        path = prepare(args.size, args.asset_dir)
        print(f"Prepared {args.size}: {path} sha256={assets()[args.size]['sha256']}")
    elif args.command == "probe":
        from .probe import run

        if not run(args, provider_factory=provider_factory):
            raise SystemExit(1)
    elif args.command == "qualification-server":
        from .qualification_server import run

        run(args, provider_factory=provider_factory)
    elif args.command == "manifest":
        from .manifest import run

        run(args)
    else:
        serve(args, provider_factory=provider_factory)


if __name__ == "__main__":
    main()
