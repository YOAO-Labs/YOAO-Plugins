"""SAM 3 ML Backend — FastAPI 入口.

实现 docs-site/dev/reference/ml-backend-protocol.md 规定的 4 个端点 + 2 个观测端点 +
2 个运维端点 (与 grounded-sam2-backend 对齐):
    GET  /health        探活 (含 GPU / cache / PerfHud / idle 状态)
    GET  /setup         模型配置 (supported_prompts: point/interactive_box/text/exemplar)
    GET  /versions      可用版本
    POST /predict       交互式 / 批量预测 (懒加载: idle unload 后自动重建)
    GET  /metrics       Prometheus exposition (sam3_* 指标)
    GET  /cache/stats   embedding cache 当前状态
    POST /unload        主动卸载模型释放显存
    POST /reload        主动重载模型

prompt 类型 (启用 inst_interactivity):
    - context.type == "text"            → Sam3Processor.set_text_prompt → 全图所有匹配概念的 masks
    - context.type == "exemplar"        → Sam3Processor.add_geometric_prompt → 全图相似实例 (PCS)
    - context.type == "point"           → model.predict_inst(point_coords) → 单实例点交互 (SAM-style)
    - context.type == "interactive_box" → model.predict_inst(box) → 单框单 mask (SAM-style)

"point" / "interactive_box" 与 "exemplar" 语义不同: 前两者是「点/框精修出单实例 mask」,
后者是 PCS「找全图与示例框相似的所有实例」. "bbox" 已退出交互 prompt 命名空间
(仅作几何形状), 旧 type=bbox 请求落到 422.

Idle Unload (双 backend 并存场景的显存让渡机制):
    SAM 3.1 FP16 ~6-7GB 常驻显存; 3090 单卡若同时常驻 grounded-sam2 (~2GB) + sam3 (~7GB),
    与平台其他 GPU 任务争用容易紧张. SAM3_IDLE_UNLOAD_SECONDS 触发自动卸载 (默认 600s
    无 /predict 即卸); 下次请求懒重载 (冷启动 ~8-12s). 端到端运维侧可通过 POST /unload
    /reload 显式控制.
"""

from __future__ import annotations

from yoao.contracts.protocol_v2.predict import normalize_context_task

import asyncio
import functools
import inspect
import logging
import math
import os
import platform
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import httpx
import torch
from yoao_plugin_sdk.inference.runtime import (
    BuildArtifact,
    DeviceUnavailableError,
    ManagedBuildTimeout,
    ManagedGpuLifecycle,
    ManagedLruPool,
    ManagedPoolBusyError,
    ResourceLease,
    TrackerSessionLost,
    TrackerSessionManager,
    WorkloadOperation,
    artifact_evidence,
    deployment_verified_flag,
    direct_plugin_setup_fields,
    fetch_image,
    plugin_manifest_identity,
    validate_single_gpu_device_set,
    versions_payload,
)
from yoao_plugin_sdk.inference.runtime.gpu import (
    observed_cuda_runtime_version,
    observed_single_nvidia_gpu,
)
from yoao_plugin_sdk.inference.runtime.plugin_service import (
    install_plugin_service,
    plugin_lifecycle_options,
    plugin_setup_fields,
    plugin_verified_lifecycle,
)
from yoao_plugin_sdk.inference.runtime.uv_qualification import UvGpuQualification, qualify_uv_gpu
from yoao.contracts.protocol_v2 import (
    COMPAT_PROTOCOL_VERSIONS,
    CorrectionFramePrompt,
    PROTOCOL_VERSION,
    ModelUnavailableError,
    MaskInteractionDiagnostic,
    PlatformRole,
    TrackerContextControl,
    VariantNotSupportedError,
    decode_low_res_mask,
    log_deprecated_model_variant_fields,
    normalize_context_model_variants,
)
from yoao.contracts.protocol_v2.errors import LifecycleErrorCode, LifecycleHTTPError
from yoao.contracts.protocol_v2.lifecycle import (
    AdmissionScope,
    GPU_ADMISSION_TOKEN_HEADER,
    GPU_GENERATION_HEADER,
    GPU_HEALTH_CHALLENGE_HEADER,
    GPU_HEALTH_CHALLENGE_QUERY_PARAM,
    GenerationTransitionRequest,
    LifecycleModeRequest,
    LifecycleResetRequest,
    ManagedLifecycleCapabilities,
    load_verify_keyring,
    match_gpu_health_challenge,
    parse_gpu_admission_header_values,
    parse_gpu_control_token_header_values,
)
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ValidationError

from embedding_cache import EmbeddingCache, compute_cache_key
from observability import (
    init_perfhud_collectors,
    record_cache,
    record_inference,
    record_mask_ai_backend_inference,
    sample_perfhud,
    shutdown_perfhud_collectors,
    update_cache_size,
)
from yoao_plugin_sdk.inference.mask_utils import PromptAdapterError
from predictor import (
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_SIMPLIFY_TOLERANCE,
    MODEL_VARIANT,
    SAM3Predictor,
)
from video_predictor import (
    DEFAULT_MAX_WINDOW_FRAMES as MULTIPLEX_MAX_WINDOW_FRAMES,
    SAM3MultiplexVideoTracker,
)
from pvs_video_predictor import (
    DEFAULT_MAX_CONTEXT_FRAMES as PVS_MAX_CONTEXT_FRAMES,
    DEFAULT_MAX_WINDOW_FRAMES as PVS_MAX_WINDOW_FRAMES,
    SAM3PVSVideoTracker,
)
from pool_domain import Sam3Pools
from schemas import BatchPredictResponse, Context, PredictionResult, WarmupResponse
from sam3_plugin.catalog import catalog_sha256, uv_weight_plan_sha256
from sam3_plugin.runtime_config import checkpoint_dir, configured_device, uv_runtime

logger = logging.getLogger("sam3-backend")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())

MODEL_VERSION = MODEL_VARIANT  # "sam3" (图像模型即 facebook/sam3 单档)
# 视频追踪权重 (sam3.1_multiplex) 的展示名, 供前端「视频权重」条目 (与图像「SAM 3」对称)。
_VIDEO_MODEL_VERSION = "SAM 3.1"
# /setup 协议标准化暴露 backend 镜像版本 (与 FastAPI app.version 同源).
BACKEND_VERSION = os.getenv("BACKEND_VERSION", "1.0.0")
_PLUGIN_IDENTITY = plugin_manifest_identity(
    "yoao-sam3-plugin", source_root=Path(__file__).resolve().parent
)
_GPU_LIFECYCLE_REGISTRY_ID = os.environ.get("GPU_LIFECYCLE_REGISTRY_ID") or None
IMAGE_DOWNLOAD_TIMEOUT = float(os.getenv("IMAGE_DOWNLOAD_TIMEOUT", "30"))
EMBEDDING_CACHE_SIZE = int(os.getenv("SAM3_EMBEDDING_CACHE_SIZE", "32"))

# 与 grounded-sam2-backend 的 IDLE_UNLOAD_SECONDS 区分开, 让两个 backend 可独立调.
# sam3 默认与 sam2 一致 (600s/60s); sam3 显存占用大, 默认值偏积极也可由用户改更短.
# 0 / 负数 关闭定时卸载, 仍可通过 POST /unload 手动卸载.
IDLE_UNLOAD_SECONDS = float(os.getenv("SAM3_IDLE_UNLOAD_SECONDS", "600"))
IDLE_CHECK_INTERVAL = float(os.getenv("SAM3_IDLE_CHECK_INTERVAL", "60"))
MODEL_POOL_BUILD_TIMEOUT = float(os.getenv("SAM3_MODEL_POOL_BUILD_TIMEOUT", "120"))
MANAGED_LIFECYCLE_VERIFIED = deployment_verified_flag("SAM3_MANAGED_LIFECYCLE_VERIFIED")
MAX_PREDICT_REQUEST_BYTES = 6 * 1024 * 1024
PVS_SESSION_TTL_SECONDS = 300.0


class AppState(str, Enum):
    """Explicit process shell lifecycle state."""

    STARTING = "starting"
    READY = "ready"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class DevicePolicy:
    """Single source of truth for SAM3's GPU-only device configuration."""

    configured_device: str
    strict_cuda: bool = True
    cpu_fallback_supported: bool = False

    @classmethod
    def resolve(cls) -> "DevicePolicy":
        return cls(configured_device=configured_device())


@dataclass
class AppRuntime:
    """Process-scoped runtime mounted on ``app.state.runtime`` by ``lifespan``."""

    state: AppState
    device_policy: DevicePolicy
    image_pool: ManagedLruPool[str, SAM3Predictor] | None = None
    multiplex_pool: ManagedLruPool[str, SAM3MultiplexVideoTracker] | None = None
    pvs_pool: ManagedLruPool[str, SAM3PVSVideoTracker] | None = None
    pvs_sessions: TrackerSessionManager | None = None
    pool_domain: Sam3Pools | None = None
    gpu_lifecycle: ManagedGpuLifecycle | None = None
    idle_task: asyncio.Task[None] | None = None
    plugin_mode: bool = False
    plugin_lifecycle_verified: bool = False
    plugin_gpu_facts: dict[str, Any] | None = None
    plugin_cuda_runtime: str | None = None
    uv_gpu: UvGpuQualification | None = None


def _default_runtime() -> AppRuntime:
    plugin_mode = bool(plugin_lifecycle_options())
    return AppRuntime(
        state=AppState.STARTING,
        device_policy=DevicePolicy.resolve(),
        plugin_mode=plugin_mode,
    )


def _runtime() -> AppRuntime:
    runtime = getattr(app.state, "runtime", None)
    if runtime is None:
        return _default_runtime()
    return runtime


def _require_ready_runtime() -> AppRuntime:
    runtime = _runtime()
    if (
        runtime.state is not AppState.READY
        or runtime.gpu_lifecycle is None
        or runtime.image_pool is None
        or runtime.multiplex_pool is None
        or runtime.pvs_pool is None
    ):
        raise HTTPException(status_code=503, detail="backend not ready")
    return runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_single_gpu_device_set()
    plugin_options = plugin_lifecycle_options()
    plugin_mode = bool(plugin_options)
    device_policy = DevicePolicy.resolve()
    uv = uv_runtime()
    manifest_sha = os.environ.get("YOAO_PLUGIN_ASSET_MANIFEST_SHA256")
    if uv and manifest_sha and not plugin_mode:
        raise RuntimeError("SAM3 uv weight plans require a registered plugin instance")
    if plugin_options:
        if uv:
            if manifest_sha != uv_weight_plan_sha256():
                raise RuntimeError("Plugin asset manifest does not match the installed uv weight plan")
            if not Path(os.environ.get("YOAO_PLUGIN_DATA_DIR", "")).is_absolute():
                raise RuntimeError("SAM3 uv weight plans require an absolute data directory")
        elif manifest_sha != catalog_sha256():
            raise RuntimeError("Plugin asset manifest does not match the installed catalog")
        keyring_file = os.environ.get("YOAO_PLUGIN_GPU_KEYRING_FILE")
        if not keyring_file:
            raise RuntimeError("CUDA plugin lifecycle keyring is unavailable")
        raw_keyring = Path(keyring_file).read_text(encoding="utf-8").strip()
    else:
        raw_keyring = os.getenv("GPU_LIFECYCLE_VERIFY_KEYS_JSON", "").strip()
    runtime = AppRuntime(
        state=AppState.STARTING,
        device_policy=device_policy,
        plugin_mode=plugin_mode,
    )
    app.state.runtime = runtime

    verify_keyring = load_verify_keyring(raw_keyring) if raw_keyring else {}
    if plugin_options and not verify_keyring:
        raise RuntimeError("CUDA plugin lifecycle keyring has no verification keys")
    if plugin_options:
        runtime.plugin_gpu_facts = observed_single_nvidia_gpu(
            os.environ["YOAO_PLUGIN_GPU_UUID"], query_by_uuid=uv
        )
        runtime.plugin_cuda_runtime = observed_cuda_runtime_version(library_name="libcudart.so.12")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA plugin requires exactly one visible CUDA device")
        if uv:
            runtime.uv_gpu = await qualify_uv_gpu(
                library_name="libcudart.so.12", gpu_facts=runtime.plugin_gpu_facts
            )
            plugin_options["boot_id"] = runtime.uv_gpu.report["boot_id"]
            runtime.plugin_lifecycle_verified = True
        else:
            runtime.plugin_lifecycle_verified = plugin_verified_lifecycle(
                pool_topology=_PLUGIN_POOLS,
                runtime_versions=_plugin_runtime_versions(runtime.plugin_cuda_runtime),
                gpu_facts=runtime.plugin_gpu_facts,
                expected_weights=_qualification_weights(),
                session_counts={},
            )
    def qualified_builder(build: Callable[[str], BuildArtifact]):
        qualification = runtime.uv_gpu
        if qualification is None:
            return build

        def load(key: str) -> BuildArtifact:
            qualification.verify_model(key, functools.partial(build, key), _strict_free_gpu_memory)
            return build(key)

        return load

    build_serial_lock = asyncio.Lock()
    runtime.image_pool = ManagedLruPool(
        cap=1,
        build_resource=qualified_builder(_image_artifact),
        key_to_str=str,
        strict_cleanup=_strict_free_gpu_memory,
        cleanup_attachments=_cleanup_image_attachments,
        preflight=_preflight_image,
        build_timeout=MODEL_POOL_BUILD_TIMEOUT,
        build_serial_lock=build_serial_lock,
        pool_name="SAM3 image models",
        logger_name="sam3-backend.managed-pool",
    )
    runtime.multiplex_pool = ManagedLruPool(
        cap=1,
        build_resource=qualified_builder(_multiplex_artifact),
        key_to_str=str,
        strict_cleanup=_strict_free_gpu_memory,
        preflight=_preflight_multiplex,
        build_timeout=MODEL_POOL_BUILD_TIMEOUT,
        build_serial_lock=build_serial_lock,
        pool_name="SAM3 multiplex video models",
        logger_name="sam3-backend.managed-pool",
    )
    runtime.pvs_pool = ManagedLruPool(
        cap=1,
        build_resource=qualified_builder(_pvs_artifact),
        key_to_str=str,
        strict_cleanup=_strict_free_gpu_memory,
        preflight=_preflight_pvs,
        build_timeout=MODEL_POOL_BUILD_TIMEOUT,
        build_serial_lock=build_serial_lock,
        pool_name="SAM3 PVS video models",
        logger_name="sam3-backend.managed-pool",
    )
    runtime.pvs_sessions = TrackerSessionManager(ttl_seconds=PVS_SESSION_TTL_SECONDS)
    runtime.pool_domain = Sam3Pools(
        runtime.image_pool, runtime.multiplex_pool, runtime.pvs_pool
    )

    async def _legacy_unload_all() -> dict[str, Any]:
        assert runtime.pool_domain is not None
        unloaded, image_loaded, video_loaded = await runtime.pool_domain.unload_legacy_all()
        return {
            "ok": True,
            "unloaded": unloaded,
            "loaded": image_loaded,
            "video_loaded": video_loaded,
        }

    managed_verified = runtime.plugin_lifecycle_verified if plugin_mode else MANAGED_LIFECYCLE_VERIFIED
    runtime.gpu_lifecycle = ManagedGpuLifecycle(
        pools={
            "image": runtime.image_pool,
            "multiplex_video": runtime.multiplex_pool,
            "pvs_video": runtime.pvs_pool,
        },
        verify_keyring=verify_keyring,
        evictable_verified=managed_verified,
        legacy_unload_fn=_legacy_unload_all,
        **(plugin_options or {
            "expected_registry_id": _GPU_LIFECYCLE_REGISTRY_ID,
            "expected_gpu_resource_id": os.environ.get("GPU_LIFECYCLE_RESOURCE_ID") or None,
        }),
    )
    logger.info(
        "SAM 3 backend ready (lazy load; variant=%s, cache_size=%d, "
        "idle_unload=%.0fs managed_verified=%s)",
        MODEL_VERSION,
        EMBEDDING_CACHE_SIZE,
        IDLE_UNLOAD_SECONDS,
        managed_verified,
    )
    init_perfhud_collectors()
    runtime.state = AppState.READY
    # Always run independent 300s session TTL expiry even when IDLE_UNLOAD_SECONDS == 0.
    runtime.pvs_sessions.start_expiry_loop(
        interval_seconds=max(1.0, min(IDLE_CHECK_INTERVAL, 30.0))
    )
    if IDLE_UNLOAD_SECONDS > 0:
        runtime.idle_task = asyncio.create_task(_idle_watcher(runtime))
    try:
        yield
    finally:
        runtime.state = AppState.STOPPING
        if runtime.idle_task is not None:
            runtime.idle_task.cancel()
            try:
                await runtime.idle_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            runtime.idle_task = None
        try:
            if runtime.pvs_sessions is not None:
                await runtime.pvs_sessions.shutdown()
        finally:
            try:
                if runtime.gpu_lifecycle is not None:
                    await runtime.gpu_lifecycle.shutdown()
            finally:
                shutdown_perfhud_collectors()
                runtime.plugin_lifecycle_verified = False
                runtime.plugin_gpu_facts = None
                runtime.plugin_cuda_runtime = None
                runtime.uv_gpu = None
                runtime.state = AppState.STOPPED


app = FastAPI(title="sam3-backend", version=BACKEND_VERSION, lifespan=lifespan)
install_plugin_service(app, lambda: _runtime().gpu_lifecycle)


async def _buffer_bounded_predict_body(request: Request) -> None:
    """Buffer one JSON predict body before acquiring GPU admission."""

    content_encoding = request.headers.get("content-encoding", "identity").lower()
    if content_encoding not in {"", "identity"}:
        raise HTTPException(
            status_code=415, detail="compressed predict bodies are not supported"
        )
    raw_length = request.headers.get("content-length")
    if raw_length is not None:
        try:
            declared = int(raw_length)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="invalid Content-Length"
            ) from exc
        if declared > MAX_PREDICT_REQUEST_BYTES:
            raise HTTPException(
                status_code=413, detail="predict request body is too large"
            )
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_PREDICT_REQUEST_BYTES:
            raise HTTPException(
                status_code=413, detail="predict request body is too large"
            )
    request._body = bytes(body)  # noqa: SLF001 - Starlette body cache after bounded stream


class _ManagedAdmissionRoute(APIRoute):
    """Admit workload routes before FastAPI reads or validates their bodies."""

    def get_route_handler(self):
        original = super().get_route_handler()
        scope = {
            "/predict": AdmissionScope.PREDICT,
            "/warmup": AdmissionScope.WARMUP,
            "/reload": AdmissionScope.RELOAD,
        }.get(self.path)
        if scope is None:
            return original

        async def admitted(request: Request):
            if scope == AdmissionScope.PREDICT:
                await _buffer_bounded_predict_body(request)
            operation = await _begin_workload(request, scope)
            request.state.gpu_workload = operation
            try:
                return await original(request)
            finally:
                await operation.close()

        return admitted


app.router.route_class = _ManagedAdmissionRoute


@app.exception_handler(ValueError)
async def _value_error_to_400(_request: Request, exc: ValueError):
    # The shared image fetcher raises ValueError for unsupported schemes.
    # Preserve its HTTP 400 response without exposing internal paths.
    return JSONResponse(status_code=400, content={"detail": str(exc)})


_POOL_KEY: str = MODEL_VERSION  # opaque key, 协议 §4.3 sam3 用 model_variant 字符串
_MULTIPLEX_KEY = "sam3_video"
_PVS_KEY = "sam3_video_interactive"
_PLUGIN_POOLS = {"image": {"cap": 1}, "multiplex_video": {"cap": 1}, "pvs_video": {"cap": 1}}


def _plugin_runtime_versions(cuda_runtime: str | None = None) -> dict[str, str]:
    result = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "backend": BACKEND_VERSION,
    }
    if cuda_runtime:
        result["cuda"] = cuda_runtime
        if not uv_runtime():
            result["cuda_image"] = os.environ["CUDA_VERSION"]
    return result


def _qualification_weights(*, required: bool = False) -> list[dict[str, Any]]:
    if not required and not os.environ.get("YOAO_PLUGIN_QUALIFICATION_FILE"):
        return []
    from sam3_plugin.catalog import descriptor

    root = Path(os.environ["YOAO_PLUGIN_DATA_DIR"]).resolve(strict=True)
    weights = []
    for item in descriptor()["assets"]:
        path = (root / item["path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("Checkpoint escapes plugin data directory")
        observed = artifact_evidence(path, kind="weight")
        if (observed["sha256"], observed["size_bytes"]) != (item["sha256"], item["size_bytes"]):
            raise ValueError("Checkpoint differs from the published SAM3 catalog")
        weights.append({"sha256": observed["sha256"], "size_bytes": observed["size_bytes"]})
    return weights


def _build_predictor(
    _key: str = _POOL_KEY,
    cache: EmbeddingCache | None = None,
) -> SAM3Predictor:
    return SAM3Predictor(embedding_cache=cache)


def _build_video_tracker(_key: str = _MULTIPLEX_KEY) -> SAM3MultiplexVideoTracker:
    return SAM3MultiplexVideoTracker()


def _build_pvs_tracker(_key: str = _PVS_KEY) -> SAM3PVSVideoTracker:
    return SAM3PVSVideoTracker()


def _strict_free_gpu_memory() -> None:
    """Release managed CUDA allocator state without hiding cleanup failure."""

    if not torch.cuda.is_available():
        return
    torch.clear_autocast_cache()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def _cleanup_image_attachments(attachments: tuple[Any, ...]) -> None:
    for attachment in attachments:
        if isinstance(attachment, EmbeddingCache):
            attachment.clear()


def _image_artifact(key: str) -> BuildArtifact[SAM3Predictor]:
    cache = EmbeddingCache(capacity=EMBEDDING_CACHE_SIZE, sam_variant=MODEL_VERSION)
    params = inspect.signature(_build_predictor).parameters
    accepts_cache = "cache" in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD
        or param.kind is inspect.Parameter.VAR_POSITIONAL
        for param in params.values()
    ) or len(params) >= 2
    predictor = (
        _build_predictor(key, cache) if accepts_cache else _build_predictor(key)
    )
    if getattr(predictor, "embedding_cache", None) is None:
        try:
            predictor.embedding_cache = cache
        except AttributeError:
            pass
    return BuildArtifact(
        resource=predictor,
        attachments=(cache,),
        cleanup_uncertain=(getattr(predictor, "cleanup_uncertain", False) is True),
    )


def _multiplex_artifact(key: str) -> BuildArtifact[SAM3MultiplexVideoTracker]:
    tracker = _build_video_tracker(key)
    return BuildArtifact(
        resource=tracker,
        cleanup_uncertain=(getattr(tracker, "cleanup_uncertain", False) is True),
    )


def _pvs_artifact(key: str) -> BuildArtifact[SAM3PVSVideoTracker]:
    tracker = _build_pvs_tracker(key)
    return BuildArtifact(
        resource=tracker,
        cleanup_uncertain=(getattr(tracker, "cleanup_uncertain", False) is True),
    )


def _empty_cache_stats() -> dict[str, Any]:
    return {
        "size": 0,
        "capacity": EMBEDDING_CACHE_SIZE,
        "hits": 0,
        "misses": 0,
        "hit_rate": 0.0,
        "variant": MODEL_VERSION,
    }


async def _image_cache_stats(runtime: AppRuntime) -> dict[str, Any]:
    inspect_entries = getattr(runtime.image_pool, "inspect_entries", None)
    if inspect_entries is None:
        return _empty_cache_stats()
    entries = await inspect_entries(
        lambda _key, _predictor, attachments: next(
            (item.stats() for item in attachments if isinstance(item, EmbeddingCache)),
            None,
        )
    )
    stats = [item for item in entries if item is not None]
    if not stats:
        return _empty_cache_stats()
    if len(stats) == 1:
        return stats[0]
    total_size = sum(item["size"] for item in stats)
    total_capacity = sum(item["capacity"] for item in stats)
    total_hits = sum(item["hits"] for item in stats)
    total_misses = sum(item["misses"] for item in stats)
    total = total_hits + total_misses
    return {
        "size": total_size,
        "capacity": total_capacity,
        "hits": total_hits,
        "misses": total_misses,
        "hit_rate": round(total_hits / total, 4) if total else 0.0,
        "variant": MODEL_VERSION,
    }


async def _image_cache_size(runtime: AppRuntime) -> int:
    inspect_entries = getattr(runtime.image_pool, "inspect_entries", None)
    if inspect_entries is None:
        return 0
    sizes = await inspect_entries(
        lambda _key, _predictor, attachments: sum(
            item.size() for item in attachments if isinstance(item, EmbeddingCache)
        )
    )
    return sum(sizes)


def _require_checkpoint(filename: str) -> None:
    path = os.path.join(checkpoint_dir(), filename)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not provisioned: {path}")


def _preflight_image(_key: str) -> None:
    _require_checkpoint("sam3.pt")


def _preflight_multiplex(_key: str) -> None:
    _require_checkpoint("sam3.1_multiplex.pt")


def _preflight_pvs(_key: str) -> None:
    _require_checkpoint("sam3.pt")


def _legacy_image_pool_status(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "cap": snapshot["cap"],
        "current_size": snapshot["current_size"],
        "loaded_keys": [
            {key: value for key, value in item.items() if key != "borrowers"}
            for item in snapshot["loaded_keys"]
        ],
        "last_evict": snapshot["last_evict"],
    }


def _legacy_video_pool_status(
    multiplex: dict[str, Any],
    pvs: dict[str, Any],
) -> dict[str, Any]:
    loaded_variants = [
        item["key"] for snapshot in (multiplex, pvs) for item in snapshot["loaded_keys"]
    ]
    return {
        "cap": multiplex["cap"] + pvs["cap"],
        "current_size": multiplex["current_size"] + pvs["current_size"],
        "loaded_keys": [{"key": key} for key in loaded_variants],
        "loaded_variants": loaded_variants,
        "active_sessions": (
            multiplex.get("active_sessions", 0) + pvs.get("active_sessions", 0)
        ),
    }


def _effective_compute_device(snapshot: dict[str, Any]) -> str | None:
    devices = {
        str(pool["device"]).strip().lower()
        for pool in snapshot["pools"].values()
        if pool.get("gpu_resident") is True and pool.get("device") is not None
    }
    if not devices or not all(device.startswith("cuda") for device in devices):
        return None
    return next(iter(devices)) if len(devices) == 1 else "cuda"


def _managed_lifecycle_headers(request: Request) -> tuple[str | None, str | None]:
    try:
        headers = parse_gpu_admission_header_values(
            request.headers.getlist(GPU_GENERATION_HEADER),
            request.headers.getlist(GPU_ADMISSION_TOKEN_HEADER),
        )
    except ValueError as exc:
        raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED) from exc
    return headers if headers is not None else (None, None)


def _managed_control_token(request: Request) -> str:
    try:
        return parse_gpu_control_token_header_values(
            request.headers.getlist(GPU_GENERATION_HEADER),
            request.headers.getlist(GPU_ADMISSION_TOKEN_HEADER),
        )
    except ValueError as exc:
        raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED) from exc


async def _begin_workload(
    request: Request,
    scope: AdmissionScope,
) -> WorkloadOperation:
    generation_header, token = _managed_lifecycle_headers(request)
    runtime = _require_ready_runtime()
    assert runtime.gpu_lifecycle is not None
    operation = await runtime.gpu_lifecycle.begin_workload(
        scope,
        generation_header=generation_header,
        token=token,
    )
    operation._backend_routing_controller = getattr(
        request.app.state, "backend_routing_controller", None
    )
    return operation


def _track_operation_future(operation: WorkloadOperation, future: Any) -> None:
    operation.track_future(future)
    controller = getattr(operation, "_backend_routing_controller", None)
    if controller is not None:
        controller.track_background_future(future)


def _request_operation(request: Request) -> WorkloadOperation:
    operation = getattr(request.state, "gpu_workload", None)
    if operation is None:
        raise RuntimeError("workload admission operation is missing")
    return operation


async def _warm_pool(
    pool: ManagedLruPool[str, Any],
    key: str,
    operation: WorkloadOperation,
) -> tuple[bool, int | None, str | None]:
    try:
        return await pool.warmup(key)
    except ManagedBuildTimeout as exc:
        _track_operation_future(operation, exc.builder)
        raise ModelUnavailableError(key, str(exc)) from exc
    except (ManagedPoolBusyError, DeviceUnavailableError, FileNotFoundError) as exc:
        raise ModelUnavailableError(key, str(exc)) from exc
    except asyncio.CancelledError:
        _track_operation_future(operation, pool.builder_for_now(key))
        raise


def _normalize_predict_context(ctx: dict) -> dict:
    try:
        normalized = normalize_context_task(
            ctx,
            model_task={
                "sam3-detection": "detect",
                "sam3-segmentation": "segment",
                "sam3-interactive-seg": "interactive_seg",
                "sam3-video-tracker": "tracker",
                "sam3-video-interactive-tracker": "tracker",
            }.get(ctx.get("model_id")),
        )
        normalized, deprecated = normalize_context_model_variants(normalized)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    log_deprecated_model_variant_fields(logger, deprecated)
    model_variants = normalized.get("model_variants") or {}
    model_variant = model_variants.get("model_variant")
    if model_variant is not None and model_variant != MODEL_VERSION:
        raise VariantNotSupportedError("model_variant", model_variant, [MODEL_VERSION])
    return normalized


async def _idle_watcher(runtime: AppRuntime) -> None:
    """Unload each independently idle pool without crossing a real owner."""
    while runtime.state is AppState.READY:
        try:
            await asyncio.sleep(IDLE_CHECK_INTERVAL)
            if runtime.pvs_sessions is not None:
                await runtime.pvs_sessions.expire()
            if IDLE_UNLOAD_SECONDS <= 0 or runtime.gpu_lifecycle is None:
                continue
            idle_before = time.monotonic() - IDLE_UNLOAD_SECONDS
            for pool_id in ("image", "multiplex_video", "pvs_video"):
                count = await runtime.gpu_lifecycle.try_idle_unload(
                    pool_id,
                    idle_before=idle_before,
                )
                if count:
                    logger.info("idle unloaded SAM3 pool %s", pool_id)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("idle watcher loop error; continuing")


def _empty_pool_snapshot() -> dict[str, Any]:
    return {
        "cap": 1,
        "current_size": 0,
        "loaded_keys": [],
        "last_evict": None,
        "builders": 0,
        "reserved_build_slots": 0,
        "borrowers": 0,
        "waiters": 0,
        "cleanup_in_progress": False,
        "cleanup_failed": False,
        "gpu_resident": False,
        "device": None,
        "active_sessions": 0,
    }


def _echo_gpu_health_challenge(request: Request, response: Response) -> None:
    challenge = match_gpu_health_challenge(
        request.headers.getlist(GPU_HEALTH_CHALLENGE_HEADER),
        request.query_params.getlist(GPU_HEALTH_CHALLENGE_QUERY_PARAM),
    )
    if challenge is not None:
        response.headers[GPU_HEALTH_CHALLENGE_HEADER] = challenge
        response.headers["Cache-Control"] = "no-store"


@app.get("/health", dependencies=[Depends(_echo_gpu_health_challenge)])
async def health(response: Response) -> dict:
    """与 grounded-sam2 /health 字段对齐, 让 AdminDashboard 卡片直接复用渲染."""
    runtime = _runtime()
    ready = runtime.state is AppState.READY and runtime.gpu_lifecycle is not None
    if not ready:
        response.status_code = 503
    if runtime.gpu_lifecycle is not None:
        aggregate, residency = await runtime.gpu_lifecycle.snapshot_and_residency()
        residency_payload = residency.model_dump(mode="json")
        total_loaded = aggregate["current_size"]
    else:
        aggregate = {
            "current_size": 0,
            "pools": {
                "image": _empty_pool_snapshot(),
                "multiplex_video": _empty_pool_snapshot(),
                "pvs_video": _empty_pool_snapshot(),
            },
        }
        residency_payload = None
        total_loaded = 0
    image_snapshot = aggregate["pools"]["image"]
    multiplex_snapshot = aggregate["pools"]["multiplex_video"]
    pvs_snapshot = aggregate["pools"]["pvs_video"]

    try:
        available = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        available = False
    perf = sample_perfhud(runtime.plugin_gpu_facts)
    identity = perf["gpu_identity"]
    gpu_info = None
    if available or "uuid_source" in identity:
        used_mb = perf.get("gpu_memory_used_mb")
        total_mb = perf.get("gpu_memory_total_mb")
        gpu_info = {
            **identity,
            "device_name": perf.get("gpu_device_name"),
            "process_memory_mb": None,
            "gpu_utilization_percent": perf.get("gpu_utilization_percent"),
            "gpu_temperature_celsius": perf.get("gpu_temperature_celsius"),
            "gpu_power_watts": perf.get("gpu_power_watts"),
        }
        if available:
            try:
                if used_mb is None or total_mb is None:
                    free_b, total_b = torch.cuda.mem_get_info()
                    if used_mb is None:
                        used_mb = int((total_b - free_b) / 1024**2)
                    if total_mb is None:
                        total_mb = int(total_b / 1024**2)
                if gpu_info["device_name"] is None:
                    gpu_info["device_name"] = torch.cuda.get_device_name(0)
                gpu_info["process_memory_mb"] = int(torch.cuda.memory_reserved() / 1024**2)
                if "physical_device_token" not in identity:
                    gpu_info["device_index"] = torch.cuda.current_device()
            except Exception:  # noqa: BLE001 — CUDA failure does not invalidate NVML readings.
                pass
        gpu_info.update(
            memory_used_mb=used_mb,
            memory_total_mb=total_mb,
            memory_free_mb=max(total_mb - used_mb, 0) if total_mb is not None and used_mb is not None else None,
        )
    host = {
        "container_cpu_percent": perf.get("container_cpu_percent"),
        "container_memory_percent": perf.get("container_memory_percent"),
    }
    return {
        "ok": ready,
        "ready": ready,
        "status": "ok" if ready else "unavailable",
        "runtime_state": runtime.state.value,
        "gpu": available,
        "gpu_info": gpu_info,
        "host": host,
        "cache": await _image_cache_stats(runtime),
        "model_version": MODEL_VERSION,
        "loaded": total_loaded > 0,
        "pool": _legacy_image_pool_status(image_snapshot),
        "video_pool": _legacy_video_pool_status(
            multiplex_snapshot,
            pvs_snapshot,
        ),
        "compute": {
            "configured_device": runtime.device_policy.configured_device,
            "effective_device": _effective_compute_device(aggregate),
            "cpu_fallback_supported": False,
        },
        "residency": residency_payload,
        "idle_unload_seconds": IDLE_UNLOAD_SECONDS,
        "pool_topology": _PLUGIN_POOLS,
    }


@app.get("/setup")
def setup() -> dict:
    # /setup 标准化为 JSON Schema 自描述协议:
    # - name / version / model_version: 必填三元组, 前端用于诊断与兼容判断
    # - supported_prompts: 决定 ToolDock 哪些 AI 工具可用 (M2 ToolDock 重构消费)
    # - params: JSON Schema (Draft-07 子集) — 前端 schema-form 自动渲染参数面板
    base = {
        "protocol_version": PROTOCOL_VERSION,
        "task_contract_revision": 1,
        "compat_protocol_versions": COMPAT_PROTOCOL_VERSIONS,
        "name": "sam3-backend",
        "version": BACKEND_VERSION,
        "model_version": MODEL_VERSION,
        # 视频追踪权重展示名 (sam3.1_multiplex → "SAM 3.1"), 前端「视频权重」条目用。
        "video_model_version": _VIDEO_MODEL_VERSION,
        # 声明本 backend 支持 POST /warmup (协议 §4.4).
        "warmup_endpoint": True,
        "labels": [],
        "is_interactive": True,
        # 开 inst_interactivity 后宣称 point + interactive_box (SAM-style 单实例
        # 点/框交互, 走 model.predict_inst). "bbox" 已退出交互 prompt 命名空间 (仅几何形状);
        # PCS「找全图相似」统一走 "exemplar" (add_geometric_prompt). text = PCS 文本概念.
        "supported_prompts": [
            "point",
            "interactive_box",
            "mask",
            "scribble",
            "text",
            "exemplar",
        ],
        # exemplar 支持多正负框 + text 组合 + per-request 阈值重过滤的迭代会话.
        # 前端据此把 exemplar 工具从「一发」升级为 refine 会话 (加正框/负框/拖阈值/叠 text).
        "exemplar_capabilities": {
            "multi_box": True,
            "negative_box": True,
            "text_combination": True,
            "threshold_refilter": True,
        },
        "supported_text_outputs": ["box", "mask", "both"],
        # exemplar 走 add_geometric_prompt; state 同时产出 boxes/masks, 三档都支持.
        "supported_geometric_outputs": ["bbox", "polygon", "mask"],
        # sam3.1_multiplex 视频文本追踪 (text-driven, 每帧按文本检测目标)。
        # 平台据 supported_trackers 判 backend 支持视频追踪; text_driven_trackers 让其区分
        # seed-bbox tracker(sam2) 与文本驱动 tracker(sam3, 需 text)。
        "supported_trackers": ["sam3_video", "sam3_video_interactive"],
        "text_driven_trackers": ["sam3_video"],
        "tracker_ui": {
            "sam3_video": {
                "label": "SAM3 · 文本检测追踪",
                "description": "按文本描述在每帧自动发现并追踪。",
                "correction_label": "SAM3 Multiplex",
            },
            "sam3_video_interactive": {
                "label": "SAM3 · 点框交互追踪",
                "description": "可在多帧添加点或框，跨帧追踪目标。",
                "correction_label": "SAM3 PVS",
                "correction_priority": 20,
            },
            "sam3_video_combo": {
                "label": "SAM3 · 文本发现并逐目标追踪",
                "description": "先按文本发现目标，再为每个目标建立独立轨迹。",
            },
        },
        # 显式暴露单档 variant, 让模型市场能展示该具体权重 (此前 [] 导致
        # 卡片/列表无法显示「该 backend 加载的是 sam3」). 三个 task 共享同一份权重,
        # variants_shared_across_tasks 在每个 model 上设 True 让列表合并到 1 行。
        "supported_variants": [
            {
                "key": "model_variant",
                "title": "模型版本",
                "description": "SAM 3 图像模型权重 (facebook/sam3, 即 image + inst 交互所用).",
                "variants": [
                    {
                        "value": MODEL_VARIANT,
                        "label": "SAM 3" if MODEL_VARIANT == "sam3" else MODEL_VARIANT,
                        "recommended": True,
                    },
                ],
            },
        ],
        "params": {
            "type": "object",
            "properties": {
                # 可调: PCS 置信度阈值 (text / exemplar 路径)。前端工作台 AI 面板据此渲染滑块,
                # 每位标注员可独立调整; per-request 经 context.score_threshold 覆盖 backend 默认值。
                "score_threshold": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": DEFAULT_SCORE_THRESHOLD,
                    "title": "置信度阈值",
                    "x-platform-role": PlatformRole.CONFIDENCE.value,
                    "description": "只保留置信度高于此值的实例。调高=更少更准的框，调低=更多但可能含误检。",
                },
                "simplify_tolerance": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 10.0,
                    "default": DEFAULT_SIMPLIFY_TOLERANCE,
                    "title": "轮廓简化容差(像素)",
                    "x-platform-role": PlatformRole.SIMPLIFY_TOLERANCE.value,
                    "description": "多边形轮廓抽稀强度（像素）。调大=顶点更少、边更直更轻量；调小=更贴合细节但顶点更多。仅影响 mask 输出。",
                },
                "model_variant": {
                    "type": "string",
                    "default": MODEL_VERSION,
                    "title": "模型版本",
                    "x-platform-role": PlatformRole.MODEL_VARIANT.value,
                    "readOnly": True,
                    "description": "当前部署的 SAM 3 模型版本，由后端固定，不可在前端切换。",
                },
                "embedding_cache_size": {
                    "type": "integer",
                    "minimum": 0,
                    "default": EMBEDDING_CACHE_SIZE,
                    "title": "图像缓存容量",
                    "readOnly": True,
                    "description": "后端缓存的图像 embedding 数量上限，启动时设定。命中缓存可跳过重复编码、加速同图多次交互。",
                },
            },
        },
    }
    # 协议 v2: 顶层 infra + 多模型目录 (models[])。
    # SAM 3 的 3 条实际能力 (PCS 路径) 拆成独立 model 条目, 让平台
    # 「协议能力目录」按 task 正确归类:
    #   - detection       (text → bbox, PCS 全图找类相似实例)
    #   - segmentation    (text → mask/polygon, PCS 出 mask 转 polygon)
    #   - interactive_seg (exemplar → bbox/polygon, 示例框 PCS 同类实例)
    # `/predict` 协议不变 (依旧由 context.type / supported_prompts 路径自路由),
    # 顶层 supported_prompts / supported_geometric_outputs 全部保留, 供未迁移平台
    # 向后兼容 (合成隐式单 model 路径)。
    base["infra"] = "pytorch"
    # `default_variants`: 跨 backend 对称声明 (sam3 图像模型只有单档).
    # 即便单值, 前端 VariantSelector 仍按统一规则消费 model.default_variants 拿初值,
    # 避免对"单档 backend"再走特殊分支.
    _default_variants = {"model_variant": MODEL_VARIANT}
    _interactive_seg_params = {
        **base["params"],
        "properties": {
            **base["params"]["properties"],
            "simplify_tolerance": {
                **base["params"]["properties"]["simplify_tolerance"],
                "x-ui-scope": ["point", "interactive_box", "scribble"],
                "x-ui-placement": "primary",
                "x-ui-widget": "slider",
            },
        },
    }
    base["models"] = [
        {
            "id": "sam3-detection",
            "display_name": "SAM 3 · 文本检测 (PCS)",
            "task": "detect",
            "model_family": "sam3",
            "infra": "pytorch",
            "is_interactive": False,
            # 纯文本检测, 原子单元。
            "composition": "atom",
            "supported_prompts": ["text"],
            # 文本检测器: 整图 / 父框 crop 上检子物体 (crop-detect 下游)。
            "supported_inputs": ["full_image", "crop"],
            "supported_geometric_outputs": ["bbox"],
            "output_attribute_types": ["class"],
            "resource_profile": {"device": "gpu", "batchable": True},
            "supported_text_outputs": ["box"],
            "supported_variants": base["supported_variants"],
            "variants_shared_across_tasks": True,
            "default_variants": _default_variants,
            "params": base["params"],
        },
        {
            "id": "sam3-segmentation",
            "display_name": "SAM 3 · 文本分割 (PCS)",
            "task": "segment",
            "model_family": "sam3",
            "infra": "pytorch",
            "is_interactive": False,
            # 文本→检测→分割一体的内置流程, 非原子。
            "composition": "composite",
            "supported_prompts": ["text"],
            # 文本→分割: 整图 / 父框 crop 上跑 (文本驱动, 内置流程)。
            "supported_inputs": ["full_image", "crop"],
            "supported_geometric_outputs": ["bbox", "polygon"],
            "output_attribute_types": ["class"],
            "resource_profile": {"device": "gpu", "batchable": True},
            "supported_text_outputs": ["mask", "both"],
            "supported_variants": base["supported_variants"],
            "variants_shared_across_tasks": True,
            "default_variants": _default_variants,
            "params": base["params"],
        },
        {
            "id": "sam3-interactive-seg",
            "display_name": "SAM 3 · 交互分割 (点/框/Exemplar)",
            "task": "interactive_seg",
            "model_family": "sam3",
            "infra": "pytorch",
            "is_interactive": True,
            # 单步交互分割, 原子单元。
            # 开 inst 后并入 SAM-style point / interactive_box 单实例交互 (与 exemplar 的
            # PCS 全图相似并列; 三者均走整图、出 polygon)。
            "composition": "atom",
            "supported_prompts": [
                "point",
                "interactive_box",
                "mask",
                "scribble",
                "exemplar",
            ],
            # 交互分割: 点/框/exemplar 提示驱动, 整图 (不作批量 crop/框下游)。
            "supported_inputs": [
                "point_prompt",
                "bbox_prompt",
                "mask_prompt",
                "scribble_prompt",
                "full_image",
            ],
            "supported_geometric_outputs": ["polygon", "mask"],
            # 交互分割: 单实例逐次推理, 不作批量。output_attribute_types 留空 (无类别/置信度产出)。
            "resource_profile": {"device": "gpu", "batchable": False},
            "supported_variants": base["supported_variants"],
            "variants_shared_across_tasks": True,
            "default_variants": _default_variants,
            "params": _interactive_seg_params,
        },
        {
            # 文本驱动视频追踪 (sam3.1_multiplex)。
            "id": "sam3-video-tracker",
            "display_name": "SAM 3.1 · 视频文本追踪 (Multiplex)",
            "task": "tracker",
            "model_family": "sam3",
            "infra": "pytorch",
            "is_interactive": True,
            # 跨帧有状态 + 文本每帧检测, 内部编排复合。
            "composition": "composite",
            # text-driven: 以文本 query 初始化 (非 bbox 种子)。
            "supported_prompts": ["text"],
            "supported_inputs": ["video", "bbox_prompt"],
            "supported_geometric_outputs": ["bbox", "polygon", "mask"],
            "output_attribute_types": ["class"],
            "resource_profile": {"device": "gpu", "batchable": False},
            "supported_trackers": ["sam3_video"],
            "text_driven_trackers": ["sam3_video"],
            "max_window_frames": MULTIPLEX_MAX_WINDOW_FRAMES,
            "supported_variants": base["supported_variants"],
            "variants_shared_across_tasks": True,
            "default_variants": _default_variants,
            "params": base["params"],
        },
        {
            "id": "sam3-video-interactive-tracker",
            "display_name": "SAM 3 · 视频交互追踪 (PVS)",
            "task": "tracker",
            "model_family": "sam3",
            "infra": "pytorch",
            "is_interactive": True,
            "composition": "composite",
            "supported_prompts": ["point", "interactive_box", "correction_frame"],
            "supported_inputs": [
                "video",
                "point_prompt",
                "bbox_prompt",
                "mask_prompt",
            ],
            "supported_geometric_outputs": ["bbox", "polygon", "mask"],
            "resource_profile": {"device": "gpu", "batchable": False},
            "supported_trackers": ["sam3_video_interactive"],
            "max_window_frames": PVS_MAX_WINDOW_FRAMES,
            "tracker_context_mode": (
                "session" if PVS_MAX_CONTEXT_FRAMES > PVS_MAX_WINDOW_FRAMES else "none"
            ),
            "max_context_frames": PVS_MAX_CONTEXT_FRAMES,
            "supported_variants": base["supported_variants"],
            "variants_shared_across_tasks": True,
            "default_variants": _default_variants,
            "params": base["params"],
        },
    ]
    base["ui_modes"] = [
        {
            "id": "sam3-box-polygon",
            "label": "框选分割",
            "description": "拖框生成多边形候选",
            "prompt_family": "interactive_box",
            "model_id": "sam3-interactive-seg",
            "default_params": {"simplify_tolerance": 1.5},
            "default_output_geometry": "polygon",
            "icon": {"kind": "host", "id": "smart-box"},
            "suggested_hotkey": None,
        }
    ]
    runtime = _runtime()
    if runtime.plugin_mode or plugin_lifecycle_options():
        base.update(
            plugin_setup_fields(
                _PLUGIN_POOLS,
                _plugin_runtime_versions(runtime.plugin_cuda_runtime),
            )
        )
        if runtime.plugin_gpu_facts:
            base["runtime_info"].update(
                driver_version=runtime.plugin_gpu_facts["driver_version"],
                total_memory_mb=runtime.plugin_gpu_facts["total_memory_mb"],
                cuda_build=runtime.plugin_cuda_runtime,
            )
    elif not _GPU_LIFECYCLE_REGISTRY_ID:
        base.update(
            direct_plugin_setup_fields(
                **_PLUGIN_IDENTITY,
                pool_topology=_PLUGIN_POOLS,
                runtime_versions=_plugin_runtime_versions(),
                device="cuda",
            )
        )
    if runtime.uv_gpu is not None:
        base["uv_gpu_qualification"] = runtime.uv_gpu.report
    if runtime.plugin_lifecycle_verified or (
        MANAGED_LIFECYCLE_VERIFIED and not (runtime.plugin_mode or plugin_lifecycle_options())
    ):
        base["managed_lifecycle"] = ManagedLifecycleCapabilities().model_dump(
            mode="json"
        )
    return base


@app.get("/versions")
def versions() -> dict:
    return versions_payload(MODEL_VERSION, BACKEND_VERSION)


@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    update_cache_size(await _image_cache_size(_runtime()))
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/cache/stats")
async def cache_stats() -> dict:
    return await _image_cache_stats(_runtime())


def _validate_body(model_type: Any, body: Any) -> Any:
    try:
        return model_type.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.errors(include_url=False),
        ) from exc


async def _request_json(request: Request) -> Any:
    try:
        return await request.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail="invalid JSON request body"
        ) from exc


@app.post("/unload")
async def unload(request: Request) -> dict[str, Any]:
    """Bodyless legacy unload and signed managed full-pool unload."""

    generation_header, token = _managed_lifecycle_headers(request)
    runtime = _runtime()
    if runtime.state is not AppState.READY or runtime.gpu_lifecycle is None:
        if generation_header is not None:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        if runtime.state in (AppState.STOPPING, AppState.STOPPED):
            raise HTTPException(status_code=503, detail="backend not ready")
        return {
            "ok": True,
            "unloaded": False,
            "loaded": False,
            "video_loaded": False,
        }
    raw_body = await request.body()
    if not raw_body.strip():
        if generation_header is not None:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        if not runtime.gpu_lifecycle._allow_legacy_workloads:  # noqa: SLF001
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        result = await runtime.gpu_lifecycle.legacy_unload()
        if "loaded" not in result or "video_loaded" not in result:
            image_loaded = (
                (await runtime.image_pool.snapshot())["current_size"] > 0
                if runtime.image_pool is not None
                else False
            )
            video_loaded = False
            if runtime.multiplex_pool is not None:
                video_loaded = video_loaded or (
                    (await runtime.multiplex_pool.snapshot())["current_size"] > 0
                )
            if runtime.pvs_pool is not None:
                video_loaded = video_loaded or (
                    (await runtime.pvs_pool.snapshot())["current_size"] > 0
                )
            return {
                "ok": True,
                "unloaded": bool(result.get("unloaded")),
                "loaded": image_loaded,
                "video_loaded": video_loaded,
            }
        return result
    body = _validate_body(
        GenerationTransitionRequest,
        await _request_json(request),
    )
    response = await runtime.gpu_lifecycle.managed_unload(
        body.generation,
        generation_header=generation_header,
        token=token,
    )
    return response.model_dump(mode="json")


@app.post("/drain")
async def drain(request: Request) -> dict[str, Any]:
    generation_header, token = _managed_lifecycle_headers(request)
    runtime = _require_ready_runtime()
    assert runtime.gpu_lifecycle is not None
    body = _validate_body(
        GenerationTransitionRequest,
        await _request_json(request),
    )
    response = await runtime.gpu_lifecycle.drain(
        body.generation,
        generation_header=generation_header,
        token=token,
    )
    return response.model_dump(mode="json")


@app.post("/drain/cancel")
async def cancel_drain(request: Request) -> dict[str, Any]:
    generation_header, token = _managed_lifecycle_headers(request)
    runtime = _require_ready_runtime()
    assert runtime.gpu_lifecycle is not None
    body = _validate_body(
        GenerationTransitionRequest,
        await _request_json(request),
    )
    response = await runtime.gpu_lifecycle.cancel_drain(
        body.generation,
        generation_header=generation_header,
        token=token,
    )
    return response.model_dump(mode="json")


@app.post("/lifecycle/mode")
async def lifecycle_mode(request: Request) -> dict[str, Any]:
    token = _managed_control_token(request)
    runtime = _require_ready_runtime()
    assert runtime.gpu_lifecycle is not None
    body = _validate_body(LifecycleModeRequest, await _request_json(request))
    response = await runtime.gpu_lifecycle.set_mode(
        body,
        token=token,
    )
    return response.model_dump(mode="json")


@app.post("/lifecycle/reset")
async def lifecycle_reset(request: Request) -> dict[str, Any]:
    token = _managed_control_token(request)
    runtime = _require_ready_runtime()
    assert runtime.gpu_lifecycle is not None
    body = _validate_body(LifecycleResetRequest, await _request_json(request))
    response = await runtime.gpu_lifecycle.reset(
        body,
        token=token,
    )
    return response.model_dump(mode="json")


@app.post("/reload")
async def reload(request: Request) -> dict:
    """主动 (重新) 加载模型. 已加载时是 noop."""
    runtime = _runtime()
    if runtime.state is not AppState.READY or runtime.image_pool is None:
        raise HTTPException(status_code=503, detail="backend not ready")
    operation = _request_operation(request)
    cache_hit, _load_ms, _evicted = await _warm_pool(
        runtime.image_pool,
        _POOL_KEY,
        operation,
    )
    return {"ok": True, "loaded": True, "reloaded": not cache_hit}


# 协议 §4.4 · /warmup 端点 (sam3 单档, body 可空).


class WarmupRequest(BaseModel):
    """图像: variants 可选 {model_variant: "sam3"}, 仅校验。
    视频: task="tracker" 预热视频追踪模型 (sam3.1_multiplex, 单档无变体)。"""

    variants: dict[str, str] = {}
    task: str | None = None


@app.post("/warmup", response_model=WarmupResponse)
async def warmup(
    request: Request,
    req: WarmupRequest | None = None,
) -> WarmupResponse:
    """加载权重到 GPU 不跑 forward。"""
    operation = _request_operation(request)
    runtime = _runtime()
    if (
        runtime.state is not AppState.READY
        or runtime.image_pool is None
        or runtime.multiplex_pool is None
        or runtime.pvs_pool is None
    ):
        raise HTTPException(status_code=503, detail="backend not ready")
    if req is not None and req.task == "tracker":
        pool: ManagedLruPool[str, Any] = runtime.multiplex_pool
        key = _MULTIPLEX_KEY
    elif req is not None and req.task == "interactive":
        pool = runtime.pvs_pool
        key = _PVS_KEY
    else:
        pool = runtime.image_pool
        key = _POOL_KEY
    if req is not None and req.variants:
        mv = req.variants.get("model_variant")
        if mv is not None and mv != MODEL_VERSION:
            raise VariantNotSupportedError("model_variant", mv, [MODEL_VERSION])
    cache_hit, load_ms, evicted = await _warm_pool(pool, key, operation)
    return WarmupResponse(
        ok=True,
        model_load_ms=load_ms,
        cache_hit=cache_hit,
        evicted=evicted,
    )


def _coerce_simplify_tolerance(ctx: dict) -> float | None:
    raw = ctx.get("simplify_tolerance")
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail=f"context.simplify_tolerance must be float, got {raw!r}",
        )
    if val < 0:
        raise HTTPException(
            status_code=422, detail="context.simplify_tolerance must be >= 0"
        )
    return val


def _coerce_output(ctx: dict) -> str:
    mode = ctx.get("output", "mask")
    if mode not in ("box", "mask", "both"):
        raise HTTPException(
            status_code=422,
            detail=f"context.output must be one of box|mask|both, got {mode!r}",
        )
    if (
        ctx.get("type") == "exemplar"
        and mode == "both"
        and ctx.get("output_geometry") == "mask"
        and ctx.get("native_mask_companion_boxes") is not True
    ):
        # Older platform APIs require an all-Mask result array. Paired output is
        # enabled only when the caller explicitly accepts companion boxes.
        return "mask"
    return mode


def _coerce_interactive_output(ctx: dict) -> tuple[str, str | None]:
    output_geometry = ctx.get("output_geometry", "polygon")
    if output_geometry not in ("polygon", "mask"):
        raise HTTPException(
            status_code=422,
            detail=(
                f"context.output_geometry must be polygon|mask, got {output_geometry!r}"
            ),
        )
    prompt_revision = ctx.get("prompt_revision")
    if output_geometry == "mask" and (
        not isinstance(prompt_revision, str)
        or not prompt_revision
        or len(prompt_revision) > 256
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                "context.prompt_revision must contain 1..256 characters "
                "for output_geometry=mask"
            ),
        )
    return output_geometry, prompt_revision


def _validate_mask_context(ctx: dict) -> Context | None:
    if ctx.get("type") not in {"point", "interactive_box", "mask", "scribble"}:
        return None
    try:
        validated = Context.model_validate(ctx)
        if validated.mask_input is not None:
            decode_low_res_mask(validated.mask_input)
        return validated
    except (ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "reason": "invalid_mask_prompt",
                "message": "interactive Mask prompt failed schema validation",
            },
        ) from exc


def _mask_prompt_payload(context: Context | None) -> dict[str, Any] | None:
    if context is None or context.mask_prompt is None:
        return None
    return context.mask_prompt.model_dump(mode="json")


def _coerce_exemplars(ctx: dict) -> list[dict]:
    """归一 type=exemplar 的几何输入为 [{bbox, label}] 列表。

    优先读多框 `exemplars[]`; 缺省退化单 `bbox` 正框 (旧路径兼容)。每框 bbox 必须长度 4。
    """
    raw = ctx.get("exemplars")
    if raw:
        out: list[dict] = []
        for i, ex in enumerate(raw):
            bbox = ex.get("bbox") if isinstance(ex, dict) else None
            if not bbox or len(bbox) != 4:
                raise HTTPException(
                    status_code=422,
                    detail=f"context.exemplars[{i}].bbox=[x1,y1,x2,y2] required (length 4)",
                )
            out.append({"bbox": bbox, "label": bool(ex.get("label", True))})
        return out

    bbox = ctx.get("bbox")
    if not bbox or len(bbox) != 4:
        raise HTTPException(
            status_code=422,
            detail="type=exemplar requires context.exemplars[] or context.bbox=[x1,y1,x2,y2]",
        )
    return [{"bbox": bbox, "label": True}]


async def _run_executor_to_completion(
    call: Callable[[], Any],
    operation: WorkloadOperation | None,
) -> Any:
    """Keep the real executor owner active across request cancellation."""

    future = asyncio.get_running_loop().run_in_executor(None, call)
    if operation is not None:
        _track_operation_future(operation, future)
    cancelled = False
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            cancelled = True
        except BaseException:
            break
    try:
        result = future.result()
    except BaseException as exc:
        if cancelled:
            raise asyncio.CancelledError from exc
        raise
    if cancelled:
        raise asyncio.CancelledError
    return result


def _run_prompt_sync(
    p: SAM3Predictor,
    file_path: str,
    ctx: dict,
) -> tuple[list[dict], bool, str | None]:
    """返回 (results, cache_hit, mask_input_next). 命中时 point/bbox/exemplar 跳过 image fetch.

    mask_input_next 仅 point 精修单 mask 阶段非空, 其余 prompt 恒 None。
    """
    ptype = ctx.get("type")
    mask_context = _validate_mask_context(ctx)
    if (
        ptype in {"point", "interactive_box", "mask", "scribble"}
        and mask_context is None
    ):
        raise HTTPException(
            status_code=422,
            detail={
                "reason": "invalid_mask_prompt",
                "message": "interactive prompt is invalid",
            },
        )
    mask_prompt = _mask_prompt_payload(mask_context)
    cache_key = compute_cache_key(file_path, MODEL_VERSION)
    simplify_tol = _coerce_simplify_tolerance(ctx)
    score_th = ctx.get("score_threshold")

    if ptype == "point":
        if mask_context is None or mask_context.points is None:
            raise HTTPException(
                status_code=422, detail="context.points required for type=point"
            )
        output_geometry, prompt_revision = _coerce_interactive_output(ctx)
        # inst 单实例点交互 (累加正负点; multimask 候选).
        points = [list(point) for point in mask_context.points]
        labels = list(mask_context.labels or [1] * len(points))
        multimask = mask_context.multimask_output
        image_loader = functools.partial(
            fetch_image, file_path, timeout=IMAGE_DOWNLOAD_TIMEOUT
        )
        try:
            return p.predict_interactive(
                None,
                image_loader=image_loader,
                points=points,
                labels=labels,
                multimask_output=multimask,
                mask_input=mask_context.mask_input,
                mask_prompt=mask_prompt,
                cache_key=cache_key,
                simplify_tolerance=simplify_tol,
                output_geometry=output_geometry,
                prompt_revision=prompt_revision,
            )
        except PromptAdapterError as exc:
            raise HTTPException(
                status_code=422,
                detail={"reason": "invalid_mask_prompt", "message": str(exc)},
            ) from exc

    if ptype == "interactive_box":
        if mask_context is None or mask_context.bbox is None:
            raise HTTPException(
                status_code=422,
                detail="context.bbox=[x1,y1,x2,y2] required for type=interactive_box",
            )
        output_geometry, prompt_revision = _coerce_interactive_output(ctx)
        # inst 单框单 mask (≠ exemplar 的全图相似; bbox prompt 已退役).
        box = list(mask_context.bbox)
        multimask = mask_context.multimask_output
        image_loader = functools.partial(
            fetch_image, file_path, timeout=IMAGE_DOWNLOAD_TIMEOUT
        )
        try:
            return p.predict_interactive(
                None,
                image_loader=image_loader,
                box=box,
                multimask_output=multimask,
                mask_input=mask_context.mask_input,
                mask_prompt=mask_prompt,
                cache_key=cache_key,
                simplify_tolerance=simplify_tol,
                output_geometry=output_geometry,
                prompt_revision=prompt_revision,
            )
        except PromptAdapterError as exc:
            raise HTTPException(
                status_code=422,
                detail={"reason": "invalid_mask_prompt", "message": str(exc)},
            ) from exc

    if ptype == "mask":
        if mask_context is None or mask_prompt is None:
            raise HTTPException(
                status_code=422,
                detail={
                    "reason": "invalid_mask_prompt",
                    "message": "mask prompt is required",
                },
            )
        output_geometry, prompt_revision = _coerce_interactive_output(ctx)
        image_loader = functools.partial(
            fetch_image, file_path, timeout=IMAGE_DOWNLOAD_TIMEOUT
        )
        try:
            return p.predict_interactive(
                None,
                image_loader=image_loader,
                mask_input=mask_context.mask_input,
                mask_prompt=mask_prompt,
                cache_key=cache_key,
                simplify_tolerance=simplify_tol,
                output_geometry=output_geometry,
                prompt_revision=prompt_revision,
            )
        except PromptAdapterError as exc:
            raise HTTPException(
                status_code=422,
                detail={"reason": "invalid_mask_prompt", "message": str(exc)},
            ) from exc

    if ptype == "scribble":
        output_geometry, prompt_revision = _coerce_interactive_output(ctx)
        if mask_context is None or mask_context.scribbles is None:
            raise HTTPException(
                status_code=422,
                detail={
                    "reason": "invalid_scribble_prompt",
                    "message": "scribbles are required",
                },
            )
        image_loader = functools.partial(
            fetch_image, file_path, timeout=IMAGE_DOWNLOAD_TIMEOUT
        )
        try:
            return p.predict_interactive(
                None,
                image_loader=image_loader,
                scribbles=[
                    stroke.model_dump(mode="json") for stroke in mask_context.scribbles
                ],
                multimask_output=False,
                mask_input=mask_context.mask_input,
                mask_prompt=mask_prompt,
                cache_key=cache_key,
                simplify_tolerance=simplify_tol,
                output_geometry=output_geometry,
                prompt_revision=prompt_revision,
            )
        except PromptAdapterError as exc:
            raise HTTPException(
                status_code=422,
                detail={"reason": "invalid_scribble_prompt", "message": str(exc)},
            ) from exc

    if ptype == "text":
        text = (ctx.get("text") or "").strip()
        if not text:
            raise HTTPException(
                status_code=422, detail="context.text required for type=text"
            )
        output_mode = _coerce_output(ctx)
        # SAM 3 PCS text 走 image predictor + 缓存; 与 grounded-sam2 (DINO 原图必拉) 不同,
        # 缓存命中时可省 fetch_image. text/exemplar 不回灌 mask_input → 第 3 项恒 None.
        image_loader = functools.partial(
            fetch_image, file_path, timeout=IMAGE_DOWNLOAD_TIMEOUT
        )
        results, hit = p.predict_text(
            None,
            text,
            image_loader=image_loader,
            output=output_mode,
            cache_key=cache_key,
            simplify_tolerance=simplify_tol,
            score_threshold=score_th,
        )
        return results, hit, None

    if ptype == "exemplar":
        output_geometry, prompt_revision = _coerce_interactive_output(ctx)
        # 多正负框 exemplars[] (+ 可选 text 组合) 优先; 缺省退化单 bbox 正框.
        exemplars = _coerce_exemplars(ctx)
        text = (ctx.get("text") or "").strip() or None
        output_mode = _coerce_output(ctx)
        image_loader = functools.partial(
            fetch_image, file_path, timeout=IMAGE_DOWNLOAD_TIMEOUT
        )
        results, hit = p.predict_exemplars(
            None,
            exemplars,
            image_loader=image_loader,
            text=text,
            output=output_mode,
            cache_key=cache_key,
            simplify_tolerance=simplify_tol,
            score_threshold=score_th,
            output_geometry=output_geometry,
            prompt_revision=prompt_revision,
        )
        return results, hit, None

    raise HTTPException(status_code=422, detail=f"unsupported context.type: {ptype}")


async def _run_prompt(
    file_path: str,
    ctx: dict,
    operation: WorkloadOperation | None = None,
) -> tuple[list[dict], bool, str | None, bool, int | None]:
    runtime = _runtime()
    if runtime.state is not AppState.READY or runtime.image_pool is None:
        raise HTTPException(status_code=503, detail="backend not ready")
    image_pool = runtime.image_pool
    try:
        async with image_pool.borrow(_POOL_KEY) as lease:
            result, hit, mask_input_next = await _run_executor_to_completion(
                functools.partial(
                    _run_prompt_sync,
                    lease.resource,
                    file_path,
                    ctx,
                ),
                operation,
            )
            return (
                result,
                hit,
                mask_input_next,
                lease.cache_hit,
                lease.load_ms,
            )
    except ManagedBuildTimeout as exc:
        if operation is not None:
            _track_operation_future(operation, exc.builder)
        raise ModelUnavailableError(_POOL_KEY, str(exc)) from exc
    except (ManagedPoolBusyError, DeviceUnavailableError, FileNotFoundError) as exc:
        raise ModelUnavailableError(_POOL_KEY, str(exc)) from exc
    except asyncio.CancelledError:
        if operation is not None:
            _track_operation_future(operation, image_pool.builder_for_now(_POOL_KEY))
        raise


async def _observe(prompt_type: str, hit: bool, started: float) -> int:
    elapsed = time.perf_counter() - started
    cache_status = "hit" if hit else "miss"
    record_cache(prompt_type, hit)
    record_inference(prompt_type, cache_status, elapsed)
    update_cache_size(await _image_cache_size(_runtime()))
    return int(elapsed * 1000)


# ── video_tracker 分支 (text-driven sam3_video) ─────────────────────────


def _seed_bbox_from_geometry(geom: Any) -> dict[str, float] | None:
    """把 video tracker 支持的几何统一成有效的归一化 xywh。"""

    def _from_points(points: list) -> dict[str, float] | None:
        xs = [float(p[0]) for p in points if len(p) >= 2]
        ys = [float(p[1]) for p in points if len(p) >= 2]
        if not xs or not ys:
            return None
        return {
            "x": min(xs),
            "y": min(ys),
            "w": max(xs) - min(xs),
            "h": max(ys) - min(ys),
        }

    def _valid(bbox: dict[str, float] | None) -> dict[str, float] | None:
        if bbox is None:
            return None
        values = tuple(bbox.values())
        if not all(math.isfinite(value) for value in values):
            return None
        if bbox["w"] <= 0 or bbox["h"] <= 0:
            return None
        return bbox

    if not isinstance(geom, dict):
        return None
    gtype = geom.get("type")
    if gtype in {"video_track_bbox", "video_track_polygon"}:
        kfs = sorted(
            geom.get("keyframes") or [],
            key=lambda k: int(k.get("frame_index", 0)),
        )
        if not kfs:
            return None
        first = kfs[0]
        if gtype == "video_track_polygon":
            return _valid(_from_points(first.get("points") or []))
        geom = first.get("bbox") or {}
        gtype = "bbox"
    if gtype == "polygon":
        return _valid(_from_points(geom.get("points") or []))
    if gtype == "mask" and isinstance(geom.get("bbox"), dict):
        geom = geom["bbox"]
        gtype = "bbox"
    if gtype in {"bbox", "video_bbox"} or any(
        key in geom for key in ("x", "y", "w", "width")
    ):
        return _valid(
            {
                "x": float(geom.get("x", 0)),
                "y": float(geom.get("y", 0)),
                "w": float(geom.get("w", geom.get("width", 0))),
                "h": float(geom.get("h", geom.get("height", 0))),
            }
        )
    return None


def _seed_bboxes_from_video_ctx(ctx: dict) -> list[dict[str, float]]:
    """收集 multiplex 的续追框；多实例优先使用平台传入的 ``seeds[]``。"""

    raw_seeds = ctx.get("seeds")
    if isinstance(raw_seeds, list):
        bboxes: list[dict[str, float]] = []
        for seed in raw_seeds:
            if not isinstance(seed, dict):
                continue
            bbox = _seed_bbox_from_geometry(seed.get("bbox"))
            if bbox is None:
                bbox = _seed_bbox_from_geometry(seed.get("geometry"))
            if bbox is not None:
                bboxes.append(bbox)
        if bboxes:
            return bboxes

    prompt = ctx.get("prompt")
    if isinstance(prompt, dict):
        seed = _seed_bbox_from_geometry(prompt.get("geometry"))
        if seed is not None:
            return [seed]
    seed = _seed_bbox_from_geometry(ctx.get("source_geometry"))
    return [seed] if seed is not None else []


def _seed_bbox_from_video_ctx(ctx: dict) -> dict[str, float] | None:
    """兼容单 seed 调用者：返回首个有效续追框。"""

    bboxes = _seed_bboxes_from_video_ctx(ctx)
    return bboxes[0] if bboxes else None


def _video_local_path(file_path: str) -> str:
    """video_tracker 的 file_path → OpenCV 可打开的源 (http(s) 先整段下载到临时文件)。"""
    if file_path.startswith(("http://", "https://")):
        from urllib.parse import urlsplit

        suffix = os.path.splitext(urlsplit(file_path).path)[-1] or ".mp4"
        fd, tmp_path = tempfile.mkstemp(suffix=suffix, prefix="sam3vid_src_")
        try:
            with (
                os.fdopen(fd, "wb") as fh,
                httpx.Client(
                    timeout=IMAGE_DOWNLOAD_TIMEOUT, follow_redirects=True
                ) as client,
                client.stream("GET", file_path) as resp,
            ):
                resp.raise_for_status()
                for chunk in resp.iter_bytes():
                    fh.write(chunk)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        return tmp_path
    if os.path.isfile(file_path):
        return file_path
    raise HTTPException(
        status_code=400, detail=f"unsupported video file_path: {file_path[:64]}"
    )


def _run_video_tracker_sync(
    tracker: SAM3MultiplexVideoTracker,
    file_path: str,
    from_frame: int,
    to_frame: int,
    direction: str,
    text: str,
    seed_bbox: dict[str, float] | None,
    output_geometry: str,
    seed_bboxes: list[dict[str, float]],
) -> list[dict]:
    local_path = _video_local_path(file_path)
    cleanup = local_path != file_path
    try:
        return tracker.propagate(
            local_path,
            from_frame,
            to_frame,
            direction,
            text,
            seed_bbox,
            output_geometry,
            seed_bboxes,
        )
    finally:
        if cleanup:
            try:
                os.unlink(local_path)
            except OSError:
                pass


async def _run_video_tracker(
    file_path: str,
    ctx: dict,
    operation: WorkloadOperation | None = None,
) -> list[dict]:
    """sam3_video: 按 text 在窗内检测+追踪目标, 返回逐帧几何 (polygon/bbox)。"""
    try:
        from_frame = int(ctx["from_frame"])
        to_frame = int(ctx["to_frame"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail="video_tracker requires integer from_frame / to_frame",
        ) from exc
    direction = ctx.get("direction") or "forward"
    if direction not in ("forward", "backward"):
        raise HTTPException(
            status_code=422,
            detail=f"video_tracker direction must be forward|backward, got {direction!r}",
        )
    text = (ctx.get("text") or "").strip()
    if not text:
        raise HTTPException(
            status_code=422,
            detail="sam3_video tracker requires context.text (text-driven detection)",
        )
    output_geometry = ctx.get("output_geometry") or "bbox"
    if output_geometry not in ("bbox", "polygon", "mask"):
        raise HTTPException(
            status_code=422,
            detail=f"output_geometry must be bbox|polygon|mask, got {output_geometry!r}",
        )
    seed_bboxes = _seed_bboxes_from_video_ctx(ctx)
    seed_bbox = seed_bboxes[0] if seed_bboxes else None

    runtime = _runtime()
    if runtime.state is not AppState.READY or runtime.multiplex_pool is None:
        raise HTTPException(status_code=503, detail="backend not ready")
    multiplex_pool = runtime.multiplex_pool
    try:
        async with multiplex_pool.borrow(_MULTIPLEX_KEY) as lease:
            return await _run_executor_to_completion(
                functools.partial(
                    _run_video_tracker_sync,
                    lease.resource,
                    file_path,
                    from_frame,
                    to_frame,
                    direction,
                    text,
                    seed_bbox,
                    output_geometry,
                    seed_bboxes,
                ),
                operation,
            )
    except ManagedBuildTimeout as exc:
        if operation is not None:
            _track_operation_future(operation, exc.builder)
        raise ModelUnavailableError(_MULTIPLEX_KEY, str(exc)) from exc
    except (ManagedPoolBusyError, DeviceUnavailableError, FileNotFoundError) as exc:
        raise ModelUnavailableError(_MULTIPLEX_KEY, str(exc)) from exc
    except asyncio.CancelledError:
        if operation is not None:
            _track_operation_future(
                operation, multiplex_pool.builder_for_now(_MULTIPLEX_KEY)
            )
        raise


def _seeds_from_video_ctx(ctx: dict) -> list[dict]:
    """PVS: 从 context 取逐对象 seed。优先 `seeds[]`(多目标 / 模式 b), 否则退单 seed
    = source_geometry/prompt.geometry(obj_id=1), 与 sam2_video 单目标种子等价。

    seeds[] 每条: {obj_id?, prompts?/bbox?/points?/geometry?}; geometry 走
    _seed_bbox_from_video_ctx 取外接框。points 直接透传 [[x,y,label],...]。缺 obj_id 时按序补
    1..N。prompts = 多帧 [{frame_index, points?/bbox?}], 原样透传给
    wrapper 逐帧播种; 优先于单帧 bbox/points。
    """
    if ctx.get("type") == "correction_frame":
        return [
            {
                "obj_id": int(ctx.get("obj_id", 1)),
                "prompts": [ctx],
            }
        ]

    raw = ctx.get("seeds")
    if isinstance(raw, list) and raw:
        seeds: list[dict] = []
        for i, s in enumerate(raw):
            if not isinstance(s, dict):
                continue
            entry: dict[str, Any] = {"obj_id": int(s.get("obj_id", i + 1))}
            if isinstance(s.get("prompts"), list) and s["prompts"]:
                entry["prompts"] = [
                    CorrectionFramePrompt.model_validate(prompt).model_dump(mode="json")
                    if isinstance(prompt, dict)
                    and prompt.get("type") == "correction_frame"
                    else prompt
                    for prompt in s["prompts"]
                ]
            elif isinstance(s.get("bbox"), dict):
                entry["bbox"] = s["bbox"]
            elif isinstance(s.get("points"), list) and s["points"]:
                entry["points"] = s["points"]
            elif isinstance(s.get("mask_prompt"), dict):
                entry["mask_prompt"] = s["mask_prompt"]
            elif s.get("geometry") is not None:
                b = _seed_bbox_from_video_ctx({"source_geometry": s["geometry"]})
                if b is not None:
                    entry["bbox"] = b
            if (
                "prompts" in entry
                or "bbox" in entry
                or "points" in entry
                or "mask_prompt" in entry
            ):
                seeds.append(entry)
        if seeds:
            return seeds
    seed = _seed_bbox_from_video_ctx(ctx)
    if seed is None:
        return []
    return [{"obj_id": 1, "bbox": seed}]


def _run_pvs_video_tracker_sync(
    tracker: SAM3PVSVideoTracker,
    file_path: str,
    from_frame: int,
    to_frame: int,
    direction: str,
    seeds: list[dict],
    output_geometry: str,
) -> list[dict]:
    local_path = _video_local_path(file_path)
    cleanup = local_path != file_path
    try:
        return tracker.propagate(
            local_path,
            from_frame,
            to_frame,
            direction,
            seeds,
            output_geometry,
        )
    finally:
        if cleanup:
            try:
                os.unlink(local_path)
            except OSError:
                pass


@asynccontextmanager
async def _borrow_pvs_session(
    pool: ManagedLruPool[str, SAM3PVSVideoTracker],
) -> AsyncIterator[
    tuple[ResourceLease[str, SAM3PVSVideoTracker], ResourceLease[str, SAM3PVSVideoTracker]]
]:
    async with pool.borrow(_PVS_KEY) as lease:
        yield lease, lease


async def _run_pvs_video_tracker(
    file_path: str,
    ctx: dict,
    operation: WorkloadOperation | None = None,
) -> tuple[list[dict], dict | None]:
    """sam3_video_interactive: 点/框 seed + memory 逐对象跨帧追踪, 返回逐帧逐对象几何。"""
    try:
        from_frame = int(ctx["from_frame"])
        to_frame = int(ctx["to_frame"])
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail="video_tracker requires integer from_frame / to_frame",
        ) from exc
    direction = ctx.get("direction") or "forward"
    if direction not in ("forward", "backward"):
        raise HTTPException(
            status_code=422,
            detail=f"video_tracker direction must be forward|backward, got {direction!r}",
        )
    output_geometry = ctx.get("output_geometry") or "bbox"
    if output_geometry not in ("bbox", "polygon", "mask"):
        raise HTTPException(
            status_code=422,
            detail=f"output_geometry must be bbox|polygon|mask, got {output_geometry!r}",
        )
    runtime = _runtime()
    if runtime.state is not AppState.READY or runtime.pvs_pool is None:
        raise HTTPException(status_code=503, detail="backend not ready")
    pvs_pool = runtime.pvs_pool
    pvs_sessions = runtime.pvs_sessions
    raw_control = ctx.get("tracker_context")
    if raw_control is not None:
        if pvs_sessions is None:
            raise HTTPException(status_code=503, detail="backend not ready")
        control = TrackerContextControl.model_validate(raw_control)
        binding = (control.job_id, direction, _PVS_KEY)
        try:
            if control.action == "close":
                await pvs_sessions.close(control.token or "", binding)
                return [], {"tracker_context": {"mode": "session", "closed": True}}

            seeds = _seeds_from_video_ctx(ctx) if control.action == "start" else []
            if control.action == "start":
                if not seeds:
                    raise HTTPException(
                        status_code=422,
                        detail="sam3_video_interactive tracker requires a seed",
                    )
                local_path = await _run_executor_to_completion(
                    functools.partial(_video_local_path, file_path),
                    operation,
                )
                cleanup = local_path != file_path
                try:
                    token = await pvs_sessions.start(
                        binding=binding,
                        borrow=lambda: _borrow_pvs_session(pvs_pool),
                        open_session=lambda lease: _run_executor_to_completion(
                            functools.partial(
                                lease.resource.start_session,
                                local_path,
                                control.span_start_frame,
                                control.span_end_frame,
                                direction,
                                seeds,
                            ),
                            operation,
                        ),
                        close_session=lambda lease, state: _run_executor_to_completion(
                            functools.partial(lease.resource.close_session, state), None
                        ),
                    )
                except ManagedBuildTimeout as exc:
                    if operation is not None:
                        _track_operation_future(operation, exc.builder)
                    raise ModelUnavailableError(_PVS_KEY, str(exc)) from exc
                except (
                    ManagedPoolBusyError,
                    DeviceUnavailableError,
                    FileNotFoundError,
                ) as exc:
                    raise ModelUnavailableError(_PVS_KEY, str(exc)) from exc
                except asyncio.CancelledError:
                    if operation is not None:
                        _track_operation_future(
                            operation, pvs_pool.builder_for_now(_PVS_KEY)
                        )
                    raise
                finally:
                    if cleanup:
                        try:
                            os.unlink(local_path)
                        except OSError:
                            pass
            else:
                token = control.token or ""
            result = await pvs_sessions.call(
                token,
                binding,
                lambda lease, state: _run_executor_to_completion(
                    functools.partial(
                        lease.resource.continue_session,
                        state,
                        from_frame,
                        to_frame,
                        output_geometry=output_geometry,
                    ),
                    operation,
                ),
            )
            return result, {"tracker_context": {"mode": "session", "token": token}}
        except TrackerSessionLost as exc:
            raise HTTPException(
                status_code=409,
                detail={"reason": "tracker_context_lost"},
            ) from exc

    seeds = _seeds_from_video_ctx(ctx)
    if not seeds:
        raise HTTPException(
            status_code=422,
            detail="sam3_video_interactive tracker requires a seed (source_geometry / seeds[])",
        )
    try:
        async with pvs_pool.borrow(_PVS_KEY) as lease:
            result = await _run_executor_to_completion(
                functools.partial(
                    _run_pvs_video_tracker_sync,
                    lease.resource,
                    file_path,
                    from_frame,
                    to_frame,
                    direction,
                    seeds,
                    output_geometry,
                ),
                operation,
            )
            return result, None
    except ManagedBuildTimeout as exc:
        if operation is not None:
            _track_operation_future(operation, exc.builder)
        raise ModelUnavailableError(_PVS_KEY, str(exc)) from exc
    except (ManagedPoolBusyError, DeviceUnavailableError, FileNotFoundError) as exc:
        raise ModelUnavailableError(_PVS_KEY, str(exc)) from exc
    except asyncio.CancelledError:
        if operation is not None:
            _track_operation_future(operation, pvs_pool.builder_for_now(_PVS_KEY))
        raise


@app.post("/predict")
async def predict(request: Request):
    operation = _request_operation(request)
    body = await request.json()
    started = time.perf_counter()

    if isinstance(body, dict) and "task" in body and "context" in body:
        task = body["task"]
        ctx = _normalize_predict_context(body.get("context") or {})
        # video_tracker 走独立视频模型分支 (与图像 prompt 路径分流)。
        # 按 model_key 分派: sam3_video_interactive → PVS 点/框 memory 追踪,
        # 否则 (sam3_video) → multiplex 文本追踪。
        if ctx.get("type") == "video_tracker":
            correction = (ctx.get("prompt") or {}).get("correction") or {}
            model_role = (
                "sam3_pvs"
                if ctx.get("model_key") == "sam3_video_interactive"
                else "sam3_multiplex"
            )
            tracker_started = time.perf_counter()
            try:
                if ctx.get("model_key") == "sam3_video_interactive":
                    result, tracker_meta = await _run_pvs_video_tracker(
                        task["file_path"],
                        ctx,
                        operation,
                    )
                else:
                    result = await _run_video_tracker(
                        task["file_path"],
                        ctx,
                        operation,
                    )
            except Exception:
                record_mask_ai_backend_inference(
                    model_role=model_role,
                    operation="correction" if correction else "tracking",
                    fallback_reason=correction.get("fallback_reason"),
                    candidate_count=0,
                    outcome="error",
                    duration_seconds=time.perf_counter() - tracker_started,
                )
                raise
            record_mask_ai_backend_inference(
                model_role=model_role,
                operation="correction" if correction else "tracking",
                fallback_reason=correction.get("fallback_reason"),
                candidate_count=len(result),
                outcome="success",
                duration_seconds=time.perf_counter() - tracker_started,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return PredictionResult(
                result=result,
                score=None,
                model_version=MODEL_VERSION,
                inference_time_ms=elapsed_ms,
                meta=tracker_meta
                if ctx.get("model_key") == "sam3_video_interactive"
                else None,
                cache_hit=False,
                model_load_ms=None,
            ).model_dump(exclude_none=True)
        result, hit, mask_input_next, pool_cache_hit, model_load_ms = await _run_prompt(
            task["file_path"], ctx, operation
        )
        elapsed_ms = await _observe(ctx.get("type") or "unknown", hit, started)
        return PredictionResult(
            result=result,
            score=max((r.get("score") or 0.0) for r in result) if result else None,
            model_version=MODEL_VERSION,
            inference_time_ms=elapsed_ms,
            cache_hit=pool_cache_hit,
            model_load_ms=model_load_ms,
            mask_input_next=mask_input_next,
            diagnostic=(
                MaskInteractionDiagnostic(reason="empty_mask")
                if ctx.get("type")
                in (
                    "point",
                    "interactive_box",
                    "mask",
                    "scribble",
                    "exemplar",
                )
                and ctx.get("output_geometry", "polygon") == "mask"
                and not result
                else None
            ),
        ).model_dump(exclude_none=True)

    if isinstance(body, dict) and "tasks" in body:
        tasks = body["tasks"]
        ctx = _normalize_predict_context(
            body.get("context") or {"type": "text", "text": body.get("text", "")}
        )
        # 文本批量按 model_id 路由输出形态 (统一 wire): detection→box, segmentation→
        # ctx.output||mask。无 model_id 回落 ctx.output (老 wire 兼容)。type 强制 text 走文本分支。
        _mid = ctx.get("model_id")
        if _mid == "sam3-detection":
            ctx = {**ctx, "type": "text", "output": "box"}
        elif _mid == "sam3-segmentation":
            ctx = {**ctx, "type": "text", "output": ctx.get("output", "mask")}
        runtime = _runtime()
        if runtime.state is not AppState.READY or runtime.image_pool is None:
            raise HTTPException(status_code=503, detail="backend not ready")
        pool_cache_hit, model_load_ms, _evicted = await _warm_pool(
            runtime.image_pool,
            _POOL_KEY,
            operation,
        )
        results = []
        for t in tasks:
            t_started = time.perf_counter()
            try:
                # 文本批量不回灌 mask_input → 丢弃 mask_input_next.
                result, hit, _, _entry_hit, _entry_load_ms = await _run_prompt(
                    t["file_path"],
                    ctx,
                    operation,
                )
            except HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("predict failed for task=%s: %s", t.get("id"), exc)
                result, hit = [], False
            elapsed_ms = await _observe(ctx.get("type") or "unknown", hit, t_started)
            results.append(
                PredictionResult(
                    task=t.get("id"),
                    result=result,
                    score=max((r.get("score") or 0.0) for r in result)
                    if result
                    else None,
                    model_version=MODEL_VERSION,
                    inference_time_ms=elapsed_ms,
                    # 整批共享同一懒加载结果: 第一条 task 触发, 后续都是 True/None.
                    cache_hit=pool_cache_hit,
                    model_load_ms=model_load_ms,
                ).model_dump(exclude_none=True)
            )
        return BatchPredictResponse(results=results).model_dump(exclude_none=True)

    raise HTTPException(
        status_code=422, detail="body must contain 'task'+'context' or 'tasks'"
    )
