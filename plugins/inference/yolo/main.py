"""yolo-backend FastAPI 入口.

端点 (ml-backend 协议 v2):
    GET  /health          健康检查 + provisioning 元信息 + 池状态
    GET  /setup           协议 v2 多模型目录 (4 task × series × size variants)
    GET  /versions        当前部署的 backend / ultralytics 版本
    POST /predict         批量预测 (单 task / 多 task 共享同 context)
    POST /unload          手动释放显存 (运维侧用)
    GET  /metrics         Prometheus

`/setup.supported_prompts = ["none"]`: yolo 是纯批量, 无交互式 prompt;
平台 ToolDock 据此把 yolo 排除出工作台交互工具栏, 只走「批量预标」入口.
"""

from __future__ import annotations

from yoao_task_contract import normalize_task
from yoao_protocol_v2.routing_runtime import install_backend_routing_controller
from training_contract.assets import resolve_prepared_asset

import asyncio
import copy
import logging
import json
import os
import platform
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from yoao_plugin_sdk.inference.runtime.uv_qualification import UvGpuQualification

import torch
from yoao_plugin_sdk.inference.runtime import (
    ManagedGpuLifecycle,
    WorkloadOperation,
    deployment_verified_flag,
    effective_device,
    effective_device_value,
    free_gpu_memory,
    is_device_error,
    latch_cpu,
    versions_payload,
    validate_single_gpu_device_set,
)
from yoao_plugin_sdk.inference.runtime.backend_auth import install_backend_auth
from yoao_plugin_sdk.inference.runtime.environment import migrated_value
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
from yoao_protocol_v2 import (
    COMPAT_PROTOCOL_VERSIONS,
    PROTOCOL_VERSION,
    BatchPredictResponse,
    ModelUnavailableError,
    PlatformRole,
    PredictionResult,
    VariantNotSupportedError,
)
from yoao_protocol_v2.errors import LifecycleErrorCode, LifecycleHTTPError
from yoao_protocol_v2.lifecycle import (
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
from yolo_plugin import uv_weights
from yolo_plugin.catalog import catalog_sha256
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import ValidationError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

import class_names
from model_metadata import ModelMetadataStore, file_signature
from managed_models import (
    runtime_receipt,
    InstallRequest,
    ManagedModelStore,
    authenticate as authenticate_managed,
    digest,
)
from model_pool import ModelBuildTimeout, ModelPool, PoolBusyError
from model_registry import (
    MODEL_MATRIX,
    OPENVOCAB_DEFAULT_WORLD,
    OPENVOCAB_DEFAULT_YOLOE,
    OPENVOCAB_SERIES_LABEL,
    OPENVOCAB_WORLD_SERIES,
    OPENVOCAB_YOLOE_SERIES,
    POOL_TASK_OPENVOCAB,
    POOL_TASK_OPENVOCAB_VP,
    RECOMMENDED_SERIES,
    RECOMMENDED_SIZE,
    SERIES_LABEL,
    SIZE_META,
    UnsupportedVariantError,
    is_openvocab_series,
    is_openvocab_supported,
    openvocab_family,
    resolve_openvocab_weight_filename,
    resolve_weight_filename,
)
from observability import (
    init_perfhud_collectors,
    sample_perfhud,
    shutdown_perfhud_collectors,
    update_pool_size,
)
from predictor import PredictOutcome, YoloPredictor
from sample_evaluations import (
    EvaluationRequestStore,
    EvaluationSeal,
    error as evaluation_error,
    qualification_profile,
    request_binding,
    verify_input,
)
from schemas import (
    BatchPredictRequest,
    Context,
    ControlledPredictPlan,
    InteractiveRequest,
    ResolvedPredictPlan,
    WarmupRequest,
    WarmupResponse,
    resolve_predict_plan,
)

logger = logging.getLogger("yolo-backend")
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

BACKEND_VERSION = "0.1.1"  # backend 仓自身版本, 与 ultralytics 版本独立
MODEL_VERSION = "ultralytics-8.4.x"

def _plugin_env(name: str, legacy_name: str) -> str | None:
    return migrated_value(os.environ, name, legacy_name)


def _require_plugin_env(name: str, legacy_name: str) -> str:
    value = _plugin_env(name, legacy_name)
    if value is None:
        raise KeyError(name)
    return value


_PLUGIN_TOKEN_FILE = _plugin_env("YOAO_PLUGIN_TOKEN_FILE", "AAP_PLUGIN_TOKEN_FILE")
DEVICE = (
    _require_plugin_env("YOAO_PLUGIN_DEVICE", "AAP_PLUGIN_DEVICE")
    if _PLUGIN_TOKEN_FILE
    else os.environ.get("YOLO_DEVICE", "cuda:0")
)
_UV_PLAN = bool(
    _PLUGIN_TOKEN_FILE
    and os.environ.get("YOAO_PLUGIN_EXECUTION_MODE") == "uv_venv"
    and os.environ.get("YOAO_PLUGIN_ASSET_MANIFEST_SHA256")
)
_MODEL_MATRIX = uv_weights.MODEL_MATRIX if _UV_PLAN else MODEL_MATRIX
_DEFAULT_SIZE = uv_weights.DEFAULT_SIZE if _UV_PLAN else RECOMMENDED_SIZE
MODEL_POOL_CAP = 2 if _UV_PLAN else int(os.environ.get("YOLO_MODEL_POOL_CAP", "2"))
BUILD_TIMEOUT = float(os.environ.get("YOLO_BUILD_TIMEOUT", "30"))
IDLE_UNLOAD_SECONDS = float(os.environ.get("YOLO_IDLE_UNLOAD_SECONDS", "600"))
IDLE_CHECK_INTERVAL = float(os.environ.get("YOLO_IDLE_CHECK_INTERVAL", "60"))
STRICT_OFFLINE = _UV_PLAN or os.environ.get("YOLO_STRICT_OFFLINE", "0") not in (
    "0",
    "",
    "false",
    "False",
)
CHECKPOINTS_DIR = (
    Path(_require_plugin_env("YOAO_PLUGIN_DATA_DIR", "AAP_PLUGIN_DATA_DIR")).resolve()
    / "checkpoints"
    if _PLUGIN_TOKEN_FILE
    else Path(os.environ.get("YOLO_CHECKPOINTS_DIR", "/app/checkpoints"))
)
MODEL_ASSETS_DIR = (
    Path(_require_plugin_env("YOAO_PLUGIN_DATA_DIR", "AAP_PLUGIN_DATA_DIR")).resolve()
    / "model-assets"
    if _PLUGIN_TOKEN_FILE
    else Path("/model-assets")
)
if _UV_PLAN:
    os.environ.update(
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        YOLO_CONFIG_DIR=str(CHECKPOINTS_DIR / "ultralytics"),
    )
_BUILTIN_DIR = CHECKPOINTS_DIR.parent / "models" if _UV_PLAN else CHECKPOINTS_DIR
_managed_models = ManagedModelStore(CHECKPOINTS_DIR / "managed")
_model_metadata = ModelMetadataStore(
    CHECKPOINTS_DIR,
    model_assets=None if _UV_PLAN else MODEL_ASSETS_DIR,
    builtin_dir=_BUILTIN_DIR,
)
_evaluation_requests = EvaluationRequestStore(CHECKPOINTS_DIR / "managed-evaluations")
_mask_evaluation_requests = EvaluationRequestStore(
    CHECKPOINTS_DIR / "managed-mask-evaluations", response_bytes=17 * 1024 * 1024
)
# Code support and deployment verification are separate. The backend does not
# advertise or enter enforce mode until real-card load/unload evidence exists.
MANAGED_LIFECYCLE_VERIFIED = deployment_verified_flag("YOLO_MANAGED_LIFECYCLE_VERIFIED")


def _strict_free_gpu_memory() -> None:
    """Release managed CUDA allocator state without hiding an untrusted outcome."""

    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return
    torch.cuda.synchronize()
    clear_cublas_workspaces = getattr(
        torch._C,  # noqa: SLF001 - PyTorch exposes no public equivalent
        "_cuda_clearCublasWorkspaces",
        None,
    )
    if callable(clear_cublas_workspaces):
        clear_cublas_workspaces()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def _prepare_uv_build(task: str, series: str, size: str):
    trained = series.startswith("trained:")
    checkpoint = None if trained else uv_weights.verified_checkpoint(_BUILTIN_DIR, task, series, size)
    build = partial(_build_model, task, series, size)

    def load():
        qualification = _runtime().uv_gpu
        if qualification is not None:
            key = size if trained else checkpoint.sha256
            qualification.verify_model(key, build, _strict_free_gpu_memory)
        return build(checkpoint=checkpoint)

    return load


def _build_model(
    task: str, series: str, size: str, *, checkpoint: uv_weights.VerifiedCheckpoint | None = None
):
    """同步构建 ultralytics 模型实例. 走 run_in_executor.

    开集 series (world/yoloe) 用 YOLOWorld/YOLOE 类加载; 闭集用 YOLO. 文件名按各自规则解析.
    """
    task = normalize_task(task, allow_unknown=True)
    if series.startswith("trained:"):
        if task not in {"detect", "segment"}:
            raise ValueError("Controlled models support qualified image tasks only")
        sha, separator, receipt_digest = size.partition(":")
        path, receipt = _managed_models.resolve(series.removeprefix("trained:"), sha)
        receipt = runtime_receipt(receipt)
        if not separator or digest(receipt) != receipt_digest:
            raise ValueError("Controlled model pool qualification differs")
        if normalize_task(receipt["task"]) != task:
            raise ValueError("Controlled model pool task differs from the receipt")
        model = _managed_models.inspect(path, receipt)
        return _move_model_to_effective_device(model)

    if _UV_PLAN:
        checkpoint = checkpoint or uv_weights.verified_checkpoint(_BUILTIN_DIR, task, series, size)
        weight_path = checkpoint.path
        before = None
        with checkpoint.snapshot as snapshot:
            from ultralytics import YOLO

            model = YOLO(snapshot.name)
    else:
        model, weight_path, before = _load_default_weight(task, series, size)

    if (
        task == "detect"
        and not is_openvocab_series(series)
        and (checkpoint is not None or weight_path.is_file())
    ):
        from importlib.metadata import version

        try:
            _model_metadata.observe(
                weight_path,
                model,
                series=series,
                size=size,
                loader_version=version("ultralytics"),
                before=before,
                verified=checkpoint,
            )
        except OSError as exc:
            logger.warning("Cannot persist model class observation: %s", exc)

    return _move_model_to_effective_device(model)


def _load_default_weight(task: str, series: str, size: str):
    from ultralytics import YOLO  # noqa: PLC0415

    if is_openvocab_series(series):
        filename = resolve_openvocab_weight_filename(series, size)
        if openvocab_family(series) == "world":
            from ultralytics import YOLOWorld  # noqa: PLC0415

            model_cls = YOLOWorld
        else:
            from ultralytics import YOLOE  # noqa: PLC0415

            model_cls = YOLOE
    else:
        filename = resolve_weight_filename(task, series, size)
        model_cls = YOLO
    # Controlled public assets are prepared before admission. A manifest entry
    # must resolve on this node; it never falls back to an upstream download.
    prepared = resolve_prepared_asset(MODEL_ASSETS_DIR, filename)
    weight_path = prepared if prepared is not None else CHECKPOINTS_DIR / filename
    before = file_signature(weight_path) if weight_path.exists() else None
    if before is None and STRICT_OFFLINE:
        raise FileNotFoundError(
            f"weight {filename} not found in {CHECKPOINTS_DIR} (STRICT_OFFLINE=1)"
        )
    return model_cls(str(weight_path)), weight_path, before


def _move_model_to_effective_device(model):
    """移动模型；只在 CPU move 成功后才提交进程级 latch。"""
    dev = effective_device(DEVICE)
    if plugin_lifecycle_options() and DEVICE == "cuda:0" and dev != "cuda:0":
        raise RuntimeError("CUDA plugin cannot fall back to CPU")
    if dev == "cpu":
        model.to("cpu")
        return model
    try:
        model.to(dev)
    except Exception as exc:  # noqa: BLE001
        if not is_device_error(exc):
            raise
        if plugin_lifecycle_options() and DEVICE == "cuda:0":
            raise
        model.to("cpu")
        free_gpu_memory()
        latch_cpu(f"model.to({dev}) 失败，CPU replacement 已提交: {exc}")
    if plugin_lifecycle_options() and DEVICE == "cuda:0" and str(model.device) != "cuda:0":
        raise RuntimeError("CUDA plugin model did not load on the allocated device")
    return model


class AppState(str, Enum):
    """Explicit process shell lifecycle state."""

    STARTING = "starting"
    READY = "ready"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class DevicePolicy:
    """Single source of truth for configured device and CUDA strictness."""

    configured_device: str
    strict_cuda: bool

    @property
    def cpu_fallback_supported(self) -> bool:
        return not (_UV_PLAN or self.strict_cuda)

    @classmethod
    def resolve(cls, *, plugin_mode: bool) -> "DevicePolicy":
        configured = (
            _require_plugin_env("YOAO_PLUGIN_DEVICE", "AAP_PLUGIN_DEVICE")
            if plugin_mode
            else DEVICE
        )
        return cls(
            configured_device=configured,
            strict_cuda=plugin_mode and configured == "cuda:0",
        )


@dataclass
class AppRuntime:
    """Process-scoped runtime mounted on ``app.state.runtime`` by ``lifespan``."""

    state: AppState
    device_policy: DevicePolicy
    model_pool: ModelPool | None = None
    predictor: YoloPredictor | None = None
    gpu_lifecycle: ManagedGpuLifecycle | None = None
    idle_task: asyncio.Task[None] | None = None
    plugin_mode: bool = False
    plugin_lifecycle_verified: bool = False
    uv_gpu: UvGpuQualification | None = None
    plugin_gpu_facts: dict[str, Any] | None = None
    plugin_cuda_runtime: str | None = None


def _default_runtime() -> AppRuntime:
    plugin_mode = bool(plugin_lifecycle_options())
    return AppRuntime(
        state=AppState.STARTING,
        device_policy=DevicePolicy.resolve(plugin_mode=plugin_mode),
        plugin_mode=plugin_mode,
    )


def _runtime() -> AppRuntime:
    runtime = getattr(app.state, "runtime", None)
    if runtime is None:
        return _default_runtime()
    return runtime


def _configured_device(runtime: AppRuntime) -> str:
    if runtime.plugin_mode:
        return runtime.device_policy.configured_device
    return DEVICE


def _require_ready_runtime() -> AppRuntime:
    runtime = _runtime()
    if (
        runtime.state is not AppState.READY
        or runtime.gpu_lifecycle is None
        or runtime.model_pool is None
        or runtime.predictor is None
    ):
        raise HTTPException(status_code=503, detail="backend not ready")
    return runtime


def _configure_ultralytics_weights_dir(weights_dir: Path) -> None:
    """Point Ultralytics weight storage at ``weights_dir`` without calling ``os.chdir``."""

    try:
        from ultralytics import settings as ultralytics_settings  # noqa: PLC0415

        ultralytics_settings.update({"weights_dir": str(weights_dir)})
    except Exception:  # noqa: BLE001
        pass


def _plugin_runtime_versions(cuda_runtime: str | None = None) -> dict[str, str]:
    from importlib.metadata import version

    result = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "ultralytics": version("ultralytics"),
        "backend": BACKEND_VERSION,
    }
    if cuda_runtime is not None:
        result["cuda"] = cuda_runtime
        if not _UV_PLAN:
            result["cuda_image"] = os.environ["CUDA_VERSION"]
    return result


def _observe_uv_gpu(expected_uuid: str) -> dict[str, Any]:
    # nvidia-smi lists every host GPU, not just this process's logical device.
    import pynvml

    properties = torch.cuda.get_device_properties(0)
    observed = "GPU-" + str(properties.uuid).removeprefix("GPU-")
    if observed != expected_uuid:
        raise RuntimeError("Visible CUDA device differs from the plugin allocation")
    pynvml.nvmlInit()
    try:
        return {
            "device_uuid": observed,
            "total_memory_mb": properties.total_memory // 1024**2,
            "driver_version": pynvml.nvmlSystemGetDriverVersion(),
        }
    finally:
        pynvml.nvmlShutdown()


def _plugin_qualification_weights(*, required: bool = False) -> list[dict[str, Any]]:
    if not required and not _plugin_env(
        "YOAO_PLUGIN_QUALIFICATION_FILE", "AAP_PLUGIN_QUALIFICATION_FILE"
    ):
        return []
    from yolo_plugin.qualification_inventory import read_inventory

    data_dir = _require_plugin_env("YOAO_PLUGIN_DATA_DIR", "AAP_PLUGIN_DATA_DIR")
    return [
        {"sha256": item["sha256"], "size_bytes": item["size_bytes"]}
        for item in read_inventory(Path(data_dir))
    ]


async def _idle_watcher(runtime: AppRuntime) -> None:
    """周期检查池空闲，并通过池内原子判断安全卸载。"""
    assert runtime.gpu_lifecycle is not None
    while runtime.state is AppState.READY:
        try:
            await asyncio.sleep(IDLE_CHECK_INTERVAL)
            if IDLE_UNLOAD_SECONDS <= 0:
                continue
            n = await runtime.gpu_lifecycle.try_idle_unload(
                idle_before=time.monotonic() - IDLE_UNLOAD_SECONDS
            )
            if n:
                logger.info("idle unloaded %d models", n)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("idle_watcher error: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_single_gpu_device_set()
    plugin_options = plugin_lifecycle_options()
    plugin_mode = bool(plugin_options)
    device_policy = DevicePolicy.resolve(plugin_mode=plugin_mode)
    runtime = AppRuntime(
        state=AppState.STARTING,
        device_policy=device_policy,
        plugin_mode=plugin_mode,
    )
    app.state.runtime = runtime

    if plugin_options and (
        manifest_sha := _plugin_env(
            "YOAO_PLUGIN_ASSET_MANIFEST_SHA256", "AAP_PLUGIN_ASSET_MANIFEST_SHA256"
        )
    ):
        if _UV_PLAN:
            if (
                not re.fullmatch(r"[0-9a-f]{64}", manifest_sha)
                or os.environ.get("YOAO_PLUGIN_OCI_ARTIFACT")
                or os.environ.get("YOAO_PLUGIN_IMAGE_ID")
            ):
                raise RuntimeError("Invalid uv weight plan binding")
        elif manifest_sha != catalog_sha256():
            raise RuntimeError("Plugin asset manifest does not match the installed catalog")
    strict_cuda = device_policy.strict_cuda
    keyring_file = (
        _plugin_env("YOAO_PLUGIN_GPU_KEYRING_FILE", "AAP_PLUGIN_GPU_KEYRING_FILE")
        if strict_cuda
        else None
    )
    if strict_cuda and not keyring_file:
        raise RuntimeError("CUDA plugin lifecycle keyring is unavailable")
    raw_keyring = (
        Path(keyring_file).read_text(encoding="utf-8").strip()
        if keyring_file
        else ("" if plugin_options else os.environ.get("GPU_LIFECYCLE_VERIFY_KEYS_JSON", "").strip())
    )
    verify_keyring = load_verify_keyring(raw_keyring) if raw_keyring else {}
    if strict_cuda and not verify_keyring:
        raise RuntimeError("CUDA plugin lifecycle keyring has no verification keys")
    if strict_cuda:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("CUDA plugin requires exactly one visible CUDA device")
        gpu_uuid = _require_plugin_env("YOAO_PLUGIN_GPU_UUID", "AAP_PLUGIN_GPU_UUID")
        runtime.plugin_gpu_facts = (
            _observe_uv_gpu(gpu_uuid) if _UV_PLAN else observed_single_nvidia_gpu(gpu_uuid)
        )
        runtime.plugin_cuda_runtime = observed_cuda_runtime_version(library_name="libcudart.so.13")
        if not _UV_PLAN and not os.environ.get("CUDA_VERSION"):
            raise RuntimeError("CUDA image version is unavailable")
    if _UV_PLAN and strict_cuda:
        from yoao_plugin_sdk.inference.runtime.uv_qualification import qualify_uv_gpu

        runtime.uv_gpu = await qualify_uv_gpu(
            library_name="libcudart.so.13", gpu_facts=runtime.plugin_gpu_facts
        )
        plugin_options["boot_id"] = runtime.uv_gpu.report["boot_id"]
        runtime.plugin_lifecycle_verified = True
    elif plugin_options:
        runtime.plugin_lifecycle_verified = plugin_verified_lifecycle(
            pool_topology={"models": {"cap": MODEL_POOL_CAP}},
            runtime_versions=_plugin_runtime_versions(runtime.plugin_cuda_runtime),
            gpu_facts=runtime.plugin_gpu_facts or {},
            expected_weights=_plugin_qualification_weights(),
            session_counts={},
        )
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    if not _UV_PLAN:
        weights_dir = CHECKPOINTS_DIR / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        _configure_ultralytics_weights_dir(weights_dir)
    init_perfhud_collectors()
    runtime.model_pool = ModelPool(
        cap=MODEL_POOL_CAP,
        build_model=_build_model,
        prepare=_prepare_uv_build if _UV_PLAN else None,
        free_gpu_memory=_strict_free_gpu_memory,
        build_timeout=BUILD_TIMEOUT,
    )
    runtime.gpu_lifecycle = ManagedGpuLifecycle(
        runtime.model_pool,
        verify_keyring=verify_keyring,
        evictable_verified=(
            runtime.plugin_lifecycle_verified if plugin_options else MANAGED_LIFECYCLE_VERIFIED
        ),
        **(plugin_options or {
            "expected_registry_id": os.environ.get("GPU_LIFECYCLE_REGISTRY_ID") or None,
            "expected_gpu_resource_id": os.environ.get("GPU_LIFECYCLE_RESOURCE_ID") or None,
        }),
    )
    update_pool_size(0)
    runtime.predictor = YoloPredictor(runtime.model_pool)
    runtime.state = AppState.READY
    runtime.idle_task = asyncio.create_task(_idle_watcher(runtime))
    logger.info(
        "yolo-backend startup: device=%s pool_cap=%d strict_offline=%s "
        "managed_lifecycle_verified=%s checkpoints=%s",
        device_policy.configured_device,
        MODEL_POOL_CAP,
        STRICT_OFFLINE,
        MANAGED_LIFECYCLE_VERIFIED,
        CHECKPOINTS_DIR,
    )
    try:
        yield
    finally:
        runtime.state = AppState.STOPPING
        if runtime.idle_task is not None:
            runtime.idle_task.cancel()
            try:
                await runtime.idle_task
            except (asyncio.CancelledError, BaseException):
                pass
            runtime.idle_task = None
        if runtime.gpu_lifecycle is not None:
            await runtime.gpu_lifecycle.shutdown()
        shutdown_perfhud_collectors()
        runtime.plugin_lifecycle_verified = False
        runtime.plugin_gpu_facts = None
        runtime.plugin_cuda_runtime = None
        runtime.state = AppState.STOPPED


app = FastAPI(title="yolo-backend", version=BACKEND_VERSION, lifespan=lifespan)
if not install_plugin_service(app, lambda: _runtime().gpu_lifecycle):
    install_backend_routing_controller(app)
    install_backend_auth(app, "yolo")


def _echo_gpu_health_challenge(request: Request, response: Response) -> None:
    challenge = match_gpu_health_challenge(
        request.headers.getlist(GPU_HEALTH_CHALLENGE_HEADER),
        request.query_params.getlist(GPU_HEALTH_CHALLENGE_QUERY_PARAM),
    )
    if challenge is not None:
        response.headers[GPU_HEALTH_CHALLENGE_HEADER] = challenge
        response.headers["Cache-Control"] = "no-store"


@app.get("/health", dependencies=[Depends(_echo_gpu_health_challenge)])
async def health(response: Response) -> dict[str, Any]:
    runtime = _runtime()
    ready = runtime.state is AppState.READY and runtime.gpu_lifecycle is not None
    if not ready:
        response.status_code = 503
    perf = sample_perfhud(runtime.plugin_gpu_facts)
    used = perf.get("gpu_memory_used_mb")
    total = perf.get("gpu_memory_total_mb")
    _vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    _cuda = False
    device_index: int | None = None
    process_memory_mb: int | None = None
    try:
        _cuda = bool(torch.cuda.is_available())
        if _cuda:
            device_index = int(_vis) if _vis.isdigit() else torch.cuda.current_device()
            process_memory_mb = int(torch.cuda.memory_reserved() / 1024**2)
    except Exception:  # noqa: BLE001 — CUDA 运行时损坏不应拖垮 /health
        _cuda = False
        device_index = None
        process_memory_mb = None
    gpu_info = {
        "device_name": perf.get("gpu_device_name"),
        "device_index": device_index,
        "memory_used_mb": used,
        "memory_total_mb": total,
        "memory_free_mb": (total - used)
        if (used is not None and total is not None)
        else None,
        "process_memory_mb": process_memory_mb,
        "gpu_utilization_percent": perf.get("gpu_utilization_percent"),
        "gpu_temperature_celsius": perf.get("gpu_temperature_celsius"),
        "gpu_power_watts": perf.get("gpu_power_watts"),
        **perf["gpu_identity"],
    }
    host = {
        "container_cpu_percent": perf.get("container_cpu_percent"),
        "container_memory_percent": perf.get("container_memory_percent"),
    }
    if runtime.gpu_lifecycle is not None:
        pool_snapshot, residency = await runtime.gpu_lifecycle.snapshot_and_residency()
        residency_payload = residency.model_dump(mode="json")
    else:
        pool_snapshot = {
            "cap": 0,
            "current_size": 0,
            "loaded_keys": [],
            "last_evict": None,
        }
        residency_payload = None
    configured_device = _configured_device(runtime)
    payload = {
        "status": "ok" if ready else "unavailable",
        "ok": ready,
        "ready": ready,
        "runtime_state": runtime.state.value,
        "service": "yolo-backend",
        "version": BACKEND_VERSION,
        "model_version": MODEL_VERSION,
        "loaded": bool(pool_snapshot.get("current_size", 0) > 0),
        "provisioning": {
            "device": configured_device,
            "strict_offline": STRICT_OFFLINE,
            "checkpoints_dir": str(_BUILTIN_DIR),
        },
        "compute": {
            "configured_device": configured_device,
            "effective_device": effective_device_value(),
            "cpu_fallback_supported": runtime.device_policy.cpu_fallback_supported,
        },
        "pool": {
            key: pool_snapshot[key]
            for key in ("cap", "current_size", "loaded_keys", "last_evict")
        },
        "residency": residency_payload,
        "gpu_info": gpu_info,
        "host": host,
    }
    if runtime.plugin_mode or plugin_lifecycle_options():
        payload["pool_topology"] = {"models": {"cap": pool_snapshot["cap"]}}
        if not runtime.device_policy.strict_cuda or "uuid_source" not in gpu_info:
            payload["gpu_info"] = None
    return payload


def _build_size_variants_for(task: str, series: str) -> list[dict[str, Any]]:
    sizes = _MODEL_MATRIX.get(task, {}).get(series, ())
    out: list[dict[str, Any]] = []
    for sz in sizes:
        meta = SIZE_META.get(sz, {})
        item: dict[str, Any] = {"value": sz, "label": meta.get("label", sz)}
        if "vram_gb" in meta:
            item["vram_gb"] = meta["vram_gb"]
        if "tier" in meta:
            item["tier"] = meta["tier"]
        if sz == _DEFAULT_SIZE and series == RECOMMENDED_SERIES:
            item["recommended"] = True
        out.append(item)
    return out


def _build_series_variants_for(task: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    series_options = list(_MODEL_MATRIX.get(task, {}).keys())
    for series in series_options:
        item: dict[str, Any] = {
            "value": series,
            "label": SERIES_LABEL.get(series, series),
        }
        if series == RECOMMENDED_SERIES:
            item["recommended"] = True
        out.append(item)
    return out


def _supported_variants_for(task: str) -> list[dict[str, Any]]:
    """协议 v2 §4.1.6 形态: 两轴 series × size, 每轴 variants 严格按预训练矩阵.

    yolo 这版 size 选项与 series 共生 (v9 在 seg 只有 c/e), 所以 size 轴的 variants
    实际上不是「全 series 共享」而是「按 series 子集合并」. 这里取**该 task 下所有
    series 用过的 size 的并集**, 前端选了 series 后再以 model_pool 的 400 兜底.
    更优做法是 protocol 支持 conditional variants (size depends on series), 留待
    协议 v3 扩展; 这版 yolo 取并集 + 服务端校验.
    """
    series_axis = {
        "key": "series",
        "title": "版本系列",
        "variants": _build_series_variants_for(task),
    }
    # 该 task 下所有 series 出现过的 size 并集 (顺序按 SIZE_META).
    used_sizes: set[str] = set()
    for series, sizes in _MODEL_MATRIX.get(task, {}).items():
        used_sizes.update(sizes)
    size_variants: list[dict[str, Any]] = []
    for sz in ("n", "t", "s", "m", "b", "c", "l", "e", "x"):
        if sz not in used_sizes:
            continue
        meta = SIZE_META.get(sz, {})
        item: dict[str, Any] = {"value": sz, "label": meta.get("label", sz)}
        if "vram_gb" in meta:
            item["vram_gb"] = meta["vram_gb"]
        if "tier" in meta:
            item["tier"] = meta["tier"]
        if sz == _DEFAULT_SIZE:
            item["recommended"] = True
        size_variants.append(item)
    size_axis = {"key": "size", "title": "尺寸 / 精度档", "variants": size_variants}
    return [series_axis, size_axis]


# 闭集四 task (detect/segment/pose/obb) 全继承 DetectionPredictor.postprocess, 走同一条
# NMS, conf/iou/max_det 三参对四 task 都生效 (obb 仅多 rotated=True 走 probiou NMS, 阈值语义
# 不变)。故参数集本就一致, 无需按 task 拆; 仅 description/default 按上下文 (闭集/开集/obb) 派生。
_BASE_PARAMS_SCHEMA = {
    "type": "object",
    "properties": {
        "conf": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "default": 0.25,
            "title": "置信度阈值",
            "x-platform-role": PlatformRole.CONFIDENCE.value,
            # task 中性文案: 被 detect/segment/pose/obb/开集六个 model 共用, 不写死"检测/分割".
            "description": "保留置信度高于此值的结果. 调高=更少更准, 调低=更多但含噪.",
        },
        "iou": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "default": 0.70,
            "title": "NMS IoU 阈值",
            "x-platform-role": PlatformRole.IOU.value,
            "description": "非极大值抑制重叠阈值. 调高保留更多重叠框, 调低更严格去重.",
        },
        "max_det": {
            "type": "integer",
            "minimum": 1,
            "maximum": 1000,
            "default": 300,
            "title": "单图最大检出数",
            "x-platform-role": PlatformRole.MAX_DET.value,
        },
    },
}


def _build_params_schema(
    *,
    conf_default: float = 0.25,
    conf_desc: str | None = None,
    iou_desc: str | None = None,
) -> dict[str, Any]:
    """从基础参数表派生一份**独立** schema (深拷贝, 避免多处共享同一可变 dict),
    仅按上下文覆盖 conf 默认值/文案与 iou 文案。参数集 (conf/iou/max_det) 保持一致。"""
    schema = copy.deepcopy(_BASE_PARAMS_SCHEMA)
    props = schema["properties"]
    props["conf"]["default"] = conf_default
    if conf_desc is not None:
        props["conf"]["description"] = conf_desc
    if iou_desc is not None:
        props["iou"]["description"] = iou_desc
    return schema


# 闭集四个任务和顶层参数提示共用基础默认值。
_PARAMS_SCHEMA = _build_params_schema()

# obb: iou 仍走 NMS 但是旋转 (probiou) 版本, 阈值语义不变; 文案补一句说明。conf/max_det 同基础。
_OBB_PARAMS_SCHEMA = _build_params_schema(
    iou_desc="非极大值抑制重叠阈值 (朝向框走旋转 NMS / probiou, 阈值含义相同). "
    "调高保留更多重叠框, 调低更严格去重.",
)

# 开集文本（detect-world / detect-yoloe / segment-yoloe）的 conf 是文本匹配置信度。
# 默认值与闭集相同（0.25）；调整阈值前需进行 GPU 实测标定。
_OPENVOCAB_PARAMS_SCHEMA = _build_params_schema(
    conf_desc="保留文本匹配置信度高于此值的结果. YOLOE/World 开集打分偏保守, "
    "调高=更少更准, 调低=更多但含噪.",
)

# exemplar (YOLOE 视觉提示) 专属 params: 用 `score_threshold` 替代 conf 作为置信度
# 旋钮 (与 sam3 字段名对齐, 平台 exemplar 阈值滑块读 model.params.score_threshold.default)。
# 默认 0.25, 与闭集 conf 同值但语义是"相似度"而非检测置信度: 实测 YOLOE VP 相似度分天然打得
# 保守 (相似小目标多框命中也仅 ~0.5), 取更高阈值 (如 0.5) 会把正确候选挡在门外; 0.25 是召回与
# 噪声的平衡点 (大目标仍 >0.9, 不受影响)。
_EXEMPLAR_DEFAULT_SCORE_THRESHOLD = 0.25
_EXEMPLAR_PARAMS_SCHEMA = {
    "type": "object",
    "properties": {
        "score_threshold": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "default": _EXEMPLAR_DEFAULT_SCORE_THRESHOLD,
            "title": "置信度阈值",
            "x-platform-role": PlatformRole.CONFIDENCE.value,
            "description": "只保留相似度高于此值的候选。YOLOE 视觉提示对相似目标打分偏保守, 阈值不宜过高; 调低=更多候选但可能含误检。",
        },
        "iou": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "default": 0.70,
            "title": "NMS IoU 阈值",
            "x-platform-role": PlatformRole.IOU.value,
            "description": "非极大值抑制重叠阈值. 调高保留更多重叠框, 调低更严格去重.",
        },
        "max_det": {
            "type": "integer",
            "minimum": 1,
            "maximum": 1000,
            "default": 300,
            "title": "单图最大检出数",
            "x-platform-role": PlatformRole.MAX_DET.value,
        },
    },
}


# 检测式视频追踪 params: 闭集 conf/iou/max_det + tracker 算法选择 (ByteTrack/BoT-SORT)。
# tracker 是 param 不是 variant 轴 (不换权重, 只换关联算法), 平台 apply-time 选, 不进全局池;
# enum 约束到 supported_trackers, 默认 bytetrack (快、通用基线)。
_TRACKER_PARAMS_SCHEMA = _build_params_schema()
_TRACKER_PARAMS_SCHEMA["properties"]["tracker"] = {
    "type": "string",
    "enum": ["bytetrack", "botsort"],
    "default": "bytetrack",
    "title": "追踪算法",
    "description": "多目标关联算法。ByteTrack 快、通用基线; BoT-SORT 带外观 ReID, 遮挡 / 交错更稳但更慢。",
}


def _variant_combinations_for(task: str) -> list[list[str]]:
    """该 task 下所有合法 (series, size) 组合, 与 supported_variants 轴顺序一致.

    协议 v2 字段 `variant_combinations` (可选): 当 backend 的多个 axis 不是真笛卡尔积
    (yolo 的 v9 在 detection 只支持 t/s/m/c/e, 不能与 size=n 组合) 时, 用这个字段显式
    列出合法组合; 前端目录展示时严格按列表展开. 若字段缺省, 前端默认按 axes 笛卡尔积.
    """
    out: list[list[str]] = []
    matrix = _MODEL_MATRIX.get(task, {})
    for series, sizes in matrix.items():
        for size in sizes:
            out.append([series, size])
    return out


def _default_variants_for(task: str) -> dict[str, str]:
    """协议 v2.1 字段 `default_variants`: backend 自报该 task 的默认 variant 组合,
    供前端在用户未选择时作为初值 (优先级低于项目级 default_variants, 高于 backend env).

    优先用当前发行包的推荐组合，否则回退到该 task 第一个合法组合。
    """
    matrix = _MODEL_MATRIX.get(task, {})
    if RECOMMENDED_SERIES in matrix and _DEFAULT_SIZE in matrix[RECOMMENDED_SERIES]:
        return {"series": RECOMMENDED_SERIES, "size": _DEFAULT_SIZE}
    for series, sizes in matrix.items():
        if sizes:
            return {"series": series, "size": sizes[0]}
    return {}  # 不应发生 (task 至少一个合法权重), 留 {} 让前端走"无默认"逻辑


def _build_model_entry(
    model_id: str,
    display_name: str,
    task: str,
    geometric_outputs: list[str],
    *,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": model_id,
        "display_name": display_name,
        "task": task,
        "model_family": "yolo",
        "infra": "pytorch",
        "is_interactive": False,
        # YOLO 各 task 均单次推理,原子(协议 v2.2)。
        "composition": "atom",
        "supported_prompts": ["none"],
        # 纯批量检测/分割: 整图, 也可在父框 crop 上跑 (crop-detect 下游)。
        "supported_inputs": ["full_image", "crop"],
        "supported_geometric_outputs": geometric_outputs,
        "output_attribute_types": ["class"],
        # YOLO 各 task 均可批量推理。
        "resource_profile": {"device": "gpu", "batchable": True},
        "supported_variants": _supported_variants_for(task),
        "variant_combinations": _variant_combinations_for(task),
        "default_variants": _default_variants_for(task),
        "params": params if params is not None else _PARAMS_SCHEMA,
    }
    # 模型类别表, 供前端渲染类别白名单. 当前权重矩阵全为官方 COCO/DOTA 预训练, 类别表是已知
    # 真值, 按 task 静态自报 (免预热、切模型稳定). 静态表覆盖 detection/segmentation/obb/keypoint;
    # 开集 task 无固定类别 (走 _build_openvocab_model_entry, 不经此函数). 若某 task 无静态表
    # (理论不会), 回退权重 metadata (仅 warmup/首次 predict 后有值).
    classes = class_names.classes_for_task(task)
    if classes:
        entry["classes"] = classes
    return entry


def _build_openvocab_variants(
    series_matrix: dict[str, tuple[str, ...]],
    default: tuple[str, str],
) -> list[dict[str, Any]]:
    """开集 model 的 series × size 两轴 (series 来自该条目自身的 series 子集)."""
    default_series, default_size = default
    series_variants: list[dict[str, Any]] = []
    for series in series_matrix:
        item: dict[str, Any] = {
            "value": series,
            "label": OPENVOCAB_SERIES_LABEL.get(series, series),
        }
        if series == default_series:
            item["recommended"] = True
        series_variants.append(item)
    used_sizes: set[str] = set()
    for sizes in series_matrix.values():
        used_sizes.update(sizes)
    size_variants: list[dict[str, Any]] = []
    for sz in ("n", "t", "s", "m", "b", "c", "l", "e", "x"):
        if sz not in used_sizes:
            continue
        meta = SIZE_META.get(sz, {})
        item = {"value": sz, "label": meta.get("label", sz)}
        if "tier" in meta:
            item["tier"] = meta["tier"]
        if sz == default_size:
            item["recommended"] = True
        size_variants.append(item)
    return [
        {"key": "series", "title": "版本系列", "variants": series_variants},
        {"key": "size", "title": "尺寸 / 精度档", "variants": size_variants},
    ]


def _openvocab_variant_combinations(
    series_matrix: dict[str, tuple[str, ...]],
) -> list[list[str]]:
    return [[series, size] for series, sizes in series_matrix.items() for size in sizes]


def _build_openvocab_model_entry(
    model_id: str,
    display_name: str,
    series_matrix: dict[str, tuple[str, ...]],
    default: tuple[str, str],
    *,
    task: str = "detect",
    geometric_outputs: list[str] | None = None,
    supported_text_outputs: list[str] | None = None,
) -> dict[str, Any]:
    """开集文本 model 条目 (检测 / 分割). 与闭集结构一致, 但
    supported_prompts=['text']; task/几何输出/文本输出形态按条目区分.

    supported_text_outputs (协议: 文本批量路径的输出形态选项, 与 gsam2 同形) 决定前端文本面板
    是否展示 box/mask/both 三选: 检测条目 ['box'] 锁框, 分割条目 ['mask','both'] 出掩膜。
    """
    default_series, default_size = default
    entry: dict[str, Any] = {
        "id": model_id,
        "display_name": display_name,
        "task": task,
        "model_family": "yolo",
        "infra": "pytorch",
        "is_interactive": False,  # 文本=批量, 不进交互工具栏.
        "composition": "atom",
        "supported_prompts": ["text"],
        "supported_inputs": ["full_image", "crop"],
        "supported_geometric_outputs": geometric_outputs or ["bbox"],
        "output_attribute_types": ["class"],
        "resource_profile": {"device": "gpu", "batchable": True},
        "supported_variants": _build_openvocab_variants(series_matrix, default),
        "variant_combinations": _openvocab_variant_combinations(series_matrix),
        "default_variants": {"series": default_series, "size": default_size},
        "params": _OPENVOCAB_PARAMS_SCHEMA,
    }
    if supported_text_outputs is not None:
        entry["supported_text_outputs"] = supported_text_outputs
    return entry


def _build_exemplar_model_entry() -> dict[str, Any]:
    """YOLOE visual prompt exemplar 交互模型条目.

    is_interactive=True + supported_prompts=["exemplar"] → 平台 useBackendRouting 据此把
    yolo-backend 视为交互 backend, 工作台 ExemplarTool 启用 (与 sam3 exemplar 同列, 路由由
    用户选定的当前交互 backend 决定)。框样例找全图同类, 输出 box/mask/both。仅 yoloe series。
    """
    default_series, default_size = OPENVOCAB_DEFAULT_YOLOE
    return {
        "id": "exemplar-yoloe",
        "display_name": "YOLOE 视觉提示 (框样例找同类)",
        "task": "interactive_seg",
        "model_family": "yolo",
        "infra": "pytorch",
        "is_interactive": True,
        "composition": "atom",
        "supported_prompts": ["exemplar"],
        # exemplar 能力声明 (字段与 sam3 对齐, 供前端按能力渲染控件):
        # YOLOE 支持多正框 + per-request 阈值, 但**无负框** (negative_box=False) /
        # MVP 不叠 text (text_combination=False) → 前端据此隐藏负极性按钮与 text 输入。
        "exemplar_capabilities": {
            "multi_box": True,
            "negative_box": False,
            "text_combination": False,
            "threshold_refilter": True,
        },
        # 交互: 框样例驱动整图相似 (不作批量 crop 下游)。
        "supported_inputs": ["full_image"],
        # VPSeg 同时产出 box + mask → 三档输出皆可。
        "supported_geometric_outputs": ["bbox", "polygon"],
        "output_attribute_types": ["class"],
        # 单次交互推理, 不作批量。
        "resource_profile": {"device": "gpu", "batchable": False},
        "supported_variants": _build_openvocab_variants(
            OPENVOCAB_YOLOE_SERIES, OPENVOCAB_DEFAULT_YOLOE
        ),
        "variant_combinations": _openvocab_variant_combinations(OPENVOCAB_YOLOE_SERIES),
        "default_variants": {"series": default_series, "size": default_size},
        # exemplar 专属 params: score_threshold 默认 0.25 (前端阈值滑块初值由此而来)。
        "params": _EXEMPLAR_PARAMS_SCHEMA,
    }


def _build_tracker_model_entry() -> dict[str, Any]:
    """检测式视频追踪 (detect-then-track) model 条目.

    复用 detection 权重 + ultralytics 原生 ByteTrack/BoT-SORT: task=tracker、仅吃 video、
    输出带 track_id 的逐帧 bbox (result item type=video_track_bbox)。走标准批量 /predict +
    Celery pipeline, 与交互式 SAM2/SAM3 tracker (predict_interactive, 单对象种子传播) 是**两条
    不同的链**。tracker 算法 (bytetrack/botsort) 经 params.tracker apply-time 选定 —— 不是
    variant 轴 (不换权重), 也不进全局编排池 (与 conf/iou 阈值同属 apply-time 参数)。

    supported_variants 复用 detection 的 series×size 轴 (MODEL_MATRIX 已把 tracker 别名到
    detection)。类别表同 COCO detection。
    """
    entry: dict[str, Any] = {
        "id": "track",
        "display_name": "YOLO 检测式视频追踪",
        "task": "tracker",
        "model_family": "yolo",
        "infra": "pytorch",
        "is_interactive": False,
        "composition": "atom",
        "supported_prompts": ["none"],
        # 仅 video: 单帧图像无跨帧状态、产不出有意义的 track_id (ultralytics 硬边界)。
        # 故不含 full_image / crop —— 与检测/分割 model 条目的关键区别。
        "supported_inputs": ["video"],
        # 协议 · backend 自报可用追踪算法; 平台 apply-time 从中选 (默认取首项)。
        "supported_trackers": ["bytetrack", "botsort"],
        "supported_geometric_outputs": ["bbox"],
        "output_attribute_types": ["class"],
        "resource_profile": {"device": "gpu", "batchable": True},
        "supported_variants": _supported_variants_for("tracker"),
        "variant_combinations": _variant_combinations_for("tracker"),
        "default_variants": _default_variants_for("tracker"),
        "params": _TRACKER_PARAMS_SCHEMA,
    }
    # 追踪的是 detection 权重, 类别表同 COCO detection (供前端类别白名单 UI)。
    classes = class_names.classes_for_task("detect")
    if classes:
        entry["classes"] = classes
    return entry


@app.get("/models/metadata")
def model_metadata():
    from importlib.metadata import version

    return _model_metadata.snapshot(
        loader_version=version("ultralytics"), detectors=_MODEL_MATRIX["detect"]
    )


@app.get("/setup")
def setup() -> dict[str, Any]:
    """协议 v2 多模型目录. 详见 docs-site/dev/reference/ml-backend-protocol.md §4.1.6."""
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "task_contract_revision": 1,
        "compat_protocol_versions": COMPAT_PROTOCOL_VERSIONS,
        "name": "yolo-backend",
        "version": BACKEND_VERSION,
        "model_version": MODEL_VERSION,
        "labels": [],  # 顶层 hint 留空; 类别表逐 model 暴露 (models[].classes) 供前端
        #               类别白名单 UI. 平台仍不做"模型类→项目标签"映射 (NG6 保留, 由 alias 配置 + 采纳时人选承担).
        # 顶层 hint; 平台实际按 models[] 并集派生 (is_interactive=any(model)),
        # exemplar 模型令本 backend 整体成为交互 backend。顶层仍报 false 仅为兼容旧消费方。
        "is_interactive": False,
        # 闭集四 task 纯批量(none) + 开集文本检测/分割(text) + 视觉提示(exemplar).
        # 顶层为各 model 并集 hint; 平台按 models[].supported_prompts 逐 model 路由
        # (text → 批量文本面板; exemplar → 工作台交互工具)。
        "supported_prompts": ["none"] if _UV_PLAN else ["none", "text", "exemplar"],
        "supported_geometric_outputs": (
            ["bbox", "polygon"] if _UV_PLAN else ["bbox", "polygon", "keypoint", "rotated_bbox"]
        ),
        "supported_variants": [],  # 顶层留空, 由 models[].supported_variants 各自声明.
        "infra": "pytorch",
        "warmup_endpoint": True,  # 声明本 backend 支持 POST /warmup (协议 §4.4)
        "model_metadata_endpoint": True,
        "params": _PARAMS_SCHEMA,
        "models": [
            _build_model_entry(
                "detect",
                "YOLO 目标检测",
                "detect",
                ["bbox"],
            ),
            _build_model_entry(
                "segment",
                "YOLO 实例分割",
                "segment",
                ["polygon"],
            ),
        ],
    }
    if not _UV_PLAN:
        payload["models"].extend([
            _build_model_entry(
                "pose",
                "YOLO 人体关键点",
                "pose",
                ["keypoint"],
            ),
            _build_model_entry(
                "obb",
                "YOLO 朝向框",
                "obb",
                ["rotated_bbox"],
                params=_OBB_PARAMS_SCHEMA,
            ),
            # 开集文本检测 (批量文本面板, 与 gsam2 text 同列).
            _build_openvocab_model_entry(
                "detect-world",
                "YOLO-World 开集文本检测",
                OPENVOCAB_WORLD_SERIES,
                OPENVOCAB_DEFAULT_WORLD,
                task="detect",
                geometric_outputs=["bbox"],
                supported_text_outputs=["box"],
            ),
            _build_openvocab_model_entry(
                "detect-yoloe",
                "YOLOE 开集文本检测",
                OPENVOCAB_YOLOE_SERIES,
                OPENVOCAB_DEFAULT_YOLOE,
                task="detect",
                geometric_outputs=["bbox"],
                supported_text_outputs=["box"],
            ),
            # YOLOE 开集文本分割 (同 -seg 权重出 mask, 与 detect-yoloe 共用句柄).
            _build_openvocab_model_entry(
                "segment-yoloe",
                "YOLOE 开集文本分割",
                OPENVOCAB_YOLOE_SERIES,
                OPENVOCAB_DEFAULT_YOLOE,
                task="segment",
                geometric_outputs=["polygon"],
                supported_text_outputs=["mask", "both"],
            ),
            # YOLOE visual prompt exemplar (交互工具, is_interactive=true).
            _build_exemplar_model_entry(),
            # 检测式视频追踪 (video 源, 复用 detection 权重 + ultralytics tracker).
            _build_tracker_model_entry(),
        ])
    runtime = _runtime()
    # Use the latched runtime device when known, without probing or allocating CUDA
    # during discovery. Before the first probe, advertise the configured device.
    configured_device = _configured_device(runtime)
    if (effective_device_value() or configured_device).strip().lower() == "cpu":
        for model in payload["models"]:
            model["resource_profile"]["device"] = "cpu"
            for axis in model["supported_variants"]:
                for variant in axis["variants"]:
                    if "vram_gb" in variant:
                        variant["vram_gb"] = 0
    if runtime.plugin_mode or plugin_lifecycle_options():
        payload.update(
            plugin_setup_fields(
                {"models": {"cap": MODEL_POOL_CAP}},
                _plugin_runtime_versions(runtime.plugin_cuda_runtime),
            )
        )
        if runtime.plugin_gpu_facts:
            payload["runtime_info"].update(
                driver_version=runtime.plugin_gpu_facts["driver_version"],
                total_memory_mb=runtime.plugin_gpu_facts["total_memory_mb"],
                cuda_build=torch.version.cuda if _UV_PLAN else runtime.plugin_cuda_runtime,
            )
    if runtime.uv_gpu is not None:
        payload["uv_gpu_qualification"] = runtime.uv_gpu.report
        payload["uv_model_cycles"] = runtime.uv_gpu.model_cycles
    if (
        runtime.plugin_lifecycle_verified
        or (MANAGED_LIFECYCLE_VERIFIED and not (runtime.plugin_mode or plugin_lifecycle_options()))
    ):
        payload["managed_lifecycle"] = ManagedLifecycleCapabilities().model_dump(
            mode="json"
        )
    return payload


@app.get("/versions")
def versions() -> dict[str, Any]:
    try:
        from ultralytics import __version__ as ul_ver
    except Exception:  # noqa: BLE001
        ul_ver = "unknown"
    return versions_payload(MODEL_VERSION, BACKEND_VERSION, ultralytics=ul_ver)


@app.post("/managed-models")
async def install_managed_model(body: InstallRequest, request: Request):
    authenticate_managed(request)
    return runtime_receipt(await _managed_models.install(body))


@app.get("/managed-models/{version_id}")
async def managed_model_receipt(version_id: str, request: Request):
    authenticate_managed(request)
    try:
        return runtime_receipt(
            await asyncio.to_thread(_managed_models.receipt, version_id)
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid model version") from exc


@app.get("/managed-evaluation/profile")
async def evaluation_profile(
    request: Request, base_model: str | None = Query(default=None, max_length=64)
):
    authenticate_managed(request)
    storage_id = await _evaluation_requests.storage_identity_async()
    return await asyncio.to_thread(
        qualification_profile,
        effective_device(DEVICE),
        storage_id,
        *([base_model] if base_model is not None else []),
    )


@app.get("/managed-evaluation/requests/{request_id}")
async def evaluation_receipt(
    request_id: uuid.UUID,
    request: Request,
    binding_digest: str = Query(pattern=r"^[a-f0-9]{64}$"),
    storage_identity: uuid.UUID = Query(),
):
    authenticate_managed(request)
    return await _evaluation_requests.receipt_async(
        request_id, binding_digest=binding_digest, storage_identity=storage_identity
    )


@app.post("/managed-evaluation/requests/{request_id}/seal")
async def seal_evaluation_request(
    request_id: uuid.UUID, body: EvaluationSeal, request: Request
):
    authenticate_managed(request)
    return await _evaluation_requests.seal_async(request_id, body)


@app.get("/managed-evaluation/segment/profile")
async def mask_evaluation_profile(
    request: Request, base_model: str | None = Query(default=None, max_length=64)
):
    from segmentation_evaluations import qualification_profile as mask_profile

    authenticate_managed(request)
    storage_id = await _mask_evaluation_requests.storage_identity_async()
    return await asyncio.to_thread(
        mask_profile,
        effective_device(DEVICE),
        storage_id,
        *([base_model] if base_model is not None else []),
    )


@app.get("/managed-evaluation/segment/requests/{request_id}")
async def mask_evaluation_receipt(
    request_id: uuid.UUID,
    request: Request,
    binding_digest: str = Query(pattern=r"^[a-f0-9]{64}$"),
    storage_identity: uuid.UUID = Query(),
):
    authenticate_managed(request)
    return await _mask_evaluation_requests.receipt_async(
        request_id, binding_digest=binding_digest, storage_identity=storage_identity
    )


@app.post("/managed-evaluation/segment/requests/{request_id}/seal")
async def seal_mask_evaluation_request(
    request_id: uuid.UUID, body: EvaluationSeal, request: Request
):
    authenticate_managed(request)
    return await _mask_evaluation_requests.seal_async(request_id, body)


async def _resolve_request_plan(
    ctx: Context,
    *,
    evaluation_profile: dict[str, Any] | None = None,
) -> ResolvedPredictPlan:
    controlled_identity: dict[str, Any] | None = None
    managed_receipt: dict[str, Any] | None = None
    managed_receipt_digest: str | None = None
    if ctx.frozen_model_ref:
        receipt = await asyncio.to_thread(
            _managed_models.receipt, str(ctx.frozen_model_ref.model_version_id)
        )
        controlled_identity = {
            k: receipt[k] for k in ("model_version_id", "sha256", "classes_digest")
        }
        receipt = runtime_receipt(receipt)
        requested = ctx.frozen_model_ref.model_dump(mode="json", exclude_none=True)
        pinned_runtime = requested.pop("inference_runtime", None)
        if (
            controlled_identity != requested
            or pinned_runtime is not None
            and pinned_runtime != receipt["inference_runtime"]
            or pinned_runtime is None
            and receipt["framework_version"] != receipt["inference_runtime"]["version"]
        ):
            raise HTTPException(
                status_code=409, detail="Controlled model identity differs"
            )
        if normalize_task(receipt["task"]) != ctx.task:
            raise HTTPException(status_code=409, detail="Controlled model task differs")
        managed_receipt_digest = digest(receipt)
        managed_receipt = receipt
    return resolve_predict_plan(
        ctx,
        controlled_identity=controlled_identity,
        managed_receipt=managed_receipt,
        managed_receipt_digest=managed_receipt_digest,
        evaluation_profile=evaluation_profile,
    )


async def _run_predict(
    req: BatchPredictRequest,
    *,
    operation: WorkloadOperation | None = None,
    evaluation_profile: dict[str, Any] | None = None,
    resolved_key_out: list[tuple[str, str, str]] | None = None,
) -> list[PredictionResult]:
    """核心: 校验组合 + 逐 task 推理, 产出 PredictionResult 列表。响应形态由调用方按 wire 决定。"""
    runtime = _runtime()
    if (
        runtime.state is not AppState.READY
        or runtime.predictor is None
        or runtime.model_pool is None
    ):
        raise HTTPException(status_code=503, detail="backend not ready")
    predictor = runtime.predictor
    model_pool = runtime.model_pool
    ctx: Context = req.context
    if _UV_PLAN and not ctx.frozen_model_ref and ctx.model_id not in (None, ctx.task):
        raise VariantNotSupportedError("model_id", ctx.model_id, (ctx.task,))
    plan = await _resolve_request_plan(ctx, evaluation_profile=evaluation_profile)
    key = plan.pool_key
    if resolved_key_out is not None:
        resolved_key_out.append(key)
    if not _is_supported_combo(ctx):
        assert ctx.variants is not None
        raise _unsupported_combo_error(ctx.task, ctx.variants.series, ctx.variants.size)
    is_controlled = isinstance(plan, ControlledPredictPlan)
    results: list[PredictionResult] = []
    segmentation_metadata_bytes = 0
    for t in req.tasks:
        try:
            if hasattr(predictor, "predict_plan"):
                outcome = await predictor.predict_plan(t.file_path, plan)
                result_items = outcome.items
                cache_hit = outcome.cache_hit
                load_ms = outcome.model_load_ms
                infer_ms = outcome.inference_ms
                evaluation_meta = outcome.evaluation_meta
                segmentation_meta = outcome.segmentation_meta
            else:
                raw = await predictor.predict_one(t.file_path, plan)
                if isinstance(raw, PredictOutcome):
                    result_items = raw.items
                    cache_hit = raw.cache_hit
                    load_ms = raw.model_load_ms
                    infer_ms = raw.inference_ms
                    evaluation_meta = raw.evaluation_meta
                    segmentation_meta = raw.segmentation_meta
                else:
                    result_items, cache_hit, load_ms, infer_ms = raw
                    evaluation_meta = None
                    segmentation_meta = None
            if (
                is_controlled
                and plan.sample_evaluation is not None
                and evaluation_meta is None
            ):
                raise ValueError(
                    "Evaluation inference did not observe its effective settings"
                )
            score = max((r.get("score", 0.0) for r in result_items), default=0.0)
            meta = None
            if is_controlled and plan.controlled_identity and plan.managed_receipt:
                meta = {
                    "trained_model": plan.controlled_identity,
                    "inference_runtime": plan.managed_receipt["inference_runtime"],
                    **(
                        {"sample_evaluation": evaluation_meta}
                        if plan.sample_evaluation is not None
                        else {}
                    ),
                    **(segmentation_meta or {}),
                }
                if plan.task == "segment":
                    from yoao_protocol_v2.mask_interaction import MAX_MASK_RESPONSE_BYTES

                    if segmentation_meta is None:
                        raise ValueError(
                            "Controlled segmentation did not produce mask evidence"
                        )
                    segmentation_metadata_bytes += len(
                        json.dumps(
                            meta, ensure_ascii=False, separators=(",", ":")
                        ).encode()
                    )
                    if segmentation_metadata_bytes > MAX_MASK_RESPONSE_BYTES:
                        raise ValueError(
                            "Segmentation batch metadata exceeds the byte budget"
                        )
            results.append(
                PredictionResult(
                    task=t.id,
                    result=result_items,
                    score=score,
                    model_version=plan.model_version,
                    meta=meta,
                    inference_time_ms=infer_ms,
                    cache_hit=cache_hit,
                    model_load_ms=load_ms,
                )
            )
        except UnsupportedVariantError as exc:
            raise VariantNotSupportedError("model_variants", str(exc), []) from exc
        except FileNotFoundError as exc:
            raise ModelUnavailableError(
                _pool_key(*key),
                str(exc),
            ) from exc
        except ModelBuildTimeout as exc:
            if operation is not None:
                _track_operation_future(operation, exc.builder)
            raise ModelUnavailableError(
                _pool_key(*key),
                str(exc),
            ) from exc
        except PoolBusyError as exc:
            raise ModelUnavailableError(
                _pool_key(*key),
                str(exc),
            ) from exc
        except asyncio.CancelledError:
            if operation is not None:
                _track_operation_future(operation, model_pool.builder_for_now(*key))
            raise
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("predict failed for task %s", t.id)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
    return results


async def _run_sample_evaluation(req, *, operation):
    from sample_evaluations import receipt_base_model

    ctx = req.context
    request = ctx.sample_evaluation
    receipt = await asyncio.to_thread(
        _managed_models.receipt, str(ctx.frozen_model_ref.model_version_id)
    )
    if receipt.get("framework") != "ultralytics":
        raise evaluation_error(
            422,
            "evaluation_framework_unqualified",
            "This framework has not qualified for the shared sample evaluator",
        )
    store, profile_function = _evaluation_requests, qualification_profile
    if ctx.task == "segment":
        from segmentation_evaluations import qualification_profile as mask_profile

        store, profile_function = _mask_evaluation_requests, mask_profile
    storage_id = await store.storage_identity_async()
    profile = await asyncio.to_thread(
        profile_function,
        effective_device(DEVICE),
        storage_id,
        *(
            [receipt_base_model(receipt)]
            if receipt_base_model(receipt) is not None
            else []
        ),
    )
    if profile["profile_digest"] != request.profile_digest:
        raise evaluation_error(
            409,
            "evaluation_profile_changed",
            "Frozen inference runtime profile is unavailable",
        )
    expected = request_binding(
        req.tasks[0].id,
        ctx.frozen_model_ref.model_dump(mode="json", exclude_none=True),
        {"conf": ctx.params.conf, "iou": ctx.params.iou, "max_det": ctx.params.max_det},
        request,
    )
    if expected != request.binding_digest:
        raise evaluation_error(
            409,
            "evaluation_request_identity_conflict",
            "Evaluation request binding differs from its input",
        )
    dimensions = await asyncio.to_thread(verify_input, req.tasks[0].file_path, request)
    resolved_keys: list[tuple[str, str, str]] = []
    async with store.execution_async(request) as eval_receipt:
        if eval_receipt["state"] == "completed":
            return copy.deepcopy(eval_receipt["response"])
        try:
            results = await _run_predict(
                req,
                operation=operation,
                evaluation_profile=profile,
                resolved_key_out=resolved_keys,
            )
        finally:
            # A timed-out/cancelled borrower can leave its native loader running.
            # Keep the request lock until that owner actually exits, including
            # repeated transport cancellation while waiting for it.
            pool_key = (
                resolved_keys[-1]
                if resolved_keys
                else (
                    ctx.task,
                    f"trained:{ctx.frozen_model_ref.model_version_id}",
                    ctx.frozen_model_ref.sha256,
                )
            )
            builder = (
                runtime.model_pool.builder_for_now(*pool_key)
                if (runtime := _runtime()).model_pool is not None
                else None
            )
            cancelled = False
            while builder is not None and not builder.done():
                try:
                    await asyncio.shield(builder)
                except asyncio.CancelledError:
                    cancelled = True
                except BaseException:
                    break
            if cancelled:
                raise asyncio.CancelledError
        observed_meta = (
            (results[0].meta or {}).get("sample_evaluation") if results else None
        )
        if not isinstance(observed_meta, dict) or any(
            observed_meta.get(key) != value for key, value in dimensions.items()
        ):
            raise evaluation_error(
                409,
                "evaluation_input_changed",
                "Observed inference dimensions differ from verified input",
            )
        response = BatchPredictResponse(results=results).model_dump(exclude_none=True)
        await store.publish_async(request, eval_receipt, response)
        return response


@app.post("/predict")
async def predict(request: Request) -> dict[str, Any]:
    """批量 (复数 tasks[]) 与交互 (单数 task) 共用端点, 按 wire 形态回不同响应:

    - 单数 ``{task, context}`` (平台 predict_interactive 的 exemplar / 交互调用) → **单数**
      ``PredictionResult`` (顶层 ``result``); 平台交互客户端读 ``data["result"]``, 必须单数。
    - 复数 ``{tasks, context}`` (批量预标) → ``BatchPredictResponse`` (``results[]``)。

    与 gsam2/sam3 的 /predict 双形态契约一致。
    """
    operation = await _begin_workload(request, AdmissionScope.PREDICT)
    try:
        body = await _request_json(request)
        is_single = isinstance(body, dict) and "task" in body and "tasks" not in body
        req = _validate_body(BatchPredictRequest, body)
        if req.context.frozen_model_ref:
            authenticate_managed(request)
            if is_single and req.context.task != "segment":
                raise HTTPException(
                    status_code=422,
                    detail="Controlled models support batch image detection only",
                )
        if req.context.sample_evaluation:
            return await _run_sample_evaluation(req, operation=operation)
        results = await _run_predict(req, operation=operation)
        if is_single:
            return results[0].model_dump(exclude_none=True)
        return BatchPredictResponse(results=results).model_dump(exclude_none=True)
    finally:
        await operation.close()


@app.post("/predict/interactive")
async def predict_interactive(request: Request) -> dict[str, Any]:
    """交互式单 task 路由 (兼容旧路径): 返回单数 PredictionResult, 与 /predict 单数 wire 一致。"""
    operation = await _begin_workload(request, AdmissionScope.PREDICT)
    try:
        req = _validate_body(InteractiveRequest, await _request_json(request))
        if req.context.sample_evaluation is not None:
            raise HTTPException(
                status_code=422,
                detail="Sample evaluation is not supported on /predict/interactive",
            )
        if req.context.frozen_model_ref:
            authenticate_managed(request)
            if req.context.task != "segment":
                raise HTTPException(
                    status_code=422,
                    detail="Controlled detection does not support interactive prediction",
                )
        results = await _run_predict(
            BatchPredictRequest(tasks=[req.task], context=req.context),
            operation=operation,
        )
        return results[0].model_dump(exclude_none=True)
    finally:
        await operation.close()


def _is_supported_combo(ctx: Context) -> bool:
    if ctx.frozen_model_ref:
        return ctx.task in {"detect", "segment"}
    series = ctx.variants.series
    size = ctx.variants.size
    if not _UV_PLAN and (ctx.type == "text" or is_openvocab_series(series)):
        return is_openvocab_supported(series, size)
    return size in _MODEL_MATRIX.get(ctx.task, {}).get(series, ())


def _unsupported_combo_error(
    task: str, series: str, size: str
) -> VariantNotSupportedError:
    if not _UV_PLAN and (is_openvocab_series(series) or task == "text"):
        from model_registry import openvocab_sizes  # noqa: PLC0415

        return VariantNotSupportedError("size", size, openvocab_sizes(series))
    task_matrix = _MODEL_MATRIX.get(task, {})
    if series not in task_matrix:
        return VariantNotSupportedError("series", series, tuple(task_matrix))
    return VariantNotSupportedError("size", size, tuple(task_matrix.get(series, ())))


def _pool_key(task: str, series: str, size: str) -> str:
    return f"{series}/{size}/{task}"


def _pool_task_for_context(ctx: Context) -> str:
    if ctx.type == "text":
        return POOL_TASK_OPENVOCAB
    if ctx.type == "exemplar":
        return POOL_TASK_OPENVOCAB_VP
    return ctx.task


def _validate_body(model_type, body):
    try:
        return model_type.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422, detail=exc.errors(include_url=False)
        ) from exc


async def _request_json(request: Request) -> Any:
    try:
        return await request.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail="invalid JSON request body"
        ) from exc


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


@app.post("/unload")
async def unload(request: Request) -> dict[str, Any]:
    generation_header, token = _managed_lifecycle_headers(request)
    runtime = _runtime()
    if runtime.state is not AppState.READY or runtime.gpu_lifecycle is None:
        if generation_header is not None:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        if runtime.state in (AppState.STOPPING, AppState.STOPPED):
            raise HTTPException(status_code=503, detail="backend not ready")
        return {"ok": True, "unloaded": 0}
    raw_body = await request.body()
    if not raw_body.strip():
        if generation_header is not None:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        return await runtime.gpu_lifecycle.legacy_unload()
    body = _validate_body(GenerationTransitionRequest, await _request_json(request))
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
    body = _validate_body(GenerationTransitionRequest, await _request_json(request))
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
    body = _validate_body(GenerationTransitionRequest, await _request_json(request))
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


@app.post("/warmup", response_model=WarmupResponse)
async def warmup(request: Request) -> WarmupResponse:
    """协议 §4.4: 加载指定 (task, series, size) 权重到 pool, 不跑 forward.

    重复预热同 variant 返回 cache_hit=true. pool 满时按 LRU 淘汰最旧的 key, evicted 字段
    回填被淘汰的 key 名供前端 toast 提示.
    """
    _require_ready_runtime()
    operation = await _begin_workload(request, AdmissionScope.WARMUP)
    try:
        req = _validate_body(WarmupRequest, await _request_json(request))
        return await _run_warmup(req, operation=operation)
    finally:
        await operation.close()


async def _run_warmup(
    req: WarmupRequest,
    *,
    operation: WorkloadOperation,
) -> WarmupResponse:
    runtime = _require_ready_runtime()
    assert runtime.model_pool is not None
    model_pool = runtime.model_pool
    series, size = req.variants.series, req.variants.size
    if not _UV_PLAN and is_openvocab_series(series):
        if not is_openvocab_supported(series, size):
            raise _unsupported_combo_error(req.task, series, size)
        pool_task = (
            POOL_TASK_OPENVOCAB_VP
            if req.task == "interactive_seg"
            else POOL_TASK_OPENVOCAB
        )
    else:
        if size not in _MODEL_MATRIX.get(req.task, {}).get(series, ()):
            raise _unsupported_combo_error(req.task, series, size)
        pool_task = req.task
    try:
        cache_hit, load_ms, evicted = await model_pool.warmup(pool_task, series, size)
    except FileNotFoundError as exc:
        raise ModelUnavailableError(
            _pool_key(pool_task, series, size), str(exc)
        ) from exc
    except ModelBuildTimeout as exc:
        _track_operation_future(operation, exc.builder)
        raise ModelUnavailableError(
            _pool_key(pool_task, series, size), str(exc)
        ) from exc
    except PoolBusyError as exc:
        raise ModelUnavailableError(
            _pool_key(pool_task, series, size), str(exc)
        ) from exc
    except asyncio.CancelledError:
        _track_operation_future(
            operation, model_pool.builder_for_now(pool_task, series, size)
        )
        raise
    return WarmupResponse(
        ok=True,
        model_load_ms=load_ms,
        cache_hit=cache_hit,
        evicted=evicted,
    )


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
