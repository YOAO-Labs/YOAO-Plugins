"""onnxtools-backend FastAPI 入口 —— 二阶段车辆属性预标注（ml-backend 协议 v2.2）。

端点：
    GET  /health    健康检查 + 句柄池状态 (pool)
    GET  /setup     协议 v2.2 model 目录（三个 model，自报 output_attribute_schema）
    GET  /versions  版本
    POST /predict   批量预测（按 context.model_id 路由一锅端 / 纯检测 / 纯分类）
    POST /warmup    预加载句柄到显存（ModelMarket 预热按钮，协议 §4.4）
    POST /unload    legacy / 受管全池卸载
    POST /drain     受管 generation drain
    POST /drain/cancel、/lifecycle/mode、/lifecycle/reset
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import platform
import sysconfig
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from pydantic import ValidationError
from yoao_plugin_sdk.inference.runtime import (
    ManagedGpuLifecycle,
    WorkloadOperation,
    artifact_evidence,
    deployment_verified_flag,
    direct_plugin_setup_fields,
    physical_gpu_identity,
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
from yoao_plugin_sdk.inference.runtime.uv_qualification import (
    UvGpuQualification,
    qualify_uv_gpu,
)
from yoao.contracts.protocol_v2 import (
    COMPAT_PROTOCOL_VERSIONS,
    PROTOCOL_VERSION,
    BatchPredictResponse,
    PredictionResult,
    WarmupResponse,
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
from yoao.contracts.protocol_v2.predict import normalize_context_task

from attribute_schema import OUTPUT_ATTRIBUTE_SCHEMA
from handle_pool import (
    HANDLE_ORDER,
    HANDLE_SESSION_COUNTS,
    HandleBuildTimeout,
    HandleDeviceError,
    HandlePool,
    HandlePoolBusyError,
)
from predictor import (
    VehicleAttributePredictor,
    inspect_handle_providers,
    strict_cuda_handle_error,
)
from schemas import BatchPredictRequest

logger = logging.getLogger("onnxtools-backend")
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

_PLUGIN_IDENTITY = plugin_manifest_identity(
    "yoao-onnxtools-plugin", source_root=Path(__file__).resolve().parent
)
BACKEND_VERSION = _PLUGIN_IDENTITY["version"]
_GPU_LIFECYCLE_REGISTRY_ID = os.environ.get("GPU_LIFECYCLE_REGISTRY_ID") or None
_POOL_TOPOLOGY = {name: {"cap": 1} for name in HANDLE_ORDER}
MODEL_VERSION = "onnxtools-rtdetr+va"
VA_MODEL_VERSION = "onnxtools-va"
DET_ONLY_MODEL_VERSION = "onnxtools-rtdetr"

DETECT_MODEL_ID = "vehicle-attr"
DETECT_ONLY_MODEL_ID = "vehicle-detect"
CLASSIFY_MODEL_ID = "vehicle-attr-classify"

VEHICLE_TYPES = [
    "car",
    "truck",
    "bus",
    "tanker",
    "slagcar",
    "fire engine",
    "mixer",
    "ambulance",
    "police car",
    "engineering truck",
    "hazardous_goods_vehicle",
    "manned_sweeping_vehicle",
    "school_bus",
]

MODEL_DIR = (
    os.path.join(os.environ.get("YOAO_PLUGIN_DATA_DIR") or "", "models")
    if os.environ.get("YOAO_PLUGIN_DATA_DIR")
    else os.environ.get("ONNXTOOLS_MODEL_DIR", "/app/models")
)
DET_MODEL = os.environ.get("ONNXTOOLS_DET_MODEL", "rtdetr-2024080100.onnx")
VA_MODEL = os.environ.get("ONNXTOOLS_VA_MODEL", "va_260612.onnx")
CONF_THRES = float(os.environ.get("ONNXTOOLS_CONF_THRES", "0.5"))

IDLE_UNLOAD_SECONDS = float(os.environ.get("ONNXTOOLS_IDLE_UNLOAD_SECONDS", "600"))
IDLE_CHECK_INTERVAL = float(os.environ.get("ONNXTOOLS_IDLE_CHECK_INTERVAL", "60"))
BUILD_TIMEOUT = float(os.environ.get("ONNXTOOLS_BUILD_TIMEOUT", "30"))
MANAGED_LIFECYCLE_VERIFIED = deployment_verified_flag(
    "ONNXTOOLS_MANAGED_LIFECYCLE_VERIFIED"
)


class AppState(str, Enum):
    STARTING = "starting"
    READY = "ready"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class DevicePolicy:
    plugin_mode: bool
    strict_cuda: bool
    configured_device: str
    cpu_fallback_supported: bool
    resource_profile_device: str
    fixed_providers: tuple[str, ...] | None = None

    @classmethod
    def resolve(
        cls,
        plugin_options: dict[str, Any] | None = None,
        *,
        available_providers: list[str] | None = None,
    ) -> DevicePolicy:
        options = plugin_lifecycle_options() if plugin_options is None else plugin_options
        if options:
            strict_cuda = not options["terminal_cpu_enabled"]
            return cls(
                plugin_mode=True,
                strict_cuda=strict_cuda,
                configured_device="cuda:0" if strict_cuda else "cpu",
                cpu_fallback_supported=not strict_cuda,
                resource_profile_device="gpu" if strict_cuda else "cpu",
                fixed_providers=(
                    ("CUDAExecutionProvider", "CPUExecutionProvider")
                    if strict_cuda
                    else ("CPUExecutionProvider",)
                ),
            )
        providers = (
            _available_providers() if available_providers is None else available_providers
        )
        has_cuda = "CUDAExecutionProvider" in providers
        return cls(
            plugin_mode=False,
            strict_cuda=False,
            configured_device="cuda" if has_cuda else "cpu",
            cpu_fallback_supported=True,
            resource_profile_device="gpu" if has_cuda else "cpu",
            fixed_providers=None,
        )


@dataclass
class AppRuntime:
    state: AppState = AppState.STARTING
    device_policy: DevicePolicy = field(
        default_factory=lambda: DevicePolicy(
            plugin_mode=False,
            strict_cuda=False,
            configured_device="cpu",
            cpu_fallback_supported=True,
            resource_profile_device="cpu",
        )
    )
    handle_pool: HandlePool | None = None
    predictor: VehicleAttributePredictor | None = None
    gpu_lifecycle: ManagedGpuLifecycle | None = None
    idle_task: asyncio.Task[None] | None = None
    provider_preference: list[str] | None = None
    gpu_facts: dict[str, Any] | None = None
    uv_gpu: UvGpuQualification | None = None
    runtime_versions: dict[str, str] = field(
        default_factory=lambda: {"python": platform.python_version(), "backend": BACKEND_VERSION}
    )
    lifecycle_verified: bool = False


def _available_providers() -> list[str]:
    """ORT 构建列出的 provider 列表 (可用性, 非功能性)。"""
    try:
        import onnxruntime  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return ["CPUExecutionProvider"]
    return list(onnxruntime.get_available_providers())


def _runtime() -> AppRuntime:
    runtime = getattr(app.state, "runtime", None)
    if runtime is None:
        runtime = AppRuntime()
        app.state.runtime = runtime
    return runtime


def _require_ready_runtime() -> AppRuntime:
    runtime = _runtime()
    if (
        runtime.state is not AppState.READY
        or runtime.gpu_lifecycle is None
        or runtime.handle_pool is None
        or runtime.predictor is None
    ):
        raise HTTPException(status_code=503, detail="backend not ready")
    return runtime


def _probe_providers() -> list[str]:
    """功能探测 ORT provider 构造优先级。

    模型文件尚未落盘时不锁存乐观 CUDA 偏好，待权重落盘后在首次构造时完成真实探测。
    """
    runtime = _runtime()
    if runtime.device_policy.fixed_providers is not None:
        return list(runtime.device_policy.fixed_providers)
    if runtime.provider_preference is not None:
        return list(runtime.provider_preference)
    try:
        import onnxruntime  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        logger.warning("onnxruntime 不可用; provider 探测退回 CPU")
        runtime.provider_preference = ["CPUExecutionProvider"]
        return list(runtime.provider_preference)
    available = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        runtime.provider_preference = ["CPUExecutionProvider"]
        return list(runtime.provider_preference)
    det_path = os.path.join(MODEL_DIR, DET_MODEL)
    if not os.path.exists(det_path):
        # Do not latch optimistic CUDA before weights exist on disk.
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    probe_session: Any = None
    try:
        probe_session = onnxruntime.InferenceSession(
            det_path, providers=["CUDAExecutionProvider"]
        )
        actual = probe_session.get_providers()
        if actual and actual[0] == "CUDAExecutionProvider":
            runtime.provider_preference = [
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        else:
            logger.warning(
                "ORT CUDA 探测 session 已静默退回 %s；后续句柄改用 CPU",
                actual[0] if actual else "unknown provider",
            )
            runtime.provider_preference = ["CPUExecutionProvider"]
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "ORT CUDA 探测失败 (%s) — CUDA 已列出但不可用 (驱动/cuDNN 不匹配?)，"
            "onnxtools backend 全部句柄退回 CPUExecutionProvider。",
            exc,
        )
        runtime.provider_preference = ["CPUExecutionProvider"]
    finally:
        probe_session = None
        gc.collect()
    return list(runtime.provider_preference)


def _handle_for(model_id: str | None) -> str:
    """model_id → handle 名 (与 VehicleAttributePredictor.warm/predict 内部路由一致)。"""
    if model_id == "vehicle-attr-classify":
        return "va"
    if model_id == "vehicle-detect":
        return "detector"
    return "pipeline"


def _make_detector(providers: list[str] | None = None) -> Any:
    """构造独立 rtdetr 检测器(RtdetrORT),只给检测权重。"""
    from onnxtools import create_detector

    return create_detector(
        model_type="rtdetr",
        onnx_path=os.path.join(MODEL_DIR, DET_MODEL),
        conf_thres=CONF_THRES,
        providers=providers if providers is not None else _probe_providers(),
    )


def _make_va_classifier(providers: list[str] | None = None) -> Any:
    """构造独立车辆属性分类器(VehicleAttributeORT),只给分类权重(type/color map 用包内默认)。"""
    from onnxtools import VehicleAttributeORT

    return VehicleAttributeORT(
        os.path.join(MODEL_DIR, VA_MODEL),
        conf_thres=CONF_THRES,
        providers=providers if providers is not None else _probe_providers(),
    )


def _make_pipeline() -> Any:
    """构造一锅端 composite(VehicleAttributePipeline,内部自建 detector + va)。"""
    from onnxtools.pipeline import VehicleAttributePipeline

    providers = _probe_providers()
    pipeline = VehicleAttributePipeline.__new__(VehicleAttributePipeline)
    pipeline.roi_pad_ratio = 0.1
    try:
        pipeline.detector = _make_detector(providers)
        pipeline.va_classifier = _make_va_classifier(providers)
        pipeline.class_names = pipeline._resolve_class_names(None)
        return pipeline
    except BaseException:
        pipeline.detector = None
        pipeline.va_classifier = None
        raise


async def _idle_watcher(runtime: AppRuntime) -> None:
    """周期检查:末次推理后空闲超 IDLE_UNLOAD_SECONDS 则卸载全部句柄。"""
    while runtime.state is AppState.READY:
        try:
            await asyncio.sleep(IDLE_CHECK_INTERVAL)
            if (
                IDLE_UNLOAD_SECONDS <= 0
                or runtime.state is not AppState.READY
                or runtime.gpu_lifecycle is None
            ):
                continue
            idle_before = time.monotonic() - IDLE_UNLOAD_SECONDS
            count = await runtime.gpu_lifecycle.try_idle_unload(idle_before=idle_before)
            if count:
                logger.info("idle unloaded %d handles", count)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("idle_watcher error: %s", exc)


def _validate_uv_installation() -> None:
    root = Path(__file__).resolve().parent
    if not (root / "pyproject.toml").is_file():
        root = Path(sysconfig.get_path("data")) / "share/yoao-onnxtools-plugin"
    descriptor = root / "pretrained-model-assets.json"
    digest = sha256(descriptor.read_bytes()).hexdigest()
    if os.environ.get("YOAO_PLUGIN_ASSET_MANIFEST_SHA256") != digest:
        raise RuntimeError("Plugin asset manifest does not match the ONNXTools catalog")
    if (
        os.environ.get("YOAO_PLUGIN_ID") != _PLUGIN_IDENTITY["plugin_id"]
        or os.environ.get("YOAO_PLUGIN_VERSION") != _PLUGIN_IDENTITY["version"]
        or not os.environ.get("YOAO_PLUGIN_INSTALLATION_ID", "").strip()
        or not Path(os.environ.get("YOAO_PLUGIN_DATA_DIR", "")).is_absolute()
    ):
        raise RuntimeError("Invalid ONNXTools uv installation binding")


def _preload_uv_cuda() -> None:
    import ctypes

    root = Path(sysconfig.get_path("purelib")) / "nvidia"
    for library in (
        "cuda_runtime/lib/libcudart.so.12",
        "nvjitlink/lib/libnvJitLink.so.12",
        "cuda_nvrtc/lib/libnvrtc.so.12",
        "cublas/lib/libcublasLt.so.12",
        "cublas/lib/libcublas.so.12",
        "cufft/lib/libcufft.so.11",
        "curand/lib/libcurand.so.10",
        "cudnn/lib/libcudnn.so.9",
    ):
        ctypes.CDLL(str(root / library), mode=ctypes.RTLD_GLOBAL)


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_single_gpu_device_set()
    plugin_options = plugin_lifecycle_options()
    policy = DevicePolicy.resolve(plugin_options)
    uv = os.environ.get("YOAO_PLUGIN_EXECUTION_MODE") == "uv_venv"
    if uv and not policy.strict_cuda and os.environ.get("YOAO_PLUGIN_ASSET_MANIFEST_SHA256"):
        raise RuntimeError("ONNXTools uv assets require a registered CUDA plugin")
    runtime = AppRuntime(state=AppState.STARTING, device_policy=policy)
    app.state.runtime = runtime

    import onnxruntime

    runtime.runtime_versions["onnxruntime"] = str(onnxruntime.__version__)
    if policy.strict_cuda:
        if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            raise RuntimeError("CUDA plugin requires the ONNX Runtime CUDA provider")
        keyring_path = os.environ.get("YOAO_PLUGIN_GPU_KEYRING_FILE")
        if not keyring_path:
            raise RuntimeError("CUDA plugin lifecycle keyring is unavailable")
        raw_keyring = Path(keyring_path).read_text(encoding="utf-8").strip()
        if not raw_keyring:
            raise RuntimeError("CUDA plugin lifecycle keyring is empty")
    elif policy.plugin_mode:
        raw_keyring = ""
    else:
        raw_keyring = os.environ.get("GPU_LIFECYCLE_VERIFY_KEYS_JSON", "").strip()
    verify_keyring = load_verify_keyring(raw_keyring) if raw_keyring else {}
    if policy.strict_cuda:
        if not verify_keyring:
            raise RuntimeError("CUDA plugin lifecycle keyring has no verification keys")
        if uv:
            _validate_uv_installation()
            _preload_uv_cuda()
        else:
            cuda_image = os.environ.get("CUDA_VERSION", "").strip()
            if not cuda_image:
                raise RuntimeError("CUDA image version is unavailable")
            runtime.runtime_versions["cuda_image"] = cuda_image
        runtime.runtime_versions["cuda"] = observed_cuda_runtime_version()
        runtime.gpu_facts = observed_single_nvidia_gpu(
            os.environ["YOAO_PLUGIN_GPU_UUID"], query_by_uuid=uv
        )
    if uv and policy.strict_cuda:
        runtime.uv_gpu = await qualify_uv_gpu(
            library_name="libcudart.so.12", gpu_facts=runtime.gpu_facts
        )
        plugin_options["boot_id"] = runtime.uv_gpu.report["boot_id"]
        runtime.lifecycle_verified = True
    elif policy.plugin_mode:
        expected_weights = []
        if policy.strict_cuda and os.environ.get("YOAO_PLUGIN_QUALIFICATION_FILE"):
            for name in (DET_MODEL, VA_MODEL):
                weight = artifact_evidence(Path(MODEL_DIR) / name, kind="weight")
                expected_weights.append(
                    {"sha256": weight["sha256"], "size_bytes": weight["size_bytes"]}
                )
        runtime.lifecycle_verified = plugin_verified_lifecycle(
            pool_topology=_POOL_TOPOLOGY,
            runtime_versions=runtime.runtime_versions,
            gpu_facts=runtime.gpu_facts or {},
            expected_weights=expected_weights,
            session_counts=HANDLE_SESSION_COUNTS,
        )
    else:
        runtime.lifecycle_verified = MANAGED_LIFECYCLE_VERIFIED

    runtime.handle_pool = HandlePool(
        {
            "detector": _make_detector,
            "va": _make_va_classifier,
            "pipeline": _make_pipeline,
        },
        inspect_handle_providers,
        build_timeout=BUILD_TIMEOUT,
        validate_handle=strict_cuda_handle_error if policy.strict_cuda else None,
        uv_gpu=runtime.uv_gpu,
    )
    runtime.predictor = VehicleAttributePredictor(runtime.handle_pool)
    runtime.gpu_lifecycle = ManagedGpuLifecycle(
        runtime.handle_pool,
        verify_keyring=verify_keyring,
        evictable_verified=runtime.lifecycle_verified,
        pool_ids=HANDLE_ORDER,
        **(
            plugin_options
            or {
                "expected_registry_id": _GPU_LIFECYCLE_REGISTRY_ID,
                "expected_gpu_resource_id": os.environ.get("GPU_LIFECYCLE_RESOURCE_ID")
                or None,
            }
        ),
    )
    probed = _probe_providers()
    runtime.state = AppState.READY
    runtime.idle_task = asyncio.create_task(_idle_watcher(runtime))
    logger.info(
        "onnxtools-backend ready (lazy): model_dir=%s det=%s va=%s conf=%.2f idle_unload=%.0fs "
        "provider_preference=%s managed_verified=%s",
        MODEL_DIR,
        DET_MODEL,
        VA_MODEL,
        CONF_THRES,
        IDLE_UNLOAD_SECONDS,
        probed[0],
        runtime.lifecycle_verified,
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
        runtime.state = AppState.STOPPED


app = FastAPI(title="onnxtools-backend", version=BACKEND_VERSION, lifespan=lifespan)
app.state.runtime = AppRuntime(state=AppState.STARTING)
install_plugin_service(app, lambda: _runtime().gpu_lifecycle)


def _echo_gpu_health_challenge(request: Request, response: Response) -> None:
    challenge = match_gpu_health_challenge(
        request.headers.getlist(GPU_HEALTH_CHALLENGE_HEADER),
        request.query_params.getlist(GPU_HEALTH_CHALLENGE_QUERY_PARAM),
    )
    if challenge is not None:
        response.headers[GPU_HEALTH_CHALLENGE_HEADER] = challenge
        response.headers["Cache-Control"] = "no-store"


def _pool_status(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        key: snapshot[key]
        for key in ("cap", "current_size", "loaded_keys", "last_evict")
    }


@app.get("/health", dependencies=[Depends(_echo_gpu_health_challenge)])
async def health(response: Response) -> dict[str, Any]:
    runtime = _runtime()
    ready = runtime.state is AppState.READY and runtime.handle_pool is not None
    if not ready:
        response.status_code = 503
    if runtime.gpu_lifecycle is not None:
        pool_snapshot, residency = await runtime.gpu_lifecycle.snapshot_and_residency()
        residency_payload = residency.model_dump(mode="json")
    else:
        pool_snapshot = {
            "cap": 3,
            "current_size": 0,
            "loaded_keys": [],
            "last_evict": None,
            "provider": None,
            "device": None,
        }
        residency_payload = None
    policy = (
        runtime.device_policy
        if ready
        else DevicePolicy.resolve()
    )
    gpu_info = {}
    if runtime.gpu_facts or (not policy.plugin_mode and (
        policy.configured_device != "cpu" or _GPU_LIFECYCLE_REGISTRY_ID
    )):
        gpu_info = {
            key: value for key, value in physical_gpu_identity().items()
            if key in ("physical_device_token", "device_index")
        }
        if runtime.gpu_facts:
            requested = os.environ.get("YOAO_PLUGIN_GPU_UUID")
            if requested:
                gpu_info.setdefault("physical_device_token", requested)
            gpu_info.update(runtime.gpu_facts, uuid_source="observed")
    payload: dict[str, Any] = {
        "ok": ready,
        "status": "ok" if ready else "unavailable",
        "service": "onnxtools-backend",
        "version": BACKEND_VERSION,
        "model_version": MODEL_VERSION,
        "ready": ready,
        "runtime_state": runtime.state.value,
        "loaded_handles": pool_snapshot["current_size"],
        "pool": _pool_status(pool_snapshot),
        "pool_topology": _POOL_TOPOLOGY,
        "compute": {
            "configured_device": policy.configured_device,
            "effective_provider": pool_snapshot["provider"],
            "cpu_fallback_supported": policy.cpu_fallback_supported,
        },
        "gpu_info": gpu_info or None,
        "residency": residency_payload,
    }
    if policy.plugin_mode:
        device = pool_snapshot.get("device")
        payload["compute"]["effective_device"] = (
            "cuda:0" if device == "cuda" else device
        )
        payload["ort_session_counts"] = dict(HANDLE_SESSION_COUNTS)
    return payload


def _detect_model_entry(resource_device: str) -> dict[str, Any]:
    return {
        "id": DETECT_MODEL_ID,
        "display_name": "[专用]车辆检测+属性",
        "task": "detect",
        "model_family": "rtdetr-v1",
        "infra": "onnx",
        "composition": "composite",
        "is_interactive": False,
        "supported_prompts": ["none"],
        "supported_inputs": ["full_image", "crop"],
        "supported_geometric_outputs": ["bbox"],
        "classes": [{"index": i, "name": n} for i, n in enumerate(VEHICLE_TYPES)],
        "output_attribute_types": ["class"],
        "output_attribute_schema": OUTPUT_ATTRIBUTE_SCHEMA,
        "default_thresholds": {"conf": CONF_THRES},
        "resource_profile": {"device": resource_device, "batchable": True},
    }


def _detect_only_model_entry(resource_device: str) -> dict[str, Any]:
    return {
        "id": DETECT_ONLY_MODEL_ID,
        "display_name": "[专用]车辆检测",
        "task": "detect",
        "model_family": "rtdetr-v1",
        "infra": "onnx",
        "composition": "atom",
        "is_interactive": False,
        "supported_prompts": ["none"],
        "supported_inputs": ["full_image", "crop"],
        "supported_geometric_outputs": ["bbox"],
        "classes": [{"index": i, "name": n} for i, n in enumerate(VEHICLE_TYPES)],
        "default_thresholds": {"conf": CONF_THRES},
        "resource_profile": {"device": resource_device, "batchable": True},
    }


def _classify_model_entry(resource_device: str) -> dict[str, Any]:
    return {
        "id": CLASSIFY_MODEL_ID,
        "display_name": "[专用]车辆属性分类",
        "task": "classify",
        "model_family": "PP-lcnet",
        "infra": "onnx",
        "composition": "atom",
        "is_interactive": False,
        "supported_prompts": ["none"],
        "supported_inputs": ["full_image", "crop"],
        "supported_geometric_outputs": [],
        "output_attribute_types": ["class"],
        "output_attribute_schema": OUTPUT_ATTRIBUTE_SCHEMA,
        "default_thresholds": {"conf": CONF_THRES},
        "resource_profile": {"device": resource_device, "batchable": True},
    }


@app.get("/setup")
def setup() -> dict[str, Any]:
    runtime = _runtime()
    policy = (
        runtime.device_policy
        if runtime.state is AppState.READY
        else DevicePolicy.resolve()
    )
    payload: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "task_contract_revision": 1,
        "compat_protocol_versions": COMPAT_PROTOCOL_VERSIONS,
        "name": "onnxtools-backend",
        "version": BACKEND_VERSION,
        "model_version": MODEL_VERSION,
        "is_interactive": False,
        "supported_prompts": ["none"],
        "supported_geometric_outputs": ["bbox"],
        "infra": "onnx",
        "warmup_endpoint": True,
        "models": [
            _detect_model_entry(policy.resource_profile_device),
            _detect_only_model_entry(policy.resource_profile_device),
            _classify_model_entry(policy.resource_profile_device),
        ],
    }
    lifecycle_verified = (
        runtime.lifecycle_verified
        if runtime.state is AppState.READY
        else (False if policy.plugin_mode else MANAGED_LIFECYCLE_VERIFIED)
    )
    if lifecycle_verified:
        payload["managed_lifecycle"] = ManagedLifecycleCapabilities().model_dump(
            mode="json"
        )
        if runtime.uv_gpu is not None:
            payload["uv_gpu_qualification"] = runtime.uv_gpu.report
            payload["uv_model_cycles"] = runtime.uv_gpu.model_cycles
    if policy.plugin_mode:
        fields = plugin_setup_fields(_POOL_TOPOLOGY, runtime.runtime_versions)
        fields["runtime_info"]["ort_session_counts"] = dict(HANDLE_SESSION_COUNTS)
        if policy.strict_cuda and runtime.gpu_facts is not None:
            fields["runtime_info"].update(
                {
                    "driver_version": runtime.gpu_facts["driver_version"],
                    "total_memory_mb": runtime.gpu_facts["total_memory_mb"],
                    "cuda_build": runtime.runtime_versions["cuda"],
                }
            )
        payload.update(fields)
    elif not _GPU_LIFECYCLE_REGISTRY_ID:
        payload.update(
            direct_plugin_setup_fields(
                **_PLUGIN_IDENTITY,
                pool_topology=_POOL_TOPOLOGY,
                runtime_versions=runtime.runtime_versions,
                device=policy.configured_device,
            )
        )
    return payload


@app.get("/versions")
def versions() -> dict[str, Any]:
    return versions_payload(MODEL_VERSION, BACKEND_VERSION)


def _validate_body(model_type: Any, body: Any) -> Any:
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


async def _optional_request_json(request: Request) -> dict[str, Any]:
    raw_body = await request.body()
    if not raw_body.strip():
        return {}
    body = await _request_json(request)
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="request body must be an object")
    return body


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


@app.post("/warmup", response_model=WarmupResponse)
async def warmup(request: Request) -> WarmupResponse:
    """Preload one fixed handle after lifecycle admission, without inference."""

    runtime = _require_ready_runtime()
    assert runtime.handle_pool is not None
    operation = await _begin_workload(request, AdmissionScope.WARMUP)
    handle_name = "pipeline"
    try:
        body = await _optional_request_json(request)
        handle_name = _handle_for(body.get("model_id"))
        try:
            cache_hit, load_ms = await runtime.handle_pool.warmup(handle_name)
        except HandleBuildTimeout as exc:
            _track_operation_future(operation, exc.builder)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (HandlePoolBusyError, HandleDeviceError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except asyncio.CancelledError:
            _track_operation_future(
                operation, runtime.handle_pool.builder_for_now(handle_name)
            )
            raise
        return WarmupResponse(
            ok=True,
            model_load_ms=load_ms,
            cache_hit=cache_hit,
            evicted=None,
        )
    finally:
        await operation.close()


async def _run_predict(
    req: BatchPredictRequest,
    *,
    operation: WorkloadOperation,
) -> BatchPredictResponse:
    runtime = _require_ready_runtime()
    assert runtime.predictor is not None and runtime.handle_pool is not None

    model_id = req.context.get("model_id")
    expected_task = "classify" if model_id == CLASSIFY_MODEL_ID else "detect"
    try:
        req.context = normalize_context_task(req.context, model_task=expected_task)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    handle_name = _handle_for(model_id)
    if handle_name == "va":
        model_version = VA_MODEL_VERSION
    elif handle_name == "detector":
        model_version = DET_ONLY_MODEL_VERSION
    else:
        model_version = MODEL_VERSION

    results: list[PredictionResult] = []
    for task in req.tasks:
        try:
            items, cache_hit, load_ms, inference_ms = await runtime.predictor.predict_one(
                task.file_path,
                handle_name,
            )
            score = max((item.get("score", 0.0) for item in items), default=0.0)
            results.append(
                PredictionResult(
                    task=task.id,
                    result=items,
                    score=score,
                    model_version=model_version,
                    inference_time_ms=inference_ms,
                    cache_hit=cache_hit,
                    model_load_ms=load_ms,
                )
            )
        except HandleBuildTimeout as exc:
            _track_operation_future(operation, exc.builder)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (HandlePoolBusyError, HandleDeviceError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except asyncio.CancelledError:
            _track_operation_future(
                operation, runtime.handle_pool.builder_for_now(handle_name)
            )
            raise
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("predict failed for task %s", task.id)
            raise HTTPException(status_code=500, detail=str(exc)) from exc
    return BatchPredictResponse(results=results)


@app.post("/predict", response_model=BatchPredictResponse)
async def predict(request: Request) -> BatchPredictResponse:
    operation = await _begin_workload(request, AdmissionScope.PREDICT)
    try:
        req = _validate_body(BatchPredictRequest, await _request_json(request))
        return await _run_predict(req, operation=operation)
    finally:
        await operation.close()


@app.post("/unload")
async def unload(request: Request) -> dict[str, Any]:
    """Keep the bodyless legacy wire; a generation body invokes managed unload."""

    generation_header, token = _managed_lifecycle_headers(request)
    runtime = _runtime()
    if runtime.state is not AppState.READY or runtime.gpu_lifecycle is None:
        if generation_header is not None:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        raise HTTPException(status_code=503, detail="backend not ready")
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
