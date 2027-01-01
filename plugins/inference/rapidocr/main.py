"""RapidOCR plugin: OCR task family and managed GPU lifecycle.

三个 det/rec/e2e 对外 model 共享按权重三件套分组的动态引擎池。每个池条目完整拥有
det/cls/rec 三条 ORT session；single-flight builder、borrower、per-entry use lock 与
取消安全清理共同守住容量与驻留真值。

端点：
    GET  /health、/setup、/versions
    POST /predict、/warmup、/unload
    POST /drain、/drain/cancel、/lifecycle/mode、/lifecycle/reset
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import platform
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from yoao_plugin_sdk.inference.runtime.uv_qualification import UvGpuQualification

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from pydantic import ValidationError
from yoao_plugin_sdk.inference.runtime import (
    ManagedGpuLifecycle,
    NvmlPerfHudCollector,
    PerfHudSample,
    WorkloadOperation,
    deployment_verified_flag,
    direct_plugin_setup_fields,
    physical_gpu_identity,
    plugin_manifest_identity,
    run_blocking_until_complete,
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
from yoao.contracts.task import normalize_task

import catalog
from engine_pool import (
    COMPONENTS,
    EngineBuildTimeout,
    EngineDeviceError,
    EnginePool,
    EnginePoolBusyError,
)
from plugin_assets import OnDemandAssets, verify_assets_inventory
from predictor import (
    RapidOCREngineBuildError,
    RapidOCREngineFactory,
    RapidOCRPredictor,
    inspect_engine_providers,
    strict_cuda_engine_error,
)
from schemas import BatchPredictRequest

logger = logging.getLogger("yoao-rapidocr-plugin")
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

MODEL_VERSION = "rapidocr-v3.9.0"
_PLUGIN_IDENTITY = plugin_manifest_identity(
    "yoao-rapidocr-plugin", source_root=Path(__file__).resolve().parent
)
BACKEND_VERSION = _PLUGIN_IDENTITY["version"]
_GPU_LIFECYCLE_REGISTRY_ID = os.environ.get("GPU_LIFECYCLE_REGISTRY_ID") or None

POOL_CAP = int(os.environ.get("RAPIDOCR_POOL_CAP", "3"))
BUILD_TIMEOUT = float(os.environ.get("RAPIDOCR_BUILD_TIMEOUT", "30"))
IDLE_UNLOAD_SECONDS = float(os.environ.get("RAPIDOCR_IDLE_UNLOAD_SECONDS", "600"))
IDLE_CHECK_INTERVAL = float(os.environ.get("RAPIDOCR_IDLE_CHECK_INTERVAL", "60"))
MANAGED_LIFECYCLE_VERIFIED = deployment_verified_flag(
    "RAPIDOCR_MANAGED_LIFECYCLE_VERIFIED"
)


class AppState(str, Enum):
    STARTING = "starting"
    READY = "ready"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class DevicePolicy:
    """Single source of truth for RapidOCR compute device and resource profile."""

    plugin_mode: bool
    strict_cuda: bool
    configured_device: str
    cpu_fallback_supported: bool
    resource_profile_device: str

    @classmethod
    def resolve(
        cls,
        plugin_options: dict[str, Any] | None = None,
    ) -> DevicePolicy:
        options = plugin_lifecycle_options() if plugin_options is None else plugin_options
        if options:
            plugin_device = (
                os.environ.get("YOAO_PLUGIN_DEVICE") or "cpu"
            ).strip().lower()
            strict_cuda = plugin_device == "cuda:0"
            return cls(
                plugin_mode=True,
                strict_cuda=strict_cuda,
                configured_device="cuda:0" if strict_cuda else "cpu",
                cpu_fallback_supported=not strict_cuda,
                resource_profile_device="gpu" if strict_cuda else "cpu",
            )
        raw = os.environ.get("RAPIDOCR_DEVICE", "gpu").strip().lower()
        use_gpu = raw in {"gpu", "cuda", "cuda:0"}
        return cls(
            plugin_mode=False,
            strict_cuda=False,
            configured_device="cuda" if use_gpu else "cpu",
            cpu_fallback_supported=True,
            resource_profile_device="gpu" if use_gpu else "cpu",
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
    engine_factory: RapidOCREngineFactory | None = None
    engine_pool: EnginePool | None = None
    predictor: RapidOCRPredictor | None = None
    gpu_lifecycle: ManagedGpuLifecycle | None = None
    idle_task: asyncio.Task[None] | None = None
    plugin_gpu_facts: dict[str, Any] | None = None
    cuda_runtime: str | None = None
    lifecycle_verified: bool = False
    uv_gpu: UvGpuQualification | None = None
    models_dir: Path | None = None
    installed_assets: frozenset[str] | None = None
    on_demand_assets: OnDemandAssets | None = None
    perf_hud: NvmlPerfHudCollector | None = None

    async def resolve_engine(
        self, model_id: str, variants: dict[str, str] | None
    ) -> catalog.ResolvedEngine:
        if self.on_demand_assets is not None:
            # Verify off the event loop, before the pool can evict or quarantine a builder.
            return await run_blocking_until_complete(
                self.on_demand_assets.resolve, model_id, variants
            )
        return catalog.resolve(
            model_id, variants, installed_assets=self.installed_assets, models_dir=self.models_dir
        )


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
        or runtime.engine_pool is None
        or runtime.predictor is None
    ):
        raise HTTPException(status_code=503, detail="backend not ready")
    return runtime


def _plugin_runtime_versions(cuda_runtime: str | None = None) -> dict[str, str]:
    import onnxruntime

    result = {
        "python": platform.python_version(),
        "onnxruntime": str(onnxruntime.__version__),
        "onnxruntime_device": str(onnxruntime.get_device()),
        "rapidocr": version("rapidocr"),
        "backend": BACKEND_VERSION,
    }
    if cuda_runtime is not None:
        result["cuda"] = cuda_runtime
        if image_cuda := os.environ.get("CUDA_VERSION"):
            result["cuda_image"] = image_cuda
    return result


async def _idle_watcher(runtime: AppRuntime) -> None:
    """整池空闲超时时经同一 lifecycle/pool 所有权边界卸载。"""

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
                logger.info("idle unloaded %d RapidOCR engines", count)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("idle_watcher error: %s", exc)


def _preload_uv_cuda() -> None:
    import ctypes
    import sysconfig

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
    uv_plan = uv and policy.plugin_mode
    if uv_plan:
        policy = replace(policy, cpu_fallback_supported=False)
    elif uv and os.environ.get("YOAO_PLUGIN_ASSET_MANIFEST_SHA256"):
        raise RuntimeError("RapidOCR uv weight plans require a registered plugin instance")
    runtime = AppRuntime(state=AppState.STARTING, device_policy=policy)
    app.state.runtime = runtime

    weights = []
    if policy.plugin_mode:
        data_dir = Path(os.environ.get("YOAO_PLUGIN_DATA_DIR") or "")
        asset_sha = os.environ.get("YOAO_PLUGIN_ASSET_MANIFEST_SHA256") or ""
        if uv_plan:
            if (
                not re.fullmatch(r"[0-9a-f]{64}", asset_sha)
                or not data_dir.is_absolute()
                or os.environ.get("YOAO_PLUGIN_ID") != _PLUGIN_IDENTITY["plugin_id"]
                or POOL_CAP != 3
                or os.environ.get("YOAO_PLUGIN_OCI_ARTIFACT")
                or os.environ.get("YOAO_PLUGIN_IMAGE_ID")
            ):
                raise RuntimeError("Invalid RapidOCR uv weight plan binding")
            runtime.on_demand_assets = OnDemandAssets(data_dir)
            runtime.models_dir = runtime.on_demand_assets.models_dir
        else:
            weights, runtime.installed_assets = verify_assets_inventory(data_dir, asset_sha)
            runtime.models_dir = data_dir / "models"
    else:
        runtime.models_dir = Path(os.environ.get("RAPIDOCR_MODEL_DIR", catalog.MODELS_DIR))
        runtime.installed_assets = catalog.discover_installed_assets(runtime.models_dir)
    keyring_file = (
        os.environ.get("YOAO_PLUGIN_GPU_KEYRING_FILE")
        if policy.plugin_mode
        else None
    )
    raw_keyring = (
        Path(keyring_file).read_text(encoding="utf-8").strip()
        if keyring_file
        else os.environ.get("GPU_LIFECYCLE_VERIFY_KEYS_JSON", "").strip()
    )
    verify_keyring = load_verify_keyring(raw_keyring) if raw_keyring else {}
    if uv_plan and policy.strict_cuda:
        if not verify_keyring:
            raise RuntimeError("CUDA plugin lifecycle keyring is unavailable")
        _preload_uv_cuda()
    if policy.strict_cuda:
        gpu_uuid = os.environ.get("YOAO_PLUGIN_GPU_UUID") or ""
        runtime.plugin_gpu_facts = (
            observed_single_nvidia_gpu(gpu_uuid, query_by_uuid=True)
            if uv_plan
            else observed_single_nvidia_gpu(gpu_uuid)
        )
    runtime.cuda_runtime = observed_cuda_runtime_version() if policy.strict_cuda else None
    if uv_plan and policy.strict_cuda:
        from yoao_plugin_sdk.inference.runtime.uv_qualification import qualify_uv_gpu

        runtime.uv_gpu = await qualify_uv_gpu(
            library_name="libcudart.so.12", gpu_facts=runtime.plugin_gpu_facts
        )
        plugin_options["boot_id"] = runtime.uv_gpu.report["boot_id"]
        runtime.lifecycle_verified = True
    elif policy.plugin_mode:
        runtime.lifecycle_verified = plugin_verified_lifecycle(
            pool_topology={"engines": {"cap": POOL_CAP}},
            runtime_versions=_plugin_runtime_versions(runtime.cuda_runtime),
            gpu_facts=runtime.plugin_gpu_facts or {},
            expected_weights=weights,
            session_counts={"engines": len(COMPONENTS) * POOL_CAP},
        )
    else:
        runtime.lifecycle_verified = MANAGED_LIFECYCLE_VERIFIED
    runtime.engine_factory = RapidOCREngineFactory(
        configured_device=policy.configured_device,
        strict_cuda=policy.strict_cuda,
    )

    def build_cuda(resolved: catalog.ResolvedEngine):
        artifact = runtime.engine_factory.build(resolved)
        error = strict_cuda_engine_error(artifact.engine)
        if error or artifact.cleanup_uncertain:
            raise EngineDeviceError(error or "CUDA cleanup uncertain")
        return artifact

    def build_engine(resolved: catalog.ResolvedEngine):
        if runtime.on_demand_assets is None:
            return runtime.engine_factory.build(resolved)
        with runtime.on_demand_assets.snapshot(resolved) as verified:
            if runtime.uv_gpu is not None:
                key = "|".join(
                    Path(p).name for p in (resolved.det_path, resolved.cls_path, resolved.rec_path)
                )
                runtime.uv_gpu.verify_model(key, lambda: build_cuda(verified))
            return runtime.engine_factory.build(verified)

    runtime.engine_pool = EnginePool(
        POOL_CAP,
        build_engine,
        inspect_engine_providers,
        preflight_engine=(
            catalog.preflight_engine if runtime.installed_assets is not None else None
        ),
        build_timeout=BUILD_TIMEOUT,
        validate_engine=strict_cuda_engine_error if policy.strict_cuda else None,
    )
    runtime.predictor = RapidOCRPredictor(runtime.engine_pool)
    runtime.gpu_lifecycle = ManagedGpuLifecycle(
        runtime.engine_pool,
        verify_keyring=verify_keyring,
        evictable_verified=runtime.lifecycle_verified,
        pool_id="engines",
        **(
            plugin_options
            or {
                "expected_registry_id": _GPU_LIFECYCLE_REGISTRY_ID,
                "expected_gpu_resource_id": os.environ.get("GPU_LIFECYCLE_RESOURCE_ID")
                or None,
            }
        ),
    )
    requested_gpu_uuid = os.environ.get("YOAO_PLUGIN_GPU_UUID")
    # The pinned SDK only supports NVML. Newer collectors can also run nvidia-smi.
    collector_options: dict[str, Any] = {}
    if "allow_nvidia_smi_fallback" in inspect.signature(NvmlPerfHudCollector).parameters:
        collector_options["allow_nvidia_smi_fallback"] = (
            policy.strict_cuda or policy.resource_profile_device == "gpu"
        )
    runtime.perf_hud = NvmlPerfHudCollector(
        gpu_uuid=requested_gpu_uuid if policy.strict_cuda or requested_gpu_uuid else None,
        include_system=True,
        **collector_options,
    )
    runtime.perf_hud.sample_snapshot()
    runtime.state = AppState.READY
    runtime.idle_task = asyncio.create_task(_idle_watcher(runtime))
    logger.info(
        "yoao-rapidocr-plugin ready (lazy): model_dir=%s cap=%d configured_device=%s "
        "idle_unload=%.0fs managed_verified=%s",
        runtime.models_dir,
        POOL_CAP,
        policy.configured_device,
        IDLE_UNLOAD_SECONDS,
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
            except BaseException:
                pass
            runtime.idle_task = None
        if runtime.gpu_lifecycle is not None:
            await runtime.gpu_lifecycle.shutdown()
        if runtime.perf_hud is not None:
            runtime.perf_hud.close()
            runtime.perf_hud = None
        runtime.plugin_gpu_facts = None
        runtime.cuda_runtime = None
        runtime.lifecycle_verified = False
        runtime.state = AppState.STOPPED


app = FastAPI(title="yoao-rapidocr-plugin", version=BACKEND_VERSION, lifespan=lifespan)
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


def _observed_gpu_uuids(
    snap: PerfHudSample, target_uuid: str | None
) -> tuple[str | None, str | None]:
    if hasattr(snap, "observed_device_uuid") or hasattr(snap, "observed_mig_uuid"):
        return (
            getattr(snap, "observed_device_uuid", None),
            getattr(snap, "observed_mig_uuid", None),
        )
    # The pinned SDK echoes the requested UUID if NVML cannot read it.
    if target_uuid is None and snap.gpu_uuid:
        if snap.gpu_uuid.startswith("GPU-"):
            return snap.gpu_uuid, None
        if snap.gpu_uuid.startswith("MIG-"):
            return None, snap.gpu_uuid
    return None, None


@app.get("/health", dependencies=[Depends(_echo_gpu_health_challenge)])
async def health(response: Response) -> dict[str, Any]:
    runtime = _runtime()
    ready = runtime.state is AppState.READY and runtime.engine_pool is not None
    if not ready:
        response.status_code = 503
    if runtime.gpu_lifecycle is not None:
        pool_snapshot, residency = await runtime.gpu_lifecycle.snapshot_and_residency()
        residency_payload = residency.model_dump(mode="json")
    else:
        pool_snapshot = {
            "cap": POOL_CAP,
            "current_size": 0,
            "loaded_keys": [],
            "last_evict": None,
            "provider": None,
        }
        residency_payload = None
    policy = runtime.device_policy if ready else DevicePolicy.resolve()
    snap = (
        runtime.perf_hud.sample_snapshot()
        if runtime.perf_hud is not None
        else PerfHudSample()
    )
    gpu_info: dict[str, Any] = {}
    if policy.configured_device != "cpu" and (not policy.plugin_mode or runtime.plugin_gpu_facts):
        gpu_info = {
            key: value
            for key, value in physical_gpu_identity().items()
            if key in ("physical_device_token", "device_index")
        }
        if runtime.plugin_gpu_facts:
            requested = os.environ.get("YOAO_PLUGIN_GPU_UUID")
            if requested:
                gpu_info.setdefault("physical_device_token", requested)
            gpu_info.update(runtime.plugin_gpu_facts, uuid_source="observed")
        target_uuid = runtime.perf_hud.target_gpu_uuid if runtime.perf_hud else None
        device_uuid, mig_uuid = _observed_gpu_uuids(snap, target_uuid)
        is_slice = (
            "mig_uuid" in gpu_info
            or str(gpu_info.get("physical_device_token") or "").startswith("MIG-")
            or (target_uuid or "").startswith("MIG-")
            or mig_uuid is not None
        )
        expected_uuid = (
            runtime.plugin_gpu_facts.get("device_uuid")
            if runtime.plugin_gpu_facts
            else None
        )
        if expected_uuid is None or expected_uuid in {device_uuid, mig_uuid}:
            if device_uuid and "device_uuid" not in gpu_info:
                gpu_info["device_uuid"] = device_uuid
                gpu_info["uuid_source"] = "observed"
            if mig_uuid and "mig_uuid" not in gpu_info:
                gpu_info["mig_uuid"] = mig_uuid
                gpu_info["uuid_source"] = "observed"
            if snap.gpu_device_name is not None:
                gpu_info["device_name"] = snap.gpu_device_name
            if snap.gpu_util_pct is not None:
                gpu_info["gpu_utilization_percent"] = int(snap.gpu_util_pct)
            if snap.gpu_mem_used_mb is not None:
                gpu_info["memory_used_mb"] = snap.gpu_mem_used_mb
            if snap.gpu_mem_total_mb is not None:
                gpu_info["memory_total_mb"] = snap.gpu_mem_total_mb
            if snap.gpu_mem_free_mb is not None:
                gpu_info["memory_free_mb"] = snap.gpu_mem_free_mb
            if not is_slice and snap.gpu_temp_c is not None:
                gpu_info["gpu_temperature_celsius"] = snap.gpu_temp_c
            if not is_slice and snap.gpu_power_w is not None:
                gpu_info["gpu_power_watts"] = round(snap.gpu_power_w, 1)
    host_info: dict[str, Any] = {}
    for key in ("container_cpu_percent", "container_memory_percent"):
        value = getattr(snap, key, None)
        if value is not None:
            host_info[key] = round(value, 1)
    payload: dict[str, Any] = {
        "ok": ready,
        "status": "ok" if ready else "unavailable",
        "service": "rapidocr-backend",
        "version": BACKEND_VERSION,
        "model_version": MODEL_VERSION,
        "ready": ready,
        "runtime_state": runtime.state.value,
        "loaded": pool_snapshot["current_size"] > 0,
        "idle_unload_seconds": IDLE_UNLOAD_SECONDS,
        "loaded_engines": pool_snapshot["current_size"],
        "pool": _pool_status(pool_snapshot),
        "pool_topology": {"engines": {"cap": pool_snapshot["cap"]}},
        "compute": {
            "configured_device": policy.configured_device,
            "effective_provider": pool_snapshot["provider"],
            "cpu_fallback_supported": policy.cpu_fallback_supported,
        },
        "gpu_info": gpu_info or None,
        "host": host_info or None,
        "residency": residency_payload,
    }
    if policy.strict_cuda:
        payload["ort_session_counts"] = {
            "engines": len(COMPONENTS) * pool_snapshot["cap"]
        }
    return payload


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
        "name": "rapidocr-backend",
        "version": BACKEND_VERSION,
        "model_version": MODEL_VERSION,
        "is_interactive": False,
        "supported_prompts": ["none"],
        "supported_geometric_outputs": ["polygon"],
        "infra": "onnx",
        "warmup_endpoint": True,
        "models": catalog.model_entries(
            device=policy.resource_profile_device,
            installed_assets=runtime.installed_assets,
        ),
    }
    pools = {"engines": {"cap": POOL_CAP}}
    if policy.plugin_mode:
        payload.update(plugin_setup_fields(pools, _plugin_runtime_versions(runtime.cuda_runtime)))
        if policy.strict_cuda and runtime.plugin_gpu_facts is not None:
            payload["runtime_info"].update(
                driver_version=runtime.plugin_gpu_facts["driver_version"],
                total_memory_mb=runtime.plugin_gpu_facts["total_memory_mb"],
                cuda_build=runtime.cuda_runtime,
            )
            payload["runtime_info"]["ort_session_counts"] = {
                "engines": len(COMPONENTS) * POOL_CAP
            }
    elif not _GPU_LIFECYCLE_REGISTRY_ID:
        payload.update(
            direct_plugin_setup_fields(
                **_PLUGIN_IDENTITY,
                pool_topology=pools,
                runtime_versions=_plugin_runtime_versions(),
                device=policy.configured_device,
            )
        )
    lifecycle_verified = (
        runtime.lifecycle_verified
        if runtime.state is AppState.READY
        else (False if policy.plugin_mode else MANAGED_LIFECYCLE_VERIFIED)
    )
    if runtime.uv_gpu is not None:
        payload["uv_gpu_qualification"] = runtime.uv_gpu.report
        payload["uv_model_cycles"] = runtime.uv_gpu.model_cycles
    if lifecycle_verified:
        payload["managed_lifecycle"] = ManagedLifecycleCapabilities().model_dump(
            mode="json"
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
            status_code=422,
            detail=exc.errors(include_url=False),
        ) from exc


async def _request_json(request: Request) -> Any:
    try:
        return await request.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="invalid JSON request body",
        ) from exc


async def _optional_request_json(request: Request) -> dict[str, Any]:
    raw_body = await request.body()
    if not raw_body.strip():
        return {}
    body = await _request_json(request)
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="request body must be an object")
    return body


def _warmup_target(body: dict[str, Any]) -> tuple[str, dict[str, str] | None]:
    context = body.get("context")
    if context is not None and not isinstance(context, dict):
        raise HTTPException(status_code=422, detail="context must be an object")
    source = context if isinstance(context, dict) else body
    model_id = source.get("model_id")
    variants = source.get("model_variants")
    if variants is None:
        variants = body.get("variants")
    if model_id is None:
        try:
            task = (
                normalize_task(body["task"]) if body.get("task") is not None else None
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if task in (None, "ocr"):
            model_id = catalog.E2E_MODEL_ID
        elif task == "detect":
            model_id = catalog.DET_MODEL_ID
        else:
            raise HTTPException(
                status_code=422, detail=f"unsupported warmup task: {task}"
            )
    try:
        normalize_context_task(
            source, model_task="detect" if model_id == catalog.DET_MODEL_ID else "ocr"
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not isinstance(model_id, str):
        raise HTTPException(status_code=422, detail="model_id must be a string")
    if variants is not None:
        if not isinstance(variants, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in variants.items()
        ):
            raise HTTPException(
                status_code=422,
                detail="model variants must be a string-to-string object",
            )
    return model_id, variants


def _extract_params(context: dict[str, Any]) -> dict[str, Any]:
    params = context.get("params")
    out: dict[str, Any] = dict(params) if isinstance(params, dict) else {}
    for key in ("text_score", "box_thresh", "unclip_ratio"):
        if key not in out and key in context:
            out[key] = context[key]
    return out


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
    """在 lifecycle admission 之后预加载一个 composite engine。"""

    runtime = _require_ready_runtime()
    assert runtime.engine_pool is not None
    operation = await _begin_workload(request, AdmissionScope.WARMUP)
    resolved = None
    try:
        model_id, variants = _warmup_target(await _optional_request_json(request))
        try:
            resolved = await runtime.resolve_engine(model_id, variants)
            cache_hit, load_ms, evicted = await runtime.engine_pool.warmup(resolved)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except EngineBuildTimeout as exc:
            _track_operation_future(operation, exc.builder)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (EnginePoolBusyError, EngineDeviceError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RapidOCREngineBuildError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except asyncio.CancelledError:
            if resolved is not None:
                _track_operation_future(
                    operation, runtime.engine_pool.builder_for_now(resolved)
                )
            raise
        return WarmupResponse(
            ok=True,
            model_load_ms=load_ms,
            cache_hit=cache_hit,
            evicted=evicted,
        )
    finally:
        await operation.close()


async def _run_predict(
    req: BatchPredictRequest,
    *,
    operation: WorkloadOperation,
) -> BatchPredictResponse:
    runtime = _require_ready_runtime()
    assert runtime.predictor is not None and runtime.engine_pool is not None

    model_id = req.context.get("model_id", catalog.E2E_MODEL_ID)
    try:
        req.context = normalize_context_task(
            req.context,
            model_task="detect" if model_id == catalog.DET_MODEL_ID else "ocr",
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    variants = req.context.get("model_variants")
    params = _extract_params(req.context)
    if variants is not None and (
        not isinstance(variants, dict)
        or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in variants.items()
        )
    ):
        raise HTTPException(
            status_code=422,
            detail="model_variants must be a string-to-string object",
        )
    try:
        resolved = await runtime.resolve_engine(model_id, variants)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    results: list[PredictionResult] = []
    for task in req.tasks:
        try:
            items, cache_hit, load_ms, inference_ms = await runtime.predictor.predict_one(
                model_id,
                resolved,
                task.file_path,
                params,
            )
            score = max((item.get("score", 0.0) for item in items), default=0.0)
            results.append(
                PredictionResult(
                    task=task.id,
                    result=items,
                    score=score,
                    model_version=f"{MODEL_VERSION}/{model_id}",
                    inference_time_ms=inference_ms,
                    cache_hit=cache_hit,
                    model_load_ms=load_ms,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except EngineBuildTimeout as exc:
            _track_operation_future(operation, exc.builder)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (EnginePoolBusyError, EngineDeviceError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except RapidOCREngineBuildError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except asyncio.CancelledError:
            _track_operation_future(
                operation, runtime.engine_pool.builder_for_now(resolved)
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
    """无 body 保持 legacy wire；generation body 进入受管全池卸载。"""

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
