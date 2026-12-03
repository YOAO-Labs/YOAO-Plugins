"""Prometheus 指标定义.

镜像 grounded-sam2-backend/observability.py. 指标名与 grounded-sam2 逐字同名 (无
`sam3_` 前缀), 靠 Prometheus `service` label 区分两个 backend 实例, 不靠名字前缀.

暴露的 metric:
    embedding_cache_hits_total{prompt_type}      Counter
    embedding_cache_misses_total{prompt_type}    Counter
    embedding_cache_size                         Gauge
    inference_latency_seconds{prompt_type,cache} Histogram
    gpu_utilization_percent                      Gauge
    gpu_temperature_celsius                      Gauge
    gpu_power_watts                              Gauge
    gpu_memory_used_mb                           Gauge
    gpu_memory_total_mb                          Gauge
    container_cpu_percent                        Gauge
    container_memory_percent                     Gauge

`/metrics` 端点在 main.py 注册, 用 prometheus_client.generate_latest().
"""

from __future__ import annotations

import logging
import os
from typing import Any

from prometheus_client import REGISTRY, Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily
from yoao_plugin_sdk.inference.runtime import (
    NvmlPerfHudCollector,
    PerfHudSample,
    physical_gpu_identity,
)

logger = logging.getLogger(__name__)


EMBEDDING_CACHE_HITS = Counter(
    "embedding_cache_hits_total",
    "SAM 3 image embedding 缓存命中次数",
    labelnames=("prompt_type",),
)

EMBEDDING_CACHE_MISSES = Counter(
    "embedding_cache_misses_total",
    "SAM 3 image embedding 缓存未命中次数",
    labelnames=("prompt_type",),
)

EMBEDDING_CACHE_SIZE = Gauge(
    "embedding_cache_size",
    "SAM 3 image embedding 缓存当前条目数",
)

INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds",
    "/predict 端到端耗时 (秒) — SAM 3",
    labelnames=("prompt_type", "cache"),
    buckets=(0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

MASK_AI_BACKEND_INFERENCE_TOTAL = Counter(
    "mask_ai_backend_inference_total",
    "Mask-capable video inference operations",
    labelnames=(
        "model_role",
        "operation",
        "fallback_reason",
        "candidate_count",
        "outcome",
    ),
)

MASK_AI_BACKEND_INFERENCE_SECONDS = Histogram(
    "mask_ai_backend_inference_seconds",
    "Mask-capable video inference duration in seconds",
    labelnames=("model_role", "operation", "outcome"),
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
)


_PERFHUD_GAUGES = {
    "gpu_utilization_percent": "GPU SM 利用率 (%) — sam3-backend",
    "gpu_temperature_celsius": "GPU 温度 (°C) — sam3-backend",
    "gpu_power_watts": "GPU 实时功耗 (W) — sam3-backend",
    "gpu_memory_used_mb": "GPU 已用显存 (MB)",
    "gpu_memory_total_mb": "GPU 总显存 (MB)",
    "container_cpu_percent": "容器 CPU 利用率 (%) — sam3-backend",
    "container_memory_percent": "容器内存利用率 (%) — sam3-backend",
}


class _PerfHudGauges:
    def __init__(self) -> None:
        self.latest: dict[str, Any] = {}

    def collect(self):
        latest = self.latest
        for name, description in _PERFHUD_GAUGES.items():
            yield GaugeMetricFamily(name, description, value=latest.get(name))


_perfhud_gauges = _PerfHudGauges()
REGISTRY.register(_perfhud_gauges)


def record_inference(
    prompt_type: str, cache_status: str, duration_seconds: float
) -> None:
    INFERENCE_LATENCY.labels(prompt_type=prompt_type, cache=cache_status).observe(
        duration_seconds
    )


def record_mask_ai_backend_inference(
    *,
    model_role: str,
    operation: str,
    fallback_reason: str | None,
    candidate_count: int,
    outcome: str,
    duration_seconds: float,
) -> None:
    count_bucket = (
        "0"
        if candidate_count <= 0
        else "1"
        if candidate_count == 1
        else "2_3"
        if candidate_count <= 3
        else "4_10"
        if candidate_count <= 10
        else "11_plus"
    )
    normalized_fallback = (
        "mask_prompt_unsupported"
        if fallback_reason == "mask_prompt_unsupported"
        else "none"
    )
    normalized_outcome = outcome if outcome in {"success", "error"} else "error"
    normalized_operation = (
        operation if operation in {"tracking", "correction"} else "tracking"
    )
    try:
        MASK_AI_BACKEND_INFERENCE_TOTAL.labels(
            model_role=model_role,
            operation=normalized_operation,
            fallback_reason=normalized_fallback,
            candidate_count=count_bucket,
            outcome=normalized_outcome,
        ).inc()
        MASK_AI_BACKEND_INFERENCE_SECONDS.labels(
            model_role=model_role,
            operation=normalized_operation,
            outcome=normalized_outcome,
        ).observe(max(0.0, duration_seconds))
    except Exception:  # noqa: BLE001 - metrics must never break inference
        return


def record_cache(prompt_type: str, hit: bool) -> None:
    if hit:
        EMBEDDING_CACHE_HITS.labels(prompt_type=prompt_type).inc()
    else:
        EMBEDDING_CACHE_MISSES.labels(prompt_type=prompt_type).inc()


def update_cache_size(size: int) -> None:
    EMBEDDING_CACHE_SIZE.set(size)


_collector: NvmlPerfHudCollector | None = None


def init_perfhud_collectors() -> None:
    """lifespan startup 调用一次. 失败不阻塞 (无 GPU 环境降级)."""
    global _collector
    shutdown_perfhud_collectors()
    token = physical_gpu_identity().get("physical_device_token")
    mig_target = None
    if isinstance(token, str) and token.startswith("MIG-"):
        mig_target = os.getenv("YOAO_PLUGIN_GPU_UUID") or os.getenv("AAP_PLUGIN_GPU_UUID") or token
    _collector = NvmlPerfHudCollector(gpu_uuid=mig_target, include_system=True)
    _collector.sample_snapshot()


def shutdown_perfhud_collectors() -> None:
    global _collector
    if _collector is not None:
        _collector.close()
        _collector = None
    _perfhud_gauges.latest = {}


def _gpu_identity(
    snap: PerfHudSample, target_uuid: str | None, gpu_facts: dict[str, Any] | None,
) -> dict[str, Any]:
    identity: dict[str, Any] = {
        key: value for key, value in physical_gpu_identity().items()
        if key in ("physical_device_token", "device_index")
    }
    if target_uuid is not None:
        identity.setdefault("physical_device_token", target_uuid)

    # The old SDK echoes a requested UUID on read failure, but never an unrequested one.
    legacy_uuid = (
        snap.gpu_uuid
        if target_uuid is None
        and not hasattr(snap, "observed_device_uuid")
        and not hasattr(snap, "observed_mig_uuid")
        else None
    )
    device_uuid = getattr(snap, "observed_device_uuid", legacy_uuid)
    mig_uuid = getattr(snap, "observed_mig_uuid", legacy_uuid)
    if device_uuid and device_uuid.startswith("GPU-"):
        identity["device_uuid"] = device_uuid
    if mig_uuid and mig_uuid.startswith("MIG-"):
        identity["mig_uuid"] = mig_uuid
    if gpu_facts and (
        "device_uuid" not in identity or identity["device_uuid"] == gpu_facts["device_uuid"]
    ):
        identity.update(gpu_facts)
    if "device_uuid" in identity or "mig_uuid" in identity:
        identity["uuid_source"] = "observed"
    return identity


def _one_decimal(value: float | None) -> float | None:
    return round(value, 1) if value is not None else None


def sample_perfhud(gpu_facts: dict[str, Any] | None = None) -> dict[str, Any]:
    collector = _collector
    snap = collector.sample_snapshot() if collector is not None else PerfHudSample()
    target_uuid = collector.target_gpu_uuid if collector is not None else None
    identity = _gpu_identity(snap, target_uuid, gpu_facts)
    is_slice = (
        "mig_uuid" in identity or (target_uuid or "").startswith("MIG-")
        or identity.get("physical_device_token", "").startswith("MIG-")
    )
    out = {
        "gpu_identity": identity,
        "gpu_device_name": snap.gpu_device_name,
        "gpu_utilization_percent": int(snap.gpu_util_pct) if snap.gpu_util_pct is not None else None,
        "gpu_temperature_celsius": None if is_slice else snap.gpu_temp_c,
        "gpu_power_watts": None if is_slice else _one_decimal(snap.gpu_power_w),
        "gpu_memory_used_mb": snap.gpu_mem_used_mb,
        "gpu_memory_total_mb": snap.gpu_mem_total_mb,
        "container_cpu_percent": _one_decimal(getattr(snap, "container_cpu_percent", None)),
        "container_memory_percent": _one_decimal(getattr(snap, "container_memory_percent", None)),
    }
    _perfhud_gauges.latest = out
    return out
