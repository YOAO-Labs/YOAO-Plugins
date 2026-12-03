"""Prometheus 指标 + GPU / 容器 PerfHud 采样 (yolo-backend).

指标命名与 sam3-backend / grounded-sam2-backend 对齐, 靠 Prometheus `service`
label 区分 backend 实例, 不靠 metric 名前缀. yolo 无 embedding cache, 该组 metric 不暴露;
新增 model_pool 维度 (因为 yolo 池可同时托管 ~7 series × ~5 size × 4 task 任意子集).

暴露的 metric:
    inference_latency_seconds{task,series,size}  Histogram
    model_pool_size                              Gauge (当前驻留 model 数)
    model_pool_loads_total{task,series,size}     Counter (lazy load 触发次数)
    model_pool_evicts_total                      Counter (LRU 淘汰次数)
    model_pool_idle_unloads_total                Counter (空闲卸载次数)
    gpu_utilization_percent / temperature / power / memory_used / memory_total  Gauge
    container_cpu_percent / container_memory_percent  Gauge

`/metrics` 端点在 main.py 注册.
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


INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds",
    "/predict 端到端耗时 (秒) — yolo",
    labelnames=("task", "series", "size"),
    buckets=(0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

MODEL_POOL_SIZE = Gauge("model_pool_size", "yolo model_pool 当前驻留 model 数")
MODEL_POOL_LOADS = Counter(
    "model_pool_loads_total",
    "yolo model_pool lazy load 触发次数",
    labelnames=("task", "series", "size"),
)
MODEL_POOL_EVICTS = Counter("model_pool_evicts_total", "yolo model_pool LRU 淘汰次数")
MODEL_POOL_IDLE_UNLOADS = Counter(
    "model_pool_idle_unloads_total", "yolo model_pool 空闲卸载次数"
)


_PERFHUD_GAUGES = {
    "gpu_utilization_percent": "GPU SM 利用率 (%) — yolo-backend",
    "gpu_temperature_celsius": "GPU 温度 (°C) — yolo-backend",
    "gpu_power_watts": "GPU 实时功耗 (W) — yolo-backend",
    "gpu_memory_used_mb": "GPU 已用显存 (MB)",
    "gpu_memory_total_mb": "GPU 总显存 (MB)",
    "container_cpu_percent": "容器 CPU 利用率 (%) — yolo-backend",
    "container_memory_percent": "容器内存利用率 (%) — yolo-backend",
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
    task: str, series: str, size: str, duration_seconds: float
) -> None:
    INFERENCE_LATENCY.labels(task=task, series=series, size=size).observe(
        duration_seconds
    )


def record_pool_load(task: str, series: str, size: str) -> None:
    MODEL_POOL_LOADS.labels(task=task, series=series, size=size).inc()


def record_pool_evict() -> None:
    MODEL_POOL_EVICTS.inc()


def record_pool_idle_unload() -> None:
    MODEL_POOL_IDLE_UNLOADS.inc()


def update_pool_size(size: int) -> None:
    MODEL_POOL_SIZE.set(size)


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
