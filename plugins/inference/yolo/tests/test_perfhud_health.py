import asyncio
import sys
from types import SimpleNamespace

import pytest
from fastapi import Response
from prometheus_client import REGISTRY

import main
import observability


@pytest.mark.parametrize(
    ("requested", "sample_uuid", "observed"),
    [
        (None, "GPU-measured", {"device_uuid": "GPU-measured"}),
        (None, "MIG-measured", {"mig_uuid": "MIG-measured"}),
        ("GPU-configured", "GPU-configured", {}),
        (None, None, {}),
    ],
)
def test_health_separates_legacy_uuid_reads_from_selectors(
    monkeypatch, requested, sample_uuid, observed
):
    sample = SimpleNamespace(
        gpu_uuid=sample_uuid, gpu_device_name="Card", gpu_util_pct=0,
        gpu_temp_c=53, gpu_power_w=42.5, gpu_mem_used_mb=32, gpu_mem_total_mb=128,
        cpu_percent=91, ram_percent=82,
    )
    monkeypatch.setenv("GPU_PHYSICAL_DEVICE_TOKEN", "GPU-configured")
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(observability, "_collector", SimpleNamespace(
        target_gpu_uuid=requested, sample_snapshot=lambda: sample,
    ))

    payload = asyncio.run(main.health(Response()))
    gpu = payload["gpu_info"]
    assert gpu["physical_device_token"] == "GPU-configured"
    assert {key: gpu[key] for key in ("device_uuid", "mig_uuid") if key in gpu} == observed
    assert gpu.get("uuid_source") == ("observed" if observed else None)
    assert gpu["gpu_temperature_celsius"] == (None if "mig_uuid" in observed else 53)
    assert gpu["gpu_power_watts"] == (None if "mig_uuid" in observed else 42.5)
    assert gpu["gpu_utilization_percent"] == 0
    assert gpu["memory_free_mb"] == 96
    assert payload["host"] == {"container_cpu_percent": None, "container_memory_percent": None}
    assert REGISTRY.get_sample_value("container_cpu_percent") is None
    assert REGISTRY.get_sample_value("container_memory_percent") is None


def test_mig_selector_reads_slice_memory_without_certifying_a_failed_uuid_read(monkeypatch):
    monkeypatch.delenv("YOAO_PLUGIN_GPU_UUID", raising=False)
    monkeypatch.delenv("AAP_PLUGIN_GPU_UUID", raising=False)
    monkeypatch.setenv("GPU_PHYSICAL_DEVICE_TOKEN", "MIG-selected")
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: False)
    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
        nvmlDeviceGetHandleByIndex=lambda _index: "GPU-parent",
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(
            used=32 << 20, free=96 << 20,
            total=(128 if handle == "MIG-selected" else 1024) << 20,
        ),
        nvmlDeviceGetTemperature=lambda *_args: 71,
        nvmlDeviceGetPowerUsage=lambda _handle: 123400,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    observability.init_perfhud_collectors()
    try:
        gpu = asyncio.run(main.health(Response()))["gpu_info"]
        assert gpu["physical_device_token"] == "MIG-selected"
        assert gpu["memory_total_mb"] == 128
        assert gpu["gpu_temperature_celsius"] is None
        assert gpu["gpu_power_watts"] is None
        assert "uuid_source" not in gpu
        assert "mig_uuid" not in gpu
    finally:
        observability.shutdown_perfhud_collectors()
