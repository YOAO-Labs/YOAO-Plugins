import asyncio
from types import SimpleNamespace

from fastapi import Response
from prometheus_client import REGISTRY

import main
import observability


def test_health_keeps_slice_identity_without_parent_thermals(monkeypatch):
    for name in (
        "YOAO_GPU_PHYSICAL_DEVICE_TOKEN", "AAP_GPU_PHYSICAL_DEVICE_TOKEN",
        "GPU_PHYSICAL_DEVICE_TOKEN", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: False)
    sample = SimpleNamespace(
        observed_device_uuid="GPU-parent", observed_mig_uuid=None, gpu_uuid="GPU-parent",
        gpu_device_name="Card", gpu_util_pct=32, gpu_temp_c=71, gpu_power_w=123.4,
        gpu_mem_used_mb=256, gpu_mem_total_mb=1024, cpu_percent=90, ram_percent=80,
        container_cpu_percent=0.0, container_memory_percent=35.4,
    )
    monkeypatch.setattr(observability, "_collector", SimpleNamespace(
        target_gpu_uuid=None, sample_snapshot=lambda: sample,
    ))

    card = asyncio.run(main.health(Response()))
    assert card["gpu_info"]["device_uuid"] == "GPU-parent"
    assert card["gpu_info"]["gpu_temperature_celsius"] == 71
    assert card["gpu_info"]["gpu_power_watts"] == 123.4
    assert "physical_device_token" not in card["gpu_info"]
    assert card["host"] == {"container_cpu_percent": 0.0, "container_memory_percent": 35.4}
    assert REGISTRY.get_sample_value("container_cpu_percent") == 0.0

    sample.observed_mig_uuid = "MIG-slice"
    sample.container_cpu_percent = None
    payload = asyncio.run(main.health(Response()))
    gpu = payload["gpu_info"]
    assert gpu["device_uuid"] == "GPU-parent"
    assert gpu["mig_uuid"] == "MIG-slice"
    assert gpu["uuid_source"] == "observed"
    assert gpu["gpu_temperature_celsius"] is None
    assert gpu["gpu_power_watts"] is None
    assert gpu["gpu_utilization_percent"] == 32
    assert gpu["memory_used_mb"] == 256
    assert payload["host"] == {"container_cpu_percent": None, "container_memory_percent": 35.4}
    assert REGISTRY.get_sample_value("gpu_temperature_celsius") is None
    assert REGISTRY.get_sample_value("gpu_power_watts") is None
    assert REGISTRY.get_sample_value("container_cpu_percent") is None
