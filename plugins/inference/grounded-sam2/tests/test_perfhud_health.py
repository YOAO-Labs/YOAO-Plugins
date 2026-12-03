import asyncio
from types import SimpleNamespace

from fastapi import Response

import main
import observability


def test_health_prefers_hardware_to_config_and_keeps_managed_facts(monkeypatch):
    monkeypatch.setenv("GPU_PHYSICAL_DEVICE_TOKEN", "GPU-selected")
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: False)
    runtime = main.AppRuntime(
        state=main.AppState.STARTING,
        device_policy=main.DevicePolicy(configured_device="cuda:0", strict_cuda=True),
        plugin_mode=True,
        plugin_gpu_facts={"device_uuid": "GPU-hardware", "driver_version": "600", "total_memory_mb": 512},
    )
    monkeypatch.setattr(main.app.state, "runtime", runtime, raising=False)
    sample = SimpleNamespace(
        observed_device_uuid=None, observed_mig_uuid=None, gpu_uuid="GPU-requested",
        gpu_device_name=None, gpu_util_pct=None, gpu_temp_c=None, gpu_power_w=None,
        gpu_mem_used_mb=None, gpu_mem_total_mb=None, cpu_percent=88, ram_percent=34,
        container_cpu_percent=1.5, container_memory_percent=None,
    )
    monkeypatch.setattr(observability, "_collector", SimpleNamespace(
        target_gpu_uuid=None, sample_snapshot=lambda: sample,
    ))

    payload = asyncio.run(main.health(Response()))
    gpu = payload["gpu_info"]
    assert gpu["physical_device_token"] == "GPU-selected"
    assert gpu["device_uuid"] == "GPU-hardware"
    assert gpu["uuid_source"] == "observed"
    assert gpu["driver_version"] == "600"
    assert gpu["total_memory_mb"] == 512
    assert payload["host"] == {"container_cpu_percent": 1.5, "container_memory_percent": None}
    assert payload["ready"] is False

    runtime.plugin_gpu_facts = None
    sample.observed_mig_uuid = "MIG-only"
    gpu = asyncio.run(main.health(Response()))["gpu_info"]
    assert gpu["mig_uuid"] == "MIG-only"
    assert gpu["uuid_source"] == "observed"
    assert "device_uuid" not in gpu
