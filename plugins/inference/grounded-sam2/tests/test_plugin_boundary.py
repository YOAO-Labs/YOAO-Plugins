import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from yoao.contracts.inference.plugin import InferenceExtensionManifestV1
from yoao.contracts.inference.plugin_assets import PluginSelectionKey
from yoao_plugin_sdk.inference.runtime import uv_qualification

import main
from grounded_sam2_plugin.catalog import deployment_selections

ROOT = Path(__file__).resolve().parents[1]
SOURCE = InferenceExtensionManifestV1.model_validate_json((ROOT / "manifest.json").read_bytes())
LOCK_SHA = hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest()
IMAGE = "example/grounded-sam2@sha256:" + "a" * 64


def _target(mode):
    return SOURCE.resolve_runtime_manifest(
        execution_mode=mode, device="cuda", lockfile_sha256=LOCK_SHA, artifact=IMAGE,
    )


def test_uv_plan_covers_every_image_and_tracker_variant(tmp_path):
    plan = _target("uv_venv").weight_plan
    for model, variants, assets in deployment_selections(tmp_path):
        key = PluginSelectionKey(model_id=model, variants=variants)
        assert {weight.path: (weight.sha256, weight.size_bytes) for weight in plan.selected_weights([key])} == {
            asset["path"].replace("checkpoints/", "models/"): (asset["sha256"], asset["size_bytes"])
            for asset in assets
        }


@pytest.mark.parametrize("mode", ["container", "uv_venv"])
def test_cpu_plugin_http_and_terminal_retirement(tmp_path, mode):
    token = "plugin-token-" + "x" * 48
    token_file = tmp_path / "token"
    token_file.write_text(token, encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    registry = "12345678-1234-4234-8234-123456789abc"
    isolated = {
        "GPU_PHYSICAL_DEVICE_TOKEN",
    }
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("YOAO_PLUGIN_", "GPU_LIFECYCLE_")) and key not in isolated
    }
    target = _target(mode)
    env.update(
        YOAO_PLUGIN_TOKEN_FILE=str(token_file), YOAO_PLUGIN_DATA_DIR=str(data),
        YOAO_PLUGIN_DEVICE="cpu", YOAO_PLUGIN_ID=target.plugin_id,
        YOAO_PLUGIN_VERSION=target.version, YOAO_PLUGIN_REGISTRY_ID=registry,
        ROUTE_REGISTRY_ID=registry, CUDA_VISIBLE_DEVICES="-1", NVIDIA_VISIBLE_DEVICES="none",
        PREFETCH_SAM_VARIANTS="large", PREFETCH_DINO_VARIANTS="B",
    )
    if mode == "uv_venv":
        env["YOAO_PLUGIN_EXECUTION_MODE"] = mode
        env["YOAO_PLUGIN_ASSET_MANIFEST_SHA256"] = target.asset_manifest_sha256
        for weight in target.weight_plan.weights:
            path = data / weight.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    code = textwrap.dedent('''
        import asyncio, os
        import main, predictor, video_predictor
        from fastapi.testclient import TestClient
        from pathlib import Path

        uv = os.environ.get('YOAO_PLUGIN_EXECUTION_MODE') == 'uv_venv'
        root = Path(os.environ['YOAO_PLUGIN_DATA_DIR']) / ('models' if uv else 'checkpoints')
        assert Path(predictor.CHECKPOINT_DIR) == root
        assert video_predictor.CHECKPOINT_DIR == predictor.CHECKPOINT_DIR
        if uv:
            assert Path(predictor.BERT_DIR) == root / 'bert-base-uncased'
            for sam in predictor.SAM2_CONFIGS:
                main._preflight_video_model(sam)
                for dino in predictor.DINO_CONFIGS:
                    main._preflight_image_model(sam, dino)
        main.init_perfhud_collectors = lambda: None
        main.shutdown_perfhud_collectors = lambda: None
        main.torch.cuda.is_available = lambda: False
        main.sample_perfhud = lambda _facts: {'gpu_identity': {}, 'container_cpu_percent': 0, 'container_memory_percent': 0}
        attempted = []
        async def forbidden(*args, **kwargs):
            attempted.append(args)
            raise AssertionError('startup attempted asset download')
        asyncio.create_subprocess_exec = forbidden
        token = Path(os.environ['YOAO_PLUGIN_TOKEN_FILE']).read_text()
        auth = {'Authorization': 'Bearer ' + token}
        with TestClient(main.app) as client:
            health = client.get('/health')
            assert health.status_code == 200, health.text
            assert health.json()['compute']['configured_device'] == 'cpu'
            assert client.get('/setup').status_code == 403
            setup = client.get('/setup', headers=auth)
            assert setup.status_code == 200, setup.text
            assert setup.json()['plugin_identity']['plugin_id'] == 'grounded-sam2'
            assert setup.json()['pool_topology'] == {'image': {'cap': 1}, 'video': {'cap': 1}}
            body = {'registry_id': os.environ['YOAO_PLUGIN_REGISTRY_ID'], 'boot_id': health.json()['residency']['boot_id'], 'operation_id': 'retire-1'}
            response = client.post('/lifecycle/terminal-drain', json=body, headers=auth)
            assert response.status_code == 200, response.text
            assert response.json()['pool_ids'] == ['image', 'video']
            assert not attempted
    ''')
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(params=["uv_venv", "container"])
def deployment(request, monkeypatch, tmp_path):
    target = _target(request.param)
    registry = "11111111-1111-4111-8111-111111111111"
    gpu = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    keys = tmp_path / "keys.json"
    keys.write_text(json.dumps({"test": "A" * 43}))
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(main.app.state, "runtime", None, raising=False)
    for key, value in {
        "YOAO_PLUGIN_ID": target.plugin_id, "YOAO_PLUGIN_VERSION": target.version,
        "YOAO_PLUGIN_REGISTRY_ID": registry, "ROUTE_REGISTRY_ID": registry,
        "YOAO_PLUGIN_DEVICE": "cuda:0", "CUDA_VISIBLE_DEVICES": gpu,
        "YOAO_PLUGIN_GPU_UUID": gpu, "YOAO_PLUGIN_GPU_RESOURCE_ID": "node/" + gpu,
        "YOAO_PLUGIN_GPU_KEYRING_FILE": str(keys), "YOAO_PLUGIN_DATA_DIR": str(tmp_path),
        "YOAO_PLUGIN_ASSET_MANIFEST_SHA256": target.asset_manifest_sha256,
        "YOAO_PLUGIN_EXECUTION_MODE": request.param,
    }.items():
        monkeypatch.setenv(key, value)
    if request.param == "uv_venv":
        monkeypatch.setenv("YOAO_PLUGIN_LOCKFILE", "uv.lock")
        monkeypatch.delenv("CUDA_VERSION", raising=False)
    else:
        monkeypatch.setenv("YOAO_PLUGIN_OCI_ARTIFACT", IMAGE)
        monkeypatch.setenv("CUDA_VERSION", "12.1.0")
    return target


class _MemoryProbe:
    def __init__(self, uuid, library):
        self.used = 0

    def probe_working_set(self):
        self.used = 32 * 1024**2
        return self

    def close(self):
        self.used = 0

    def used_bytes(self):
        return self.used


@pytest.fixture
def gpu(monkeypatch):
    monkeypatch.setattr(uv_qualification, "CudaMemoryProbe", _MemoryProbe)
    monkeypatch.setattr(main.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(main.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(main, "observed_cuda_runtime_version", lambda **kw: "12.1")
    monkeypatch.setattr(main, "observed_single_nvidia_gpu", lambda uuid, **kw: {
        "device_uuid": uuid, "driver_version": "570.0", "total_memory_mb": 8192,
    })


def test_setup_binds_qualification_to_the_running_target(deployment, gpu):
    with TestClient(main.app) as client:
        setup = client.get("/setup").raise_for_status().json()
        versions = setup["runtime_info"]["runtime_versions"]
        assert versions["cuda"] == "12.1"
        if deployment.execution_mode == "uv_venv":
            report = setup["uv_gpu_qualification"]
            assert report["asset_manifest_sha256"] == deployment.asset_manifest_sha256
            assert report["lockfile_sha256"] == LOCK_SHA
            assert report["boot_id"] == client.get("/health").raise_for_status().json()["residency"]["boot_id"]
            assert "managed_lifecycle" in setup and "cuda_image" not in versions
            for model in setup["models"]:
                key = PluginSelectionKey(model_id=model["id"], variants=model["default_variants"])
                assert deployment.weight_plan.selected_weights([key])
        else:
            assert versions["cuda_image"] == "12.1.0"
            assert "uv_gpu_qualification" not in setup and "managed_lifecycle" not in setup


@pytest.mark.asyncio
@pytest.mark.parametrize("deployment", ["uv_venv"], indirect=True)
@pytest.mark.parametrize("pool_name, variants, constructor, preflight", [
    ("pool", ("tiny", "T"), "GroundedSAM2Predictor", "_preflight_image_model"),
    ("video_pool", ("tiny",), "SAM2VideoTracker", "_preflight_video_model"),
])
async def test_uv_pool_refuses_a_model_that_retains_cuda_memory(
    deployment, gpu, monkeypatch, pool_name, variants, constructor, preflight
):
    monkeypatch.setattr(main, preflight, lambda *args: None)
    async with main.lifespan(main.app):
        runtime = main.app.state.runtime
        pool = getattr(runtime, pool_name)

        class LeakingModel:
            device = "cuda:0"

            def __init__(self, **kwargs):
                runtime.uv_gpu.probe.used += 128 * 1024**2

        monkeypatch.setattr(main, constructor, LeakingModel)
        with pytest.raises(RuntimeError, match="working set was not loaded and released"):
            await pool.warmup(*variants)
        assert not await pool.is_loaded(*variants)


@pytest.mark.parametrize("deployment", ["uv_venv"], indirect=True)
def test_uv_qualification_is_not_reused_after_restart(deployment, gpu):
    with TestClient(main.app) as client:
        previous = client.get("/setup").raise_for_status().json()["uv_gpu_qualification"]
    with TestClient(main.app) as client:
        current = client.get("/setup").raise_for_status().json()["uv_gpu_qualification"]
        assert current["boot_id"] != previous["boot_id"]
        assert current["boot_id"] == client.get("/health").raise_for_status().json()["residency"]["boot_id"]


def test_rejects_other_target_asset_digest(deployment, gpu, monkeypatch):
    other = "uv_venv" if deployment.execution_mode == "container" else "container"
    monkeypatch.setenv("YOAO_PLUGIN_ASSET_MANIFEST_SHA256", _target(other).asset_manifest_sha256)
    with pytest.raises(RuntimeError, match="asset manifest"):
        with TestClient(main.app):
            pytest.fail("started with another target's asset digest")


@pytest.mark.parametrize("deployment", ["uv_venv"], indirect=True)
@pytest.mark.parametrize("missing", ["YOAO_PLUGIN_ASSET_MANIFEST_SHA256", "YOAO_PLUGIN_DATA_DIR"])
def test_uv_cannot_fall_back_to_standalone_assets(deployment, gpu, monkeypatch, missing):
    monkeypatch.delenv(missing)
    with pytest.raises(RuntimeError, match="asset manifest|absolute data directory"):
        with TestClient(main.app):
            pytest.fail("started without a bound uv weight plan")


@pytest.mark.parametrize("deployment", ["uv_venv"], indirect=True)
def test_uv_plan_requires_registration(deployment, monkeypatch):
    for name in ("YOAO_PLUGIN_REGISTRY_ID", "ROUTE_REGISTRY_ID", "YOAO_PLUGIN_GPU_RESOURCE_ID"):
        monkeypatch.delenv(name)
    with pytest.raises(RuntimeError, match="registered"):
        with TestClient(main.app):
            pytest.fail("started a uv weight plan as a standalone service")


@pytest.mark.parametrize("deployment", ["uv_venv"], indirect=True)
def test_uv_rejects_oci_qualification(deployment, gpu, monkeypatch):
    monkeypatch.setenv("YOAO_PLUGIN_OCI_ARTIFACT", IMAGE)
    with pytest.raises(RuntimeError, match="qualification"):
        with TestClient(main.app):
            pytest.fail("accepted OCI evidence on uv")


@pytest.mark.parametrize("deployment", ["container"], indirect=True)
def test_container_still_requires_cuda_image_version(deployment, gpu, monkeypatch):
    monkeypatch.delenv("CUDA_VERSION")
    with pytest.raises(RuntimeError, match="CUDA image version"):
        with TestClient(main.app):
            pytest.fail("ignored missing container runtime version")
