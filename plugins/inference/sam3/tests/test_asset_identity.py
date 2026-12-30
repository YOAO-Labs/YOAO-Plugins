import json
import shlex
from hashlib import sha256
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from yoao.contracts.inference.plugin import InferenceExtensionManifestV1
from yoao_plugin_sdk.inference.runtime import uv_qualification

import main
from sam3_plugin.catalog import deployment_selections
from sam3_plugin.runtime_config import checkpoint_dir

ROOT = Path(__file__).resolve().parents[1]
SOURCE = InferenceExtensionManifestV1.model_validate_json((ROOT / 'manifest.json').read_bytes())
LOCK_SHA = sha256((ROOT / 'uv.lock').read_bytes()).hexdigest()
IMAGE = 'example/sam3@sha256:' + 'a' * 64


def _target(mode):
    return SOURCE.resolve_runtime_manifest(
        execution_mode=mode, device='cuda', lockfile_sha256=LOCK_SHA, artifact=IMAGE,
    )


def test_container_label_and_source_bind_the_packaged_catalog():
    dockerfile = (ROOT / 'Dockerfile').read_text(encoding='utf-8')
    label, = (
        shlex.split(line)[1].split('=', 1)[1]
        for line in dockerfile.splitlines() if line.startswith('LABEL io.yoao.plugin.manifest=')
    )
    image = InferenceExtensionManifestV1.model_validate_json(label)
    raw = (ROOT / 'sam3_plugin/pretrained-assets.json').read_bytes()
    catalog = json.loads(raw)
    assert (image.plugin_id, image.version) == (catalog['plugin_id'], catalog['plugin_version'])
    assert image.extension.asset_manifest_sha256 == sha256(raw).hexdigest()
    assert _target('container').asset_manifest_sha256 == sha256(raw).hexdigest()


def test_uv_plan_selects_the_same_weights_under_models(tmp_path):
    uv = _target('uv_venv')
    plan = uv.weight_plan.descriptor(uv.plugin_id, uv.version)
    assert uv.asset_manifest_sha256 == plan.asset_manifest_sha256
    assert {
        selection.model_id: (selection.variants, [asset.model_dump() for asset in selection.assets])
        for selection in plan.selections
    } == {
        model: (variants, [dict(asset, path='models/' + Path(asset['path']).name) for asset in assets])
        for model, variants, assets in deployment_selections(tmp_path)
    }


@pytest.fixture(params=['container', 'uv_venv'])
def deployment(request, monkeypatch, tmp_path):
    target = _target(request.param)
    registry = '11111111-1111-4111-8111-111111111111'
    gpu = 'GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee'
    keys = tmp_path / 'keyring.json'
    keys.write_text(json.dumps({'test': 'A' * 43}))
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(main.app.state, 'runtime', None, raising=False)
    for key, value in {
        'YOAO_PLUGIN_ID': target.plugin_id, 'YOAO_PLUGIN_VERSION': target.version,
        'YOAO_PLUGIN_REGISTRY_ID': registry, 'ROUTE_REGISTRY_ID': registry,
        'YOAO_PLUGIN_GPU_UUID': gpu, 'YOAO_PLUGIN_GPU_RESOURCE_ID': 'node/' + gpu,
        'YOAO_PLUGIN_DEVICE': 'cuda:0', 'CUDA_VISIBLE_DEVICES': gpu,
        'YOAO_PLUGIN_DATA_DIR': str(tmp_path), 'YOAO_PLUGIN_GPU_KEYRING_FILE': str(keys),
        'YOAO_PLUGIN_ASSET_MANIFEST_SHA256': target.asset_manifest_sha256,
    }.items():
        monkeypatch.setenv(key, value)
    if request.param == 'uv_venv':
        monkeypatch.setenv('YOAO_PLUGIN_EXECUTION_MODE', 'uv_venv')
        monkeypatch.setenv('YOAO_PLUGIN_LOCKFILE', 'uv.lock')
        monkeypatch.delenv('CUDA_VERSION', raising=False)
    else:
        monkeypatch.delenv('YOAO_PLUGIN_EXECUTION_MODE')
        monkeypatch.setenv('YOAO_PLUGIN_OCI_ARTIFACT', IMAGE)
        monkeypatch.setenv('CUDA_VERSION', '12.8.0')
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
    monkeypatch.setattr(uv_qualification, 'CudaMemoryProbe', _MemoryProbe)
    monkeypatch.setattr(main.torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(main.torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(main.torch.cuda, 'ipc_collect', lambda: None)
    monkeypatch.setattr(main, 'observed_cuda_runtime_version', lambda **kw: '12.8')
    monkeypatch.setattr(main, 'observed_single_nvidia_gpu', lambda uuid, **kw: {
        'device_uuid': uuid, 'driver_version': '570.0', 'total_memory_mb': 8192,
    })


def test_managed_setup_binds_the_selected_target(deployment, gpu, tmp_path):
    with TestClient(main.app) as client:
        setup = client.get('/setup').raise_for_status().json()
        assert setup['plugin_identity'] == {'plugin_id': deployment.plugin_id, 'version': deployment.version}
        versions = setup['runtime_info']['runtime_versions']
        if deployment.execution_mode == 'uv_venv':
            report = setup['uv_gpu_qualification']
            assert report['asset_manifest_sha256'] == deployment.asset_manifest_sha256
            assert report['lockfile_sha256'] == LOCK_SHA
            assert report['boot_id'] == client.get('/health').raise_for_status().json()['residency']['boot_id']
            assert 'managed_lifecycle' in setup and 'cuda_image' not in versions
            assert checkpoint_dir() == str(tmp_path / 'models')
        else:
            assert versions['cuda_image'] == '12.8.0'
            assert 'uv_gpu_qualification' not in setup and 'managed_lifecycle' not in setup
            assert checkpoint_dir() == str(tmp_path / 'checkpoints')


@pytest.mark.asyncio
@pytest.mark.parametrize('deployment', ['uv_venv'], indirect=True)
@pytest.mark.parametrize('pool_name, key, constructor, preflight', [
    ('image_pool', main._POOL_KEY, 'SAM3Predictor', '_preflight_image'),
    ('multiplex_pool', main._MULTIPLEX_KEY, 'SAM3MultiplexVideoTracker', '_preflight_multiplex'),
    ('pvs_pool', main._PVS_KEY, 'SAM3PVSVideoTracker', '_preflight_pvs'),
])
async def test_uv_pool_refuses_a_model_that_retains_cuda_memory(
    deployment, gpu, monkeypatch, pool_name, key, constructor, preflight
):
    monkeypatch.setattr(main, preflight, lambda key: None)
    async with main.lifespan(main.app):
        runtime = main.app.state.runtime
        pool = getattr(runtime, pool_name)

        class LeakingModel:
            device = 'cuda:0'

            def __init__(self, **kwargs):
                runtime.uv_gpu.probe.used += 128 * 1024**2

        monkeypatch.setattr(main, constructor, LeakingModel)
        with pytest.raises(RuntimeError, match='working set was not loaded and released'):
            await pool.warmup(key)
        assert not pool.is_loaded(key)


@pytest.mark.parametrize('deployment', ['uv_venv'], indirect=True)
def test_uv_cannot_reuse_oci_evidence(deployment, gpu, monkeypatch):
    monkeypatch.setenv('YOAO_PLUGIN_OCI_ARTIFACT', IMAGE)
    with pytest.raises(RuntimeError, match='qualification'):
        with TestClient(main.app):
            pytest.fail('accepted a container identity for a uv launch')


@pytest.mark.parametrize('deployment', ['uv_venv'], indirect=True)
def test_uv_plan_requires_a_registered_data_root(deployment, monkeypatch):
    monkeypatch.delenv('YOAO_PLUGIN_DATA_DIR')
    with pytest.raises(RuntimeError, match='absolute data directory'):
        with TestClient(main.app):
            pytest.fail('used the standalone checkpoint directory for a uv plan')

    for key in ('YOAO_PLUGIN_REGISTRY_ID', 'ROUTE_REGISTRY_ID', 'YOAO_PLUGIN_GPU_RESOURCE_ID'):
        monkeypatch.delenv(key)
    with pytest.raises(RuntimeError, match='registered'):
        with TestClient(main.app):
            pytest.fail('started an unregistered uv plan')


@pytest.mark.parametrize('digest', ['other_target', 'b' * 64, ''])
def test_managed_startup_rejects_the_wrong_asset_identity(deployment, monkeypatch, digest):
    if digest == 'other_target':
        mode = 'container' if deployment.execution_mode == 'uv_venv' else 'uv_venv'
        digest = _target(mode).asset_manifest_sha256
    monkeypatch.setenv('YOAO_PLUGIN_ASSET_MANIFEST_SHA256', digest)
    with pytest.raises(RuntimeError, match='asset manifest'):
        with TestClient(main.app):
            pytest.fail('started with a mismatched asset identity')
