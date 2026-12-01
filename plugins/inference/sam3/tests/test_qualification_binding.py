import pytest

from scripts.validate_managed_lifecycle import _native_binding
from sam3_plugin.catalog import catalog_sha256


@pytest.fixture
def native_env(monkeypatch, tmp_path):
    registry = '11111111-1111-4111-8111-111111111111'
    gpu = 'GPU-00000000-0000-0000-0000-000000000000'
    image = 'sha256:' + 'a' * 64
    values = {
        'VALIDATION_REGISTRY_ID': registry, 'YOAO_PLUGIN_REGISTRY_ID': registry,
        'ROUTE_REGISTRY_ID': registry, 'VALIDATION_GPU_RESOURCE_ID': 'node/' + gpu,
        'YOAO_PLUGIN_GPU_RESOURCE_ID': 'node/' + gpu, 'YOAO_PLUGIN_GPU_UUID': gpu,
        'VALIDATION_GPU_UUID': gpu, 'VALIDATION_IMAGE_ID': image, 'YOAO_PLUGIN_IMAGE_ID': image,
        'YOAO_PLUGIN_ID': 'sam3', 'YOAO_PLUGIN_VERSION': '0.10.0', 'YOAO_PLUGIN_DEVICE': 'cuda:0',
        'YOAO_PLUGIN_OCI_ARTIFACT': 'example/sam3@' + image,
        'YOAO_PLUGIN_ASSET_MANIFEST_SHA256': catalog_sha256(),
        'YOAO_PLUGIN_TOKEN_FILE': str(tmp_path / 'token'), 'YOAO_PLUGIN_DATA_DIR': str(tmp_path),
        'CUDA_VERSION': '12.8.0',
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv('YOAO_PLUGIN_QUALIFICATION_FILE', raising=False)
    monkeypatch.delenv('YOAO_PLUGIN_QUALIFICATION_SHA256', raising=False)
    return values


def test_native_binding_uses_matching_installation_identity(native_env):
    registry, resource, plugin, version = _native_binding()
    assert (registry, resource, plugin, version) == (
        native_env['YOAO_PLUGIN_REGISTRY_ID'], native_env['YOAO_PLUGIN_GPU_RESOURCE_ID'], 'sam3', '0.10.0'
    )


@pytest.mark.parametrize('field', [
    'YOAO_PLUGIN_REGISTRY_ID', 'ROUTE_REGISTRY_ID', 'YOAO_PLUGIN_GPU_RESOURCE_ID',
    'YOAO_PLUGIN_GPU_UUID', 'YOAO_PLUGIN_IMAGE_ID', 'YOAO_PLUGIN_DEVICE',
])
def test_native_binding_rejects_identity_drift(native_env, monkeypatch, field):
    monkeypatch.setenv(field, 'different')
    with pytest.raises(RuntimeError, match='identities differ'):
        _native_binding()


def test_native_binding_rejects_reusing_qualification(native_env, monkeypatch):
    monkeypatch.setenv('YOAO_PLUGIN_QUALIFICATION_FILE', '/tmp/old-report')
    with pytest.raises(RuntimeError, match='cannot reuse'):
        _native_binding()


def test_native_binding_rejects_another_catalog(native_env, monkeypatch):
    monkeypatch.setenv('YOAO_PLUGIN_ASSET_MANIFEST_SHA256', 'b' * 64)
    with pytest.raises(RuntimeError, match='differs from the installed catalog'):
        _native_binding()
