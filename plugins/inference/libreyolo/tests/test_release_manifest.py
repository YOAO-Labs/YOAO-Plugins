import json
from pathlib import Path
import pytest

from yoao_libreyolo_plugin import manifest
from yoao_plugin_sdk.manifest import ExtensionManifestV1, load_manifest_file


def test_manifest_uses_inspected_console_script():
    entry = ["author-plugin", "serve", "--host", "0.0.0.0", "--port", "8000"]
    assert manifest.inspected_entrypoint({"Entrypoint": entry, "Cmd": []}) == entry


@pytest.mark.parametrize(
    "entry,cmd",
    [
        (["/bin/sh", "serve", "--host", "0.0.0.0", "--port", "8000"], []),
        (["author;plugin", "serve", "--host", "0.0.0.0", "--port", "8000"], []),
        (["author-plugin", "serve", "--host", "0.0.0.0", "--port", "9000"], []),
        (["author-plugin", "serve", "--host", "0.0.0.0", "--port", "8000"], ["extra"]),
        ("author-plugin serve", []),
    ],
)
def test_manifest_rejects_unapproved_entrypoint(entry, cmd):
    with pytest.raises(ValueError):
        manifest.inspected_entrypoint({"Entrypoint": entry, "Cmd": cmd})


def test_build_manifest_document_emits_valid_layered_v1():
    doc = manifest.build_manifest_document(
        publisher="YOAO Official",
        license_name="MIT",
        artifact="ghcr.io/yoao-labs/plugin-libreyolo@sha256:" + "a" * 64,
        entrypoint=["yoao-libreyolo", "serve", "--host", "0.0.0.0", "--port", "8000"],
        device="cuda",
        memory_mb=4096,
        gpu_memory_mb=2048,
        allowed_asset_sources=["https://example.com/assets"],
        plugin_version="0.1.0",
        sdk_compatibility="0.1.0",
        asset_manifest_sha256="b" * 64,
        managed_format="libreyolo-native-state-dict-1.0",
    )
    parsed = ExtensionManifestV1.model_validate(doc)
    assert parsed.manifest_schema == "yoao-extension-manifest/v1"
    assert parsed.extension_point == "inference"
    assert parsed.protocol_version == "yoao-inference/v2"
    assert parsed.extension["execution_mode"] == "container"
    assert parsed.extension["compute"] == {"device": "cuda", "gpu_memory_mb": 2048}
    assert parsed.resource.model_dump() == {"memory_mb": 4096}


def test_repo_manifest_json_validates_as_layered_v1():
    manifest_path = Path(__file__).resolve().parents[1] / "manifest.json"
    parsed = load_manifest_file(manifest_path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert parsed.manifest_schema == "yoao-extension-manifest/v1"
    assert parsed.extension_point == "inference"
    assert parsed.plugin_id == "libreyolo"
    assert "artifact" not in raw
