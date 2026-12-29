"""Published SAM3 asset metadata, not permission to acquire or run it."""
from __future__ import annotations

import json
import sysconfig
from hashlib import sha256
from importlib.resources import files
from pathlib import Path


def descriptor() -> dict:
    return json.loads(files("sam3_plugin").joinpath("pretrained-assets.json").read_text(encoding="utf-8"))


def catalog_sha256() -> str:
    return sha256(files("sam3_plugin").joinpath("pretrained-assets.json").read_bytes()).hexdigest()


def uv_weight_plan_sha256() -> str:
    from yoao.contracts.inference.plugin import InferenceExtensionManifestV1

    root = Path(__file__).resolve().parents[1]
    if not (root / "pyproject.toml").is_file():
        root = Path(sysconfig.get_path("data")) / "share/yoao-sam3-plugin"
    manifest = InferenceExtensionManifestV1.model_validate_json((root / "manifest.json").read_bytes())
    target, = (t for t in manifest.extension.runtime_targets if t.execution_mode == "uv_venv")
    plan = target.weight_plan or manifest.extension.weight_plan
    if plan is None:
        raise RuntimeError("SAM3 uv weight plan is missing")
    return plan.descriptor(manifest.plugin_id, manifest.version).asset_manifest_sha256


def deployment_selections(data_root):
    """Return selections only when publisher identities are independently verified."""
    result = []
    for item in descriptor()["assets"]:
        if not item["sha256"] or not item["size_bytes"]:
            raise ValueError(f"Unverified published asset identity: {item['path']}")
        asset = {key: item[key] for key in ("path", "sha256", "size_bytes")}
        for model in item["models"]:
            result.append((model["model_id"], model["variants"], [asset.copy()]))
    return result
