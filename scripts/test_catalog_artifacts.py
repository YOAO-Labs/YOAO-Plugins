"""Tests for official YOAO-Plugins catalog index, target matrices, and lockfile digests."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import shutil

import pytest
from yoao_plugin_sdk.manifest import validate_manifest_dict

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = ROOT / "scripts" / "validate-catalog.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_validator():
    return _load_module("validate_catalog", VALIDATOR_PATH)


def test_catalog_index_and_all_manifests_are_valid_and_in_sync() -> None:
    validator = _load_validator()
    index = validator.build_catalog_index(ROOT)
    assert index["schema_version"] == 1
    by_id = {item["plugin_id"]: item for item in index["plugins"]}

    assert len(index["plugins"]) == 13
    for entry in index["plugins"]:
        assert entry.get("manifest_file") == "manifest.json"
        assert "uv_manifest_file" not in entry
        icon_rel = entry.get("icon")
        icon_sha = entry.get("icon_sha256")
        assert isinstance(icon_rel, str) and icon_rel.endswith((".png", ".webp", ".svg")), (
            f"{entry['plugin_id']} missing valid icon declaration"
        )
        assert isinstance(icon_sha, str) and re.fullmatch(r"[0-9a-f]{64}", icon_sha), (
            f"{entry['plugin_id']} missing valid icon_sha256"
        )
        plugin_dir = ROOT / entry["repo_path"]
        manifest_doc = json.loads((plugin_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest_doc.get("icon") == icon_rel
        icon_path = plugin_dir / icon_rel
        assert icon_path.is_file() and not icon_path.is_symlink()
        icon_bytes = icon_path.read_bytes()
        assert 1 <= len(icon_bytes) <= 65536
        assert hashlib.sha256(icon_bytes).hexdigest() == icon_sha

    for inference_id in ("ultralytics-yolo", "rapidocr", "sam3", "grounded-sam2", "onnxtools", "libreyolo"):
        assert inference_id in by_id, f"missing {inference_id} in catalog index"
        assert by_id[inference_id]["extension_point"] == "inference"
        assert by_id[inference_id]["protocol_version"] == "yoao-inference/v2"
        entry = by_id[inference_id]
        plugin_dir = ROOT / entry["repo_path"]
        lock_digest = hashlib.sha256((plugin_dir / "uv.lock").read_bytes()).hexdigest()
        targets = entry["target_artifacts"]
        assert {t["execution_mode"] for t in targets} == {"container", "uv_venv"}
        for target in targets:
            if target["execution_mode"] == "uv_venv":
                assert target["lockfile"] == "uv.lock"
                assert target["lockfile_sha256"] == lock_digest
                assert "package_url" not in target and "package_sha256" not in target

    for required in ("rapidocr", "ultralytics-yolo", "libreyolo", "yoao.trainer.ultralytics-yolo"):
        assert required in by_id, f"missing {required} in catalog index"
        entry = by_id[required]
        assert entry.get("target_artifacts"), f"{required} missing target_artifacts"
        assert entry.get("lockfile") and entry.get("lockfile_sha256")
    assert by_id["yoao.trainer.libreyolo"].get("lockfile") and by_id["yoao.trainer.libreyolo"].get("lockfile_sha256")

    rapidocr = by_id["rapidocr"]
    assert len(rapidocr["weights"]) == 13
    assert all(w["license"] == "Apache-2.0" and w["auth_scope"] == "public" for w in rapidocr["weights"])
    assert {Path(w["path"]).name for w in rapidocr["weights"] if w["redistributable"]} == {
        "PP-OCRv6_det_small.onnx",
        "PP-OCRv6_rec_small.onnx",
    }
    for target in rapidocr["target_artifacts"]:
        if target["execution_mode"] == "uv_venv":
            assert target["extras"] == [target["device"]]

    yolo = by_id["ultralytics-yolo"]
    assert len(yolo["weights"]) >= 2
    assert all(
        w["redistributable"] is False and w["auth_scope"] == "license:agpl-3.0" for w in yolo["weights"]
    )

    libreyolo = by_id["libreyolo"]
    assert len(libreyolo["weights"]) == 4
    assert all(
        w["license"] == "MIT" and w["redistributable"] is False and w["auth_scope"] == "public"
        for w in libreyolo["weights"]
    )

    assert len(by_id["yoao.trainer.ultralytics-yolo"]["entrypoint_digest"]) == 64
    assert {t["execution_mode"] for t in by_id["yoao.trainer.ultralytics-yolo"]["target_artifacts"]} == {"uv_venv"}
    assert len(by_id["yoao.trainer.libreyolo"]["entrypoint_digest"]) == 64
    assert "target_artifacts" not in by_id["yoao.trainer.libreyolo"]
    assert "ghcr.io/yoao-labs/" not in json.dumps(index)

    assert (ROOT / "catalog-index.json").is_file()
    on_disk = json.loads((ROOT / "catalog-index.json").read_text(encoding="utf-8"))
    assert on_disk == index


def test_inference_and_trainer_dockerfiles_stamp_valid_v1_manifest_and_icon_labels() -> None:
    inference_dockerfiles = sorted(
        p
        for p in (ROOT / "plugins" / "inference").glob("*/Dockerfile*")
        if p.name in {"Dockerfile", "Dockerfile.cpu"}
    )
    trainer_dockerfiles = sorted(
        p for p in (ROOT / "plugins" / "trainer").glob("*/Dockerfile")
    )
    assert len(inference_dockerfiles) == 6
    assert len(trainer_dockerfiles) == 2

    for df in [*inference_dockerfiles, *trainer_dockerfiles]:
        plugin_dir = df.parent
        text = df.read_text(encoding="utf-8")
        match = re.search(r"^LABEL\s+io\.yoao\.plugin\.manifest='([^']+)'\s*$", text, re.MULTILINE)
        assert match is not None, f"{df} missing io.yoao.plugin.manifest label"
        embedded = json.loads(match.group(1))
        parsed = validate_manifest_dict(embedded)
        assert parsed.manifest_schema == "yoao-extension-manifest/v1"
        if df in inference_dockerfiles:
            assert parsed.extension_point == "inference"
            assert parsed.extension["execution_mode"] == "container"
        else:
            assert parsed.extension_point == "trainer"

        disk_manifest = json.loads((plugin_dir / "manifest.json").read_text(encoding="utf-8"))
        assert parsed.version == disk_manifest["version"]
        if parsed.extension_point == "trainer":
            assert parsed.extension["lockfile_sha256"] == disk_manifest["extension"]["lockfile_sha256"]
        assert parsed.icon is not None and parsed.icon == disk_manifest["icon"]

        icon_match = re.search(r"^LABEL\s+io\.yoao\.plugin\.icon='([^']+)'\s*$", text, re.MULTILINE)
        assert icon_match is not None, f"{df} missing io.yoao.plugin.icon label"
        raw_icon_b64 = icon_match.group(1)
        assert len(raw_icon_b64) <= 90_000
        decoded = base64.b64decode(raw_icon_b64.encode("ascii"), validate=True)
        expected_bytes = (plugin_dir / parsed.icon).read_bytes()
        assert decoded == expected_bytes


@pytest.mark.parametrize("missing", ["uv.lock", "pyproject.toml", "runtime_targets"])
def test_incomplete_source_cannot_enter_catalog(tmp_path: Path, missing: str) -> None:
    plugin_dir = tmp_path / "plugins" / "inference" / "rapidocr"
    plugin_dir.mkdir(parents=True)
    source = ROOT / "plugins" / "inference" / "rapidocr"
    manifest = json.loads((source / "manifest.json").read_text())
    if missing == "runtime_targets":
        del manifest["extension"]["runtime_targets"]
        manifest["extension"].pop("weight_plan", None)
    (plugin_dir / "manifest.json").write_text(json.dumps(manifest))
    for member in (manifest["icon"], "uv.lock", "pyproject.toml"):
        if member != missing:
            shutil.copyfile(source / member, plugin_dir / member)
    with pytest.raises(ValueError, match=missing):
        _load_validator().build_catalog_index(tmp_path)
