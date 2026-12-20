"""Tests for official YOAO-Plugins catalog index, target matrices, and lockfile digests."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = ROOT / "scripts" / "validate-catalog.py"


def _load_validator():
    spec = importlib.util.spec_from_file_location("validate_catalog", VALIDATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalog_index_and_all_manifests_are_valid_and_in_sync() -> None:
    validator = _load_validator()
    index = validator.build_catalog_index(ROOT)
    assert index["schema_version"] == 1
    by_id = {item["plugin_id"]: item for item in index["plugins"]}

    for required in ("rapidocr", "yolo", "yoao.trainer.ultralytics", "yoao.trainer.libreyolo"):
        assert required in by_id, f"missing {required} in catalog index"
        entry = by_id[required]
        assert entry.get("target_artifacts"), f"{required} missing target_artifacts"
        assert entry.get("lockfile") and entry.get("lockfile_sha256")

    # RapidOCR aligns with pretrained_manifest.py: 13 pinned weights, only the 2 verified Apache-2.0
    # digests are redistributable; unverified v5/v6 weights stay non-redistributable.
    rapidocr = by_id["rapidocr"]
    assert len(rapidocr["weights"]) == 13
    verified_weights = [w for w in rapidocr["weights"] if w["redistributable"] is True]
    unverified_weights = [w for w in rapidocr["weights"] if w["redistributable"] is False]
    assert len(verified_weights) == 2
    assert len(unverified_weights) == 11
    assert all(w["license"] == "Apache-2.0" and w["auth_scope"] == "public" for w in verified_weights)
    assert all(w["auth_scope"] == "license:unverified" for w in unverified_weights)
    assert {t["execution_mode"] for t in rapidocr["target_artifacts"]} == {"container", "uv_venv"}

    yolo = by_id["yolo"]
    assert len(yolo["weights"]) >= 2
    assert all(w["redistributable"] is False and w["auth_scope"] == "license:agpl-3.0" for w in yolo["weights"])
    assert {t["execution_mode"] for t in yolo["target_artifacts"]} == {"container", "uv_venv"}

    # Trainers publish yoao-trainer/v1 entrypoint digests and target matrices.
    # LibreYOLO's requirements.lock omits torch/torchvision/cuda (supplied by Docker base), so only container is advertised.
    assert len(by_id["yoao.trainer.ultralytics"]["entrypoint_digest"]) == 64
    assert len(by_id["yoao.trainer.libreyolo"]["entrypoint_digest"]) == 64
    assert {t["execution_mode"] for t in by_id["yoao.trainer.libreyolo"]["target_artifacts"]} == {"container"}

    # On-disk catalog-index.json matches freshly built index.
    assert (ROOT / "catalog-index.json").is_file()
    on_disk = json.loads((ROOT / "catalog-index.json").read_text(encoding="utf-8"))
    assert on_disk == index
