"""Unit tests for the rule-based read-only attribute QC sample plugin."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from yoao_plugin_sdk.manifest import load_manifest_file
from yoao_plugin_sdk.ui_view import validate_ui_view

SAMPLE_DIR = Path(__file__).resolve().parents[1]


def _load_sample_main(monkeypatch, tmp_path: Path, token: str = "test-plugin-token-1234567890abcdef"):
    token_file = tmp_path / "plugin.token"
    token_file.write_text(token, encoding="utf-8")
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(token_file))
    spec = importlib.util.spec_from_file_location("attribute_qc_sample_main", SAMPLE_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module, token


def test_health_and_image_trial_match_cpu_manifest(monkeypatch, tmp_path: Path) -> None:
    import base64
    import io

    from PIL import Image
    from yoao.contracts.protocol_v2.lifecycle import (
        GPU_HEALTH_CHALLENGE_HEADER,
        GPU_HEALTH_CHALLENGE_QUERY_PARAM,
    )
    from yoao.contracts.protocol_v2.version import PROTOCOL_VERSION

    module, token = _load_sample_main(monkeypatch, tmp_path)
    headers = {"Authorization": f"Bearer {token}"}
    image = io.BytesIO()
    Image.new("RGB", (8, 5), "red").save(image, "PNG")
    source = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()
    with TestClient(module.create_app(), headers=headers) as client:
        challenge = "ef" * 32
        proof = {GPU_HEALTH_CHALLENGE_HEADER: challenge}
        assert GPU_HEALTH_CHALLENGE_HEADER not in client.get("/health", headers=proof).headers
        response = client.get(
            "/health", headers=proof, params={GPU_HEALTH_CHALLENGE_QUERY_PARAM: challenge}
        )
        assert response.headers[GPU_HEALTH_CHALLENGE_HEADER] == challenge
        assert response.json()["residency"]["gpu_loaded"] is False
        setup = client.get("/setup").json()
        assert setup["protocol_version"] == PROTOCOL_VERSION
        assert setup["models"][0]["resource_profile"]["device"] == "cpu"
        task = {"id": "fixed-sample", "file_path": source}
        trial = client.post("/predict", json={"tasks": [task], "context": {"task": "classify"}})
        assert trial.status_code == 200, trial.text
        result = trial.json()["results"][0]
        assert result["task"] == "fixed-sample"
        assert result["meta"] == {"width": 8, "height": 5, "uniform_color": True}
        task["file_path"] = "http://unapproved.invalid/sample.png"
        assert client.post("/predict", json={"tasks": [task]}).status_code == 422


def test_sample_manifest_validates() -> None:
    manifest = load_manifest_file(SAMPLE_DIR / "manifest.json")
    assert manifest.plugin_id == "yoao.sample.attribute-qc"
    assert manifest.ui is not None
    assert manifest.ui.panels[0].id == "inspect"
    assert manifest.ui.panels[0].initial_method == "inspect_required_attributes"


def test_sample_rpc_auth_and_required_attribute_qc(monkeypatch, tmp_path: Path) -> None:
    module, token = _load_sample_main(monkeypatch, tmp_path)
    client = TestClient(module.create_app())

    envelope = {
        "protocol": "yoao-ui-view/v1",
        "trial": False,
        "panel_id": "inspect",
        "method": "inspect_required_attributes",
        "context": "annotate:video",
        "mode": "annotate",
        "task": {
            "id": "00000000-0000-0000-0000-000000000010",
            "file_type": "video",
            "status": "in_progress",
            "frame_index": 5,
            "video_segment_id": None,
            "label_schema": [
                {
                    "name": "person",
                    "attributes": [
                        {"name": "occluded", "type": "select", "required": True, "options": ["none", "partial"]},
                        {"name": "note", "type": "text", "required": False, "options": []},
                    ],
                }
            ],
        },
        "selection": {
            "annotations": [
                {"id": "ann-ok", "label": "person", "type": "bbox", "frame_index": 2, "attributes": {"occluded": "none"}},
                {"id": "ann-miss", "label": "person", "type": "bbox", "frame_index": 5, "attributes": {}},
            ],
            "total_task_annotations": 2,
        },
        "input": {"only_missing": True},
    }

    # Missing bearer token rejected with 403
    r_unauth = client.post("/plugin-rpc/inspect_required_attributes", json=envelope)
    assert r_unauth.status_code == 403

    # Unknown method returns 404
    r_unknown = client.post(
        "/plugin-rpc/unknown_method",
        json=envelope,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r_unknown.status_code == 404

    # Authorized call returns valid yoao-ui-view/v1 with 1 missing annotation and seek_frame
    r_ok = client.post(
        "/plugin-rpc/inspect_required_attributes",
        json=envelope,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    validated = validate_ui_view(
        body, allowed_methods=("inspect_required_attributes", "filter_issues")
    )
    assert validated["protocol"] == "yoao-ui-view/v1"
    metrics = {item["label"]: item["value"] for item in validated["nodes"][0]["items"]}
    assert metrics["已检查标注"] == 2
    assert metrics["缺项标注"] == 1
    assert metrics["缺少字段数"] == 1
    table_node = validated["nodes"][2]["children"][1]
    assert len(table_node["rows"]) == 1
    assert table_node["rows"][0]["id"] == "ann-miss"
    assert table_node["rows"][0]["action"]["kind"] == "focus_annotation"
    assert table_node["rows"][0]["action"]["frame_index"] == 5
    action_kinds = {a["kind"] for a in validated["nodes"][1]["actions"]}
    assert {"invoke_rpc", "seek_frame"} <= action_kinds


def test_sample_proposal_methods_attribute_patch_and_candidates(monkeypatch, tmp_path: Path) -> None:
    module, token = _load_sample_main(monkeypatch, tmp_path)
    client = TestClient(module.create_app())
    headers = {"Authorization": f"Bearer {token}"}

    patch_env = {
        "protocol": "yoao-ui-proposal/v1",
        "trial": False,
        "panel_id": "inspect",
        "method": "propose_missing_attributes",
        "context": "annotate:image",
        "mode": "annotate",
        "request_id": "req-patch-1",
        "source_revision": "rev-patch-1",
        "task": {
            "id": "00000000-0000-0000-0000-000000000010",
            "file_type": "image",
            "status": "in_progress",
            "frame_index": None,
            "video_segment_id": None,
            "label_schema": [
                {
                    "name": "person",
                    "attributes": [
                        {"name": "occluded", "type": "select", "required": True, "options": ["none", "partial"]},
                    ],
                }
            ],
        },
        "selection": {
            "selected_annotation": {
                "id": "ann-miss",
                "version": 3,
                "label": "person",
                "type": "bbox",
                "attributes": {},
            },
            "annotations": [],
            "total_task_annotations": 1,
        },
        "input": {},
    }
    r_patch = client.post("/plugin-rpc/propose_missing_attributes", json=patch_env, headers=headers)
    assert r_patch.status_code == 200
    patch_body = r_patch.json()
    assert patch_body["kind"] == "patch_selected_attributes"
    assert patch_body["request_id"] == "req-patch-1"
    assert patch_body["source_revision"] == "rev-patch-1"
    assert patch_body["patch"]["annotation_id"] == "ann-miss"
    assert patch_body["patch"]["expected_version"] == 3
    assert patch_body["patch"]["attributes"] == {"occluded": "none"}

    cand_env = {
        **patch_env,
        "method": "propose_sample_candidates",
        "request_id": "req-cand-1",
        "source_revision": "rev-cand-1",
        "input": {"count": 2},
    }
    r_cand = client.post("/plugin-rpc/propose_sample_candidates", json=cand_env, headers=headers)
    assert r_cand.status_code == 200
    cand_body = r_cand.json()
    assert cand_body["kind"] == "propose_candidates"
    assert len(cand_body["candidates"]) == 2
    assert {c["geometry"]["type"] for c in cand_body["candidates"]} == {"bbox", "polygon"}
