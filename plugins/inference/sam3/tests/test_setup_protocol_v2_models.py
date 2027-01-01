"""SAM3 协议 v2 多模型目录测试。

验证 /setup 的 models[] 暴露 detection / segmentation / interactive_seg /
tracker 四条能力。
"""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest


@pytest.fixture(scope="module")
def setup_fn():
    """干净加载 main.py 的 setup, mock 掉 sam3 / torch GPU 依赖。"""
    fake_sam3_mod = types.ModuleType("sam3")
    fake_sam3_mod.build_sam3_image_model = MagicMock(return_value=MagicMock())
    sys.modules.setdefault("sam3", fake_sam3_mod)
    sys.modules.pop("main", None)
    import main as m  # noqa: PLC0415

    return m.setup


def test_setup_top_level_infra_is_pytorch(setup_fn):
    data = setup_fn()
    assert data["infra"] == "pytorch"


def test_setup_protocol_version_v22(setup_fn):
    data = setup_fn()
    assert data["protocol_version"] == "2.2"
    assert data["compat_protocol_versions"] == ["2.1", "2.0"]


def test_setup_exposes_five_models(setup_fn):
    data = setup_fn()
    assert isinstance(data["models"], list)
    assert len(data["models"]) == 5


def test_setup_models_cover_protocol_tasks(setup_fn):
    data = setup_fn()
    tasks = {m["task"] for m in data["models"]}
    assert tasks == {"detect", "segment", "interactive_seg", "tracker"}


def test_setup_each_model_carries_infra_pytorch(setup_fn):
    data = setup_fn()
    for m in data["models"]:
        assert m["infra"] == "pytorch"
        assert m["model_family"] == "sam3"


def test_setup_models_declare_supported_inputs(setup_fn):
    """各模型在 supported_inputs 中显式声明输入契约。"""
    by_id = {m["id"]: m for m in setup_fn()["models"]}
    assert by_id["sam3-detection"]["supported_inputs"] == ["full_image", "crop"]
    assert by_id["sam3-segmentation"]["supported_inputs"] == ["full_image", "crop"]
    assert by_id["sam3-interactive-seg"]["supported_inputs"] == [
        "point_prompt",
        "bbox_prompt",
        "mask_prompt",
        "scribble_prompt",
        "full_image",
    ]
    assert by_id["sam3-video-tracker"]["supported_inputs"] == [
        "video",
        "bbox_prompt",
    ]
    assert by_id["sam3-video-interactive-tracker"]["supported_inputs"] == [
        "video",
        "point_prompt",
        "bbox_prompt",
        "mask_prompt",
    ]


def test_setup_models_declare_output_attribute_types(setup_fn):
    """检测和文本分割声明类别；交互分割不声明自产属性。score 不计入属性。"""
    by_id = {m["id"]: m for m in setup_fn()["models"]}
    assert by_id["sam3-detection"]["output_attribute_types"] == ["class"]
    assert by_id["sam3-segmentation"]["output_attribute_types"] == ["class"]
    assert "output_attribute_types" not in by_id["sam3-interactive-seg"]


def test_setup_models_declare_resource_profile(setup_fn):
    """批量模型声明 batchable=True，交互分割逐次运行；均不声明显存。"""
    by_id = {m["id"]: m for m in setup_fn()["models"]}
    assert by_id["sam3-detection"]["resource_profile"] == {
        "device": "gpu",
        "batchable": True,
    }
    assert by_id["sam3-segmentation"]["resource_profile"] == {
        "device": "gpu",
        "batchable": True,
    }
    assert by_id["sam3-interactive-seg"]["resource_profile"] == {
        "device": "gpu",
        "batchable": False,
    }


def test_detection_model_text_to_bbox(setup_fn):
    data = setup_fn()
    det = next(m for m in data["models"] if m["task"] == "detect")
    assert det["supported_prompts"] == ["text"]
    assert det["supported_geometric_outputs"] == ["bbox"]
    assert det["is_interactive"] is False


def test_segmentation_model_text_to_polygon(setup_fn):
    data = setup_fn()
    seg = next(m for m in data["models"] if m["task"] == "segment")
    assert seg["supported_prompts"] == ["text"]
    assert seg["supported_geometric_outputs"] == ["bbox", "polygon"]


def test_tracker_models_declare_each_sam3_video_mode(setup_fn):
    data = setup_fn()
    by_id = {m["id"]: m for m in data["models"]}
    assert "sam3_video_combo" not in data["supported_trackers"]
    assert data["tracker_ui"]["sam3_video_combo"]["description"]
    assert data["tracker_ui"]["sam3_video_interactive"]["correction_label"] == "SAM3 PVS"
    tracker = by_id["sam3-video-tracker"]
    assert tracker["supported_trackers"] == ["sam3_video"]
    assert tracker["text_driven_trackers"] == ["sam3_video"]
    assert by_id["sam3-video-interactive-tracker"]["supported_trackers"] == [
        "sam3_video_interactive"
    ]


def test_interactive_seg_model_prompts(setup_fn):
    """实例分割接收点、交互框、Mask 和笔迹提示；PCS 接收视觉示例。"""
    data = setup_fn()
    inter = next(m for m in data["models"] if m["task"] == "interactive_seg")
    assert inter["supported_prompts"] == [
        "point",
        "interactive_box",
        "mask",
        "scribble",
        "exemplar",
    ]
    assert inter["supported_geometric_outputs"] == ["polygon", "mask"]
    assert inter["is_interactive"] is True


def test_image_mask_and_scribble_consumers_are_advertised(
    setup_fn,
):
    """SAM3 image advertises Mask/scribble only after consumer coverage."""
    inter = next(m for m in setup_fn()["models"] if m["task"] == "interactive_seg")
    assert {"mask", "scribble"}.issubset(inter["supported_prompts"])
    assert {"mask_prompt", "scribble_prompt"}.issubset(inter["supported_inputs"])
    assert "correction_frame" not in inter["supported_prompts"]
    assert inter["supported_geometric_outputs"] == ["polygon", "mask"]


def test_only_pvs_advertises_mask_correction_seed(setup_fn):
    by_id = {m["id"]: m for m in setup_fn()["models"]}
    tracker = by_id["sam3-video-tracker"]
    assert {"mask", "scribble", "correction_frame"}.isdisjoint(
        tracker["supported_prompts"]
    )
    assert {"mask_prompt", "scribble_prompt"}.isdisjoint(tracker["supported_inputs"])
    assert tracker["supported_inputs"] == ["video", "bbox_prompt"]
    assert tracker["supported_geometric_outputs"] == ["bbox", "polygon", "mask"]
    assert tracker["max_window_frames"] > 0
    pvs = by_id["sam3-video-interactive-tracker"]
    assert "correction_frame" in pvs["supported_prompts"]
    assert "mask_prompt" in pvs["supported_inputs"]
    assert pvs["supported_geometric_outputs"] == ["bbox", "polygon", "mask"]
    assert pvs["max_window_frames"] > 0


def test_models_carry_composition_dimension(setup_fn):
    """检测和交互分割是原子能力；文本分割在内部编排检测与分割。"""
    data = setup_fn()
    comp = {m["task"]: m.get("composition") for m in data["models"]}
    assert comp["detect"] == "atom"
    assert comp["segment"] == "composite"
    assert comp["interactive_seg"] == "atom"


def test_top_level_back_compat_fields_unchanged(setup_fn):
    """顶层兼容字段包含交互、文本和视觉示例提示，但不把几何 bbox 作为提示。"""
    data = setup_fn()
    assert set(data["supported_prompts"]) == {
        "point",
        "interactive_box",
        "mask",
        "scribble",
        "text",
        "exemplar",
    }


def test_setup_params_schema_platform_roles(setup_fn):
    props = setup_fn()["params"]["properties"]
    assert props["score_threshold"]["x-platform-role"] == "confidence"
    assert props["simplify_tolerance"]["x-platform-role"] == "simplifyTolerance"
    assert props["model_variant"]["x-platform-role"] == "modelVariant"


def test_interactive_seg_declares_primary_ui_hints_without_mutating_other_models(
    setup_fn,
):
    data = setup_fn()
    by_id = {m["id"]: m for m in data["models"]}
    inter_simplify = by_id["sam3-interactive-seg"]["params"]["properties"][
        "simplify_tolerance"
    ]
    assert inter_simplify["x-ui-scope"] == ["point", "interactive_box", "scribble"]
    assert inter_simplify["x-ui-placement"] == "primary"
    assert inter_simplify["x-ui-widget"] == "slider"
    assert "x-ui-placement" not in data["params"]["properties"]["simplify_tolerance"]
    assert (
        "x-ui-placement"
        not in by_id["sam3-detection"]["params"]["properties"]["simplify_tolerance"]
    )


def test_setup_declares_canonical_sam3_box_polygon_ui_mode(setup_fn):
    data = setup_fn()
    assert data["ui_modes"] == [
        {
            "id": "sam3-box-polygon",
            "label": "框选分割",
            "description": "拖框生成多边形候选",
            "prompt_family": "interactive_box",
            "model_id": "sam3-interactive-seg",
            "default_params": {"simplify_tolerance": 1.5},
            "default_output_geometry": "polygon",
            "icon": {"kind": "host", "id": "smart-box"},
            "suggested_hotkey": None,
        }
    ]


def test_setup_ui_modes_validate_against_plugin_sdk_contract(setup_fn):
    ui_modes_mod = pytest.importorskip("yoao_plugin_sdk.inference.ui_modes")
    modes = setup_fn()["ui_modes"]
    assert modes
    for entry in modes:
        validated = ui_modes_mod.InferenceUiModeV1.model_validate(entry)
        assert validated.model_dump(mode="json") == entry
    assert ui_modes_mod.validate_ui_modes_list(modes) == modes


def test_setup_ui_modes_reference_declared_interactive_model_and_editable_params(
    setup_fn,
):
    data = setup_fn()
    by_id = {m["id"]: m for m in data["models"]}
    for mode in data["ui_modes"]:
        assert mode["model_id"] in by_id
        model = by_id[mode["model_id"]]
        assert model["task"] == "interactive_seg"
        assert model["is_interactive"] is True
        assert mode["prompt_family"] in model["supported_prompts"]
        assert mode["default_output_geometry"] in model["supported_geometric_outputs"]

        properties = model["params"]["properties"]
        for param_key, param_value in mode["default_params"].items():
            assert param_key in properties
            prop = properties[param_key]
            assert prop.get("readOnly") is not True
            if "minimum" in prop:
                assert param_value >= prop["minimum"]
            if "maximum" in prop:
                assert param_value <= prop["maximum"]
