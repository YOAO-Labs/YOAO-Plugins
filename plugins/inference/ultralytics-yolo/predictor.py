"""YOLO 推理 + 结果映射到协议 v2 result types.

四 task 分支:
- detection    → result.type=rectanglelabels, value={x,y,width,height,rectanglelabels:[cls]}
- segmentation → result.type=polygonlabels,   value={points:[[x,y]...], polygonlabels:[cls]}
- keypoint     → result.type=keypointlabels,  value={points:[{x,y,v}...], keypointlabels:[cls]}
- obb          → result.type=rectanglelabels + value.rotation=度, 用 cx/cy/w/h 等
                (apps/api services/prediction.py 在 rotation 字段存在时转 internal rotated_bbox)

坐标统一归一化百分比 (与 LabelStudio 风格一致, apps/api 已支持). ultralytics 出的
原始坐标是像素, 这里除 image (W, H) × 100.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import Any

import re

import numpy as np
from yoao_plugin_sdk.inference.runtime import fetch_image
from fastapi import HTTPException

from model_registry import (
    POOL_TASK_OPENVOCAB,
    POOL_TASK_OPENVOCAB_VP,
)
from observability import record_inference
from schemas import (
    ClosedBuiltinPlan,
    Context,
    ControlledPredictPlan,
    OpenTextPlan,
    ResolvedPredictPlan,
    TrackerPlan,
    VisualPromptPlan,
    model_key_for_context,
    resolve_predict_plan,
)
from sample_evaluations import (
    observed_inference,
    receipt_base_model,
    model_options,
    verify_inference_branch,
)

logger = logging.getLogger("yolo-backend.predictor")


def _parse_open_classes(text: str | None) -> list[str]:
    """开放词表文本 → 类名列表. 逗号/换行/分号分隔, 去空白. 顺序保留 (= cls index 映射)."""
    if not text:
        return []
    out: list[str] = []
    for part in re.split(r"[,\n;]+", text):
        name = part.strip()
        if name:
            out.append(name)
    return out


_PE_CACHE_PER_MODEL = 16  # claude[bot] P2 · 开词表 PE 缓存上限 (每模型 LRU)。


class OpenVocabBindingState(str, Enum):
    """Explicit open-vocabulary class binding state on a pooled model handle."""

    UNBOUND = "unbound"
    BOUND = "bound"
    DIRTY = "dirty"


def _ensure_open_classes(model: Any, classes: list[str], family: str) -> None:
    """把开放词表写入模型. 同一组类名 (含顺序) 已设过则跳过, 省去 CLIP/MobileCLIP 重复编码.

    批量同一 prompt 跑 N 图时只编码一次; YOLOE 另存 PE 字典, 切换 prompt 再切回也命中.
    写入前先置 DIRTY 并清空 _aap_classes, 防止 set_classes 中途 CUDA OOM 后静默复用半损状态。
    """
    key = tuple(classes)
    state = getattr(model, "_aap_open_vocab_state", None)
    if state is None:
        state = (
            OpenVocabBindingState.BOUND
            if getattr(model, "_aap_classes", None) is not None
            else OpenVocabBindingState.UNBOUND
        )
    if (
        state is OpenVocabBindingState.BOUND
        and getattr(model, "_aap_classes", None) == key
    ):
        return
    model._aap_open_vocab_state = OpenVocabBindingState.DIRTY
    model._aap_classes = None
    if family == "yoloe":
        from collections import OrderedDict  # noqa: PLC0415

        cache = getattr(model, "_aap_pe_cache", None)
        if not isinstance(cache, OrderedDict):
            cache = OrderedDict()
        pe = cache.get(key)
        if pe is None:
            pe = model.get_text_pe(list(classes))
            cache[key] = pe
            while len(cache) > _PE_CACHE_PER_MODEL:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        model._aap_pe_cache = cache
        model.set_classes(list(classes), pe)
    else:  # world: set_classes 无 embeddings 形参, 内部自做 CLIP 编码.
        model.set_classes(list(classes))
    model._aap_classes = key
    model._aap_open_vocab_state = OpenVocabBindingState.BOUND


# COCO 17 keypoints (与 ultralytics pose 模型默认顺序一致). 用作 keypointlabels
# value.keypointlabels 的节点名 / value.points 的 v(可见性)填充顺序参考.
COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def _bbox_to_rectanglelabels(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    cls_name: str,
    score: float,
    img_w: int,
    img_h: int,
    normalized: bool = False,
) -> dict[str, Any]:
    # 批量入库走 Label Studio 百分比 (0-100); 交互候选浮层 (sam3/gsam2 约定) 走归一化 (0-1)。
    # 同一 emit 两种消费方坐标系不同, 由调用方按 wire (批量/交互) 指定 normalized。
    s = 1.0 if normalized else 100.0
    return {
        "type": "rectanglelabels",
        "value": {
            "x": (x1 / img_w) * s,
            "y": (y1 / img_h) * s,
            "width": ((x2 - x1) / img_w) * s,
            "height": ((y2 - y1) / img_h) * s,
            "rectanglelabels": [cls_name],
        },
        "score": score,
    }


def _polygon_to_polygonlabels(
    points_xy: list[tuple[float, float]],
    cls_name: str,
    score: float,
    img_w: int,
    img_h: int,
    normalized: bool = False,
) -> dict[str, Any] | None:
    """ultralytics mask 已经吐出 polygon 点列 (像素), 这里只做缩放.
    normalized=False → 百分比 (批量入库); True → 0-1 (交互候选浮层)。"""
    if len(points_xy) < 3:
        return None
    s = 1.0 if normalized else 100.0
    pts = [[(x / img_w) * s, (y / img_h) * s] for x, y in points_xy]
    return {
        "type": "polygonlabels",
        "value": {
            "points": pts,
            "polygonlabels": [cls_name],
        },
        "score": score,
    }


def _keypoints_to_keypointlabels(
    kp_xyv: list[tuple[float, float, float]],
    cls_name: str,
    score: float,
    img_w: int,
    img_h: int,
) -> dict[str, Any]:
    """COCO 17 点. v 阈值: ultralytics keypoints.conf > 0.5 视为可见, > 0 为遮挡."""
    points: list[dict[str, float | int]] = []
    for x, y, v in kp_xyv:
        if v > 0.5:
            visibility = 2
        elif v > 0.0:
            visibility = 1
        else:
            visibility = 0
        points.append(
            {
                "x": (x / img_w) * 100.0,
                "y": (y / img_h) * 100.0,
                "v": visibility,
            }
        )
    return {
        "type": "keypointlabels",
        "value": {
            "points": points,
            "keypointlabels": [cls_name],
        },
        "score": score,
    }


def _obb_to_rectanglelabels(
    cx: float,
    cy: float,
    w: float,
    h: float,
    rot_rad: float,
    cls_name: str,
    score: float,
    img_w: int,
    img_h: int,
) -> dict[str, Any]:
    """OBB → rectanglelabels + value.rotation (度). apps/api 走 rectanglelabels +
    rotation 分支转 internal rotated_bbox."""
    angle_deg = math.degrees(rot_rad) % 360
    # rotation 时 LS 约定 x/y 是旋转中心? 还是左上? 看 apps/api prediction.py:187 ——
    # 它把 x,y 视为旋转前左上, 旋转后中心算 cx/cy. 这里反向: 我们有真实 cx,cy,
    # 倒推得到「未旋转时的左上 x,y」 = (cx - w/2, cy - h/2).
    x_topleft = cx - w / 2.0
    y_topleft = cy - h / 2.0
    return {
        "type": "rectanglelabels",
        "value": {
            "x": (x_topleft / img_w) * 100.0,
            "y": (y_topleft / img_h) * 100.0,
            "width": (w / img_w) * 100.0,
            "height": (h / img_h) * 100.0,
            "rotation": angle_deg,
            "rectanglelabels": [cls_name],
        },
        "score": score,
    }


async def _run_blocking_until_complete(call: Callable[[], Any]) -> Any:
    """Keep awaiting a shielded executor future after request cancellation."""

    future = asyncio.get_running_loop().run_in_executor(None, call)
    cancelled = False
    while True:
        try:
            result = await asyncio.shield(future)
        except asyncio.CancelledError:
            cancelled = True
            continue
        except BaseException:
            if cancelled:
                raise asyncio.CancelledError() from None
            raise
        if cancelled:
            raise asyncio.CancelledError()
        return result


@dataclass(frozen=True, slots=True)
class ClosedExecution:
    items: list[dict[str, Any]]
    inference_ms: int
    evaluation_meta: dict[str, Any] | None = None
    segmentation_meta: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PredictOutcome:
    items: list[dict[str, Any]]
    cache_hit: bool
    model_load_ms: int | None
    inference_ms: int
    evaluation_meta: dict[str, Any] | None = None
    segmentation_meta: dict[str, Any] | None = None


class YoloPredictor:
    """Run every model access under a pool borrower and tracked executor future."""

    def __init__(self, model_pool: Any) -> None:
        self._pool = model_pool

    async def predict_plan(
        self,
        file_path: str,
        plan: ResolvedPredictPlan,
    ) -> PredictOutcome:
        if isinstance(plan, OpenTextPlan):
            items, cache_hit, load_ms, infer_ms = await self._predict_open_text(
                file_path, plan
            )
            return PredictOutcome(
                items=items,
                cache_hit=cache_hit,
                model_load_ms=load_ms,
                inference_ms=infer_ms,
            )
        if isinstance(plan, VisualPromptPlan):
            items, cache_hit, load_ms, infer_ms = await self._predict_visual_prompt(
                file_path, plan
            )
            return PredictOutcome(
                items=items,
                cache_hit=cache_hit,
                model_load_ms=load_ms,
                inference_ms=infer_ms,
            )
        if isinstance(plan, TrackerPlan):
            items, cache_hit, load_ms, infer_ms = await self._predict_tracker(
                file_path, plan
            )
            return PredictOutcome(
                items=items,
                cache_hit=cache_hit,
                model_load_ms=load_ms,
                inference_ms=infer_ms,
            )

        async with self._pool.borrow(*plan.pool_key) as lease:
            execution = await _run_blocking_until_complete(
                partial(self._predict_closed_sync, lease.model, file_path, plan)
            )
            return PredictOutcome(
                items=execution.items,
                cache_hit=lease.cache_hit,
                model_load_ms=lease.model_load_ms,
                inference_ms=execution.inference_ms,
                evaluation_meta=execution.evaluation_meta,
                segmentation_meta=execution.segmentation_meta,
            )

    async def predict_one(
        self,
        file_path: str,
        ctx_or_plan: Context | ResolvedPredictPlan,
    ) -> tuple[list[dict[str, Any]], bool, int | None, int]:
        plan = (
            resolve_predict_plan(ctx_or_plan)
            if isinstance(ctx_or_plan, Context)
            else ctx_or_plan
        )
        outcome = await self.predict_plan(file_path, plan)
        return (
            outcome.items,
            outcome.cache_hit,
            outcome.model_load_ms,
            outcome.inference_ms,
        )

    @staticmethod
    def _predict_closed_sync(
        model: Any,
        file_path: str,
        plan: ClosedBuiltinPlan | ControlledPredictPlan | Context,
    ) -> ClosedExecution:
        if isinstance(plan, Context):
            resolved = resolve_predict_plan(plan)
            if not isinstance(resolved, (ClosedBuiltinPlan, ControlledPredictPlan)):
                raise ValueError(f"expected closed or controlled plan, got {resolved.kind}")
            plan = resolved
        task = plan.task
        params = plan.params
        img = fetch_image(file_path)
        img_w, img_h = img.size
        started = time.monotonic()
        is_controlled = isinstance(plan, ControlledPredictPlan)
        sample_evaluation = plan.sample_evaluation if is_controlled else None
        evaluation_profile = plan.evaluation_profile if is_controlled else None
        managed_receipt = plan.managed_receipt if is_controlled else None
        if sample_evaluation is not None and evaluation_profile is None:
            raise ValueError("Sample evaluation requires a verified runtime profile")
        options = (
            {
                key: value
                for key, value in evaluation_profile["options"].items()
                if key not in {"max_det", "classes", "verbose"}
            }
            if sample_evaluation is not None and evaluation_profile is not None
            else {}
        )
        controlled_segment = task == "segment" and is_controlled
        base_model = None
        if is_controlled and managed_receipt is not None:
            base_model = receipt_base_model(managed_receipt)
            if base_model is not None:
                options["nms"] = model_options(base_model)["nms"]
        if controlled_segment:
            from managed_segmentation import (
                FIXED_OPTIONS as SEGMENT_OPTIONS,
                validate_budget,
                validate_receipt,
            )

            if managed_receipt is None:
                raise ValueError("Controlled segmentation requires a verified receipt")
            validate_receipt(managed_receipt)
            validate_budget(img_w, img_h, params.max_det)
            options = (
                {
                    key: value
                    for key, value in evaluation_profile["options"].items()
                    if key not in {"max_det", "classes", "verbose"}
                }
                if sample_evaluation is not None and evaluation_profile is not None
                else {
                    **SEGMENT_OPTIONS,
                    **(
                        {"nms": model_options(base_model)["nms"]}
                        if base_model is not None
                        else {}
                    ),
                }
            )
        if isinstance(plan, ClosedBuiltinPlan) and plan.builtin_model_ref is not None:
            observed = getattr(model, "_aap_class_metadata", None)
            if not isinstance(observed, dict) or any(
                observed.get(key) != value
                for key, value in plan.builtin_model_ref.model_dump().items()
            ):
                raise HTTPException(
                    status_code=409,
                    detail={
                        "reason": "builtin_model_identity_changed",
                        "message": "实际权重或类别身份已变更，请重新选择模型并提交",
                    },
                )
        if task == "detect" and not is_controlled and plan.classes:
            from class_names import COCO80

            names = getattr(model, "names", None)
            if (
                not isinstance(names, dict)
                or set(names) != set(range(len(COCO80)))
                or any(type(index) is not int for index in names)
                or [names[index] for index in range(len(COCO80))] != list(COCO80)
            ):
                raise HTTPException(
                    status_code=409,
                    detail={
                        "reason": "model_class_metadata_mismatch",
                        "message": "权重类别与预置声明不一致，不能使用旧类别索引过滤",
                    },
                )
        results = model.predict(
            img,
            conf=params.conf,
            iou=params.iou,
            max_det=params.max_det,
            classes=list(plan.classes) if plan.classes else None,
            device=str(model.device),
            verbose=False,
            **options,
        )
        elapsed = time.monotonic() - started
        if is_controlled and managed_receipt is not None:
            verify_inference_branch(model, managed_receipt)
        _, series, size = plan.pool_key
        record_inference(task, series, size, elapsed)
        inference_ms = int(elapsed * 1000)
        evaluation_meta = (
            observed_inference(model, plan, img_w, img_h)
            if sample_evaluation is not None
            else None
        )
        if controlled_segment and len(results) != 1:
            raise ValueError(
                "Controlled segmentation requires exactly one native result"
            )
        if not results:
            return ClosedExecution(
                items=[],
                inference_ms=inference_ms,
                evaluation_meta=evaluation_meta,
            )

        result = results[0]
        if sample_evaluation is not None and tuple(result.orig_shape) != (img_h, img_w):
            raise ValueError(
                "Evaluation result logical dimensions differ from normalized input"
            )
        names: dict[int, str] = getattr(result, "names", {}) or getattr(
            model, "names", {}
        )
        segmentation_meta: dict[str, Any] | None = None
        if task == "detect":
            items = _emit_detection(result, names, img_w, img_h)
        elif task == "segment":
            if controlled_segment:
                from managed_segmentation import emit_instances

                items, segmentation_meta = emit_instances(
                    result, managed_receipt, img_w, img_h, params.max_det
                )
            else:
                items = _emit_segmentation(result, names, img_w, img_h)
        elif task == "pose":
            items = _emit_keypoint(result, names, img_w, img_h)
        elif task == "obb":
            items = _emit_obb(result, names, img_w, img_h)
        else:
            raise ValueError(f"unsupported task: {task}")
        return ClosedExecution(
            items=items,
            inference_ms=inference_ms,
            evaluation_meta=evaluation_meta,
            segmentation_meta=segmentation_meta,
        )

    async def _predict_open_text(
        self,
        file_path: str,
        plan: OpenTextPlan,
    ) -> tuple[list[dict[str, Any]], bool, int | None, int]:
        if plan.family == "world" and plan.output in ("mask", "both"):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"YOLO-World ({plan.series}) 仅支持 output='box' "
                    f"(无分割头), 收到 output='{plan.output}'。"
                ),
            )
        classes = _parse_open_classes(plan.text)
        async with self._pool.borrow(POOL_TASK_OPENVOCAB, plan.series, plan.size) as lease:
            items, inference_ms = await _run_blocking_until_complete(
                partial(
                    self._predict_open_text_sync,
                    lease.model,
                    file_path,
                    plan,
                    classes,
                )
            )
            return items, lease.cache_hit, lease.model_load_ms, inference_ms

    @staticmethod
    def _predict_open_text_sync(
        model: Any,
        file_path: str,
        plan: OpenTextPlan,
        classes: list[str],
    ) -> tuple[list[dict[str, Any]], int]:
        img = fetch_image(file_path)
        img_w, img_h = img.size
        if not classes:
            return [], 0
        _ensure_open_classes(model, classes, plan.family)
        params = plan.params
        started = time.monotonic()
        results = model.predict(
            img,
            conf=params.conf,
            iou=params.iou,
            max_det=params.max_det,
            device=str(model.device),
            verbose=False,
        )
        elapsed = time.monotonic() - started
        record_inference(POOL_TASK_OPENVOCAB, plan.series, plan.size, elapsed)
        inference_ms = int(elapsed * 1000)
        if not results:
            return [], inference_ms

        result = results[0]
        names: dict[int, str] = getattr(result, "names", {}) or getattr(
            model, "names", {}
        )
        want_mask = plan.output in ("mask", "both") and plan.family == "yoloe"
        want_box = plan.output == "box" or plan.output == "both" or not want_mask
        items: list[dict[str, Any]] = []
        if want_box:
            items += _emit_detection(result, names, img_w, img_h)
        if want_mask:
            items += _emit_segmentation(result, names, img_w, img_h)
        return items, inference_ms

    async def _predict_visual_prompt(
        self,
        file_path: str,
        plan: VisualPromptPlan,
    ) -> tuple[list[dict[str, Any]], bool, int | None, int]:
        async with self._pool.borrow(
            POOL_TASK_OPENVOCAB_VP,
            plan.series,
            plan.size,
        ) as lease:
            items, inference_ms = await _run_blocking_until_complete(
                partial(self._predict_visual_prompt_sync, lease.model, file_path, plan)
            )
            return items, lease.cache_hit, lease.model_load_ms, inference_ms

    @staticmethod
    def _predict_visual_prompt_sync(
        model: Any,
        file_path: str,
        plan: VisualPromptPlan,
    ) -> tuple[list[dict[str, Any]], int]:
        from ultralytics.models.yolo.yoloe.predict import (  # noqa: PLC0415
            YOLOEVPSegPredictor,
        )

        img = fetch_image(file_path)
        img_w, img_h = img.size
        pos_boxes = [
            [
                exemplar.bbox[0] * img_w,
                exemplar.bbox[1] * img_h,
                exemplar.bbox[2] * img_w,
                exemplar.bbox[3] * img_h,
            ]
            for exemplar in plan.exemplars
            if exemplar.label and len(exemplar.bbox) == 4
        ]
        if not pos_boxes:
            return [], 0
        visual_prompts = {
            "bboxes": np.array(pos_boxes, dtype=float),
            "cls": np.zeros(len(pos_boxes), dtype=int),
        }
        conf = (
            plan.score_threshold if plan.score_threshold is not None else plan.params.conf
        )
        started = time.monotonic()
        results = model.predict(
            img,
            visual_prompts=visual_prompts,
            refer_image=img,
            predictor=YOLOEVPSegPredictor,
            conf=conf,
            iou=plan.params.iou,
            max_det=plan.params.max_det,
            device=str(model.device),
            verbose=False,
        )
        elapsed = time.monotonic() - started
        record_inference(
            POOL_TASK_OPENVOCAB_VP, plan.series, plan.size, elapsed
        )
        inference_ms = int(elapsed * 1000)
        if not results:
            return [], inference_ms

        result = results[0]
        names: dict[int, str] = getattr(result, "names", {}) or getattr(
            model, "names", {}
        )
        items: list[dict[str, Any]] = []
        if plan.output in ("box", "both"):
            items += _emit_detection(result, names, img_w, img_h, normalized=True)
        if plan.output in ("mask", "both"):
            items += _emit_segmentation(result, names, img_w, img_h, normalized=True)
        return items, inference_ms

    async def _predict_tracker(
        self,
        file_path: str,
        plan: TrackerPlan,
    ) -> tuple[list[dict[str, Any]], bool, int | None, int]:
        async with self._pool.borrow(
            "tracker", plan.series, plan.size
        ) as lease:
            items, inference_ms = await _run_blocking_until_complete(
                partial(self._predict_tracker_sync, lease.model, file_path, plan)
            )
            return items, lease.cache_hit, lease.model_load_ms, inference_ms

    @staticmethod
    def _predict_tracker_sync(
        model: Any,
        file_path: str,
        plan: TrackerPlan | Context,
    ) -> tuple[list[dict[str, Any]], int]:
        if isinstance(plan, Context):
            resolved = resolve_predict_plan(plan)
            if not isinstance(resolved, TrackerPlan):
                raise ValueError(f"expected tracker plan, got {resolved.kind}")
            plan = resolved
        params = plan.params
        tracker_yaml = f"{params.tracker}.yaml"
        max_frames = int(os.environ.get("YOLO_TRACKER_MAX_FRAMES", "900"))
        video_path: str | None = None
        cleanup = False
        stream: Any = None
        frame_result: Any = None
        tracks: dict[int, dict[str, Any]] = {}
        frame_idx = 0
        truncated = False
        started = time.monotonic()
        try:
            video_path, cleanup = _fetch_video(file_path)
            stream = model.track(
                source=video_path,
                stream=True,
                persist=False,
                tracker=tracker_yaml,
                conf=params.conf,
                iou=params.iou,
                classes=list(plan.classes) if plan.classes else None,
                device=str(model.device),
                verbose=False,
            )
            for frame_result in stream:
                if frame_idx >= max_frames:
                    truncated = True
                    break
                _accumulate_track_frame(frame_result, frame_idx, tracks)
                frame_idx += 1
        finally:
            frame_result = None
            close_stream = getattr(stream, "close", None)
            if callable(close_stream):
                try:
                    close_stream()
                except Exception:  # noqa: BLE001
                    logger.warning("tracker stream close failed", exc_info=True)
            stream = None
            if cleanup and video_path is not None:
                _safe_unlink(video_path)

        elapsed = time.monotonic() - started
        record_inference("tracker", plan.series, plan.size, elapsed)
        if truncated:
            logger.warning(
                "tracker 视频超帧上限 %d, 已截断 (track_id 数=%d); 首版单次整段限制, "
                "长视频请拆分或调高 YOLO_TRACKER_MAX_FRAMES",
                max_frames,
                len(tracks),
            )
        return _emit_tracks(tracks), int(elapsed * 1000)


# ── 检测式视频追踪辅助 ──────────────────────────────────────────────


def _fetch_video(file_path: str) -> tuple[str, bool]:
    """把视频取到本地路径供 ultralytics ``model.track(source=path)`` 消费.

    返回 ``(path, cleanup)``: http(s) presigned URL 下载到临时文件 (cleanup=True, 用后删);
    本地绝对路径 / ``file://`` 原样返回 (cleanup=False)。与 fetch_image 的来源并集对齐,
    但视频不进内存 (交给 ultralytics 解帧), 故落磁盘临时文件而非 PIL。
    """
    from urllib.parse import urlparse  # noqa: PLC0415

    parsed = urlparse(file_path)
    if parsed.scheme in ("http", "https"):
        import httpx  # noqa: PLC0415

        suffix = os.path.splitext(parsed.path)[1] or ".mp4"
        fd, tmp = tempfile.mkstemp(suffix=suffix, prefix="yolo-track-")
        try:
            with (
                os.fdopen(fd, "wb") as f,
                httpx.stream(
                    "GET", file_path, timeout=60.0, follow_redirects=True
                ) as resp,
            ):
                resp.raise_for_status()
                for chunk in resp.iter_bytes(chunk_size=1 << 20):
                    f.write(chunk)
        except Exception:
            _safe_unlink(tmp)
            raise
        return tmp, True
    if parsed.scheme == "file":
        return parsed.path, False
    return file_path, False


def _safe_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _accumulate_track_frame(
    r: Any, frame_idx: int, tracks: dict[int, dict[str, Any]]
) -> None:
    """把一帧 ultralytics Results 的带 id 检测框累加进 track 聚合器 (id=None 的帧/框跳过)。"""
    boxes = getattr(r, "boxes", None)
    if boxes is None or getattr(boxes, "id", None) is None:
        return
    h, w = r.orig_shape  # (height, width) 像素
    if not w or not h:
        return
    ids = boxes.id.int().cpu().tolist()
    xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy
    confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf
    clss = (
        boxes.cls.int().cpu().tolist()
        if hasattr(boxes.cls, "cpu")
        else [int(c) for c in boxes.cls]
    )
    names: dict[int, str] = getattr(r, "names", {}) or {}
    for i, tid in enumerate(ids):
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        # 归一 0-1 + clamp (防越界的亚像素/负值污染下游)。
        bbox = {
            "x": min(max(x1 / w, 0.0), 1.0),
            "y": min(max(y1 / h, 0.0), 1.0),
            "w": min(max((x2 - x1) / w, 0.0), 1.0),
            "h": min(max((y2 - y1) / h, 0.0), 1.0),
        }
        score = float(confs[i])
        entry = tracks.setdefault(
            tid, {"class_counts": {}, "scores": [], "keyframes": []}
        )
        entry["keyframes"].append(
            {"frame_index": frame_idx, "bbox": bbox, "score": score}
        )
        cls_name = names.get(clss[i], str(clss[i]))
        entry["class_counts"][cls_name] = entry["class_counts"].get(cls_name, 0) + 1
        entry["scores"].append(score)


def _emit_tracks(tracks: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    """聚合器 → ``video_track_bbox`` result item 列表 (track_id 升序稳定输出)。

    class_name 取该轨迹跨帧多数票 (类别可能逐帧抖动); score 取帧置信度均值。
    """
    items: list[dict[str, Any]] = []
    for tid in sorted(tracks):
        entry = tracks[tid]
        counts: dict[str, int] = entry["class_counts"]
        class_name = max(counts, key=lambda k: counts[k]) if counts else ""
        scores: list[float] = entry["scores"]
        track_score = sum(scores) / len(scores) if scores else 0.0
        items.append(
            {
                "type": "video_track_bbox",
                "track_id": int(
                    tid
                ),  # ultralytics 原生 int; 平台 ingestion 映射 trk_<uuid>
                "class_name": class_name,
                "score": track_score,
                "keyframes": entry["keyframes"],
            }
        )
    return items


def _emit_detection(
    r0: Any,
    names: dict[int, str],
    img_w: int,
    img_h: int,
    normalized: bool = False,
) -> list[dict]:
    out: list[dict] = []
    boxes = getattr(r0, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return out
    xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy
    confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf
    clss = (
        boxes.cls.cpu().numpy().astype(int)
        if hasattr(boxes.cls, "cpu")
        else boxes.cls.astype(int)
    )
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        cls_idx = int(clss[i])
        cls_name = names.get(cls_idx, str(cls_idx))
        out.append(
            _bbox_to_rectanglelabels(
                x1,
                y1,
                x2,
                y2,
                cls_name,
                float(confs[i]),
                img_w,
                img_h,
                normalized=normalized,
            )
        )
        out[-1]["native_class_index"] = cls_idx
    return out


def _emit_segmentation(
    r0: Any,
    names: dict[int, str],
    img_w: int,
    img_h: int,
    normalized: bool = False,
) -> list[dict]:
    out: list[dict] = []
    masks = getattr(r0, "masks", None)
    boxes = getattr(r0, "boxes", None)
    if masks is None or boxes is None:
        return out
    # ultralytics masks.xy 是 list[ndarray[N,2]], 每项一个 polygon 点列 (像素).
    polys_xy = masks.xy if hasattr(masks, "xy") else []
    confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf
    clss = (
        boxes.cls.cpu().numpy().astype(int)
        if hasattr(boxes.cls, "cpu")
        else boxes.cls.astype(int)
    )
    for i, poly in enumerate(polys_xy):
        pts = [(float(p[0]), float(p[1])) for p in poly]
        cls_idx = int(clss[i]) if i < len(clss) else 0
        cls_name = names.get(cls_idx, str(cls_idx))
        score = float(confs[i]) if i < len(confs) else 0.0
        item = _polygon_to_polygonlabels(
            pts, cls_name, score, img_w, img_h, normalized=normalized
        )
        if item is not None:
            out.append(item)
    return out


def _emit_keypoint(
    r0: Any, names: dict[int, str], img_w: int, img_h: int
) -> list[dict]:
    out: list[dict] = []
    kp = getattr(r0, "keypoints", None)
    boxes = getattr(r0, "boxes", None)
    if kp is None or boxes is None:
        return out
    # ultralytics keypoints.data: tensor[N,17,3] (x,y,v).
    data = kp.data.cpu().numpy() if hasattr(kp.data, "cpu") else kp.data
    confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf
    clss = (
        boxes.cls.cpu().numpy().astype(int)
        if hasattr(boxes.cls, "cpu")
        else boxes.cls.astype(int)
    )
    for i in range(len(data)):
        kp_xyv = [(float(p[0]), float(p[1]), float(p[2])) for p in data[i]]
        cls_idx = int(clss[i]) if i < len(clss) else 0
        cls_name = names.get(cls_idx, str(cls_idx))
        score = float(confs[i]) if i < len(confs) else 0.0
        out.append(_keypoints_to_keypointlabels(kp_xyv, cls_name, score, img_w, img_h))
    return out


def _emit_obb(r0: Any, names: dict[int, str], img_w: int, img_h: int) -> list[dict]:
    out: list[dict] = []
    obb = getattr(r0, "obb", None)
    if obb is None or len(obb) == 0:
        return out
    # ultralytics obb.xywhr: tensor[N,5] = cx, cy, w, h, rotation(弧度).
    xywhr = obb.xywhr.cpu().numpy() if hasattr(obb.xywhr, "cpu") else obb.xywhr
    confs = obb.conf.cpu().numpy() if hasattr(obb.conf, "cpu") else obb.conf
    clss = (
        obb.cls.cpu().numpy().astype(int)
        if hasattr(obb.cls, "cpu")
        else obb.cls.astype(int)
    )
    for i in range(len(xywhr)):
        cx, cy, w, h, rot = (float(v) for v in xywhr[i])
        cls_idx = int(clss[i])
        cls_name = names.get(cls_idx, str(cls_idx))
        out.append(
            _obb_to_rectanglelabels(
                cx, cy, w, h, rot, cls_name, float(confs[i]), img_w, img_h
            )
        )
    return out
