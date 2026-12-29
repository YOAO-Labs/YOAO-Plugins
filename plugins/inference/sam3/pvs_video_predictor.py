"""SAM 3 PVS (Promptable Visual Segmentation) 视频追踪封装.

平行于 multiplex 的 video_predictor.py, 但走 **点/框 seed + memory 传播**(SAM2 式),
而非 text 开集检测:
    build_sam3_video_model → model.tracker (Sam3TrackerPredictor) + 嫁接 detector.backbone
      → init_state → add_new_points_or_box(obj_id, box/points) 逐对象播种
      → propagate_in_video → 每帧逐对象 mask(memory 跨帧跟随)

每个 obj_id 各自 seed, memory 逐对象跨帧跟随, **caller 指定 obj_id = 跨窗稳定身份**
(决策 #7 B-pvs: 分窗时下一窗用上一窗末帧框 + 同一 obj_id 重播种, 身份直接是 caller 账本)。
与 multiplex(text 开集、框不跨帧, 见 video_predictor.py)互补; 权重同 sam3.pt
(图像检测与 PVS tracker 共享 detector backbone, spike 已验加载正常 + 框跨帧传播)。

协议契约 (apps/api 侧后续接入):
    seeds 每条: {obj_id:int, bbox:{x,y,w,h}} 或 {obj_id:int, points:[[x,y,label],...]}, 归一化 [0,1]。
    返回 result 每条: {frame_index(源帧), instance_id(=obj_id), geometry, confidence, outside}。
"""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import torch

from yoao_plugin_sdk.inference.runtime import (
    DeviceUnavailableError,
    free_gpu_memory,
    is_device_error,
    require_gpu_device,
)
from yoao.contracts.protocol_v2 import MaskPromptPayload
from yoao_plugin_sdk.inference.mask_utils import decode_coco_rle
from sam3_plugin.runtime_config import checkpoint_dir, configured_device

# 复用 multiplex 封装里的通用几何/IO 静态工具(抽窗解码、mask→几何、临时目录清理),
# 避免重复实现; 这些与 multiplex 逻辑无关, 纯 OpenCV/几何。
from video_predictor import SAM3MultiplexVideoTracker, _to_numpy

logger = logging.getLogger("sam3-backend.pvs")


CHECKPOINT_DIR = checkpoint_dir()
_IMAGE_CKPT = os.path.join(CHECKPOINT_DIR, "sam3.pt")
# 单窗安全上限(帧)。PVS 是 SAM2 式 memory 传播(常驻 = memory bank + 当前帧, 非整窗特征),
# 显存应轻于 multiplex; 但 SAM3 1008² backbone 仍重。默认取 16 与 multiplex 齐, 阶段 B-pvs
# 用真机 VRAM 画像再调。runner 侧仍按 model_key 分窗。
DEFAULT_MAX_WINDOW_FRAMES = int(os.getenv("SAM3_PVS_MAX_WINDOW_FRAMES", "16"))
DEFAULT_MAX_CONTEXT_FRAMES = int(
    os.getenv("SAM3_PVS_MAX_CONTEXT_FRAMES", str(DEFAULT_MAX_WINDOW_FRAMES))
)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _is_cuda_failure(exc: BaseException) -> bool:
    return (
        is_device_error(exc)
        or isinstance(exc, torch.cuda.OutOfMemoryError)
        or "cuda" in f"{type(exc).__name__}: {exc}".lower()
    )


def _to_np_float(x: Any) -> np.ndarray | None:
    """转 numpy, 先 float() —— PVS tracker 跑 bf16 autocast, 输出是 bfloat16,
    numpy 不支持该 dtype, 直接 np.asarray 会 TypeError。"""
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "float"):
        x = x.float()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x)


class SessionState(str, Enum):
    """Explicit lifecycle state for a SAM3 PVS tracking session."""

    OPEN_PENDING_PREFLIGHT = "open_pending_preflight"
    OPEN_READY = "open_ready"
    CLOSING = "closing"
    CLOSED = "closed"
    FAILED = "failed"


@dataclass
class SAM3PVSSession:
    lo: int
    hi: int
    direction: str
    tmp_dir: str
    state: Any
    local_count: int
    status: SessionState = SessionState.OPEN_PENDING_PREFLIGHT

    @property
    def started(self) -> bool:
        return self.status is SessionState.OPEN_READY


class SAM3PVSVideoTracker:
    """SAM 3 PVS video predictor 封装(单模型, 无变体维)。

    权重在 __init__ build(冷启数十秒), 之后每个 job 起独立 session(init_state);
    session 结束即 reset_state 释放, 模型权重留给下个 job 复用(由 main.py 持有/idle 卸载)。
    """

    def __init__(
        self,
        *,
        max_window_frames: int = DEFAULT_MAX_WINDOW_FRAMES,
        max_context_frames: int = DEFAULT_MAX_CONTEXT_FRAMES,
    ) -> None:
        self.max_window_frames = max_window_frames
        self.cleanup_uncertain = False
        self.max_context_frames = max_context_frames
        self.device = require_gpu_device(configured_device())
        self.active_sessions = 0
        self._predictor = self._load_predictor()

    def _load_predictor(self):
        from sam3.model_builder import (  # type: ignore[import-not-found]
            build_sam3_video_model,
        )

        if not os.path.isfile(_IMAGE_CKPT):
            raise FileNotFoundError(_IMAGE_CKPT)
        logger.info("building sam3 PVS video predictor ckpt=%s", _IMAGE_CKPT)
        # tracker 内部仍有 CUDA-only 路径；显式锁定 GPU 并在设备失效时直接拒绝。
        prev_autocast = (
            torch.is_autocast_enabled("cuda") if torch.cuda.is_available() else False
        )
        try:
            with torch.cuda.device(self.device):
                model = build_sam3_video_model(
                    checkpoint_path=_IMAGE_CKPT,
                    # 图像/视频权重同容 sam3.pt, tracker 相关键齐, 但整包含非 tracker 键 →
                    # 非严格加载(与官方 notebook 及 multiplex 封装一致)。
                    strict_state_dict_loading=False,
                    device=self.device,
                )
        except Exception as exc:  # noqa: BLE001
            if is_device_error(exc):
                self.cleanup_uncertain = True
                free_gpu_memory()
                err = DeviceUnavailableError(
                    "SAM3 PVS video model requires a healthy CUDA device; "
                    "CPU fallback is not supported"
                )
                setattr(err, "cleanup_uncertain", True)
                raise err from exc
            if _is_cuda_failure(exc):
                self.cleanup_uncertain = True
                free_gpu_memory()
                setattr(exc, "cleanup_uncertain", True)
            raise
        from video_predictor import _release_leaked_bf16_autocast

        _release_leaked_bf16_autocast(model, previously_enabled=prev_autocast)
        predictor = model.tracker
        # 嫁接 detector 的 backbone 给 tracker(官方 notebook 配方: 二者共享视觉 backbone,
        # build 时 tracker.backbone 被剥离以省显存, 用前接回)。
        predictor.backbone = model.detector.backbone
        return predictor

    # ---------- 公开接口 ----------

    def propagate(
        self,
        video_path: str,
        from_frame: int,
        to_frame: int,
        direction: str,
        seeds: list[dict[str, Any]],
        output_geometry: str = "bbox",
    ) -> list[dict[str, Any]]:
        device_type = self.device.split(":", 1)[0]
        device_context = torch.cuda.device(self.device) if device_type == "cuda" else nullcontext()
        with device_context, torch.autocast(
            device_type=device_type,
            dtype=torch.bfloat16,
            enabled=device_type == "cuda",
        ):
            return self._propagate(
                video_path,
                from_frame,
                to_frame,
                direction,
                seeds,
                output_geometry,
            )

    def _propagate(
        self,
        video_path: str,
        from_frame: int,
        to_frame: int,
        direction: str,
        seeds: list[dict[str, Any]],
        output_geometry: str = "bbox",
    ) -> list[dict[str, Any]]:
        span = abs(to_frame - from_frame) + 1
        if span > self.max_window_frames:
            raise ValueError(
                f"video tracker window {span} frames exceeds "
                f"SAM3_PVS_MAX_WINDOW_FRAMES={self.max_window_frames}"
            )
        session = self.start_session(video_path, from_frame, to_frame, direction, seeds)
        try:
            return self._continue_session(
                session, from_frame, to_frame, output_geometry=output_geometry
            )
        finally:
            self.close_session(session)

    def start_session(
        self,
        video_path: str,
        span_start_frame: int,
        span_end_frame: int,
        direction: str,
        seeds: list[dict[str, Any]],
    ) -> SAM3PVSSession:
        if not seeds:
            raise ValueError("sam3 PVS tracker requires at least one seed")
        lo, hi = (
            min(span_start_frame, span_end_frame),
            max(span_start_frame, span_end_frame),
        )
        span = hi - lo + 1
        max_context_frames = getattr(self, "max_context_frames", self.max_window_frames)
        if span > max_context_frames:
            raise ValueError(
                f"video tracker context {span} frames exceeds "
                f"SAM3_PVS_MAX_CONTEXT_FRAMES={max_context_frames}"
            )
        if direction not in {"forward", "backward"}:
            raise ValueError(f"invalid tracker direction: {direction}")
        reverse = direction == "backward"
        seed_src_frame = hi if reverse else lo

        tmp_dir: str | None = None
        state = None
        self.active_sessions += 1
        try:
            tmp_dir = tempfile.mkdtemp(prefix="sam3pvs_")
            _fw, _fh, local_count = SAM3MultiplexVideoTracker._extract_window_jpegs(
                video_path, lo, hi, tmp_dir
            )
            if local_count != span:
                raise ValueError(
                    f"decoded {local_count}/{span} tracker context frames [{lo},{hi}]"
                )
            local_seed = max(0, min(seed_src_frame - lo, local_count - 1))

            device_type = self.device.split(":", 1)[0]
            device_context = torch.cuda.device(self.device) if device_type == "cuda" else nullcontext()
            with device_context, torch.autocast(
                device_type=device_type,
                dtype=torch.bfloat16,
                enabled=device_type == "cuda",
            ):
                state = self._predictor.init_state(
                    video_path=tmp_dir,
                    offload_video_to_cpu=True,
                    offload_state_to_cpu=True,
                )
                for seed in seeds:
                    self._add_seed(state, local_seed, seed, lo, local_count)
            return SAM3PVSSession(
                lo,
                hi,
                direction,
                tmp_dir,
                state,
                local_count,
                status=SessionState.OPEN_PENDING_PREFLIGHT,
            )
        except BaseException as exc:
            if (state is None and self.device != "cpu") or _is_cuda_failure(exc):
                self.cleanup_uncertain = True
            if isinstance(state, dict):
                state.clear()
            if tmp_dir is not None:
                SAM3MultiplexVideoTracker._cleanup_tmp(tmp_dir)
            free_gpu_memory()
            self.active_sessions = max(0, self.active_sessions - 1)
            raise

    def continue_session(
        self,
        session: SAM3PVSSession,
        from_frame: int,
        to_frame: int,
        *,
        output_geometry: str = "bbox",
    ) -> list[dict[str, Any]]:
        device_type = self.device.split(":", 1)[0]
        device_context = torch.cuda.device(self.device) if device_type == "cuda" else nullcontext()
        with device_context, torch.autocast(
            device_type=device_type,
            dtype=torch.bfloat16,
            enabled=device_type == "cuda",
        ):
            return self._continue_session(
                session, from_frame, to_frame, output_geometry=output_geometry
            )

    def _continue_session(
        self,
        session: SAM3PVSSession,
        from_frame: int,
        to_frame: int,
        *,
        output_geometry: str = "bbox",
    ) -> list[dict[str, Any]]:
        if session.status not in (
            SessionState.OPEN_PENDING_PREFLIGHT,
            SessionState.OPEN_READY,
        ):
            raise RuntimeError(
                f"cannot continue SAM3 PVS session in state {session.status.value}"
            )
        lo, hi = min(from_frame, to_frame), max(from_frame, to_frame)
        if lo < session.lo or hi > session.hi:
            raise ValueError("tracker window is outside context span")
        local_start = (hi if session.direction == "backward" else lo) - session.lo
        needs_preflight = session.status is SessionState.OPEN_PENDING_PREFLIGHT
        results: list[dict[str, Any]] = []
        try:
            for out in self._predictor.propagate_in_video(
                session.state,
                start_frame_idx=local_start,
                max_frame_num_to_track=hi - lo,
                reverse=session.direction == "backward",
                tqdm_disable=True,
                # 该 sam3 tracker 的 propagate 默认不跑 preflight, 需显式开启把逐对象
                # 临时 seed(temp_output_dict_per_obj)consolidate 进 cond_frame_outputs,
                # 否则报 "No points are provided"。
                propagate_preflight=needs_preflight,
            ):
                frame_idx, obj_ids, _low, video_masks, obj_scores = out
                local_idx = int(frame_idx)
                src_idx = local_idx + session.lo
                if not lo <= src_idx <= hi:
                    continue
                masks = _to_np_float(video_masks)  # [num_obj,1,H,W] logits (bf16→f32)
                scores = _to_np_float(obj_scores)
                ids = _to_numpy(obj_ids)
                id_list = ids.tolist() if ids is not None else list(obj_ids)
                for i, oid in enumerate(id_list):
                    mask = masks[i, 0] > 0 if masks.ndim == 4 else masks[i] > 0
                    geometry, outside = SAM3MultiplexVideoTracker._mask_geometry(
                        mask, output_geometry
                    )
                    if outside:
                        confidence = 0.0
                    elif scores is not None and i < len(scores):
                        confidence = _sigmoid(
                            float(np.asarray(scores[i]).reshape(-1)[0])
                        )
                    else:
                        confidence = 1.0
                    results.append(
                        {
                            "frame_index": src_idx,
                            "instance_id": str(int(oid)),
                            "geometry": geometry,
                            "confidence": confidence,
                            "outside": outside,
                        }
                    )
        except BaseException as exc:
            session.status = SessionState.FAILED
            if _is_cuda_failure(exc):
                self.cleanup_uncertain = True
            raise
        session.status = SessionState.OPEN_READY
        return results

    def close_session(self, session: SAM3PVSSession) -> None:
        if session.status in (SessionState.CLOSING, SessionState.CLOSED):
            return
        session.status = SessionState.CLOSING
        try:
            if isinstance(session.state, dict):
                session.state.clear()
            session.state = None
            SAM3MultiplexVideoTracker._cleanup_tmp(session.tmp_dir)
            free_gpu_memory()
            self.active_sessions = max(0, self.active_sessions - 1)
            session.status = SessionState.CLOSED
        except BaseException:
            self.cleanup_uncertain = True
            session.state = None
            session.status = SessionState.FAILED
            raise

    # ---------- 内部工具 ----------

    def _add_prompt(
        self, state: Any, frame_idx: int, obj_id: int, prompt: dict[str, Any]
    ) -> bool:
        """在指定(局部)帧对 obj_id 加一条 prompt(框或点)。框 = 归一化 xyxy; 点 =
        归一化 [x,y]+label(1 正 / 0 负)。无框无点返回 False(跳过)。"""
        mask_prompt = prompt.get("mask_prompt")
        if mask_prompt is not None:
            payload = MaskPromptPayload.model_validate(mask_prompt)
            height, width = payload.rle.size
            expected_height = int(state["video_height"])
            expected_width = int(state["video_width"])
            if (height, width) != (expected_height, expected_width):
                raise ValueError(
                    "mask_prompt size must match video frame "
                    f"{expected_height}x{expected_width}, got {height}x{width}"
                )
            decoded = decode_coco_rle(payload.rle.model_dump(mode="json"))
            mask = torch.from_numpy(
                np.frombuffer(decoded, dtype=np.uint8).reshape(height, width).copy()
            ).to(dtype=torch.bool)
            self._predictor.add_new_mask(
                inference_state=state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                mask=mask,
            )
            return True

        bbox = prompt.get("bbox")
        pts = prompt.get("points")
        if not bbox and not pts:
            return False

        box_t = None
        if bbox:
            x = float(bbox.get("x", 0.0))
            y = float(bbox.get("y", 0.0))
            w = float(bbox.get("w", bbox.get("width", 0.0)))
            h = float(bbox.get("h", bbox.get("height", 0.0)))
            box_t = torch.tensor([x, y, x + w, y + h], dtype=torch.float32)

        points_t = None
        labels_t = None
        if pts:
            points_t = torch.tensor(
                [[float(p[0]), float(p[1])] for p in pts], dtype=torch.float32
            )
            labels_t = torch.tensor(
                [int(p[2]) if len(p) > 2 else 1 for p in pts], dtype=torch.int32
            )

        self._predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            points=points_t,
            labels=labels_t,
            box=box_t,
            rel_coordinates=True,
        )
        return True

    def _add_seed(
        self,
        state: Any,
        local_seed: int,
        seed: dict[str, Any],
        lo: int,
        local_count: int,
    ) -> None:
        """把一条 seed 的 prompt(s) 按 obj_id 加进 state。

        - 多帧 (纠偏): seed["prompts"]=[{frame_index?, points?/bbox?/mask_prompt?}],
          各在其局部帧 (frame_index-lo) 播种，越界稳定拒绝；缺 frame_index 的落窗种子帧。
        - 单帧: seed 直接带 points/bbox/mask_prompt, 落窗种子帧 local_seed。
        """
        obj_id = int(seed["obj_id"])
        prompts = seed.get("prompts")
        if isinstance(prompts, list) and prompts:
            added = 0
            for p in prompts:
                if not isinstance(p, dict):
                    continue
                fi = p.get("frame_index")
                if fi is None:
                    local_f = local_seed
                else:
                    local_f = int(fi) - lo
                    if local_f < 0 or local_f >= local_count:
                        raise ValueError(
                            f"seed frame {fi} outside decoded window "
                            f"[{lo},{lo + local_count - 1}]"
                        )
                if self._add_prompt(state, local_f, obj_id, p):
                    added += 1
            if added == 0:
                raise ValueError(f"seed obj_id={obj_id} 的 prompts 无有效框/点/Mask")
        elif not self._add_prompt(state, local_seed, obj_id, seed):
            raise ValueError(
                f"seed for obj_id={obj_id} has neither bbox, points nor mask_prompt"
            )
