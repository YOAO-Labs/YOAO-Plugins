"""Rule-based read-only attribute QC sample plugin for YOAO plugin UI RPC."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
from os import environ
from platform import python_version
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from PIL import Image
from pydantic import BaseModel, Field
from yoao.contracts.protocol_v2 import BatchPredictResponse, PredictionResult, TaskItem
from yoao.contracts.protocol_v2.errors import LifecycleErrorCode, LifecycleHTTPError
from yoao.contracts.protocol_v2.lifecycle import (
    AdmissionScope,
    GPU_ADMISSION_TOKEN_HEADER,
    GPU_GENERATION_HEADER,
    GPU_HEALTH_CHALLENGE_HEADER,
    GPU_HEALTH_CHALLENGE_QUERY_PARAM,
    match_gpu_health_challenge,
)
from yoao.contracts.protocol_v2.predict import normalize_context_task
from yoao.contracts.protocol_v2.version import PROTOCOL_VERSION
from yoao_plugin_sdk.inference.authoring.image import fetch_image
from yoao_plugin_sdk.inference.runtime.gpu_lifecycle import ManagedGpuLifecycle
from yoao_plugin_sdk.inference.runtime.managed_pool import (
    BuildArtifact,
    ManagedBuildTimeout,
    ManagedLruPool,
    ManagedPoolBusyError,
    run_blocking_until_complete,
)
from yoao_plugin_sdk.inference.runtime.plugin_service import (
    direct_plugin_setup_fields,
    install_plugin_service,
    plugin_lifecycle_options,
    plugin_setup_fields,
    register_plugin_rpc_handlers,
)
from yoao_plugin_sdk.proposals import (
    bbox_candidate,
    patch_selected_attributes_bundle,
    polygon_candidate,
    propose_candidates_bundle,
)
from yoao_plugin_sdk.ui_view import (
    action_bar,
    alert,
    focus_annotation,
    form,
    invoke_rpc,
    metric_item,
    metric_row,
    section,
    seek_frame,
    table,
    table_column,
    table_row,
    ui_view,
)

PLUGIN_ID = "yoao.sample.attribute-qc"
PLUGIN_VERSION = "1.1.0"

FILTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label_filter": {
            "type": "string",
            "title": "按类别筛选",
            "maxLength": 64,
        },
        "only_missing": {
            "type": "boolean",
            "title": "仅显示缺项",
            "default": True,
        },
    },
    "additionalProperties": False,
}


def inspect_required_attributes(envelope: dict[str, Any]) -> dict[str, Any]:
    """Inspect authorized annotation summaries against required label attributes."""
    task = envelope.get("task") or {}
    selection = envelope.get("selection") or {}
    rpc_input = envelope.get("input") or {}
    label_filter = str(rpc_input.get("label_filter") or "").strip()
    only_missing = bool(rpc_input.get("only_missing", True))

    required_by_label: dict[str, list[str]] = {}
    for item in task.get("label_schema") or []:
        if not isinstance(item, dict):
            continue
        label_name = str(item.get("name") or "").strip()
        if not label_name:
            continue
        req_attrs = [
            str(attr["name"])
            for attr in (item.get("attributes") or [])
            if isinstance(attr, dict)
            and attr.get("required") is True
            and isinstance(attr.get("name"), str)
            and attr["name"].strip()
        ]
        required_by_label[label_name] = req_attrs

    annotations = selection.get("annotations") or []
    checked_count = 0
    missing_ann_count = 0
    total_missing_fields = 0
    rows: list[dict[str, Any]] = []
    first_issue_frame: int | None = None

    for ann in annotations:
        if not isinstance(ann, dict):
            continue
        label_name = str(ann.get("label") or "")
        if label_filter and label_name != label_filter:
            continue
        checked_count += 1
        req_attrs = required_by_label.get(label_name, [])
        attrs = ann.get("attributes") if isinstance(ann.get("attributes"), dict) else {}
        missing = [
            attr_name
            for attr_name in req_attrs
            if attr_name not in attrs
            or attrs[attr_name] is None
            or (isinstance(attrs[attr_name], str) and not attrs[attr_name].strip())
        ]
        if missing:
            missing_ann_count += 1
            total_missing_fields += len(missing)
        if only_missing and not missing:
            continue

        ann_id = str(ann.get("id") or "")
        frame_index = ann.get("frame_index")
        valid_frame = frame_index if type(frame_index) is int and frame_index >= 0 else None
        if missing and first_issue_frame is None and valid_frame is not None:
            first_issue_frame = valid_frame

        row_action = (
            focus_annotation("定位", ann_id, frame_index=valid_frame)
            if ann_id
            else None
        )
        rows.append(
            table_row(
                ann_id or f"row-{checked_count}",
                {
                    "label": label_name or "-",
                    "frame": valid_frame if valid_frame is not None else "-",
                    "missing": ", ".join(missing) if missing else "完整",
                },
                action=row_action,
                tone="danger" if missing else "positive",
            )
        )

    pass_rate = (
        100
        if checked_count == 0
        else round(((checked_count - missing_ann_count) / checked_count) * 100)
    )
    actions: list[dict[str, Any]] = [
        invoke_rpc(
            "重新检查",
            "inspect_required_attributes",
            input={"only_missing": only_missing, **({"label_filter": label_filter} if label_filter else {})},
            style="primary",
        )
    ]
    if first_issue_frame is not None:
        actions.append(seek_frame(f"跳至第 {first_issue_frame} 帧", first_issue_frame))

    nodes: list[dict[str, Any]] = [
        metric_row(
            [
                metric_item("已检查标注", checked_count),
                metric_item(
                    "缺项标注",
                    missing_ann_count,
                    tone="danger" if missing_ann_count > 0 else "positive",
                ),
                metric_item("缺少字段数", total_missing_fields),
                metric_item("完整率", pass_rate, unit="%", tone="positive" if pass_rate == 100 else "caution"),
            ]
        ),
        action_bar(actions),
        section(
            "缺项明细",
            [
                alert(
                    "全部已检查标注均满足必填属性要求",
                    tone="positive",
                )
                if missing_ann_count == 0
                else alert(
                    f"发现 {missing_ann_count} 条标注缺少必填属性",
                    tone="caution",
                    message="点击行内「定位」按钮可直接聚焦对应标注。",
                ),
                table(
                    [
                        table_column("label", "类别"),
                        table_column("frame", "帧", align="right", mono=True),
                        table_column("missing", "缺少属性"),
                    ],
                    rows[:200],
                    empty_text="暂无缺项记录",
                ),
            ],
        ),
        form(
            "filter_issues",
            FILTER_SCHEMA,
            title="筛选条件",
            submit_label="应用筛选",
            initial_values={
                "only_missing": only_missing,
                **({"label_filter": label_filter} if label_filter else {}),
            },
        ),
    ]
    return ui_view(
        nodes,
        title="必填属性质检",
        summary=f"上下文 {envelope.get('context', '-')} · 共 {selection.get('total_task_annotations', checked_count)} 条标注",
        allowed_methods=("inspect_required_attributes", "filter_issues"),
    )


def propose_missing_attributes(envelope: dict[str, Any]) -> dict[str, Any]:
    """Propose editable attribute patches for missing required attributes on selected annotation."""
    task = envelope.get("task") or {}
    selection = envelope.get("selection") or {}
    selected = selection.get("selected_annotation")
    if not isinstance(selected, dict) or not selected.get("id"):
        raise ValueError("请先在画布或列表中选中一条需要补齐属性的标注")
    label_name = str(selected.get("label") or "")
    current_attrs = (
        selected.get("attributes") if isinstance(selected.get("attributes"), dict) else {}
    )
    suggested: dict[str, Any] = {}
    for item in task.get("label_schema") or []:
        if not isinstance(item, dict) or str(item.get("name") or "") != label_name:
            continue
        for attr in item.get("attributes") or []:
            if not isinstance(attr, dict) or attr.get("required") is not True:
                continue
            aname = str(attr.get("name") or "").strip()
            if not aname:
                continue
            cur = current_attrs.get(aname)
            if cur is None or (isinstance(cur, str) and not cur.strip()):
                options = attr.get("options") if isinstance(attr.get("options"), list) else []
                if options:
                    suggested[aname] = options[0]
                elif attr.get("type") == "boolean":
                    suggested[aname] = False
                elif attr.get("type") == "number":
                    suggested[aname] = 0
                else:
                    suggested[aname] = "verified"
    if not suggested:
        for item in task.get("label_schema") or []:
            if not isinstance(item, dict) or str(item.get("name") or "") != label_name:
                continue
            for attr in item.get("attributes") or []:
                if not isinstance(attr, dict):
                    continue
                aname = str(attr.get("name") or "").strip()
                options = attr.get("options") if isinstance(attr.get("options"), list) else []
                if aname and options:
                    cur = current_attrs.get(aname)
                    suggested[aname] = options[1] if len(options) > 1 and cur == options[0] else options[0]
                    break
    if not suggested:
        raise ValueError("当前选中标注暂无可建议的必填属性")
    return patch_selected_attributes_bundle(
        str(selected["id"]),
        int(selected["version"]),
        suggested,
        request_id=str(envelope.get("request_id") or ""),
        source_revision=str(envelope.get("source_revision") or ""),
        reason="按项目标签必填配置建议补齐缺失属性（需人工确认）",
        title="必填属性补齐建议",
    )


def propose_sample_candidates(envelope: dict[str, Any]) -> dict[str, Any]:
    """Propose rule-based normalized geometry candidates for current image or video frame."""
    task = envelope.get("task") or {}
    rpc_input = envelope.get("input") or {}
    raw_count = rpc_input.get("count", 2)
    count = raw_count if type(raw_count) is int and 1 <= raw_count <= 500 else 2
    labels = [
        str(item["name"])
        for item in (task.get("label_schema") or [])
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip()
    ]
    target_label = labels[0] if labels else "person"
    is_video = task.get("file_type") == "video"
    frame_index = task.get("frame_index") if is_video and type(task.get("frame_index")) is int else (0 if is_video else None)

    candidates: list[dict[str, Any]] = []
    if count == 2:
        candidates.append(
            bbox_candidate(
                "rule-bbox-1",
                target_label,
                x=0.12,
                y=0.16,
                w=0.22,
                h=0.26,
                score=0.94,
                frame_index=frame_index,
                summary="规则建议框 #1",
            )
        )
        candidates.append(
            polygon_candidate(
                "rule-poly-2",
                target_label,
                points=[[0.56, 0.2], [0.76, 0.2], [0.78, 0.44], [0.54, 0.44]],
                score=0.89,
                frame_index=frame_index,
                summary="规则建议多边形 #2",
            )
        )
    else:
        cols = 25
        rows = max(1, (count + cols - 1) // cols)
        cell_w = 0.9 / cols
        cell_h = 0.9 / rows
        for idx in range(count):
            r = idx // cols
            c = idx % cols
            candidates.append(
                bbox_candidate(
                    f"rule-cand-{idx + 1}",
                    target_label,
                    x=round(0.04 + c * cell_w, 5),
                    y=round(0.04 + r * cell_h, 5),
                    w=round(cell_w * 0.72, 5),
                    h=round(cell_h * 0.72, 5),
                    score=0.9,
                    frame_index=frame_index,
                )
            )
    return propose_candidates_bundle(
        candidates,
        request_id=str(envelope.get("request_id") or ""),
        source_revision=str(envelope.get("source_revision") or ""),
        title="规则候选几何提案",
        summary=f"共生成 {len(candidates)} 条候选（需人工确认采纳）",
    )


MODEL_ID = "attribute-qc-rules"
POOL_ID = "rules"
POOL_CAP = 4


class _BatchRequest(BaseModel):
    tasks: list[TaskItem] = Field(min_length=1)
    context: dict[str, Any] = Field(default_factory=dict)


def _inspect_image(source: str, allowed_hosts: tuple[str, ...]) -> dict[str, Any]:
    with fetch_image(source, allowed_hosts) as image:
        return {
            "width": image.width,
            "height": image.height,
            "uniform_color": all(low == high for low, high in image.getextrema()),
        }


def create_app() -> FastAPI:
    options = plugin_lifecycle_options()
    if options and not options["terminal_cpu_enabled"]:
        raise RuntimeError("Attribute QC requires a CPU deployment")
    topology = {POOL_ID: {"cap": POOL_CAP}}
    versions = {"python": python_version()}
    identity = {"plugin_id": PLUGIN_ID, "version": PLUGIN_VERSION}
    setup_fields = plugin_setup_fields(topology, versions) or direct_plugin_setup_fields(
        **identity, pool_topology=topology, runtime_versions=versions, device="cpu"
    )
    if setup_fields["plugin_identity"] != identity:
        raise RuntimeError("Attribute QC identity differs from deployment")
    image_hosts = tuple(
        host.strip() for host in environ.get("YOAO_PLUGIN_IMAGE_HOSTS", "").split(",") if host.strip()
    )
    pool = ManagedLruPool(
        POOL_CAP,
        lambda _: BuildArtifact(_inspect_image),
        str,
        lambda: None,
        device_of=lambda _: "cpu",
        pool_name=POOL_ID,
    )
    lifecycle = ManagedGpuLifecycle(pool, verify_keyring={}, pool_id=POOL_ID, **options)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            await lifecycle.shutdown()

    app = FastAPI(title="YOAO Attribute QC Sample Plugin", version=PLUGIN_VERSION, lifespan=lifespan)
    install_plugin_service(app, lambda: lifecycle)

    def lifecycle_rpc(handler: Callable[[dict[str, Any]], dict[str, Any]]):
        async def invoke(envelope: dict[str, Any]) -> dict[str, Any]:
            operation = await lifecycle.begin_maintenance()
            try:
                return handler(envelope)
            finally:
                await operation.close()

        return invoke

    register_plugin_rpc_handlers(
        app,
        {
            "inspect_required_attributes": lifecycle_rpc(inspect_required_attributes),
            "filter_issues": lifecycle_rpc(inspect_required_attributes),
        },
        proposal_handlers={
            "propose_missing_attributes": lifecycle_rpc(propose_missing_attributes),
            "propose_sample_candidates": lifecycle_rpc(propose_sample_candidates),
        },
        allowed_methods=(
            "inspect_required_attributes",
            "filter_issues",
        ),
    )

    @app.get("/health")
    async def health(request: Request, response: Response) -> dict[str, Any]:
        challenge = match_gpu_health_challenge(
            request.headers.getlist(GPU_HEALTH_CHALLENGE_HEADER),
            request.query_params.getlist(GPU_HEALTH_CHALLENGE_QUERY_PARAM),
        )
        response.headers["Cache-Control"] = "no-store"
        if challenge is not None:
            response.headers[GPU_HEALTH_CHALLENGE_HEADER] = challenge
        snapshot, residency = await lifecycle.snapshot_and_residency()
        return {
            "ok": True,
            "status": "ok",
            "ready": True,
            "model_version": PLUGIN_VERSION,
            "loaded": snapshot["current_size"] > 0,
            "pool": {key: snapshot[key] for key in ("cap", "current_size", "loaded_keys", "last_evict")},
            "pool_topology": topology,
            "compute": {
                "device": "cpu",
                "configured_device": "cpu",
                "effective_device": "cpu",
                "cpu_fallback_supported": False,
            },
            "residency": residency.model_dump(mode="json"),
        }

    @app.get("/setup")
    async def setup() -> dict[str, Any]:
        return {
            **setup_fields,
            "protocol_version": PROTOCOL_VERSION,
            "task_contract_revision": 1,
            "model_version": PLUGIN_VERSION,
            "models": [
                {
                    "id": MODEL_ID,
                    "task": "classify",
                    "is_interactive": False,
                    "supported_prompts": ["none"],
                    "supported_inputs": ["full_image"],
                    "supported_geometric_outputs": [],
                    "resource_profile": {"device": "cpu"},
                }
            ],
        }

    @app.post("/predict", response_model_exclude_none=True)
    async def predict(body: _BatchRequest, request: Request) -> BatchPredictResponse:
        if GPU_GENERATION_HEADER in request.headers or GPU_ADMISSION_TOKEN_HEADER in request.headers:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        operation = await lifecycle.begin_workload(
            AdmissionScope.PREDICT, generation_header=None, token=None
        )
        try:
            try:
                context = normalize_context_task(body.context, model_task="classify")
                if context.get("model_id", MODEL_ID) != MODEL_ID:
                    raise ValueError("Unknown Attribute QC model")
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            results = []
            async with pool.borrow(MODEL_ID) as rule:
                for task in body.tasks:
                    try:
                        facts = await run_blocking_until_complete(
                            rule.resource, task.file_path, image_hosts
                        )
                    except (ValueError, OSError, Image.DecompressionBombError, httpx.HTTPError) as exc:
                        raise HTTPException(status_code=422, detail="Unable to read task image") from exc
                    results.append(
                        PredictionResult(
                            task=task.id,
                            score=float(not facts["uniform_color"]),
                            model_version=PLUGIN_VERSION,
                            meta=facts,
                        )
                    )
            return BatchPredictResponse(results=results)
        except ManagedBuildTimeout as exc:
            raise HTTPException(status_code=503, detail="Attribute QC rules are loading") from exc
        except ManagedPoolBusyError as exc:
            raise HTTPException(status_code=503, detail="Attribute QC rules are unavailable") from exc
        finally:
            await operation.close()

    return app


app = create_app()
