"""Rule-based read-only attribute QC sample plugin for YOAO plugin UI RPC."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from yoao_plugin_sdk.inference.runtime.plugin_service import (
    install_plugin_service,
    plugin_setup_fields,
    register_plugin_rpc_handlers,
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
PLUGIN_VERSION = "1.0.0"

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


class _RuleOnlyLifecycle:
    boot_id = "rule-only-attribute-qc"

    async def terminal_drain(self, **_kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "drained": True}


_lifecycle = _RuleOnlyLifecycle()


def create_app() -> FastAPI:
    app = FastAPI(title="YOAO Attribute QC Sample Plugin", version=PLUGIN_VERSION)
    install_plugin_service(app, lambda: _lifecycle)
    register_plugin_rpc_handlers(
        app,
        {
            "inspect_required_attributes": inspect_required_attributes,
            "filter_issues": inspect_required_attributes,
        },
        allowed_methods=("inspect_required_attributes", "filter_issues"),
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "status": "ok", "loaded": True, "compute": {"device": "cpu"}}

    @app.get("/setup")
    async def setup() -> dict[str, Any]:
        base: dict[str, Any] = {
            "protocol_version": "2.0",
            "model_version": PLUGIN_VERSION,
            "plugin_identity": {"plugin_id": PLUGIN_ID, "version": PLUGIN_VERSION},
            "pool_topology": {"rules": {"cap": 4}},
            "runtime_info": {"device": "cpu", "runtime_versions": {"python": "3.12"}},
            "models": [
                {
                    "id": "attribute-qc-rules",
                    "task": "classify",
                    "is_interactive": False,
                    "supported_prompts": ["none"],
                    "supported_inputs": ["full_image"],
                    "supported_geometric_outputs": [],
                }
            ],
        }
        base.update(
            plugin_setup_fields(
                {"rules": {"cap": 4}},
                {"python": "3.12"},
            )
        )
        return base

    @app.post("/predict")
    async def predict(body: dict[str, Any]) -> dict[str, Any]:
        tasks = body.get("tasks") or []
        return {
            "results": [
                {"task_id": str(t.get("id") or ""), "result": [], "score": 1.0}
                for t in tasks
                if isinstance(t, dict)
            ],
            "model_version": PLUGIN_VERSION,
        }

    return app


app = create_app()
