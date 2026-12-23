# LabelMe JSON 格式适配器插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao.format.labelme-json`（`format_id: "labelme-json"`，版本 `3.0.0`）是零依赖的 Node.js（`>=20`）原生 ESM 格式适配器插件，实现 `yoao-format-adapter/stdio-v1` 协议与 `yoao-extension-manifest/v1` 清单规范。

插件通过流式 NDJSON stdio 协议完成 LabelMe JSON 与 YOAO 标准标注之间的双向转换，由 YOAO 宿主按需拉起为短生命周期本地子进程，无需常驻 HTTP 服务、Docker 镜像、鉴权令牌或网络访问，也不持有平台凭据。

## 能力说明

- **扩展点与协议**：`format_adapter`（`yoao-format-adapter/stdio-v1`）
- **启动入口**：`["node", "src/main.mjs"]`
- **分组信息**：`group: "labelme"`（`LabelMe` — LabelMe JSON desktop annotation format）
- **支持能力**：`import`、`export`
- **媒体类型**：`image`
- **支持的几何类型**：
  - `import`：接受 `.json` 与 `.ndjson`（`import.accept: [".json", ".ndjson"]`），支持以有界内存流式解析单个 LabelMe JSON 对象、JSON 对象数组（`[{...}, {...}]`）及 NDJSON 文件。将 LabelMe `rectangle`（2 点）转为 `bbox`、`polygon`（不少于 3 点）转为 `polygon`，归一化至 `[0, 1]` 坐标并应用显式标签映射。
  - `export`：逐任务流式将 YOAO 的 `bbox` 与 `polygon` 渲染为 LabelMe JSON（`version: "5.0.0"`、`imageData: null`），无需在内存中缓存全量导出任务。小于等于 `256 KiB` 的文件输出为 UTF-8 `file` 帧；大于 `256 KiB` 的文件按 `256 KiB` 原始字节分片输出为 Base64 `file_chunk` 帧。
- **导入选项（`import.options`）**：`ignore_unsupported_shapes`（布尔值，默认 `true`），跳过 `rectangle` 与 `polygon` 之外的图形并返回告警；设为 `false` 时直接报错拒绝。
- **导出选项（`export.options`）**：`include_images`（布尔值，默认 `false`），开启后为带 `task_id` 的任务输出目标路径为 `images/<stem>.<ext>` 的 `media_ref` 帧，并将对应 JSON 中的 `imagePath` 设为该相对路径，便于 LabelMe 桌面端直接打开图像。

## Stdio 协议（`yoao-format-adapter/stdio-v1`）

宿主通过环境变量传入 `YOAO_FORMAT_INPUT_DIR`、`YOAO_FORMAT_OUTPUT_DIR` 和 `YOAO_FORMAT_PACKAGE_DIR`，通过 `stdin` 写入 NDJSON 帧，从 `stdout` 读取 NDJSON 帧；所有诊断日志仅输出到 `stderr`。

| 操作 | Stdin 帧 | Stdout 帧 |
| --- | --- | --- |
| `parse_import` | `meta`（包含 `YOAO_FORMAT_INPUT_DIR` 内的相对路径 `input_handle`），随后 `end` | 流式 `item` 帧，最后 `end`（`{"summary":{"item_count":N}}`） |
| `render_export` | `meta`、流式 `task` 帧，最后 `end` | 流式可选 `media_ref` 帧与 `file` / `file_chunk` 帧，最后 `end`（`{"summary":{"file_count":F,"media_ref_count":M}}`） |

发生错误时，进程向 `stdout` 输出 `{"type":"error","code":"...","message":"..."}`，将诊断详情写入 `stderr`，并以非零退出码退出。

## 许可证

采用 [MIT](../../../LICENSE) 许可证。
