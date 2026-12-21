# RapidOCR 推理插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-rapidocr-plugin` 是基于 RapidOCR `3.9.0` 与 ONNX Runtime `1.23.2` 实现的 YOAO OCR 推理插件。插件遵循 YOAO ML Backend 协议 v2.2，将 `det -> cls -> rec` 流程拆分为可编排的原子模型与端到端复合模型。

## 能力与模型

| `/setup` 模型 ID | 任务 | 组合形态 | 输入 | 输出 | 可调参数 |
| --- | --- | --- | --- | --- | --- |
| `ocr-det` | `detect` | `atom` | `full_image` | `polygon` 文本框 | `box_thresh`（`0.5`）、`unclip_ratio`（`1.6`） |
| `ocr-rec` | `ocr` | `atom`（内置 `cls` 方向校正） | `crop` | `attributes.text`、`orientation`（`0`/`180`）、`language`（`universal`/`en`） | 无 |
| `ocr-e2e` | `ocr` | `composite`（`det -> cls -> rec`） | `full_image` | `polygon` + `text`、`orientation`、`language` | `box_thresh`（`0.5`）、`unclip_ratio`（`1.6`）、`text_score`（`0.5`） |

- 文本行方向分类（`cls`，0/180 度）内化在 `ocr-rec` 与 `ocr-e2e` 中，不单独暴露；平台编排也可将 `ocr-det` 与 `ocr-rec` 串联使用。
- 通过 `context.model_variants`（`{version, size, lang}`）选择变体，默认为 `v5` / `mobile` / `universal`：
  - **`ocr-det`**：PP-OCR `v5`（`mobile`、`server`）与 `v6`（`tiny`、`small`、`medium`），与语言无关。
  - **`ocr-rec` / `ocr-e2e`**：通用中英（`universal`）支持 `v5`（`mobile`、`server`）与 `v6`（`tiny`、`small`、`medium`）；英文（`en`）仅支持 `v5`（`mobile`）。
  - 内置 `cls` 按尺寸自动选择：`mobile`/`tiny`/`small` 使用 `mobile` 档，`server`/`medium` 使用 `server` 档。

## 许可证

第一方插件源码采用 [MIT](LICENSE) 许可证。上游 RapidOCR 及第三方依赖遵循各自许可。

[RapidOCR 模型许可声明](https://rapidai.github.io/RapidOCRDocs/main/en/model_licenses/)覆盖 `default_models.yaml` 中登记的模型。发布时按来源和 SHA-256 核对 13 个 ONNX 文件。使用时须遵守 Apache-2.0，并保留 PaddleOCR 归属与声明。离线包仍只允许附带 `PP-OCRv6_det_small.onnx` 和 `PP-OCRv6_rec_small.onnx`。
