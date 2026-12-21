# RapidOCR Inference Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-rapidocr-plugin` is an ONNX-based OCR inference plugin for YOAO built on RapidOCR `3.9.0` and ONNX Runtime `1.23.2`. It splits the `det -> cls -> rec` pipeline into reusable atomic models and an end-to-end composite model under YOAO ML Backend protocol v2.2.

## Capabilities and models

| `/setup` model ID | Task | Composition | Input | Output | Tunable parameters |
| --- | --- | --- | --- | --- | --- |
| `ocr-det` | `detect` | `atom` | `full_image` | `polygon` text regions | `box_thresh` (`0.5`), `unclip_ratio` (`1.6`) |
| `ocr-rec` | `ocr` | `atom` (runs internal `cls` orientation) | `crop` | `attributes.text`, `orientation` (`0`/`180`), `language` (`universal`/`en`) | None |
| `ocr-e2e` | `ocr` | `composite` (`det -> cls -> rec`) | `full_image` | `polygon` + `text`, `orientation`, `language` | `box_thresh` (`0.5`), `unclip_ratio` (`1.6`), `text_score` (`0.5`) |

- Textline orientation (`cls`, 0/180 degrees) is built into `ocr-rec` and `ocr-e2e` rather than exposed as a separate model. Platforms can also chain `ocr-det` into `ocr-rec` in a multi-stage pipeline.
- Select model variants via `context.model_variants` (`{version, size, lang}`; defaults to `v5`, `mobile`, `universal`):
  - **`ocr-det`**: PP-OCR `v5` (`mobile`, `server`) and `v6` (`tiny`, `small`, `medium`), language-agnostic.
  - **`ocr-rec` / `ocr-e2e`**: `universal` (Chinese and English) supports `v5` (`mobile`, `server`) and `v6` (`tiny`, `small`, `medium`); `en` (English) supports `v5` (`mobile`) only.
  - Internal `cls` selects `mobile` for `mobile`/`tiny`/`small` and `server` for `server`/`medium`.

## License

First-party plugin code is licensed under [MIT](LICENSE). Upstream RapidOCR and third-party dependencies follow their own licenses.

[RapidOCR's model license notice](https://rapidai.github.io/RapidOCRDocs/main/en/model_licenses/) covers the models listed in `default_models.yaml`. The release build matches all 13 ONNX files by source and SHA-256. Follow Apache-2.0 and preserve PaddleOCR attribution and notices. The offline bundle policy still permits only `PP-OCRv6_det_small.onnx` and `PP-OCRv6_rec_small.onnx`.
