# Grounded-SAM2 Inference Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-grounded-sam2-plugin` is an open-vocabulary detection, interactive image segmentation, and stateful video tracking plugin for YOAO built on GroundingDINO and SAM 2.1 (`IDEA-Research/Grounded-SAM-2`). It implements YOAO ML Backend protocol v2.2 with separate image and video model pools.

## Capabilities and models

| `/setup` model ID | Task | Composition | Prompts | Inputs | Outputs |
| --- | --- | --- | --- | --- | --- |
| `grounded-sam2-detection` | `detect` | `atom` (DINO) | `text` | `full_image`, `crop` | `bbox` |
| `grounded-sam2-segmentation` | `segment` | `composite` (DINO + SAM 2.1) | `text` | `full_image`, `crop` | `polygon` (`mask` / `both`) |
| `grounded-sam2-interactive-seg` | `interactive_seg` | `atom` (SAM 2.1, interactive) | `point`, `interactive_box`, `mask`, `scribble` | `full_image` + prompts | `polygon`, `mask` (multimask candidates and low-res logits) |
| `grounded-sam2-box-seg` | `segment` | `atom` (SAM 2.1, batchable) | `bbox` | `bbox_prompt`, `full_image` | `polygon` |
| `grounded-sam2-tracker` | `tracker` | `composite` (SAM 2.1 Video, interactive) | `point`, `bbox`, `correction_frame` | `video` + prompts | `bbox`, `polygon`, `mask` (forward/reverse window tracking) |

- **SAM 2.1 variants** (`sam_variant`): `tiny` (default), `small`, `base_plus`, `large` (`sam2.1_hiera_{tiny,small,base_plus,large}.pt`).
- **GroundingDINO variants** (`dino_variant`): `T` (default, `groundingdino_swint_ogc.pth`) and `B` (`groundingdino_swinb_cogcoor.pth`).
- Image models load both SAM 2.1 and GroundingDINO; the video tracker uses only the selected SAM 2.1 checkpoint in a dedicated video model pool with persistent session contexts.

## License

First-party plugin code is licensed under [MIT](LICENSE). Upstream SAM 2 and GroundingDINO code in `vendor/grounded-sam-2` retains Apache-2.0, and the container retains upstream notices (including the BSD-3-Clause `cctorch` notice) under `/usr/share/licenses/grounded-sam2-vendor`.

Model cards for SAM 2.1, GroundingDINO, and `google-bert/bert-base-uncased` declare Apache-2.0; operators must independently verify model and third-party dependency terms before use or redistribution.
