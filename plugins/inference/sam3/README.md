# SAM3 Inference Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-sam3-plugin` is a GPU-only inference plugin for YOAO built on SAM 3 and SAM 3.1 (`facebookresearch/sam3`). It implements YOAO ML Backend protocol v2.2 for text-prompted detection and segmentation, interactive image segmentation, interactive video tracking (PVS), and multiplex text video tracking.

## Capabilities and models

| `/setup` model ID | Task | Composition | Prompts | Inputs | Outputs | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- |
| `sam3-detection` | `detect` | `atom` | `text` (PCS) | `full_image`, `crop` | `bbox` | `checkpoints/sam3.pt` |
| `sam3-segmentation` | `segment` | `composite` | `text` (PCS) | `full_image`, `crop` | `bbox`, `polygon` (`mask` / `both`) | `checkpoints/sam3.pt` |
| `sam3-interactive-seg` | `interactive_seg` | `atom` (interactive) | `point`, `interactive_box`, `mask`, `scribble`, `exemplar` | `full_image` + prompts | `polygon`, `mask` (multimask candidates and low-res logits) | `checkpoints/sam3.pt` |
| `sam3-video-interactive-tracker` | `tracker` | `composite` (PVS, interactive) | `point`, `interactive_box`, `correction_frame` | `video` + prompts | `bbox`, `polygon`, `mask` (forward/reverse tracking) | `checkpoints/sam3.pt` |
| `sam3-video-tracker` | `tracker` | `composite` (SAM 3.1 multiplex) | `text` | `video` | `bbox`, `polygon`, `mask` | `checkpoints/sam3.1_multiplex.pt` |

- All five models use `model_variant=sam3`. BPE vocabulary assets are packaged inside the upstream `sam3` package; local checkpoints do not require extra Hugging Face config files.
- Video tracking responses return whole-window JSON. Persistent PVS session contexts are bound to the active PVS pool entry and invalidated on idle unload, eviction, or terminal drain.

## License

First-party plugin code is licensed under [MIT](LICENSE). The upstream `facebookresearch/sam3` submodule and model weights (`facebook/sam3` and `facebook/sam3.1`) are governed by the **SAM License**, not MIT.

Administrators must independently obtain gated access and review and comply with the SAM License (including redistribution conditions and required notices) before distributing source, images, or weights.
