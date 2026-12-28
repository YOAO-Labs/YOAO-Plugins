# YOAO Plugins

English | [简体中文](README.zh-CN.md)

Official plugin repository for YOAO (You Only Annotate Once), maintaining the platform's inference, trainer, format adapter, and theme plugins.

The plugin development SDK and shared inference runtime live in [YOAO-Labs/Plugin-SDK](https://github.com/YOAO-Labs/Plugin-SDK). Each plugin directory provides `README.md` / `README.zh-CN.md` for the plugin overview and `INSTALL.md` / `INSTALL.zh-CN.md` for installation and configuration.

## Publish inference packages for uv

Run **Actions → Plugin Python acceptance** on `main` with **publish_catalog** selected (optionally pass `plugins`, e.g. `rapidocr`, to package only changed plugins incrementally). The workflow builds the selected plugins from the commit and verifies the catalog and archives. After plugin tests pass, it publishes a `catalog-YYYY.MM.DD` Release, downloads the public assets anonymously to compare byte-for-byte, and updates `catalog-index.json` directly on `main` (or opens a PR if `direct_commit_catalog=false`). Unchanged plugins remain pinned to their existing Release URLs.

Pushes, PRs and manual runs without **publish_catalog** only produce a preview. The `uv-packages` artifact contains `release/` (ZIPs and `SHA256SUMS`) and `catalog/` (the catalog changes and target dependency locks). The workflow installs RapidOCR CPU on Linux amd64 and checks dependency resolution for the other targets. It does not test GPU inference.

Archives contain the plugin wheel and, for RapidOCR, a copy of the Apache-2.0 runtime with its bundled models removed. First-party SDKs (`yoao-sdk` and `yoao-plugin-sdk`) and third-party dependencies are hash-locked in `requirements.lock` and resolved directly from PyPI / PyTorch indexes. Target machines still need access to locked dependencies. YOLO CPU and CUDA share a PyTorch lock that includes CUDA dependencies. Install the service first. In the instance details, select the model variants you need and confirm the applicable licenses before downloading. A cache hit grants neither access nor redistribution rights.

CUDA services verify the allocated GPU and measure memory release at startup. The first signed load of each model also measures two cold load and unload cycles. A failed check blocks inference instead of switching to CPU.

## Repository contents

### Inference plugins (`plugins/inference/`)

| Plugin | Install | Description |
| --- | --- | --- |
| [LibreYOLO](plugins/inference/libreyolo/README.md) | [Install Guide](plugins/inference/libreyolo/INSTALL.md) | Object detection inference plugin based on LibreYOLO (YOLOv9), with no Ultralytics dependency |
| [Ultralytics YOLO](plugins/inference/ultralytics-yolo/README.md) | [Install Guide](plugins/inference/ultralytics-yolo/INSTALL.md) | Multi-task inference plugin based on Ultralytics YOLO supporting detection, instance segmentation, pose estimation, oriented bounding boxes (OBB), open-vocabulary detection and segmentation, visual exemplar prompts, and video tracking |
| [RapidOCR](plugins/inference/rapidocr/README.md) | [Install Guide](plugins/inference/rapidocr/INSTALL.md) | ONNX-based OCR inference plugin built on RapidOCR for text detection, text recognition, and end-to-end OCR |
| [ONNX Tools](plugins/inference/onnxtools/README.md) | [Install Guide](plugins/inference/onnxtools/INSTALL.md) | Two-stage vehicle attribute inference plugin built on ONNX Tools for vehicle detection and vehicle type and color classification |
| [Grounded-SAM2](plugins/inference/grounded-sam2/README.md) | [Install Guide](plugins/inference/grounded-sam2/INSTALL.md) | Open-vocabulary detection, interactive image segmentation, and video tracking plugin based on GroundingDINO and SAM 2.1 |
| [SAM3](plugins/inference/sam3/README.md) | [Install Guide](plugins/inference/sam3/INSTALL.md) | Text-prompted detection and segmentation, interactive image segmentation, and video tracking plugin based on SAM 3 and SAM 3.1 |

### Trainer plugins (`plugins/trainer/`)

| Plugin | Install | Description |
| --- | --- | --- |
| [Ultralytics YOLO](plugins/trainer/ultralytics-yolo/README.md) | [Install Guide](plugins/trainer/ultralytics-yolo/INSTALL.md) | Object detection and instance segmentation trainer plugin based on Ultralytics YOLO, supporting YOLOv8, YOLO11, YOLO26, and offline augmentation preview (runtime dependency is AGPL-3.0-only) |
| [LibreYOLO](plugins/trainer/libreyolo/README.md) | [Install Guide](plugins/trainer/libreyolo/INSTALL.md) | Object detection trainer plugin based on LibreYOLO (LibreYOLO9), MIT-licensed with no Ultralytics dependency |

### Format adapter plugins (`plugins/format-adapter/`)

| Plugin | Install | Description |
| --- | --- | --- |
| [LabelMe JSON](plugins/format-adapter/labelme-json/README.md) | [Install Guide](plugins/format-adapter/labelme-json/INSTALL.md) | Zero-dependency Node.js LabelMe JSON format adapter supporting rectangle and polygon annotation import and export |

### Theme plugins (`plugins/theme/`)

| Plugin | Install | Description |
| --- | --- | --- |
| [GitHub Primer](plugins/theme/github/README.md) | [Install Guide](plugins/theme/github/INSTALL.md) | Official GitHub Primer Light & Dark declarative theme (`yoao-theme/v1`) |
| [Gruvbox Retro](plugins/theme/gruvbox/README.md) | [Install Guide](plugins/theme/gruvbox/INSTALL.md) | Classic Gruvbox warm retro Light & Dark declarative theme (`yoao-theme/v1`) |
| [Catppuccin](plugins/theme/catppuccin/README.md) | [Install Guide](plugins/theme/catppuccin/INSTALL.md) | Catppuccin Latte (Light) & Mocha (Dark) soothing pastel theme (`yoao-theme/v1`) |
| [Nord Arctic](plugins/theme/nord/README.md) | [Install Guide](plugins/theme/nord/INSTALL.md) | Nord Snow Storm (Light) & Polar Night (Dark) arctic theme (`yoao-theme/v1`) |

## License

First-party source code is licensed under [MIT](LICENSE). Third-party dependencies, upstream submodules, and model weights remain subject to their own licenses. This repository does not include model weights, training artifacts, datasets, or credentials.
