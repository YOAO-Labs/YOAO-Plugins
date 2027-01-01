# YOAO Plugins

English | [简体中文](README.zh-CN.md)

Official plugin repository for YOAO (You Only Annotate Once), maintaining the platform's inference, trainer, format adapter, and theme plugins.

The plugin development SDK and shared inference runtime (`yoao-plugin-sdk` and `@yoao/plugin-sdk`) live in [YOAO-Labs/YOAO](https://github.com/YOAO-Labs/YOAO) under [`packages/plugin-sdk-python`](https://github.com/YOAO-Labs/YOAO/tree/dev/packages/plugin-sdk-python) and [`packages/plugin-sdk-js`](https://github.com/YOAO-Labs/YOAO/tree/dev/packages/plugin-sdk-js). Each plugin directory provides `README.md` / `README.zh-CN.md` for the plugin overview and `INSTALL.md` / `INSTALL.zh-CN.md` for installation and configuration.

## Install inference plugins with uv

Run `git submodule update --init --depth 1` before generating or checking the catalog. After changing a plugin with a submodule, run `python scripts/validate-catalog.py --write` and commit `catalog-index.json` with the source. The runner checks the full snapshot, including the pinned submodule files.

Commit `manifest.json`, `pyproject.toml`, `uv.lock`, and all local build inputs in each plugin directory. Declare the supported operating systems, architectures, devices, and extras in `extension.runtime_targets`. Run `uv lock --project plugins/inference/<plugin> --check` and `python scripts/validate-catalog.py --check` before submitting a change.

The marketplace pins a Git commit and verifies the plugin directory before it runs `uv sync --locked` with the chosen device extras. Only changes inside that directory trigger an update. Administrators must approve snapshots from other repositories or managed directories. Model licenses and downloads remain separate from installation. A cache hit grants neither access nor redistribution rights.

CUDA services verify the allocated GPU and measure memory release at startup. The first signed load of each model also measures two cold load and unload cycles. A failed check blocks inference instead of switching to CPU.

## Local SDK integration

For [coordinated upgrades](https://yoao-labs.github.io/YOAO-Docs/dev/release#sdk-rollout), keep the generated lock PR attached to the original YOAO group. Review the project locks, hashed requirements, catalog and trainer manifests, including CPU and CUDA image labels. After that PR merges, verify the consumer PR against the published SDKs before merging it. A candidate pass or a closed, unmerged lock PR cannot complete the group.

Native CI installs the committed SDK pins without overlaying test wheels. Only coordinated integration checks pass an explicit candidate directory. The standalone released track runs the attribute QC example separately from the catalog check.

On Linux, `scripts/test-sdk-candidates.sh` serializes heavy installations with `flock` and shares only hash-verified third-party wheels across suites. The cache is `${XDG_CACHE_HOME:-$HOME/.cache}/yoao/sdk-wheels` unless `YOAO_SDK_WHEEL_CACHE` is set. PyPI and CUDA-specific PyTorch wheels use domestic mirrors first, then the official source if unavailable. A checksum mismatch stops the run. Hosted CI keeps its registry configuration.

Use `YOAO_SDK_WHEEL_OFFLINE=1` to reject third-party wheel cache misses. This does not block network access for the SDKs, build dependencies, source packages or Git. JSON log lines report the wheel source, cache hits and payload bytes, not total network traffic.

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
