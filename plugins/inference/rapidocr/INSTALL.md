# RapidOCR Inference Plugin Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

Use this guide to stage weights, configure `yoao-rapidocr-plugin`, and verify runtime requirements alongside the capabilities and license terms in the [plugin overview](README.md).

## Model weights and assets

For official uv packages with a weight plan, install the service first. Select variants and confirm the license in the instance details. The target downloads and verifies the detection, orientation and recognition files required by the selected engines from ModelScope. No restart is needed. The `assets.json` instructions below apply to containers.

This plugin uses 13 ONNX files from RapidOCR `3.9.0` (5 detection, 2 orientation classification, 6 recognition). Weights are not bundled in this repository or built images.

- For direct CPU inference, set `RAPIDOCR_DEVICE=cpu`, `RAPIDOCR_MODEL_DIR` to your installed models, and `YOAO_PLUGIN_TOKEN_FILE` to a private Bearer token file. Compose mounts the host token file read-only and uses `RAPIDOCR_MODELS_PATH` for the host model directory. Authentication does not register the service.
- For a registered container, verified weights reside under `YOAO_PLUGIN_DATA_DIR/models`; at startup the service validates digests against `data/assets.json` generated with `python -m plugin_assets` and rejects unlisted files.
- In standalone mode, weights are loaded from `RAPIDOCR_MODEL_DIR`.
- Operators can inspect the 13-file catalog of paths and SHA-256 digests with `python -m pretrained_manifest`, or explicitly fetch weights in an authorized environment with `python -m download_models --models-dir /path/to/models`.

## Configuration

The container entrypoint is `python3 -m uvicorn main:app --host 0.0.0.0 --port 8005 --workers 1`.

| Variable | Default | Description |
| --- | --- | --- |
| `RAPIDOCR_MODEL_DIR` | GPU `/app/models`; CPU `/var/lib/aap-plugin/models` | Standalone weight root directory (overridden by `YOAO_PLUGIN_DATA_DIR/models` in plugin mode) |
| `RAPIDOCR_DEVICE` | GPU `gpu`; CPU `cpu` | Execution device in standalone mode (plugin mode uses `YOAO_PLUGIN_DEVICE`) |
| `RAPIDOCR_POOL_CAP` | `3` | Maximum composite engines in the pool (each holds `det`, `cls`, and `rec` ORT sessions) |
| `RAPIDOCR_BUILD_TIMEOUT` | `30` | Cold-start wait timeout in seconds |
| `RAPIDOCR_IDLE_UNLOAD_SECONDS` | `600` | Full-pool idle unload threshold in seconds (`<=0` disables) |
| `RAPIDOCR_IDLE_CHECK_INTERVAL` | `60` | Idle check interval in seconds |
| `LOG_LEVEL` | `INFO` | Python logging level |

Managed plugin mode reads `YOAO_PLUGIN_TOKEN_FILE`, `YOAO_PLUGIN_DATA_DIR`, `YOAO_PLUGIN_DEVICE`, and `YOAO_PLUGIN_ASSET_MANIFEST_SHA256`, plus GPU identity and verification bindings (`YOAO_PLUGIN_REGISTRY_ID`, `ROUTE_REGISTRY_ID`, `YOAO_PLUGIN_GPU_RESOURCE_ID`, `YOAO_PLUGIN_GPU_UUID`, `YOAO_PLUGIN_GPU_KEYRING_FILE`) for CUDA deployments.

## Runtime requirements

- **Python**: `>=3.10`
- **Core dependencies**: `rapidocr==3.9.0`, `numpy==2.2.6`, `opencv-python-headless==5.0.0.93`
- Build image inputs with `build-inputs.py`. Use both wheels from `wheels/`: the plugin and the same weight-free RapidOCR runtime used by the locked source installation.
- **CPU vs. CUDA profiles** (mutually exclusive extras in `pyproject.toml`):
  - `cpu` (`Dockerfile.cpu`): `onnxruntime==1.23.2` with no NVIDIA wheels.
  - `cuda` (`Dockerfile`): `onnxruntime-gpu==1.23.2` and `nvidia-cudnn-cu12==9.10.2.21` on a CUDA `12.8` runtime base image (required for PP-OCRv6).
- **Fallback policy**: standalone `gpu` mode falls back to CPU only on explicit device errors. Managed CUDA plugin mode requires `CUDAExecutionProvider` as the primary provider on every session and rejects CPU fallback.
