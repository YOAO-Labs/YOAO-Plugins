# ONNX Tools Inference Plugin Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

Use this guide to stage weights, configure `yoao-onnxtools-plugin`, and verify runtime requirements alongside the capabilities and license terms in the [plugin overview](README.md).

## Model weights and assets

No model weights are bundled in this repository or built images. `pretrained-model-assets.json` describes the two ONNX files (`rtdetr-2024080100.onnx` for vehicle detection and `va_260612.onnx` for attribute classification) with their expected sizes and SHA-256 digests.

- For standalone Compose, set `YOAO_PLUGIN_TOKEN_FILE` to the host path of a private Bearer token file. Compose mounts it read-only. Authentication does not register the service.
- For a registered service, mount approved weights read-only under `YOAO_PLUGIN_DATA_DIR/models`.
- In standalone mode, mount weights under `ONNXTOOLS_MODEL_DIR` (default `/app/models`).

## Configuration

The container entrypoint is `python3 -m uvicorn main:app --host 0.0.0.0 --port 8004 --workers 1`.

| Variable | Default | Description |
| --- | --- | --- |
| `ONNXTOOLS_MODEL_DIR` | `/app/models` | Standalone model directory (overridden by `YOAO_PLUGIN_DATA_DIR/models` in plugin mode) |
| `ONNXTOOLS_DET_MODEL` | `rtdetr-2024080100.onnx` | Vehicle detection ONNX filename |
| `ONNXTOOLS_VA_MODEL` | `va_260612.onnx` | Vehicle attribute classification ONNX filename |
| `ONNXTOOLS_CONF_THRES` | `0.5` | Detection confidence threshold |
| `ONNXTOOLS_BUILD_TIMEOUT` | `30` | Cold-start wait timeout in seconds |
| `ONNXTOOLS_IDLE_UNLOAD_SECONDS` | `600` | Full-pool idle unload threshold in seconds (`<=0` disables) |
| `ONNXTOOLS_IDLE_CHECK_INTERVAL` | `60` | Idle check interval in seconds |
| `LOG_LEVEL` | `INFO` | Python logging level |

Managed plugin mode also consumes `YOAO_PLUGIN_TOKEN_FILE`, `YOAO_PLUGIN_DATA_DIR`, `YOAO_PLUGIN_DEVICE`, `YOAO_PLUGIN_REGISTRY_ID`, `ROUTE_REGISTRY_ID`, `YOAO_PLUGIN_GPU_RESOURCE_ID`, `YOAO_PLUGIN_GPU_UUID`, and `YOAO_PLUGIN_GPU_KEYRING_FILE`.

- **Container**: CUDA lifecycle enforcement requires the image's `CUDA_VERSION` and approved evidence in `YOAO_PLUGIN_QUALIFICATION_FILE` and `YOAO_PLUGIN_QUALIFICATION_SHA256`.
- **Managed uv**: The launcher selects the `cuda` extra and supplies the lockfile and asset manifest digest. The serving process measures CUDA allocation and release before it advertises managed lifecycle support. It rejects container qualification files. The first admitted load of each handle checks that its CUDA sessions release memory.

## Runtime requirements

- **Python**: `>=3.10,<3.14`
- **ML stack**: pinned `onnxtools[inference]`, `onnxruntime-gpu==1.22.0` (runs on both CUDA and CPU), `numpy==2.2.6`, `opencv-contrib-python-headless==5.0.0.93`
- **Headless image**: the image and CPU checks build Supervision from its hash-pinned source with the contrib headless OpenCV dependency. Do not install the GUI wheel alongside it; both providers write `cv2`.
- **CUDA**: Containers use the CUDA 12.8 runtime image. The Linux AMD64 uv target requires an NVIDIA driver that supports CUDA 12.8, `libgl1`, and `libglib2.0-0`. The `cuda` extra installs CUDA 12.8 libraries and cuDNN 9.
- **Device policy**: standalone mode may fall back to CPU when CUDA is unavailable. Managed CUDA plugin mode rejects whole-session CPU fallback.
- **Environment isolation**: flat top-level modules (`main`, `schemas`, `predictor`) must be installed in an isolated Python environment.
