# Ultralytics YOLO Inference Plugin Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

Use this guide to stage weights, configure `yoao-ultralytics-yolo-plugin`, and verify runtime requirements alongside the capabilities and license terms in the [plugin overview](README.md).

## Model weights and assets

For official uv packages with a weight plan, install the service first. In the instance details, select YOLOv8n or YOLO11n detection or segmentation weights. Check AGPL-3.0 or your applicable commercial rights before confirming the download. The target verifies files from the Ultralytics release. Inference never triggers a download. Read access does not authorize redistribution. The `model-assets` instructions below apply to containers.

No model weights are bundled in this repository or built images. `yolo_plugin/pretrained-assets.json` lists 30 controlled detection and segmentation base models (`yolov8`, `yolo11`, `yolo26` across `n/s/m/l/x`) plus 6 inference and text-encoder assets (`yolo11s-pose.pt`, `yolo11s-obb.pt`, `yolov8s-worldv2.pt`, `yoloe-11s-seg.pt`, `ViT-B-32.pt`, `mobileclip_blt.ts`).

- For standalone Compose, set `YOAO_PLUGIN_TOKEN_FILE` to the host path of a private Bearer token file. Compose mounts it read-only. Authentication does not register the service.
- For registered containers, mutable checkpoints and receipts live under `YOAO_PLUGIN_DATA_DIR/checkpoints`, and verified controlled assets live under `YOAO_PLUGIN_DATA_DIR/model-assets`.
- In standalone mode, weights default to `YOLO_CHECKPOINTS_DIR` (`/app/checkpoints`).
- Explicit preparation helpers are available for operators: `python -m scripts.prepare_assets` (stages controlled assets from local approved files) and `python -m scripts.download_weights` (downloads selected closed-set stock weights).
- Set `YOLO_STRICT_OFFLINE=1` to forbid Ultralytics network weight downloads. Open-vocabulary text encoders still require local encoder files and network isolation in offline environments.

## Configuration

The container entrypoint is `uvicorn main:app --host 0.0.0.0 --port 8003 --workers 1`.

| Variable | Default | Description |
| --- | --- | --- |
| `YOAO_PLUGIN_TOKEN_FILE` | Required for standalone Compose | Path to private Bearer token file (at least 32 characters) |
| `YOAO_PLUGIN_DEVICE` / `YOLO_DEVICE` | `cuda:0` | Target device (`cpu` or `cuda:0`); plugin mode reads `YOAO_PLUGIN_DEVICE` |
| `YOAO_PLUGIN_DATA_DIR` / `YOLO_CHECKPOINTS_DIR` | `/app/checkpoints` | Asset root; plugin mode uses `YOAO_PLUGIN_DATA_DIR` |
| `YOLO_MODEL_POOL_CAP` | `2` | Maximum resident models in the model pool |
| `YOLO_BUILD_TIMEOUT` | `30` | Cold-start build wait timeout in seconds |
| `YOLO_IDLE_UNLOAD_SECONDS` | `600` | Idle model pool unload threshold in seconds (`<=0` disables) |
| `YOLO_IDLE_CHECK_INTERVAL` | `60` | Idle check interval in seconds |
| `YOLO_STRICT_OFFLINE` | `0` | Set to `1` to disable network weight downloads |
| `YOLO_TRACKER_MAX_FRAMES` | `900` | Maximum frames per video tracking request |
| `LOG_LEVEL` | `INFO` | Python logging level |

Plugin mode also consumes `YOAO_PLUGIN_ID`, `YOAO_PLUGIN_VERSION`, `YOAO_PLUGIN_REGISTRY_ID`, and `ROUTE_REGISTRY_ID`. Managed CUDA deployments additionally require `YOAO_PLUGIN_GPU_RESOURCE_ID`, `YOAO_PLUGIN_GPU_UUID`, `YOAO_PLUGIN_GPU_KEYRING_FILE`, and `CUDA_VERSION=13.2` (set by the image); managed GPU lifecycle is advertised via `/setup` only when approved qualification evidence (`YOAO_PLUGIN_QUALIFICATION_FILE` and `YOAO_PLUGIN_QUALIFICATION_SHA256`) matches the deployment.

## Runtime requirements

- **Python**: `>=3.11,<3.14`
- **ML stack**: `ultralytics==8.4.183`, pinned Ultralytics CLIP fork, `torch==2.14.1+cu132`, `torchvision==0.29.1+cu132`, CUDA `13.2`
- **Device policy**: supports both CPU and CUDA. Managed CUDA plugin mode rejects CPU fallback.
- **Environment isolation**: flat top-level modules (`main`, `schemas`, `predictor`) must be installed in an isolated Python environment to avoid conflicts with other flat backends.
