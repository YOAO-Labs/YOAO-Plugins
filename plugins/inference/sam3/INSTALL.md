# SAM3 Inference Plugin Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

Use this guide to stage weights, configure `yoao-sam3-plugin`, and verify runtime requirements alongside the capabilities and license terms in the [plugin overview](README.md).

## Model weights and assets

No weights are bundled in this repository or built images, and the service never downloads checkpoints at startup. `sam3_plugin/pretrained-assets.json` pins the expected paths, sizes, and SHA-256 digests for `checkpoints/sam3.pt` (`facebook/sam3`) and `checkpoints/sam3.1_multiplex.pt` (`facebook/sam3.1`).

- For standalone Compose, set `YOAO_PLUGIN_TOKEN_FILE` to the host path of a private Bearer token file. Compose mounts it read-only. Authentication does not register the service.
- For a managed container, mount approved weights under `YOAO_PLUGIN_DATA_DIR/checkpoints`. The asset digest identifies the packaged `pretrained-assets.json`.
- For `uv_venv`, the runner stages approved weights under `YOAO_PLUGIN_DATA_DIR/models`. The asset digest identifies the weight plan in `manifest.json`.
- In standalone mode, checkpoints default to `CHECKPOINT_DIR` (`/app/checkpoints`).
- Both Hugging Face repositories are separately gated. Authorized administrators must obtain access independently and may run `scripts/download_checkpoints.py` in a separate preparation environment; never bake credentials into container images.

## Configuration

The container entrypoint is `uvicorn main:app --host 0.0.0.0 --port 8002 --workers 1`, with `HOME=/tmp` so kernel caches work under non-root and read-only root filesystems.

| Variable | Default | Description |
| --- | --- | --- |
| `CHECKPOINT_DIR` | `/app/checkpoints` | Standalone checkpoint directory. Managed deployments use the paths above. |
| `SAM3_SCORE_THRESHOLD` | `0.5` | Default score threshold |
| `SAM3_EMBEDDING_CACHE_SIZE` | `32` | Cached image embeddings for interactive segmentation |
| `SAM3_MODEL_POOL_BUILD_TIMEOUT` | `120` | Model pool cold-start wait timeout in seconds |
| `SAM3_IDLE_UNLOAD_SECONDS` | `600` | Idle unload threshold in seconds (`<=0` disables) |
| `SAM3_IDLE_CHECK_INTERVAL` | `60` | Idle check interval in seconds |
| `SAM3_VIDEO_MAX_WINDOW_FRAMES` | `16` | Maximum frames per SAM 3.1 multiplex tracking window |
| `SAM3_PVS_MAX_WINDOW_FRAMES` | `16` | Maximum frames per PVS interactive tracking window |
| `SAM3_PVS_MAX_CONTEXT_FRAMES` | `16` | Maximum frames per persistent PVS session context (enables session mode when greater than window size) |
| `SAM3_VIDEO_USE_FA3` | `0` | Set to `1` to enable FlashAttention-3 in video inference |
| `LOG_LEVEL` | `INFO` | Python logging level |

Managed plugin mode consumes `YOAO_PLUGIN_TOKEN_FILE`, `YOAO_PLUGIN_DATA_DIR`, `YOAO_PLUGIN_DEVICE`, `YOAO_PLUGIN_ASSET_MANIFEST_SHA256`, `YOAO_PLUGIN_REGISTRY_ID`, `ROUTE_REGISTRY_ID`, `YOAO_PLUGIN_GPU_RESOURCE_ID`, `YOAO_PLUGIN_GPU_UUID`, and `YOAO_PLUGIN_GPU_KEYRING_FILE`. Containers use approved qualification evidence (`YOAO_PLUGIN_QUALIFICATION_FILE` and `YOAO_PLUGIN_QUALIFICATION_SHA256`). The `uv_venv` process measures GPU memory release at startup and binds the results to `YOAO_PLUGIN_LOCKFILE` and the weight plan.

## Runtime requirements

- **Python**: `3.12` (`>=3.12,<3.13`)
- **ML stack**: `torch==2.7.1`, `torchvision==0.22.1`, CUDA `12.8`
- **Submodule**: initialize the `vendor/sam3` Git submodule before building the image.
- **Device policy**: CUDA is required. Build or device failures fail closed with no CPU fallback.
