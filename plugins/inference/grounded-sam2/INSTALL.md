# Grounded-SAM2 Inference Plugin Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

Use this guide to stage weights, configure `yoao-grounded-sam2-plugin`, and verify runtime requirements alongside the capabilities and license terms in the [plugin overview](README.md).

## Model weights and assets

No checkpoints or tokenizers are bundled in this repository or built images. The service enforces Hugging Face offline mode (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) and fails fast when required files are missing. `grounded_sam2_plugin/pretrained-assets.json` pins the official SAM 2.1, GroundingDINO, and `bert-base-uncased` files with SHA-256 digests.

- For standalone Compose, set `YOAO_PLUGIN_TOKEN_FILE` to the host path of a private Bearer token file. Compose mounts it read-only. Authentication does not register the service.
- For a registered container, stage approved checkpoints under `YOAO_PLUGIN_DATA_DIR/checkpoints`.
- For a registered `uv_venv` process, use the paths in the `manifest.json` weight plan under `YOAO_PLUGIN_DATA_DIR/models`.
- In standalone mode, checkpoints default to `CHECKPOINT_DIR` (`/app/checkpoints`).
- Every image variant requires both SAM and GroundingDINO checkpoints. Put `config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.txt`, and `model.safetensors` in the `bert-base-uncased/` subdirectory beside those checkpoints. The video tracker only needs SAM.
- Administrators can run `scripts/download_checkpoints.py` in a separate authorized environment to fetch SAM 2.1 and GroundingDINO weights; BERT files must be staged separately.

## Configuration

The container entrypoint is `uvicorn main:app --host 0.0.0.0 --port 8001 --workers 1`.

| Variable | Default | Description |
| --- | --- | --- |
| `CHECKPOINT_DIR` | `/app/checkpoints` | Standalone checkpoint directory. Registered deployments use `YOAO_PLUGIN_DATA_DIR` instead. |
| `SAM_VARIANT` | `tiny` | Default SAM 2.1 variant (`tiny`, `small`, `base_plus`, `large`) |
| `DINO_VARIANT` | `T` | Default GroundingDINO variant (`T`, `B`) |
| `BOX_THRESHOLD` | `0.35` | Default GroundingDINO box confidence threshold |
| `TEXT_THRESHOLD` | `0.25` | Default GroundingDINO text confidence threshold |
| `EMBEDDING_CACHE_SIZE` | `16` | Cached image embeddings for interactive segmentation |
| `MODEL_POOL_CAP` | `1` | Maximum resident image models |
| `VIDEO_MODEL_POOL_CAP` | `1` | Maximum resident video tracker models |
| `MODEL_POOL_BUILD_TIMEOUT` | `30` | Image model cold-start wait timeout in seconds |
| `VIDEO_MODEL_POOL_BUILD_TIMEOUT` | `60` | Video model cold-start wait timeout in seconds |
| `IDLE_UNLOAD_SECONDS` | `600` | Image pool idle unload threshold in seconds |
| `VIDEO_IDLE_UNLOAD_SECONDS` | `600` | Video pool idle unload threshold in seconds |
| `VIDEO_TRACKER_MAX_WINDOW_FRAMES` | `300` | Maximum frames per video tracking window |
| `VIDEO_TRACKER_MAX_CONTEXT_FRAMES` | `300` | Maximum frames per persistent video context (enables session mode when greater than window size) |
| `LOG_LEVEL` | `INFO` | Python logging level |

Managed plugin mode uses `YOAO_PLUGIN_TOKEN_FILE`, `YOAO_PLUGIN_DATA_DIR`, `YOAO_PLUGIN_DEVICE`, `YOAO_PLUGIN_ASSET_MANIFEST_SHA256`, `YOAO_PLUGIN_REGISTRY_ID`, and `ROUTE_REGISTRY_ID`. CUDA deployments also need `YOAO_PLUGIN_GPU_RESOURCE_ID`, `YOAO_PLUGIN_GPU_UUID`, and `YOAO_PLUGIN_GPU_KEYRING_FILE`.

Containers check the packaged catalog digest and require `CUDA_VERSION` for CUDA. They use `YOAO_PLUGIN_QUALIFICATION_FILE` and `YOAO_PLUGIN_QUALIFICATION_SHA256` for approved lifecycle evidence. A `uv_venv` process checks the weight plan digest and measures GPU release at each startup using `YOAO_PLUGIN_LOCKFILE` and its installation identity. It reports the result in `/setup` as `uv_gpu_qualification`.

## Runtime requirements

- **Python**: `3.10` (`>=3.10,<3.11`)
- **ML stack**: `torch==2.3.1`, `torchvision==0.18.1`, CUDA `12.1`
- **Submodule**: initialize `vendor/grounded-sam-2` before building the image or running `uv sync --locked`. The source build uses `patch` to prepare GroundingDINO without changing the checkout.
- **Device policy**: managed CUDA plugin mode rejects CPU fallback.
