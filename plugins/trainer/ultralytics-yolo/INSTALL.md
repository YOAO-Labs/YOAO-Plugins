# Ultralytics YOLO Trainer Plugin Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

Use this guide to run `yoao-trainer-ultralytics-yolo` CLI subcommands and verify runtime requirements alongside the capabilities and license terms in the [plugin overview](README.md).

## CLI subcommands

The container entrypoint is `yoao-trainer-ultralytics-yolo`:

```sh
# Emit TrainerCapabilitiesV1 JSON (architectures, base-asset SHA-256 catalog, parameter schema)
yoao-trainer-ultralytics-yolo describe

# Validate a training spec and emit ValidateConfigResultV1 JSON (exits 0 even when valid=false)
yoao-trainer-ultralytics-yolo validate-config --spec /work/input/config-spec.json

# Run offline fixed-batch training, evaluation, and receipt generation
yoao-trainer-ultralytics-yolo train --spec /work/input/spec.json --output /work/output

# Run CPU-only deterministic augmentation preview (preview-*.png and report.json)
yoao-trainer-ultralytics-yolo preview --spec /work/input/spec.json --output /work/output
```

- `train` runs offline with telemetry disabled, deterministic settings, resume-aware checkpointing, `input-membership.json`, monotonic `events.jsonl`, and atomic `result.json` receipts.
- `preview` enforces CPU-only execution (`CUDA_VISIBLE_DEVICES=""`) with memory, CPU time, and timeout limits.

## Runtime requirements

- **Python**: `>=3.11,<3.14` (container image uses Python `3.12`)
- **ML stack**: `ultralytics==8.4.183`, `torch==2.14.1+cu132`, `torchvision==0.29.1+cu132`, CUDA `13.2`
- **Resources and container**: `manifest.json` declares `requires_gpu: true` and `memory_mb: 8192`. The container runs as non-root UID/GID `10001` with `--network=none` and writable caches under `/tmp`.
- **Model weights**: the 30 controlled base `.pt` weights are not bundled in this repository or image; mount approved weights read-only at runtime.
