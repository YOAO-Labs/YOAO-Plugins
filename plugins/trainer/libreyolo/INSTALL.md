# LibreYOLO Trainer Plugin Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

Use this guide to run `yoao-trainer-libreyolo` CLI subcommands and verify runtime requirements alongside the capabilities and license terms in the [plugin overview](README.md).

## CLI subcommands

The container entrypoint is `yoao-trainer-libreyolo`:

```sh
# Emit TrainerCapabilitiesV1 JSON without GPU or network access
yoao-trainer-libreyolo describe

# Validate a training configuration and emit ValidateConfigResultV1 JSON
yoao-trainer-libreyolo validate-config --spec /work/input/config-spec.json

# Run offline deterministic training, evaluation, and receipt generation
yoao-trainer-libreyolo train --spec /work/input/spec.json --output /work/output
```

- Checkpoint loading enforces `torch.load(..., weights_only=True)`, and optimizer, EMA, RNG, or GradScaler restore mismatches fail fast rather than silently falling back.
- Training writes `libreyolo-data.yaml` under the output directory without mutating read-only dataset mounts, records `input-membership.json` when task identities are present, and reports canonical COCO metrics (`mAP50-95`, `mAP50`, `mAP75`, `AR100`).

## Runtime requirements

- **Python**: `>=3.11` (container image uses Python `3.12`)
- **ML stack**: `libreyolo==1.6.0`, `torch==2.14.1+cu132`, `torchvision==0.29.1+cu132`, `pycocotools>=2.0.7,<3`, CUDA `13.2` (zero `ultralytics` dependency)
- **Resources and container**: `manifest.json` declares `requires_gpu: true` and `memory_mb: 8192`. The container runs as non-root UID/GID `10001` with `--network=none` and writable caches under `/tmp`.
- **Model weights**: base weights (`LibreYOLO9{t,s,m,c}.pt`) are not bundled in this repository or image; mount approved weights read-only at runtime.
