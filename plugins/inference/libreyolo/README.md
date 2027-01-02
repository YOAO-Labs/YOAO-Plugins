# LibreYOLO Inference Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-libreyolo-plugin` is an object detection inference plugin for YOAO built on the native LibreYOLO `1.6.0` loader (`yoao-libreyolo-native`), with no Ultralytics dependency. It uses the YOAO plugin SDK ([`yoao-plugin-sdk`](https://github.com/YOAO-Labs/YOAO/tree/dev/packages/plugin-sdk-python)) and shared GPU lifecycle runtime.

## Capabilities and models

| `/setup` model ID | Task | Inputs | Outputs | Variants / checkpoints |
| --- | --- | --- | --- | --- |
| `detect` | `detect` | `full_image`, `crop` | `bbox` | Pretrained YOLOv9 `t` (default), `s`, `m`, `c`; managed checkpoints (`trained:<model_version_id>`) |

- Pretrained variants map to `LibreYOLO9t.pt`, `LibreYOLO9s.pt`, `LibreYOLO9m.pt`, and `LibreYOLO9c.pt`. The `t` variant must be prepared before starting the service.
- Managed checkpoints use the `libreyolo-native-state-dict-1.0` format and are validated against immutable training receipts before loading.
- Per-request parameters support `conf` (default `0.25`), `iou` (default `0.45`), `max_det` (default `300`), and optional `classes` filtering.

## License

First-party plugin and native loader source code is licensed under [MIT](LICENSE). Upstream [LibreYOLO](https://www.libreyolo.com/docs/licensing) identifies its library code and YOLO9 COCO weights as MIT, while bundled third-party notices (including DINOv3), PyTorch, NVIDIA runtime components, and each weight repository remain subject to their own terms and must be reviewed before use or redistribution.
