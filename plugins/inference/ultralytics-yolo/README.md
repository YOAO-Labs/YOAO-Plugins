# Ultralytics YOLO Inference Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-ultralytics-yolo-plugin` is a multi-task inference plugin for YOAO built on Ultralytics YOLO `8.4.183` and the pinned Ultralytics CLIP fork. It implements YOAO ML Backend protocol v2.2 with a pooled PyTorch runtime and supports both stock pretrained models and managed trained checkpoints.

## Capabilities and models

| `/setup` model ID | Task | Prompt | Inputs | Outputs | Supported series and sizes |
| --- | --- | --- | --- | --- | --- |
| `detect` | `detect` | `none` | `full_image`, `crop` | `bbox` | `yolov8` (`n/s/m/l/x`), `yolov9` (`t/s/m/c/e`), `yolov10` (`n/s/m/b/l/x`), `yolo11` (`n/s/m/l/x`, default `yolo11`/`s`), `yolo12` (`n/s/m/l/x`), `yolo26` (`n/s/m/l/x`), `rtdetr` (`l/x`) |
| `segment` | `segment` | `none` | `full_image`, `crop` | `polygon` (native RLE for managed models) | `yolov8` (`n/s/m/l/x`), `yolov9` (`c/e`), `yolo11` (`n/s/m/l/x`, default `yolo11`/`s`), `yolo26` (`n/s/m/l/x`) |
| `pose` | `pose` | `none` | `full_image`, `crop` | `keypoint` | `yolov8`, `yolo11` (default `yolo11`/`s`), `yolo26` (`n/s/m/l/x`) |
| `obb` | `obb` | `none` | `full_image`, `crop` | `rotated_bbox` | `yolov8`, `yolo11` (default `yolo11`/`s`), `yolo26` (`n/s/m/l/x`) |
| `detect-world` | `detect` | `text` | `full_image`, `crop` | `bbox` | `yolo-worldv2` (default `s`), `yolo-world` (`s/m/l/x`) |
| `detect-yoloe` | `detect` | `text` | `full_image`, `crop` | `bbox` | `yoloe-v8` (`s/m/l`), `yoloe-11` (default `s`, `s/m/l`), `yoloe-26` (`n/s/m/l/x`) |
| `segment-yoloe` | `segment` | `text` | `full_image`, `crop` | `polygon` (`mask` / `both`) | `yoloe-v8` (`s/m/l`), `yoloe-11` (default `s`, `s/m/l`), `yoloe-26` (`n/s/m/l/x`) |
| `exemplar-yoloe` | `interactive_seg` | `exemplar` | `full_image` | `bbox`, `polygon` | `yoloe-v8` (`s/m/l`), `yoloe-11` (default `s`, `s/m/l`), `yoloe-26` (`n/s/m/l/x`); multi-box positive prompts only |
| `track` | `tracker` | `none` | `video` | `bbox` with `track_id` | Reuses `detect` series and sizes for video tracking with `bytetrack` or `botsort` (stock BoT-SORT has ReID disabled) |

- Supported series and size combinations are defined in `model_registry.py`; unsupported combinations return an error.
- Managed Ultralytics detection and segmentation checkpoints are verified against their immutable training receipts and support platform evaluation requests.

## License

First-party YOAO source code is licensed under [MIT](LICENSE). The `ultralytics==8.4.183` runtime dependency and pinned Ultralytics CLIP fork carry [AGPL-3.0](AGPL-3.0.txt) (upstream repositories: [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) and [ultralytics/CLIP](https://github.com/ultralytics/CLIP)). Other transitive dependencies and model weights carry separate terms; the combined runtime is not MIT and operators must evaluate AGPL-3.0 and model rights independently.
