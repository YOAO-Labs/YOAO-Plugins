# Ultralytics YOLO 推理插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-ultralytics-yolo-plugin` 是基于 Ultralytics YOLO `8.4.183` 与固定版本 Ultralytics CLIP 分支实现的 YOAO 多任务推理插件。插件遵循 YOAO ML Backend 协议 v2.2，提供模型池化的 PyTorch 推理运行时，同时支持官方预训练模型与平台受管训练模型。

## 能力与模型

| `/setup` 模型 ID | 任务 | 提示类型 | 输入 | 输出 | 支持的系列与规格 |
| --- | --- | --- | --- | --- | --- |
| `detect` | `detect` | `none` | `full_image`、`crop` | `bbox` | `yolov8`（`n/s/m/l/x`）、`yolov9`（`t/s/m/c/e`）、`yolov10`（`n/s/m/b/l/x`）、`yolo11`（`n/s/m/l/x`，默认 `yolo11`/`s`）、`yolo12`（`n/s/m/l/x`）、`yolo26`（`n/s/m/l/x`）、`rtdetr`（`l/x`） |
| `segment` | `segment` | `none` | `full_image`、`crop` | `polygon`（受管模型输出原生 RLE） | `yolov8`（`n/s/m/l/x`）、`yolov9`（`c/e`）、`yolo11`（`n/s/m/l/x`，默认 `yolo11`/`s`）、`yolo26`（`n/s/m/l/x`） |
| `pose` | `pose` | `none` | `full_image`、`crop` | `keypoint` | `yolov8`、`yolo11`（默认 `yolo11`/`s`）、`yolo26`（`n/s/m/l/x`） |
| `obb` | `obb` | `none` | `full_image`、`crop` | `rotated_bbox` | `yolov8`、`yolo11`（默认 `yolo11`/`s`）、`yolo26`（`n/s/m/l/x`） |
| `detect-world` | `detect` | `text` | `full_image`、`crop` | `bbox` | `yolo-worldv2`（默认 `s`）、`yolo-world`（`s/m/l/x`） |
| `detect-yoloe` | `detect` | `text` | `full_image`、`crop` | `bbox` | `yoloe-v8`（`s/m/l`）、`yoloe-11`（默认 `s`，`s/m/l`）、`yoloe-26`（`n/s/m/l/x`） |
| `segment-yoloe` | `segment` | `text` | `full_image`、`crop` | `polygon`（`mask` / `both`） | `yoloe-v8`（`s/m/l`）、`yoloe-11`（默认 `s`，`s/m/l`）、`yoloe-26`（`n/s/m/l/x`） |
| `exemplar-yoloe` | `interactive_seg` | `exemplar` | `full_image` | `bbox`、`polygon` | `yoloe-v8`（`s/m/l`）、`yoloe-11`（默认 `s`，`s/m/l`）、`yoloe-26`（`n/s/m/l/x`）；支持多正框提示，不支持负框 |
| `track` | `tracker` | `none` | `video` | 带 `track_id` 的 `bbox` | 复用 `detect` 系列与规格进行视频跟踪，支持 `bytetrack` 与 `botsort`（默认 BoT-SORT 关闭 ReID） |

- 合法的系列与规格组合由 `model_registry.py` 定义，不支持的组合会返回错误。
- 受管 Ultralytics 检测与实例分割训练模型会依据不可变训练回执校验，并支持平台评估请求。

## 许可证

第一方 YOAO 源码采用 [MIT](LICENSE) 许可证。运行时依赖 `ultralytics==8.4.183` 与固定提交的 Ultralytics CLIP 分支均采用 [AGPL-3.0](AGPL-3.0.txt)（上游源码仓库：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)、[ultralytics/CLIP](https://github.com/ultralytics/CLIP)）。其他传递依赖与模型权重遵循各自条款；组合运行时整体不视为 MIT，使用与分发前须独立评估 AGPL-3.0 及模型授权义务。
