# LibreYOLO 推理插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-libreyolo-plugin` 是基于原生 LibreYOLO `1.6.0` 加载器（`yoao-libreyolo-native`）实现的 YOAO 目标检测推理插件，不依赖 Ultralytics。插件使用 YOAO 插件 SDK（[`yoao-plugin-sdk`](https://github.com/YOAO-Labs/YOAO/tree/dev/packages/plugin-sdk-python)）与共享 GPU 生命周期运行时。

## 能力与模型

| `/setup` 模型 ID | 任务 | 输入 | 输出 | 变体与权重 |
| --- | --- | --- | --- | --- |
| `detect` | `detect` | `full_image`、`crop` | `bbox` | 预训练 YOLOv9 `t`（默认）、`s`、`m`、`c`；受管训练权重（`trained:<model_version_id>`） |

- 预训练变体对应 `LibreYOLO9t.pt`、`LibreYOLO9s.pt`、`LibreYOLO9m.pt` 与 `LibreYOLO9c.pt`。启动服务前必须先准备好默认变体 `t`。
- 受管训练权重使用 `libreyolo-native-state-dict-1.0` 格式，加载前会依据不可变训练回执独立校验。
- 请求级推理参数支持 `conf`（默认 `0.25`）、`iou`（默认 `0.45`）、`max_det`（默认 `300`）以及可选的 `classes` 类别过滤。

## 许可证

第一方插件及原生加载器源码采用 [MIT](LICENSE) 许可证。上游 [LibreYOLO 许可说明](https://www.libreyolo.com/docs/licensing) 将其库代码与 YOLO9 COCO 权重标示为 MIT，但随包附带的第三方声明（含 DINOv3）、PyTorch、NVIDIA 运行时组件以及各具体权重仓库仍适用各自许可，使用或再分发前须独立核查。
