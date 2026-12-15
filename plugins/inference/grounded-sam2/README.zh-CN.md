# Grounded-SAM2 推理插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-grounded-sam2-plugin` 是基于 GroundingDINO 与 SAM 2.1（`IDEA-Research/Grounded-SAM-2`）实现的 YOAO 开放词汇检测、交互式图像分割与有状态视频跟踪插件。插件遵循 YOAO ML Backend 协议 v2.2，维护独立的图像模型池与视频模型池。

## 能力与模型

| `/setup` 模型 ID | 任务 | 组合形态 | 提示类型 | 输入 | 输出 |
| --- | --- | --- | --- | --- | --- |
| `grounded-sam2-detection` | `detect` | `atom`（DINO） | `text` | `full_image`、`crop` | `bbox` |
| `grounded-sam2-segmentation` | `segment` | `composite`（DINO + SAM 2.1） | `text` | `full_image`、`crop` | `polygon`（`mask` / `both`） |
| `grounded-sam2-interactive-seg` | `interactive_seg` | `atom`（SAM 2.1，交互式） | `point`、`interactive_box`、`mask`、`scribble` | `full_image` + 提示 | `polygon`、`mask`（支持多候选与低分辨率 logits） |
| `grounded-sam2-box-seg` | `segment` | `atom`（SAM 2.1，可批处理） | `bbox` | `bbox_prompt`、`full_image` | `polygon` |
| `grounded-sam2-tracker` | `tracker` | `composite`（SAM 2.1 Video，交互式） | `point`、`bbox`、`correction_frame` | `video` + 提示 | `bbox`、`polygon`、`mask`（支持正反向窗口跟踪） |

- **SAM 2.1 规格**（`sam_variant`）：`tiny`（默认）、`small`、`base_plus`、`large`（对应 `sam2.1_hiera_{tiny,small,base_plus,large}.pt`）。
- **GroundingDINO 规格**（`dino_variant`）：`T`（默认，`groundingdino_swint_ogc.pth`）与 `B`（`groundingdino_swinb_cogcoor.pth`）。
- 图像模型池同时构造 SAM 2.1 与 GroundingDINO；视频跟踪器使用独立的 SAM 2.1 视频模型池并支持跨窗口会话状态。

## 许可证

第一方插件源码采用 [MIT](LICENSE) 许可证。`vendor/grounded-sam-2` 中的上游 SAM 2 与 GroundingDINO 源码继续适用 Apache-2.0，镜像在 `/usr/share/licenses/grounded-sam2-vendor` 下保留上游声明（含 BSD-3-Clause `cctorch` 声明）。

SAM 2.1、GroundingDINO 与 `google-bert/bert-base-uncased` 模型卡片均声明 Apache-2.0；使用或再分发前仍须独立核验模型及第三方依赖条款。
