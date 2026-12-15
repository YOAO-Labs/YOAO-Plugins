# SAM3 推理插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-sam3-plugin` 是基于 SAM 3 与 SAM 3.1（`facebookresearch/sam3`）实现的 YOAO GPU 推理插件。插件遵循 YOAO ML Backend 协议 v2.2，支持文本检测与分割、交互式图像分割、交互式视频跟踪（PVS）及多路文本视频跟踪。

## 能力与模型

| `/setup` 模型 ID | 任务 | 组合形态 | 提示类型 | 输入 | 输出 | 权重文件 |
| --- | --- | --- | --- | --- | --- | --- |
| `sam3-detection` | `detect` | `atom` | `text`（PCS） | `full_image`、`crop` | `bbox` | `checkpoints/sam3.pt` |
| `sam3-segmentation` | `segment` | `composite` | `text`（PCS） | `full_image`、`crop` | `bbox`、`polygon`（`mask` / `both`） | `checkpoints/sam3.pt` |
| `sam3-interactive-seg` | `interactive_seg` | `atom`（交互式） | `point`、`interactive_box`、`mask`、`scribble`、`exemplar` | `full_image` + 提示 | `polygon`、`mask`（支持多候选与低分辨率 logits） | `checkpoints/sam3.pt` |
| `sam3-video-interactive-tracker` | `tracker` | `composite`（PVS，交互式） | `point`、`interactive_box`、`correction_frame` | `video` + 提示 | `bbox`、`polygon`、`mask`（正反向跟踪） | `checkpoints/sam3.pt` |
| `sam3-video-tracker` | `tracker` | `composite`（SAM 3.1 Multiplex） | `text` | `video` | `bbox`、`polygon`、`mask` | `checkpoints/sam3.1_multiplex.pt` |

- 五个模型统一使用 `model_variant=sam3`。BPE 词表内置于上游 `sam3` 包中，本地加载权重无需额外的 Hugging Face 配置文件。
- 视频跟踪以整窗口 JSON 返回结果。持久化 PVS 会话上下文绑定到对应 PVS 模型池条目，空闲卸载、驱逐或终态排空时会立即失效并释放。

## 许可证

第一方插件源码采用 [MIT](LICENSE) 许可证。上游 `facebookresearch/sam3` 子模块与模型权重（`facebook/sam3`、`facebook/sam3.1`）均适用 **SAM License**，而非 MIT。

在分发源码、镜像或权重前，管理员须独立取得门控访问权限并核查遵守 SAM License（含再分发条件及必留声明）。
