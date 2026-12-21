# YOAO Plugins

[English](README.md) | 简体中文

YOAO（You Only Annotate Once）的官方插件仓库，集中维护平台使用的推理、训练、通知渠道、格式适配器与主题插件。

插件开发 SDK 与共享推理运行时由 [YOAO-Labs/Plugin-SDK](https://github.com/YOAO-Labs/Plugin-SDK) 维护。各插件目录提供 `README.md` / `README.zh-CN.md` 用于插件介绍，以及 `INSTALL.md` / `INSTALL.zh-CN.md` 用于安装与配置。

## 发布独立 uv 环境的推理插件包

在 `main` 上运行 **Actions → Plugin Python acceptance**，勾选 **publish_uv**。流程按所选提交构建 RapidOCR 和 YOLO，校验目录和安装包。插件测试通过后，流程发布 `uv-<提交 SHA>`，再匿名下载公开制品，逐字节比对通过才创建目录更新 PR。仓库设置需允许 GitHub Actions 创建 PR。审核合并后，在 YOAO 同步官方目录。只发布 Release 不会更新插件市场。

推送、PR 和未勾选 **publish_uv** 的手动运行只生成预览。`uv-packages` 构建产物中的 `release/` 存放 ZIP 和 `SHA256SUMS`，`catalog/` 存放目录变更和各目标的依赖锁。流程在 Linux amd64 上试装 RapidOCR CPU 包，对其余目标检查依赖能否解析，不验证 GPU 推理。

安装包包含插件和第一方 wheel。RapidOCR 包还包含已移除内置模型的 Apache-2.0 运行库。目标机仍须能访问锁定的依赖源。YOLO 的 CPU 和 CUDA 包共用含 CUDA 依赖的 PyTorch 锁。先安装服务，再到实例详情选择模型规格、确认相应许可并下载。命中缓存不代表有权读取或再分发。

uv 发布流程用固定提交构建 Plugin-SDK，不替换现有镜像中的 SDK。CUDA 服务启动时核对分配的 GPU 并实测显存释放。每个模型首次通过签名准入后，还要实测两轮冷加载和卸载。检查失败会阻止推理，不会切换到 CPU。

## 仓库内容

### 推理插件（`plugins/inference/`）

| 插件 | 安装 | 说明 |
| --- | --- | --- |
| [LibreYOLO](plugins/inference/libreyolo/README.zh-CN.md) | [安装指南](plugins/inference/libreyolo/INSTALL.zh-CN.md) | 基于 LibreYOLO（YOLOv9）的目标检测推理插件，不依赖 Ultralytics |
| [YOLO](plugins/inference/yolo/README.zh-CN.md) | [安装指南](plugins/inference/yolo/INSTALL.zh-CN.md) | 基于 Ultralytics YOLO 的多任务推理插件，支持目标检测、实例分割、姿态估计、旋转框（OBB）、开放词汇检测与分割、视觉示例交互及视频跟踪 |
| [RapidOCR](plugins/inference/rapidocr/README.zh-CN.md) | [安装指南](plugins/inference/rapidocr/INSTALL.zh-CN.md) | 基于 RapidOCR（ONNX）的 OCR 推理插件，支持文本检测、文本识别与端到端识别 |
| [ONNX Tools](plugins/inference/onnxtools/README.zh-CN.md) | [安装指南](plugins/inference/onnxtools/INSTALL.zh-CN.md) | 基于 ONNX Tools 的两阶段车辆属性推理插件，支持车辆检测与车型、颜色属性分类 |
| [Grounded-SAM2](plugins/inference/grounded-sam2/README.zh-CN.md) | [安装指南](plugins/inference/grounded-sam2/INSTALL.zh-CN.md) | 基于 GroundingDINO 与 SAM 2.1 的开放词汇检测、交互式图像分割与视频跟踪插件 |
| [SAM3](plugins/inference/sam3/README.zh-CN.md) | [安装指南](plugins/inference/sam3/INSTALL.zh-CN.md) | 基于 SAM 3 与 SAM 3.1 的文本检测与分割、交互式图像分割及视频跟踪插件 |

### 训练器插件（`plugins/trainer/`）

| 插件 | 安装 | 说明 |
| --- | --- | --- |
| [Ultralytics YOLO](plugins/trainer/ultralytics/README.zh-CN.md) | [安装指南](plugins/trainer/ultralytics/INSTALL.zh-CN.md) | 基于 Ultralytics YOLO 的目标检测与实例分割训练器插件，支持 YOLOv8、YOLO11 与 YOLO26 及离线增强预览（运行时依赖为 AGPL-3.0-only） |
| [LibreYOLO](plugins/trainer/libreyolo/README.zh-CN.md) | [安装指南](plugins/trainer/libreyolo/INSTALL.zh-CN.md) | 基于 LibreYOLO（LibreYOLO9）的目标检测训练器插件（MIT 许可，无 Ultralytics 依赖） |

### 通知渠道插件（`plugins/notification-channel/`）

| 插件 | 安装 | 说明 |
| --- | --- | --- |
| [飞书私信（Feishu DM）](plugins/notification-channel/feishu-dm/README.zh-CN.md) | [安装指南](plugins/notification-channel/feishu-dm/INSTALL.zh-CN.md) | 零依赖 Node.js 飞书私信通知渠道插件，向绑定用户的 `open_id` 发送任务与作业卡片消息 |
| [钉钉企业通知（DingTalk DM）](plugins/notification-channel/dingtalk-dm/README.zh-CN.md) | [安装指南](plugins/notification-channel/dingtalk-dm/INSTALL.zh-CN.md) | 零依赖 Node.js 钉钉企业内部应用机器人插件，向绑定成员的 `user_id` 发送 ActionCard 或 Markdown 通知消息 |
| [企业微信应用通知（WeCom DM）](plugins/notification-channel/wecom-dm/README.zh-CN.md) | [安装指南](plugins/notification-channel/wecom-dm/INSTALL.zh-CN.md) | 零依赖 Node.js 企业微信自建应用插件，向绑定成员的 `userid` 推送通知，开启企业微信「微信插件」后支持个人微信直收 |

### 格式适配器插件（`plugins/format-adapter/`）

| 插件 | 安装 | 说明 |
| --- | --- | --- |
| [LabelMe JSON](plugins/format-adapter/labelme-json/README.zh-CN.md) | [安装指南](plugins/format-adapter/labelme-json/INSTALL.zh-CN.md) | 零依赖 Node.js LabelMe JSON 格式适配器插件，支持矩形框与多边形标注的导入和导出 |

### 主题插件（`plugins/theme/`）

| 插件 | 安装 | 说明 |
| --- | --- | --- |
| [GitHub Primer](plugins/theme/github/README.zh-CN.md) | [安装指南](plugins/theme/github/INSTALL.zh-CN.md) | 官方 GitHub Primer 明暗双色声明式主题（`yoao-theme/v1`） |
| [Gruvbox Retro](plugins/theme/gruvbox/README.zh-CN.md) | [安装指南](plugins/theme/gruvbox/INSTALL.zh-CN.md) | 经典 Gruvbox 暖复古明暗双色声明式主题（`yoao-theme/v1`） |
| [Catppuccin](plugins/theme/catppuccin/README.zh-CN.md) | [安装指南](plugins/theme/catppuccin/INSTALL.zh-CN.md) | Catppuccin Latte（亮色）与 Mocha（暗色）柔和粉彩双模主题（`yoao-theme/v1`） |
| [Nord Arctic](plugins/theme/nord/README.zh-CN.md) | [安装指南](plugins/theme/nord/INSTALL.zh-CN.md) | Nord Snow Storm（亮色）与 Polar Night（暗色）极地蓝灰双模主题（`yoao-theme/v1`） |

## 许可证

第一方源码采用 [MIT](LICENSE) 许可证。第三方依赖、上游子模块及模型权重继续适用各自许可；本仓库不包含模型权重、训练产物、数据集和凭据。
