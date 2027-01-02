# YOAO Plugins

[English](README.md) | 简体中文

YOAO（You Only Annotate Once）的官方插件仓库，集中维护平台使用的推理、训练、格式适配器与主题插件。

插件开发 SDK 与共享推理运行时（`yoao-plugin-sdk` 与 `@yoao/plugin-sdk`）维护在主仓 [YOAO-Labs/YOAO](https://github.com/YOAO-Labs/YOAO) 的 [`packages/plugin-sdk-python`](https://github.com/YOAO-Labs/YOAO/tree/dev/packages/plugin-sdk-python) 与 [`packages/plugin-sdk-js`](https://github.com/YOAO-Labs/YOAO/tree/dev/packages/plugin-sdk-js)。各插件目录提供 `README.md` / `README.zh-CN.md` 用于插件介绍，以及 `INSTALL.md` / `INSTALL.zh-CN.md` 用于安装与配置。

## 用 uv 安装推理插件

生成或校验目录前，先运行 `git submodule update --init --depth 1`。修改含子模块的插件后，运行 `python scripts/validate-catalog.py --write`，将 `catalog-index.json` 与源码一起提交。部署器会核对完整快照，包括固定提交的子模块文件。

在插件目录中提交 `manifest.json`、`pyproject.toml`、`uv.lock` 和构建所需的本地文件。在 `extension.runtime_targets` 中声明支持的系统、架构、设备和依赖组。提交前运行 `uv lock --project plugins/inference/<插件名> --check` 和 `python scripts/validate-catalog.py --check`。

插件市场固定 Git 提交并核对插件目录，部署器按选定设备的依赖组执行 `uv sync --locked`。只有当前目录的内容变化才会触发更新。自建仓库和受控目录的快照须经管理员确认。模型下载和许可独立于安装，命中缓存不代表有权读取或再分发。

CUDA 服务启动时核对分配的 GPU 并实测显存释放。每个模型首次通过签名准入后，还要实测两轮冷加载和卸载。检查失败会阻止推理，不会切换到 CPU。

## 本地 SDK 联测

[跨仓升级](https://yoao-labs.github.io/YOAO-Docs/dev/release#sdk-rollout)生成的依赖 PR 归属原 YOAO 联测组。审阅项目锁、哈希清单、目录和训练器清单，包括 CPU 与 CUDA 镜像标签。先合并依赖 PR，再用已发布的 SDK 回归消费者 PR。仅候选通过或关闭未合并的依赖 PR 都不能结束联测。

原生 CI 使用已提交的正式 SDK 锁，不再覆盖安装候选 wheel。只有跨仓联测会显式传入候选目录。联测的正式轨道把属性质检示例与目录检查分开执行。

Linux 下 `scripts/test-sdk-candidates.sh` 用 `flock` 串行执行重型安装，各套件只共享经过哈希校验的第三方 wheel。缓存默认位于 `${XDG_CACHE_HOME:-$HOME/.cache}/yoao/sdk-wheels`，可用 `YOAO_SDK_WHEEL_CACHE` 指定。PyPI 和各 CUDA 版本的 PyTorch wheel 优先从国内镜像下载，缺包或连接失败时回退到官方源。校验不符时停止。托管 CI 保留原来的源配置。

设置 `YOAO_SDK_WHEEL_OFFLINE=1` 后，第三方 wheel 缓存未命中会直接报错。该开关不阻断 SDK、构建依赖、源码包或 Git 的网络请求。JSON 日志记录各 wheel 的来源、缓存命中和下载字节数，不代表整机网络流量。

## 仓库内容

### 推理插件（`plugins/inference/`）

| 插件 | 安装 | 说明 |
| --- | --- | --- |
| [LibreYOLO](plugins/inference/libreyolo/README.zh-CN.md) | [安装指南](plugins/inference/libreyolo/INSTALL.zh-CN.md) | 基于 LibreYOLO（YOLOv9）的目标检测推理插件，不依赖 Ultralytics |
| [Ultralytics YOLO](plugins/inference/ultralytics-yolo/README.zh-CN.md) | [安装指南](plugins/inference/ultralytics-yolo/INSTALL.zh-CN.md) | 基于 Ultralytics YOLO 的多任务推理插件，支持目标检测、实例分割、姿态估计、旋转框（OBB）、开放词汇检测与分割、视觉示例交互及视频跟踪 |
| [RapidOCR](plugins/inference/rapidocr/README.zh-CN.md) | [安装指南](plugins/inference/rapidocr/INSTALL.zh-CN.md) | 基于 RapidOCR（ONNX）的 OCR 推理插件，支持文本检测、文本识别与端到端识别 |
| [ONNX Tools](plugins/inference/onnxtools/README.zh-CN.md) | [安装指南](plugins/inference/onnxtools/INSTALL.zh-CN.md) | 基于 ONNX Tools 的两阶段车辆属性推理插件，支持车辆检测与车型、颜色属性分类 |
| [Grounded-SAM2](plugins/inference/grounded-sam2/README.zh-CN.md) | [安装指南](plugins/inference/grounded-sam2/INSTALL.zh-CN.md) | 基于 GroundingDINO 与 SAM 2.1 的开放词汇检测、交互式图像分割与视频跟踪插件 |
| [SAM3](plugins/inference/sam3/README.zh-CN.md) | [安装指南](plugins/inference/sam3/INSTALL.zh-CN.md) | 基于 SAM 3 与 SAM 3.1 的文本检测与分割、交互式图像分割及视频跟踪插件 |

### 训练器插件（`plugins/trainer/`）

| 插件 | 安装 | 说明 |
| --- | --- | --- |
| [Ultralytics YOLO](plugins/trainer/ultralytics-yolo/README.zh-CN.md) | [安装指南](plugins/trainer/ultralytics-yolo/INSTALL.zh-CN.md) | 基于 Ultralytics YOLO 的目标检测与实例分割训练器插件，支持 YOLOv8、YOLO11 与 YOLO26 及离线增强预览（运行时依赖为 AGPL-3.0-only） |
| [LibreYOLO](plugins/trainer/libreyolo/README.zh-CN.md) | [安装指南](plugins/trainer/libreyolo/INSTALL.zh-CN.md) | 基于 LibreYOLO（LibreYOLO9）的目标检测训练器插件（MIT 许可，无 Ultralytics 依赖） |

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
