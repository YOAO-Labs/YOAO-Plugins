# RapidOCR 推理插件安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

本文说明 `yoao-rapidocr-plugin` 的权重准备、配置与运行环境要求，插件能力与许可条款请见[插件介绍](README.zh-CN.md)。

## 模型权重与资产

使用带按需权重清单的官方 uv 包时，先安装服务，再从实例详情选择规格并确认许可。目标机会从 ModelScope 获取所选引擎需要的检测、方向分类和识别文件，并校验摘要。已下载的组合无须重启即可使用。以下 `assets.json` 步骤适用于容器。

插件共使用 RapidOCR `3.9.0` 对应的 13 个 ONNX 文件（5 个检测、2 个方向分类、6 个识别）。本仓库与构建镜像均不包含模型权重。

- 直连 CPU 服务时，设置 `RAPIDOCR_DEVICE=cpu`，将 `RAPIDOCR_MODEL_DIR` 指向已安装的模型目录，`YOAO_PLUGIN_TOKEN_FILE` 指向私有 Bearer 令牌文件。使用 Compose 时，宿主机上的令牌文件以只读方式挂载，宿主机模型目录由 `RAPIDOCR_MODELS_PATH` 指定。配置令牌不会注册服务。
- 已注册的受管容器从 `YOAO_PLUGIN_DATA_DIR/models` 读取权重，启动时依据 `python -m plugin_assets` 生成的 `data/assets.json` 校验摘要并拒绝未列入清单的文件。
- 独立模式下，从 `RAPIDOCR_MODEL_DIR` 读取权重。
- 管理员可运行 `python -m pretrained_manifest` 查看全部 13 个文件的路径与 SHA-256 清单，或在获准环境中运行 `python -m download_models --models-dir /path/to/models` 显式准备权重。

## 关键配置

容器默认入口为 `python3 -m uvicorn main:app --host 0.0.0.0 --port 8005 --workers 1`。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `RAPIDOCR_MODEL_DIR` | GPU `/app/models`；CPU `/var/lib/aap-plugin/models` | 独立模式权重根目录（插件模式改用 `YOAO_PLUGIN_DATA_DIR/models`） |
| `RAPIDOCR_DEVICE` | GPU `gpu`；CPU `cpu` | 独立模式运行设备（插件模式读取 `YOAO_PLUGIN_DEVICE`） |
| `RAPIDOCR_POOL_CAP` | `3` | 复合引擎池上限（每个引擎持有 `det`/`cls`/`rec` 三个 ORT session） |
| `RAPIDOCR_BUILD_TIMEOUT` | `30` | 冷启动构建等待超时（秒） |
| `RAPIDOCR_IDLE_UNLOAD_SECONDS` | `600` | 整池空闲自动卸载阈值（秒，`<=0` 关闭） |
| `RAPIDOCR_IDLE_CHECK_INTERVAL` | `60` | 空闲检查周期（秒） |
| `LOG_LEVEL` | `INFO` | Python 日志级别 |

受管插件模式同时读取 `YOAO_PLUGIN_TOKEN_FILE`、`YOAO_PLUGIN_DATA_DIR`、`YOAO_PLUGIN_DEVICE` 与 `YOAO_PLUGIN_ASSET_MANIFEST_SHA256`；CUDA 部署还需提供 `YOAO_PLUGIN_REGISTRY_ID`、`ROUTE_REGISTRY_ID`、`YOAO_PLUGIN_GPU_RESOURCE_ID`、`YOAO_PLUGIN_GPU_UUID` 与 `YOAO_PLUGIN_GPU_KEYRING_FILE`。

## 运行环境与依赖

- **Python**：`>=3.10`
- **核心依赖**：`rapidocr==3.9.0`、`numpy==2.2.6`、`opencv-python-headless==5.0.0.93`
- 使用 `build-inputs.py` 准备镜像输入。`wheels/` 中的两个包都要安装：插件本身，以及与源码锁一致、不含模型权重的 RapidOCR 运行时。
- **CPU 与 CUDA 配置**（`pyproject.toml` 中互斥 extra）：
  - `cpu`（`Dockerfile.cpu`）：使用 `onnxruntime==1.23.2`，不包含 NVIDIA wheel。
  - `cuda`（`Dockerfile`）：基于 CUDA `12.8` 运行时镜像，使用 `onnxruntime-gpu==1.23.2` 与 `nvidia-cudnn-cu12==9.10.2.21`（支持 PP-OCRv6）。
- **回退策略**：独立 `gpu` 模式仅在明确设备错误时尝试回退 CPU；受管 CUDA 插件模式要求全部业务 session 以 `CUDAExecutionProvider` 为首 provider，拒绝回退 CPU。
