# Grounded-SAM2 推理插件安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

本文说明 `yoao-grounded-sam2-plugin` 的权重准备、配置与运行环境要求，插件能力与许可条款请见[插件介绍](README.zh-CN.md)。

## 模型权重与资产

本仓库与构建镜像均不包含模型权重或分词器文件。服务强制开启 Hugging Face 离线模式（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`），缺失权重时直接报错而不自动联网下载。`grounded_sam2_plugin/pretrained-assets.json` 记录了 SAM 2.1、GroundingDINO 与 `bert-base-uncased` 文件的 SHA-256 摘要。

- 使用 Compose 独立部署时，将 `YOAO_PLUGIN_TOKEN_FILE` 设为宿主机上的私有 Bearer 令牌文件路径。Compose 会以只读方式挂载该文件。配置令牌不会注册服务。
- 已注册的容器从 `YOAO_PLUGIN_DATA_DIR/checkpoints` 读取权重。
- 已注册的 `uv_venv` 进程按 `manifest.json` 权重计划从 `YOAO_PLUGIN_DATA_DIR/models` 读取权重。
- 独立模式下，默认从 `CHECKPOINT_DIR`（`/app/checkpoints`）读取权重。
- 所有图像变体均需 SAM 和 GroundingDINO 权重。请将 `config.json`、`tokenizer.json`、`tokenizer_config.json`、`vocab.txt` 和 `model.safetensors` 放在权重目录下的 `bert-base-uncased/` 子目录中。视频跟踪只需 SAM 权重。
- 管理员可在独立的获准环境中运行 `scripts/download_checkpoints.py` 下载 SAM 2.1 与 GroundingDINO 权重；BERT 文件须另行准备。

## 关键配置

容器默认入口为 `uvicorn main:app --host 0.0.0.0 --port 8001 --workers 1`。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CHECKPOINT_DIR` | `/app/checkpoints` | 独立模式权重目录，已注册的服务改用 `YOAO_PLUGIN_DATA_DIR` |
| `SAM_VARIANT` | `tiny` | 默认 SAM 2.1 规格（`tiny`、`small`、`base_plus`、`large`） |
| `DINO_VARIANT` | `T` | 默认 GroundingDINO 规格（`T`、`B`） |
| `BOX_THRESHOLD` | `0.35` | 默认 GroundingDINO 检测框阈值 |
| `TEXT_THRESHOLD` | `0.25` | 默认 GroundingDINO 文本阈值 |
| `EMBEDDING_CACHE_SIZE` | `16` | 交互式分割图像特征缓存容量 |
| `MODEL_POOL_CAP` | `1` | 图像模型池常驻上限 |
| `VIDEO_MODEL_POOL_CAP` | `1` | 视频跟踪模型池常驻上限 |
| `MODEL_POOL_BUILD_TIMEOUT` | `30` | 图像模型冷启动等待超时（秒） |
| `VIDEO_MODEL_POOL_BUILD_TIMEOUT` | `60` | 视频模型冷启动等待超时（秒） |
| `IDLE_UNLOAD_SECONDS` | `600` | 图像模型池空闲卸载阈值（秒） |
| `VIDEO_IDLE_UNLOAD_SECONDS` | `600` | 视频模型池空闲卸载阈值（秒） |
| `VIDEO_TRACKER_MAX_WINDOW_FRAMES` | `300` | 单次视频跟踪窗口最大帧数 |
| `VIDEO_TRACKER_MAX_CONTEXT_FRAMES` | `300` | 有状态视频上下文最大帧数（大于窗口帧数时启用会话模式） |
| `LOG_LEVEL` | `INFO` | Python 日志级别 |

受管插件模式读取 `YOAO_PLUGIN_TOKEN_FILE`、`YOAO_PLUGIN_DATA_DIR`、`YOAO_PLUGIN_DEVICE`、`YOAO_PLUGIN_ASSET_MANIFEST_SHA256`、`YOAO_PLUGIN_REGISTRY_ID` 和 `ROUTE_REGISTRY_ID`。CUDA 部署还需 `YOAO_PLUGIN_GPU_RESOURCE_ID`、`YOAO_PLUGIN_GPU_UUID` 和 `YOAO_PLUGIN_GPU_KEYRING_FILE`。

容器校验随包提供的资产清单摘要。CUDA 容器还需要 `CUDA_VERSION`，并通过 `YOAO_PLUGIN_QUALIFICATION_FILE` 和 `YOAO_PLUGIN_QUALIFICATION_SHA256` 读取经审批的生命周期验收报告。`uv_venv` 进程校验权重计划摘要，每次启动时结合 `YOAO_PLUGIN_LOCKFILE` 和安装身份实测 GPU 显存释放情况，并在 `/setup` 的 `uv_gpu_qualification` 字段中返回结果。

## 运行环境与依赖

- **Python**：`3.10`（`>=3.10,<3.11`）
- **推理栈**：`torch==2.3.1`、`torchvision==0.18.1`、CUDA `12.1`
- **子模块**：构建镜像或运行 `uv sync --locked` 前，需初始化 Git 子模块 `vendor/grounded-sam-2`。源码构建使用 `patch` 为 GroundingDINO 应用补丁，不修改检出的源码。
- **设备策略**：受管 CUDA 插件模式拒绝回退 CPU。
