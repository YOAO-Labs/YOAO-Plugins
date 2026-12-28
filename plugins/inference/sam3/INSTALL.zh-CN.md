# SAM3 推理插件安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

本文说明 `yoao-sam3-plugin` 的权重准备、配置与运行环境要求，插件能力与许可条款请见[插件介绍](README.zh-CN.md)。

## 模型权重与资产

本仓库与构建镜像均不包含模型权重，服务启动时也不会自动下载权重。`sam3_plugin/pretrained-assets.json` 记录了 `checkpoints/sam3.pt`（`facebook/sam3`）与 `checkpoints/sam3.1_multiplex.pt`（`facebook/sam3.1`）的路径、大小与 SHA-256 摘要。

- 使用 Compose 独立部署时，将 `YOAO_PLUGIN_TOKEN_FILE` 设为宿主机上的私有 Bearer 令牌文件路径。Compose 会以只读方式挂载该文件。配置令牌不会注册服务。
- 受管容器须将获批权重挂载到 `YOAO_PLUGIN_DATA_DIR/checkpoints`。资产摘要对应随包发布的 `pretrained-assets.json`。
- 使用 `uv_venv` 时，部署器将获批权重放入 `YOAO_PLUGIN_DATA_DIR/models`。资产摘要对应 `manifest.json` 中的权重计划。
- 独立模式下，默认从 `CHECKPOINT_DIR`（`/app/checkpoints`）读取权重。
- 上述两个 Hugging Face 仓库均为独立门控（gated）仓库。获准管理员须分别申请访问权限，并可在独立的准备环境中运行 `scripts/download_checkpoints.py`；切勿将访问凭据打入容器镜像。

## 关键配置

容器默认入口为 `uvicorn main:app --host 0.0.0.0 --port 8002 --workers 1`，镜像默认设置 `HOME=/tmp` 以兼容非 root 及只读根文件系统下的内核缓存写入。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CHECKPOINT_DIR` | `/app/checkpoints` | 独立模式权重目录，受管部署使用上文列出的路径 |
| `SAM3_SCORE_THRESHOLD` | `0.5` | 默认置信度阈值 |
| `SAM3_EMBEDDING_CACHE_SIZE` | `32` | 交互式分割图像特征缓存容量 |
| `SAM3_MODEL_POOL_BUILD_TIMEOUT` | `120` | 模型池冷启动等待超时（秒） |
| `SAM3_IDLE_UNLOAD_SECONDS` | `600` | 空闲自动卸载阈值（秒，`<=0` 关闭） |
| `SAM3_IDLE_CHECK_INTERVAL` | `60` | 空闲检查周期（秒） |
| `SAM3_VIDEO_MAX_WINDOW_FRAMES` | `16` | SAM 3.1 多路文本跟踪单窗口最大帧数 |
| `SAM3_PVS_MAX_WINDOW_FRAMES` | `16` | PVS 交互式视频跟踪单窗口最大帧数 |
| `SAM3_PVS_MAX_CONTEXT_FRAMES` | `16` | PVS 持久化上下文最大帧数（大于窗口帧数时启用会话模式） |
| `SAM3_VIDEO_USE_FA3` | `0` | 设为 `1` 时在视频推理中启用 FlashAttention-3 |
| `LOG_LEVEL` | `INFO` | Python 日志级别 |

受管插件模式同时读取 `YOAO_PLUGIN_TOKEN_FILE`、`YOAO_PLUGIN_DATA_DIR`、`YOAO_PLUGIN_DEVICE`、`YOAO_PLUGIN_ASSET_MANIFEST_SHA256`、`YOAO_PLUGIN_REGISTRY_ID`、`ROUTE_REGISTRY_ID`、`YOAO_PLUGIN_GPU_RESOURCE_ID`、`YOAO_PLUGIN_GPU_UUID` 和 `YOAO_PLUGIN_GPU_KEYRING_FILE`。容器使用经审批的验收报告（`YOAO_PLUGIN_QUALIFICATION_FILE` 和 `YOAO_PLUGIN_QUALIFICATION_SHA256`）。`uv_venv` 进程在启动时测量显存释放情况，将结果与 `YOAO_PLUGIN_LOCKFILE` 及权重计划绑定。

## 运行环境与依赖

- **Python**：`3.12`（`>=3.12,<3.13`）
- **推理栈**：`torch==2.7.1`、`torchvision==0.22.1`、CUDA `12.8`
- **子模块**：构建镜像前需初始化 Git 子模块 `vendor/sam3`。
- **设备策略**：强制要求 CUDA；设备不可用或构建失败时直接报错，不回退 CPU。
