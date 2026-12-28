# Ultralytics YOLO 推理插件安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

本文说明 `yoao-ultralytics-yolo-plugin` 的权重准备、配置与运行环境要求，插件能力与许可条款请见[插件介绍](README.zh-CN.md)。

## 模型权重与资产

使用带按需权重清单的官方 uv 包时，先安装服务，再从实例详情选择 YOLOv8n 或 YOLO11n 的检测或分割权重。核实 AGPL-3.0 或适用的商业授权后再确认下载。目标机从 Ultralytics 发布页获取所选文件并校验摘要，不会在推理时自动下载。该读取授权不允许平台再分发权重。以下 `model-assets` 步骤适用于容器。

本仓库与构建镜像均不包含模型权重。`yolo_plugin/pretrained-assets.json` 描述了 30 个受控检测与分割基础模型（`yolov8`、`yolo11`、`yolo26` × `n/s/m/l/x`）以及 6 个推理与文本编码器资产（`yolo11s-pose.pt`、`yolo11s-obb.pt`、`yolov8s-worldv2.pt`、`yoloe-11s-seg.pt`、`ViT-B-32.pt`、`mobileclip_blt.ts`）。

- 使用 Compose 独立部署时，将 `YOAO_PLUGIN_TOKEN_FILE` 设为宿主机上的私有 Bearer 令牌文件路径。Compose 会以只读方式挂载该文件。配置令牌不会注册服务。
- 已注册的受管容器将可变权重与回执放在 `YOAO_PLUGIN_DATA_DIR/checkpoints`，已校验受控资产位于 `YOAO_PLUGIN_DATA_DIR/model-assets`。
- 独立模式下默认从 `YOLO_CHECKPOINTS_DIR`（`/app/checkpoints`）读取权重。
- 管理员可使用 `python -m scripts.prepare_assets`（从已审批的本地权重文件准备受控资产）或 `python -m scripts.download_weights`（按需下载闭集官方权重）。
- 设置 `YOLO_STRICT_OFFLINE=1` 可禁止 Ultralytics 联网下载权重；离线使用开放词汇模型时仍须提前准备本地文本编码器并隔离网络。

## 关键配置

容器默认入口为 `uvicorn main:app --host 0.0.0.0 --port 8003 --workers 1`。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `YOAO_PLUGIN_TOKEN_FILE` | Compose 独立部署时必填 | 私有 Bearer 令牌文件路径（不少于 32 个字符） |
| `YOAO_PLUGIN_DEVICE` / `YOLO_DEVICE` | `cuda:0` | 运行设备（`cpu` 或 `cuda:0`）；插件模式读取 `YOAO_PLUGIN_DEVICE` |
| `YOAO_PLUGIN_DATA_DIR` / `YOLO_CHECKPOINTS_DIR` | `/app/checkpoints` | 资产根目录；插件模式使用 `YOAO_PLUGIN_DATA_DIR` |
| `YOLO_MODEL_POOL_CAP` | `2` | 模型池最大常驻模型数 |
| `YOLO_BUILD_TIMEOUT` | `30` | 冷启动构建等待超时（秒） |
| `YOLO_IDLE_UNLOAD_SECONDS` | `600` | 空闲自动卸载阈值（秒，`<=0` 关闭） |
| `YOLO_IDLE_CHECK_INTERVAL` | `60` | 空闲检查周期（秒） |
| `YOLO_STRICT_OFFLINE` | `0` | 设为 `1` 时禁止联网下载权重 |
| `YOLO_TRACKER_MAX_FRAMES` | `900` | 单次视频跟踪请求最大帧数 |
| `LOG_LEVEL` | `INFO` | Python 日志级别 |

插件模式同时需要 `YOAO_PLUGIN_ID`、`YOAO_PLUGIN_VERSION`、`YOAO_PLUGIN_REGISTRY_ID` 与 `ROUTE_REGISTRY_ID`。受管 CUDA 部署还需 `YOAO_PLUGIN_GPU_RESOURCE_ID`、`YOAO_PLUGIN_GPU_UUID`、`YOAO_PLUGIN_GPU_KEYRING_FILE` 以及镜像内置的 `CUDA_VERSION=13.2`；仅当经审批的验收报告与摘要（`YOAO_PLUGIN_QUALIFICATION_FILE`、`YOAO_PLUGIN_QUALIFICATION_SHA256`）匹配当前部署时，`/setup` 才会声明受管 GPU 生命周期能力。

## 运行环境与依赖

- **Python**：`>=3.11,<3.14`
- **推理栈**：`ultralytics==8.4.183`、固定提交的 Ultralytics CLIP 分支、`torch==2.14.1+cu132`、`torchvision==0.29.1+cu132`、CUDA `13.2`
- **设备策略**：支持 CPU 与 CUDA；受管 CUDA 插件模式拒绝回退 CPU。
- **环境隔离**：顶层平铺模块（`main`、`schemas`、`predictor`）须安装在独立 Python 环境中，避免与其他平铺后端冲突。
