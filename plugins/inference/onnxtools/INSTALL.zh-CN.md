# ONNX Tools 推理插件安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

本文说明 `yoao-onnxtools-plugin` 的权重准备、配置与运行环境要求，插件能力与许可条款请见[插件介绍](README.zh-CN.md)。

## 模型权重与资产

本仓库与构建镜像均不包含模型权重。`pretrained-model-assets.json` 记录了两个 ONNX 文件（检测模型 `rtdetr-2024080100.onnx` 与属性分类模型 `va_260612.onnx`）的预期大小与 SHA-256 摘要。

- 使用 Compose 独立部署时，将 `YOAO_PLUGIN_TOKEN_FILE` 设为宿主机上的私有 Bearer 令牌文件路径。Compose 会以只读方式挂载该文件。配置令牌不会注册服务。
- 已注册的受管服务须将已审批权重只读挂载到 `YOAO_PLUGIN_DATA_DIR/models`。
- 独立模式下，从 `ONNXTOOLS_MODEL_DIR`（默认 `/app/models`）加载权重。

## 关键配置

容器默认入口为 `python3 -m uvicorn main:app --host 0.0.0.0 --port 8004 --workers 1`。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `ONNXTOOLS_MODEL_DIR` | `/app/models` | 独立模式模型目录（插件模式改用 `YOAO_PLUGIN_DATA_DIR/models`） |
| `ONNXTOOLS_DET_MODEL` | `rtdetr-2024080100.onnx` | 车辆检测 ONNX 文件名 |
| `ONNXTOOLS_VA_MODEL` | `va_260612.onnx` | 车辆属性分类 ONNX 文件名 |
| `ONNXTOOLS_CONF_THRES` | `0.5` | 检测置信度阈值 |
| `ONNXTOOLS_BUILD_TIMEOUT` | `30` | 冷启动构建等待超时（秒） |
| `ONNXTOOLS_IDLE_UNLOAD_SECONDS` | `600` | 整池空闲自动卸载阈值（秒，`<=0` 关闭） |
| `ONNXTOOLS_IDLE_CHECK_INTERVAL` | `60` | 空闲检查周期（秒） |
| `LOG_LEVEL` | `INFO` | Python 日志级别 |

受管插件模式同时读取 `YOAO_PLUGIN_TOKEN_FILE`、`YOAO_PLUGIN_DATA_DIR`、`YOAO_PLUGIN_DEVICE`、`YOAO_PLUGIN_REGISTRY_ID`、`ROUTE_REGISTRY_ID`、`YOAO_PLUGIN_GPU_RESOURCE_ID`、`YOAO_PLUGIN_GPU_UUID` 和 `YOAO_PLUGIN_GPU_KEYRING_FILE`。

- **容器**：启用 CUDA 生命周期管控需要镜像中的 `CUDA_VERSION`，以及经审批的验收报告和摘要（`YOAO_PLUGIN_QUALIFICATION_FILE`、`YOAO_PLUGIN_QUALIFICATION_SHA256`）。
- **受管 uv**：启动器选择 `cuda` 扩展依赖，并提供锁文件和资产清单摘要。服务进程实测 CUDA 显存分配和释放后才声明支持受管生命周期，不接受容器验收报告。每个句柄首次获准加载时还会检查 CUDA 会话能否释放显存。

## 运行环境与依赖

- **Python**：`>=3.10,<3.14`
- **推理栈**：固定提交的 `onnxtools[inference]`、`onnxruntime-gpu==1.22.0`（支持 CUDA 与 CPU）、`numpy==2.2.6`、`opencv-contrib-python-headless==5.0.0.93`
- **无界面镜像**：镜像和 CPU 验证从固定摘要的源码构建 Supervision，使用无界面的 OpenCV contrib 依赖。请勿再安装 GUI 版，两者会写入同一个 `cv2` 模块。
- **CUDA**：容器使用 CUDA 12.8 运行时镜像。Linux AMD64 的 uv 部署需要支持 CUDA 12.8 的 NVIDIA 驱动、`libgl1` 和 `libglib2.0-0`。`cuda` 扩展依赖会安装 CUDA 12.8 运行库和 cuDNN 9。
- **设备策略**：独立部署在 CUDA 不可用时可回退 CPU；受管 CUDA 插件模式拒绝整条业务 session 回退 CPU。
- **环境隔离**：顶层平铺模块（`main`、`schemas`、`predictor`）须安装在独立 Python 环境中。
