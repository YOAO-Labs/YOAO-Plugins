# LibreYOLO 训练器插件安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

本文说明 `yoao-trainer-libreyolo` 的 CLI 子命令与运行环境要求，插件能力与许可条款请见[插件介绍](README.zh-CN.md)。

## CLI 子命令

容器入口为 `yoao-trainer-libreyolo`：

```sh
# 无需 GPU 或网络，输出 TrainerCapabilitiesV1 JSON
yoao-trainer-libreyolo describe

# 校验训练配置并输出 ValidateConfigResultV1 JSON
yoao-trainer-libreyolo validate-config --spec /work/input/config-spec.json

# 执行离线确定性训练、评估并生成回执产物
yoao-trainer-libreyolo train --spec /work/input/spec.json --output /work/output
```

- 检查点读取强制使用 `torch.load(..., weights_only=True)`，并在断点恢复时将优化器、EMA、RNG 或 GradScaler 状态异常升级为硬错误。
- 训练过程在输出目录内生成 `libreyolo-data.yaml` 而不修改只读数据集挂载，在具备样本任务标识时写入 `input-membership.json`，最终评估报告标准 COCO 指标（`mAP50-95`、`mAP50`、`mAP75`、`AR100`）。

## 运行环境与依赖

- **Python**：`>=3.11`（容器镜像使用 Python `3.12`）
- **训练栈**：`libreyolo==1.6.0`、`torch==2.14.1+cu132`、`torchvision==0.29.1+cu132`、`pycocotools>=2.0.7,<3`、CUDA `13.2`（无任何 `ultralytics` 依赖）
- **资源与容器**：`manifest.json` 声明 `requires_gpu: true`、`memory_mb: 8192`。镜像以非 root 用户 UID/GID `10001` 在 `--network=none` 环境下运行，缓存目录位于 `/tmp`。
- **模型权重**：本仓库与镜像均不包含基础权重（`LibreYOLO9{t,s,m,c}.pt`），须在运行时将已审批权重只读挂载进容器。
