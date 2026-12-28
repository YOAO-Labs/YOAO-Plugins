# Ultralytics YOLO 训练器插件安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

本文说明 `yoao-trainer-ultralytics-yolo` 的 CLI 子命令与运行环境要求，插件能力与许可条款请见[插件介绍](README.zh-CN.md)。

## CLI 子命令

容器入口为 `yoao-trainer-ultralytics-yolo`：

```sh
# 输出 TrainerCapabilitiesV1 JSON（架构列表、基础权重 SHA-256 目录、参数 schema）
yoao-trainer-ultralytics-yolo describe

# 校验训练配置并输出 ValidateConfigResultV1 JSON（校验不通过时同样返回退出码 0）
yoao-trainer-ultralytics-yolo validate-config --spec /work/input/config-spec.json

# 执行离线固定批大小训练、评估并生成回执产物
yoao-trainer-ultralytics-yolo train --spec /work/input/spec.json --output /work/output

# 执行纯 CPU 确定性数据增强预览（输出 preview-*.png 与 report.json）
yoao-trainer-ultralytics-yolo preview --spec /work/input/spec.json --output /work/output
```

- `train` 在离线环境中禁用遥测并以确定性配置运行，产出支持断点续训的检查点、`input-membership.json`、单调递增的 `events.jsonl` 与原子写入的 `result.json` 回执。
- `preview` 强制在纯 CPU 下运行（`CUDA_VISIBLE_DEVICES=""`），并施加内存、CPU 时间与超时约束。

## 运行环境与依赖

- **Python**：`>=3.11,<3.14`（容器镜像使用 Python `3.12`）
- **训练栈**：`ultralytics==8.4.183`、`torch==2.14.1+cu132`、`torchvision==0.29.1+cu132`、CUDA `13.2`
- **资源与容器**：`manifest.json` 声明 `requires_gpu: true`、`memory_mb: 8192`。镜像以非 root 用户 UID/GID `10001` 在 `--network=none` 环境下运行，缓存目录位于 `/tmp`。
- **模型权重**：本仓库与镜像均不包含 30 个受控基础 `.pt` 权重，须在运行时将已审批权重只读挂载进容器。
