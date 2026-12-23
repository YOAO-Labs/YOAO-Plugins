# LibreYOLO 推理插件安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

本文说明 `yoao-libreyolo-plugin` 的权重准备、配置与运行环境要求，插件能力与许可条款请见[插件介绍](README.zh-CN.md)。

## 模型权重与资产

本仓库与构建镜像均不包含模型权重，推理过程也不会自动下载权重。插件内置版本化预训练资产清单 `yoao_libreyolo_plugin/controlled-model-assets.json`，固定记录四个官方 YOLOv9 权重的文件名、来源与 SHA-256 摘要。

在获准环境中启动服务前，可显式下载并校验所需权重：

```sh
yoao-libreyolo prepare-assets --size t --asset-dir /var/lib/yoao-libreyolo/assets
```

如需暴露其他规格，可分别传入 `--size s`、`m` 或 `c`。资产清单可见不代表已获得下载、启用或再分发授权。

## 关键配置

容器默认入口为 `yoao-libreyolo serve --host 0.0.0.0 --port 8000`（以 UID/GID `10001` 运行）。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `YOAO_PLUGIN_TOKEN_FILE` | 必填 | 私有 Bearer 令牌文件路径（不少于 32 个字符） |
| `YOAO_PLUGIN_DEVICE` | `cpu` | 运行设备（`cpu` 或 `cuda:0`） |
| `YOAO_PLUGIN_ASSET_DIR` | `/var/lib/yoao-libreyolo/assets` | 已校验预训练权重目录 |
| `YOAO_PLUGIN_DATA_DIR` | `/var/lib/yoao-libreyolo` | 私有状态目录（受管模型保存在 `managed/` 下） |
| `YOAO_PLUGIN_ASSET_ORIGINS` | 空 | 允许拉取受管模型的来源列表（逗号分隔） |
| `YOAO_PLUGIN_IMAGE_HOSTS` | 空 | 允许拉取远程图像的主机列表（逗号分隔） |

受管 CUDA 部署还需提供 `YOAO_PLUGIN_REGISTRY_ID`、`YOAO_PLUGIN_GPU_RESOURCE_ID`、`YOAO_PLUGIN_GPU_UUID`（物理 `GPU-...`）与 `YOAO_PLUGIN_GPU_KEYRING_FILE`（Ed25519 公钥验签 keyring JSON）。仅当同时挂载经审批的验收报告与摘要（`YOAO_PLUGIN_QUALIFICATION_FILE`、`YOAO_PLUGIN_QUALIFICATION_SHA256`、`YOAO_PLUGIN_OCI_ARTIFACT`、`YOAO_PLUGIN_IMAGE_ID`）时，服务才会声明受管 GPU 生命周期能力。

本地 CPU 回环调试可运行 `yoao-libreyolo serve --local --device cpu --host 127.0.0.1 --port 8000`。

## 运行环境与依赖

- **Python**：`>=3.11`
- **推理栈**：`libreyolo==1.6.0`、`torch==2.14.1+cu132`、`torchvision==0.29.1+cu132`（CUDA `13.2` 基线）
- **精度与回退策略**：固定 FP32 执行，禁用 half、AMP 与 TF32；CUDA 设备校验失败时直接报错，不回退 CPU。
