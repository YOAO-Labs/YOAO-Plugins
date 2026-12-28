# Ultralytics YOLO 训练器插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-trainer-ultralytics-yolo`（`yoao.trainer.ultralytics-yolo`）是面向 Ultralytics YOLO `8.4.183` 的官方 `yoao-trainer/v1` 训练器插件，遵循 `yoao-extension-manifest/v1` 清单规范，支持离线目标检测与实例分割训练、配置校验及纯 CPU 数据增强预览。

## 支持的能力

- **扩展点与协议**：`trainer`（`yoao-trainer/v1`，清单能力：`train`、`evaluate`、`preview`、`export_weights`）
- **上游框架**：`ultralytics` `8.4.183`
- **支持任务**：`detect`（目标检测）、`segment`（实例分割）
- **支持架构（共 30 个）**：`yolov8`、`yolo11`、`yolo26` × `n`/`s`/`m`/`l`/`x` 的检测（`{family}{scale}`）与分割（`{family}{scale}-seg`）架构；其中 `yolo26` 采用端到端检测头（固定 `nms=False`，不适用 `dfl` 损失权重）。
- **数据集契约**：`ultralytics-yolo-1`、`ultralytics-bbox-1`、`ultralytics-simple-polygon-1`、`ultralytics-instance-rle-1`
- **推理兼容性**：`framework: "ultralytics"`、`min_version: "8.4.183"`、`format: null`（实例分割使用 `aap-instance-rle-1` 输出契约）

## 许可证

第一方插件源码采用 [MIT](LICENSE) 许可证。容器运行时固定依赖 `ultralytics==8.4.183`（采用 [AGPL-3.0-only](AGPL-3.0.txt) 许可），`manifest.json` 相应声明为 `AGPL-3.0-only`。模型权重与其他第三方依赖继续适用各自条款。
