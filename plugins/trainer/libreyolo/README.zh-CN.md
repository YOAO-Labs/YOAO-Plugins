# LibreYOLO 训练器插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-trainer-libreyolo`（`yoao.trainer.libreyolo`）是基于 LibreYOLO `1.6.0`（LibreYOLO9）实现的官方 MIT 许可目标检测训练器插件，遵循 `yoao-trainer/v1` 协议与 `yoao-extension-manifest/v1` 清单规范。源码、依赖锁与容器镜像均不包含任何 Ultralytics 依赖。

## 支持的能力

- **扩展点与协议**：`trainer`（`yoao-trainer/v1`，清单能力：`train`、`evaluate`、`export_weights`；不声明 `preview`）
- **上游框架**：`libreyolo` `1.6.0`
- **支持任务**：`detect`（仅目标检测）
- **支持架构（共 4 个）**：`libreyolo9t`、`libreyolo9s`、`libreyolo9m`、`libreyolo9c`（`family: "libreyolo9"`、`end2end: false`）
- **数据集契约**：`ultralytics-yolo-1`、`ultralytics-bbox-1`
- **推理兼容性**：`framework: "libreyolo"`、`min_version: "1.6.0"`、`format: "libreyolo-native-state-dict-1.0"`

## 许可证

第一方插件源码采用 [MIT](LICENSE) 许可证，`manifest.json` 声明为 `MIT` 且无 Ultralytics 依赖。PyTorch、CUDA、`pycocotools`、`libreyolo` 随附第三方声明及预训练权重继续适用各自许可。
