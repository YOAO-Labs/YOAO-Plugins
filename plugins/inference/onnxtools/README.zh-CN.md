# ONNX Tools 推理插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-onnxtools-plugin` 是基于 [onnxtools](https://github.com/yyq19990828/onnxtools) 与 ONNX Runtime `1.22.0` 实现的 YOAO 两阶段车辆属性推理插件。插件遵循 YOAO ML Backend 协议 v2.2，同时提供检测加属性的复合管道与可独立编排的检测、分类原子模型。

## 能力与模型

| `/setup` 模型 ID | 任务 | 组合形态 | 输入 | 输出 | ORT session 数 |
| --- | --- | --- | --- | --- | --- |
| `vehicle-attr` | `detect` | `composite`（RT-DETR + PP-LCNet） | `full_image`、`crop` | `bbox` + `vehicle_type`、`color` | 2 |
| `vehicle-detect` | `detect` | `atom`（仅 RT-DETR） | `full_image`、`crop` | `bbox` | 1 |
| `vehicle-attr-classify` | `classify` | `atom`（仅 PP-LCNet） | `full_image`、`crop` | `vehicle_type`、`color`（不产出几何框） | 1 |

- **车型（`vehicle_type`，13 类）**：`car`（小车）、`truck`（卡车）、`bus`（公交）、`tanker`（油罐车）、`slagcar`（渣土车）、`fire_engine`（消防车）、`mixer`（混凝土搅拌车）、`ambulance`（救护车）、`police_car`（警车）、`engineering_truck`（工程车）、`hazardous_goods_vehicle`（危险品运输车）、`manned_sweeping_vehicle`（有人扫路车）、`school_bus`（校车）。
- **颜色（`color`，11 类）**：`black`（黑）、`white`（白）、`gray`（灰）、`red`（红）、`yellow`（黄）、`green`（绿）、`blue`（蓝）、`purple`（紫）、`brown`（棕）、`pink`（粉）、`other`（其他）。
- `/setup` 为 `vehicle-attr` 与 `vehicle-attr-classify` 自报 `output_attribute_schema`，方便项目直接导入属性分类选项。

## 许可证

第一方插件源码采用 [MIT](LICENSE) 许可证。上游 `onnxtools` 与第三方运行时依赖遵循各自许可。

`rtdetr-2024080100.onnx` 与 `va_260612.onnx` 的来源与许可尚未核实；`pretrained-model-assets.json` 不授予下载、使用或再分发权利，部署前须由管理员独立核查授权。
