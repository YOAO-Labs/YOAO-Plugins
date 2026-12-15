# ONNX Tools Inference Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-onnxtools-plugin` is a two-stage vehicle attribute inference plugin for YOAO built on [onnxtools](https://github.com/yyq19990828/onnxtools) and ONNX Runtime `1.22.0`. It implements YOAO ML Backend protocol v2.2 and exposes both a combined detection-and-attribute pipeline and standalone atomic handles for multi-stage workflows.

## Capabilities and models

| `/setup` model ID | Task | Composition | Inputs | Outputs | ORT sessions |
| --- | --- | --- | --- | --- | --- |
| `vehicle-attr` | `detect` | `composite` (RT-DETR + PP-LCNet) | `full_image`, `crop` | `bbox` + `vehicle_type`, `color` | 2 |
| `vehicle-detect` | `detect` | `atom` (RT-DETR only) | `full_image`, `crop` | `bbox` | 1 |
| `vehicle-attr-classify` | `classify` | `atom` (PP-LCNet only) | `full_image`, `crop` | `vehicle_type`, `color` (no geometry) | 1 |

- **`vehicle_type`** (13 classes): `car`, `truck`, `bus`, `tanker`, `slagcar`, `fire_engine`, `mixer`, `ambulance`, `police_car`, `engineering_truck`, `hazardous_goods_vehicle`, `manned_sweeping_vehicle`, `school_bus`.
- **`color`** (11 classes): `black`, `white`, `gray`, `red`, `yellow`, `green`, `blue`, `purple`, `brown`, `pink`, `other`.
- `/setup` publishes `output_attribute_schema` for `vehicle-attr` and `vehicle-attr-classify` so projects can import the attribute classification options directly.

## License

First-party plugin code is licensed under [MIT](LICENSE). Upstream `onnxtools` and third-party runtime dependencies remain subject to their own licenses.

Provenance and licenses for `rtdetr-2024080100.onnx` and `va_260612.onnx` are unverified; `pretrained-model-assets.json` grants no rights to download, use, or redistribute those files, and administrators must verify rights independently before deployment.
