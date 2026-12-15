# LibreYOLO Trainer Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-trainer-libreyolo` (`yoao.trainer.libreyolo`) is the official MIT-licensed `yoao-trainer/v1` object detection trainer plugin built on LibreYOLO `1.6.0` (LibreYOLO9). It implements `yoao-extension-manifest/v1` with no Ultralytics dependency anywhere in code, packaging, or container images.

## Capabilities

- **Extension point and protocol**: `trainer` (`yoao-trainer/v1`, manifest capabilities `train`, `evaluate`, `export_weights`; `preview` is not declared)
- **Framework**: `libreyolo` `1.6.0`
- **Tasks**: `detect` (object detection only)
- **Architectures (4 total)**: `libreyolo9t`, `libreyolo9s`, `libreyolo9m`, `libreyolo9c` (`family: "libreyolo9"`, `end2end: false`)
- **Dataset contracts**: `ultralytics-yolo-1`, `ultralytics-bbox-1`
- **Serving compatibility**: `framework: "libreyolo"`, `min_version: "1.6.0"`, `format: "libreyolo-native-state-dict-1.0"`

## License

First-party plugin code is licensed under [MIT](LICENSE), and `manifest.json` declares `MIT` with no Ultralytics dependency. Third-party runtime dependencies (such as PyTorch, CUDA, `pycocotools`, and notices bundled with `libreyolo`) and pretrained weights remain subject to their own licenses.
