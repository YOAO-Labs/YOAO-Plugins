# Ultralytics YOLO Trainer Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-trainer-ultralytics-yolo` (`yoao.trainer.ultralytics-yolo`) is the official `yoao-trainer/v1` trainer plugin for Ultralytics YOLO `8.4.183`. It supports offline object detection and instance segmentation training, configuration validation, and CPU-only augmentation preview under `yoao-extension-manifest/v1`.

## Capabilities

- **Extension point and protocol**: `trainer` (`yoao-trainer/v1`, manifest capabilities `train`, `evaluate`, `preview`, `export_weights`)
- **Framework**: `ultralytics` `8.4.183`
- **Tasks**: `detect` (object detection) and `segment` (instance segmentation)
- **Architectures (30 total)**: `yolov8`, `yolo11`, and `yolo26` across scales `n`, `s`, `m`, `l`, and `x` for detection (`{family}{scale}`) and segmentation (`{family}{scale}-seg`). `yolo26` uses the end-to-end head (`nms=False`, no `dfl` loss gain).
- **Dataset contracts**: `ultralytics-yolo-1`, `ultralytics-bbox-1`, `ultralytics-simple-polygon-1`, `ultralytics-instance-rle-1`
- **Serving compatibility**: `framework: "ultralytics"`, `min_version: "8.4.183"`, `format: null` (segmentation uses the `aap-instance-rle-1` output contract)

## License

First-party plugin code is licensed under [MIT](LICENSE). The container runtime pins `ultralytics==8.4.183`, which is licensed under [AGPL-3.0-only](AGPL-3.0.txt); `manifest.json` declares `AGPL-3.0-only` accordingly. Model weights and other third-party dependencies remain subject to their own terms.
