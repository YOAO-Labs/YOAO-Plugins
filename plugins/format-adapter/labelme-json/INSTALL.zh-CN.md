# LabelMe JSON 格式适配器安装与运行

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

## 运行方式

YOAO 宿主直接按照 `manifest.json` 声明的入口（`["node", "src/main.mjs"]`）以本地 `stdio-v1` 子进程方式运行本插件，无需 Docker 容器、HTTP 服务端口或 Bearer 令牌。

如需在本地命令行直接验证：

```sh
cd plugins/format-adapter/labelme-json
YOAO_FORMAT_INPUT_DIR=/path/to/input-dir \
YOAO_FORMAT_OUTPUT_DIR=/path/to/output-dir \
YOAO_FORMAT_PACKAGE_DIR="$(pwd)" \
node src/main.mjs <<'EOF'
{"type":"meta","protocol_version":"yoao-format-adapter/stdio-v1","operation":"parse_import","format_id":"labelme-json","media_type":"image","input_handle":"sample.json","mapping":{},"options":{}}
{"type":"end"}
EOF
```

## 环境变量

| 环境变量 | 是否必填 | 说明 |
| --- | --- | --- |
| `YOAO_FORMAT_INPUT_DIR` | `parse_import` 必填 | 宿主暂存导入文件的根目录，`input_handle` 必须安全解析到该目录之内 |
| `YOAO_FORMAT_OUTPUT_DIR` | 可选 | 宿主分配的输出临时目录 |
| `YOAO_FORMAT_PACKAGE_DIR` | 可选 | 插件包安装目录 |

## 运行环境与依赖

- **运行时**：Node.js `>=20.0.0`，零第三方 npm 运行时依赖
- **隔离特性**：纯 stdio 子进程，不监听网络端口，无需外网访问
- **本地测试**：在 `plugins/format-adapter/labelme-json` 目录运行 `node --test test/plugin.test.mjs`
