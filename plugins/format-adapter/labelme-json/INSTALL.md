# LabelMe JSON Format Adapter Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

## Running

YOAO runs this plugin directly as a local `stdio-v1` subprocess using the entrypoint declared in `manifest.json` (`["node", "src/main.mjs"]`). No Docker container, HTTP listener, port, or bearer token is required.

To invoke the plugin manually for local verification:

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

## Environment variables

| Variable | Required | Description |
| --- | --- | --- |
| `YOAO_FORMAT_INPUT_DIR` | For `parse_import` | Root directory containing staged import files; `input_handle` must resolve inside this directory |
| `YOAO_FORMAT_OUTPUT_DIR` | Optional | Host-provisioned output scratch directory |
| `YOAO_FORMAT_PACKAGE_DIR` | Optional | Installed plugin package directory |

## Runtime requirements

- **Runtime**: Node.js `>=20.0.0`, zero third-party npm dependencies
- **Isolation**: Pure stdio subprocess with no listening sockets and no outbound network access
- **Tests**: run `node --test test/plugin.test.mjs` inside `plugins/format-adapter/labelme-json`
