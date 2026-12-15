# LabelMe JSON Format Adapter Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

## Running

**Bare Node.js process:**

```sh
cd plugins/format-adapter/labelme-json
YOAO_FORMAT_ADAPTER_TOKEN="replace-with-random-token" \
HOST=127.0.0.1 \
PORT=8092 \
node src/server.mjs
```

**Hardened OCI container:**

```sh
docker build -t yoao-format-labelme-json:1.0.0 plugins/format-adapter/labelme-json
docker run --rm \
  --read-only \
  --cap-drop ALL \
  --security-opt no-new-privileges \
  --memory 128m \
  --user 1000:1000 \
  -e YOAO_FORMAT_ADAPTER_TOKEN="replace-with-random-token" \
  -p 127.0.0.1:8092:8092 \
  yoao-format-labelme-json:1.0.0
```

Register the endpoint URL and `YOAO_FORMAT_ADAPTER_TOKEN` in YOAO's admin format-adapter settings (`/api/v1/admin/format-adapters`).

## Configuration

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `YOAO_FORMAT_ADAPTER_TOKEN` | Yes | None | Bearer token required from YOAO |
| `HOST` | No | `127.0.0.1` (`0.0.0.0` in image) | HTTP listen host |
| `PORT` | No | `8092` | HTTP listen port (`0` to `65535`) |

## Runtime requirements

- **Runtime**: Node.js `>=20.0.0` (container image uses `node:22-alpine`), zero third-party npm dependencies
- **Resources and container**: `manifest.json` declares `memory_mb: 128` and `allowed_egress_hosts: []`; runs as non-root with a read-only root filesystem
- **Tests**: run `node --test test/plugin.test.mjs` inside `plugins/format-adapter/labelme-json`
