# LabelMe JSON 格式适配器安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

## 运行方式

**直接以 Node.js 运行：**

```sh
cd plugins/format-adapter/labelme-json
YOAO_FORMAT_ADAPTER_TOKEN="replace-with-random-token" \
HOST=127.0.0.1 \
PORT=8092 \
node src/server.mjs
```

**受限非 root 容器运行：**

```sh
docker build -t yoao-format-labelme-json:2.0.0 plugins/format-adapter/labelme-json
docker run --rm \
  --read-only \
  --cap-drop ALL \
  --security-opt no-new-privileges \
  --memory 128m \
  --user 1000:1000 \
  -e YOAO_FORMAT_ADAPTER_TOKEN="replace-with-random-token" \
  -p 127.0.0.1:8092:8092 \
  yoao-format-labelme-json:2.0.0
```

在 YOAO 管理端格式适配器设置（`/api/v1/admin/format-adapters`）中填写插件地址与 `YOAO_FORMAT_ADAPTER_TOKEN` 即可完成注册。

## 关键配置

| 环境变量 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `YOAO_FORMAT_ADAPTER_TOKEN` | 是 | 无 | YOAO 平台调用本插件的 Bearer 密钥 |
| `HOST` | 否 | `127.0.0.1`（镜像默认 `0.0.0.0`） | HTTP 监听地址 |
| `PORT` | 否 | `8092` | HTTP 监听端口（`0` 至 `65535`） |

## 运行环境与依赖

- **运行时**：Node.js `>=20.0.0`（容器镜像基于 `node:22-alpine`），零第三方 npm 运行时依赖
- **资源与容器**：`manifest.json` 声明 `memory_mb: 128` 与 `allowed_egress_hosts: []`，支持非 root 用户与只读根文件系统
- **本地测试**：在 `plugins/format-adapter/labelme-json` 目录运行 `node --test test/plugin.test.mjs`
