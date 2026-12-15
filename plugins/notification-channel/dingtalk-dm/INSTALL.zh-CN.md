# 钉钉企业通知渠道安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

## 钉钉开放平台前置准备

1. 登录钉钉开放平台，创建一个企业内部应用。
2. 在应用能力中开启**机器人**能力，配置机器人名称与简介，并发布应用版本使目标组织成员可见。
3. 在**权限管理**中开通 `qyapi_robot_sendmsg`（企业机器人单聊消息发送）接口权限。
4. 记录应用的 `AppKey`（Client ID）、`AppSecret`（Client Secret）以及 `RobotCode`（通常与 `AppKey` 一致）。
5. 在钉钉管理后台的**通讯录**成员详情中查看需要接收通知成员的员工 `user_id`。

## 插件市场一键容器部署

1. 在 YOAO 管理后台进入**插件市场**，选择**钉钉企业通知**（`yoao-dingtalk-dm`）。
2. 按表单填写 `config_schema` 字段：`app_key`、`app_secret`、`robot_code`，以及可选的 `public_base_url`。
3. 确认部署容器。YOAO 会通过只读密钥文件注入 `YOAO_CHANNEL_AUTH_TOKEN_FILE` 与 `DINGTALK_APP_SECRET_FILE`，并自动注册 `dingtalk_dm` 通知渠道。
4. 平台成员在**通知偏好**中填写自己的钉钉员工 `user_id` 并完成地址验证。

## 手动部署

手动部署前请先生成用于平台鉴权的随机 Bearer 令牌 `YOAO_CHANNEL_AUTH_TOKEN`。

**直接以 Node.js 运行：**

```sh
cd plugins/notification-channel/dingtalk-dm
YOAO_CHANNEL_HOST=0.0.0.0 \
YOAO_CHANNEL_PORT=8090 \
YOAO_CHANNEL_AUTH_TOKEN="replace-with-strong-random-token" \
DINGTALK_APP_KEY="dingxxxxxxxxxxxx" \
DINGTALK_APP_SECRET="xxxxxxxxxxxxxxxx" \
DINGTALK_ROBOT_CODE="dingxxxxxxxxxxxx" \
YOAO_PUBLIC_BASE_URL="https://yoao.example.com" \
node src/server.mjs
```

**受限非 root 容器运行：**

```sh
docker build -t yoao-dingtalk-dm:1.0.0 plugins/notification-channel/dingtalk-dm
docker run -d \
  --name yoao-dingtalk-dm \
  --read-only \
  --cap-drop ALL \
  --security-opt no-new-privileges \
  --memory 128m \
  --user 1000:1000 \
  -p 127.0.0.1:8090:8090 \
  -e YOAO_CHANNEL_AUTH_TOKEN="replace-with-strong-random-token" \
  -e DINGTALK_APP_KEY="dingxxxxxxxxxxxx" \
  -e DINGTALK_APP_SECRET="xxxxxxxxxxxxxxxx" \
  -e DINGTALK_ROBOT_CODE="dingxxxxxxxxxxxx" \
  -e YOAO_PUBLIC_BASE_URL="https://yoao.example.com" \
  yoao-dingtalk-dm:1.0.0
```

在 YOAO 管理端通知渠道设置（`/api/v1/admin/notification-channels`）中填写插件地址与 `YOAO_CHANNEL_AUTH_TOKEN` 并启用 `dingtalk_dm` 后，成员即可在通知偏好中绑定并验证自己的钉钉员工 `user_id`。

## 关键配置

密钥类变量支持直接传值或通过 `*_FILE` 指定只读凭据文件路径（每组二选一，不可同时设置）。

| 环境变量 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `YOAO_CHANNEL_HOST` | 否 | `127.0.0.1`（镜像默认 `0.0.0.0`） | HTTP 监听地址 |
| `YOAO_CHANNEL_PORT` | 否 | `8090` | HTTP 监听端口（`0` 至 `65535`） |
| `YOAO_CHANNEL_AUTH_TOKEN` / `*_FILE` | 是 | 无 | YOAO 平台调用本插件的 Bearer 密钥 |
| `DINGTALK_APP_KEY` / `*_FILE` | 是 | 无 | 钉钉企业内部应用 AppKey |
| `DINGTALK_APP_SECRET` / `*_FILE` | 是 | 无 | 钉钉企业内部应用 AppSecret |
| `DINGTALK_ROBOT_CODE` / `*_FILE` | 是 | 无 | 钉钉应用机器人 RobotCode |
| `DINGTALK_API_BASE` | 否 | `https://api.dingtalk.com` | 钉钉开放平台 API 基址 |
| `YOAO_PUBLIC_BASE_URL` | 否 | 空 | YOAO 外部访问基址，用于生成 ActionCard 跳转链接 |
| `DINGTALK_HTTP_TIMEOUT_MS` | 否 | `8000` | 单次投递共享的钉钉上游总超时毫秒数（`500` 至 `9000`） |
| `DINGTALK_DEDUP_TTL_MS` | 否 | `86400000` | 内存 `delivery_id` 幂等缓存保留毫秒数（`1000` 至 `604800000`） |
| `DINGTALK_DEDUP_MAX_ENTRIES` | 否 | `10000` | 内存幂等缓存最大条目数（`10` 至 `100000`） |

## 运行环境与依赖

- **运行时**：Node.js `>=20.0.0`（容器镜像基于 `node:22-alpine`），零第三方 npm 运行时依赖
- **资源与容器**：`manifest.json` 声明 `memory_mb: 128`，支持非 root 用户与只读根文件系统
- **本地测试**：在 `plugins/notification-channel/dingtalk-dm` 目录运行 `node --test test/*.test.mjs`
