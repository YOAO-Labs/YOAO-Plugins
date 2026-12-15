# 企业微信应用通知渠道安装与部署

[English](INSTALL.md) | 简体中文 | [插件介绍](README.zh-CN.md)

## 企业微信前置准备与个人微信直收配置

1. 登录企业微信管理后台，在**我的企业**中记录企业 ID（**CorpID**）。
2. 进入**应用管理 -> 自建 -> 创建应用**，创建自建应用并将可见范围配置为包含目标成员。
3. 在自建应用详情页记录数字 **AgentId** 与应用 **Secret**，并将插件部署主机的出口 IP 添加到应用的**企业可信 IP** 白名单。
4. 如需成员在个人微信直接接收通知，进入管理后台**我的企业 -> 微信插件**，复制邀请关注二维码让成员用个人微信扫码关注，并开启**允许在微信中接收通知**。
5. 在管理后台**通讯录**成员详情中查看需要接收通知成员的账号 **UserID**。

## 插件市场一键容器部署

1. 在 YOAO 管理后台进入**插件市场**，选择**企业微信应用通知（支持个人微信）**（`yoao-wecom-dm`）。
2. 按表单填写 `config_schema` 字段：`corp_id`、`agent_id`、`corp_secret`，以及可选的 `public_base_url`。
3. 确认部署容器。YOAO 会通过只读密钥文件注入 `YOAO_CHANNEL_AUTH_TOKEN_FILE` 与 `WECOM_CORP_SECRET_FILE`，并自动注册 `wecom_dm` 通知渠道。
4. 平台成员在**通知偏好**中填写自己的企业微信成员 `userid` 并完成地址验证。

## 手动部署

手动部署前请先生成用于平台鉴权的随机 Bearer 令牌 `YOAO_CHANNEL_AUTH_TOKEN`。

**直接以 Node.js 运行：**

```sh
cd plugins/notification-channel/wecom-dm
YOAO_CHANNEL_HOST=0.0.0.0 \
YOAO_CHANNEL_PORT=8090 \
YOAO_CHANNEL_AUTH_TOKEN="replace-with-strong-random-token" \
WECOM_CORP_ID="wwxxxxxxxxxxxxxxxx" \
WECOM_AGENT_ID="1000002" \
WECOM_CORP_SECRET="xxxxxxxxxxxxxxxx" \
YOAO_PUBLIC_BASE_URL="https://yoao.example.com" \
node src/server.mjs
```

**受限非 root 容器运行：**

```sh
docker build -t yoao-wecom-dm:1.0.0 plugins/notification-channel/wecom-dm
docker run -d \
  --name yoao-wecom-dm \
  --read-only \
  --cap-drop ALL \
  --security-opt no-new-privileges \
  --memory 128m \
  --user 1000:1000 \
  -p 127.0.0.1:8090:8090 \
  -e YOAO_CHANNEL_AUTH_TOKEN="replace-with-strong-random-token" \
  -e WECOM_CORP_ID="wwxxxxxxxxxxxxxxxx" \
  -e WECOM_AGENT_ID="1000002" \
  -e WECOM_CORP_SECRET="xxxxxxxxxxxxxxxx" \
  -e YOAO_PUBLIC_BASE_URL="https://yoao.example.com" \
  yoao-wecom-dm:1.0.0
```

在 YOAO 管理端通知渠道设置（`/api/v1/admin/notification-channels`）中填写插件地址与 `YOAO_CHANNEL_AUTH_TOKEN` 并启用 `wecom_dm` 后，成员即可在通知偏好中绑定并验证自己的企业微信 `userid`。

## 关键配置

密钥类变量支持直接传值或通过 `*_FILE` 指定只读凭据文件路径（每组二选一，不可同时设置）。

| 环境变量 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `YOAO_CHANNEL_HOST` | 否 | `127.0.0.1`（镜像默认 `0.0.0.0`） | HTTP 监听地址 |
| `YOAO_CHANNEL_PORT` | 否 | `8090` | HTTP 监听端口（`0` 至 `65535`） |
| `YOAO_CHANNEL_AUTH_TOKEN` / `*_FILE` | 是 | 无 | YOAO 平台调用本插件的 Bearer 密钥 |
| `WECOM_CORP_ID` / `*_FILE` | 是 | 无 | 企业微信企业 CorpID |
| `WECOM_AGENT_ID` | 是 | 无 | 企业微信自建应用数字 AgentId |
| `WECOM_CORP_SECRET` / `*_FILE` | 是 | 无 | 企业微信自建应用 Secret |
| `WECOM_API_BASE` | 否 | `https://qyapi.weixin.qq.com` | 企业微信 API 基址 |
| `YOAO_PUBLIC_BASE_URL` | 否 | 空 | YOAO 外部访问基址，用于生成 `textcard` 跳转链接（留空时自动降级为纯文本 `text` 消息） |
| `WECOM_HTTP_TIMEOUT_MS` | 否 | `8000` | 单次投递共享的企业微信上游总超时毫秒数（`500` 至 `9000`） |
| `WECOM_DEDUP_TTL_MS` | 否 | `86400000` | 内存 `delivery_id` 幂等缓存保留毫秒数（`1000` 至 `604800000`） |
| `WECOM_DEDUP_MAX_ENTRIES` | 否 | `10000` | 内存幂等缓存最大条目数（`10` 至 `100000`） |

## 运行环境与依赖

- **运行时**：Node.js `>=20.0.0`（容器镜像基于 `node:22-alpine`），零第三方 npm 运行时依赖
- **资源与容器**：`manifest.json` 声明 `memory_mb: 128`，支持非 root 用户与只读根文件系统
- **本地测试**：在 `plugins/notification-channel/wecom-dm` 目录运行 `node --test test/*.test.mjs`
