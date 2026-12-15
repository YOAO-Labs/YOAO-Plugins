# 企业微信应用通知渠道插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-wecom-dm`（`channel_id: "wecom_dm"`）是零依赖的 Node.js（`>=20`）原生 ESM 通知渠道插件，实现 `yoao-notification-channel/v1` 协议与 `yoao-extension-manifest/v1` 清单规范。

插件接收 YOAO 平台投递的脱敏 5 字段事件信封，通过企业微信自建应用向绑定成员的 `userid` 发送 `textcard` 卡片或 `text` 文本消息。企业开启官方「微信插件」后，成员无需安装企业微信客户端，即可在个人微信中直接接收通知。插件不接触平台数据库、用户 JWT、平台管理凭据或用户列表。

## 能力与接口

- **扩展点与协议**：`notification_channel`（`yoao-notification-channel/v1`）
- **支持能力**：`deliver`、`verify_address`
- **收件地址格式**：`{"userid": "ZhangSan"}`（1 至 64 个字符，不含空白、`|`、控制字符或 `@all`）
- **允许出站主机**：`qyapi.weixin.qq.com`

| 接口 | 鉴权 | 说明 |
| --- | --- | --- |
| `GET /health` | 无 | 存活检查，返回 `{"status": "ok"}` |
| `GET /setup` | Bearer 令牌 | 返回通道元信息、能力列表与 `address_schema` |
| `POST /deliver` | Bearer 令牌 | 发送 `textcard` 或 `text` 消息，内置基于 `delivery_id` 的内存幂等去重 |
| `POST /verify-address` | Bearer 令牌 | 发送地址验证消息以确认成员的 `userid` |

## 许可证

采用 [MIT](../../../LICENSE) 许可证。
