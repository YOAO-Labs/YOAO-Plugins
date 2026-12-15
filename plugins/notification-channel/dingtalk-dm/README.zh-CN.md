# 钉钉企业通知渠道插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-dingtalk-dm`（`channel_id: "dingtalk_dm"`）是零依赖的 Node.js（`>=20`）原生 ESM 通知渠道插件，实现 `yoao-notification-channel/v1` 协议与 `yoao-extension-manifest/v1` 清单规范。

插件接收 YOAO 平台投递的脱敏 5 字段事件信封，使用自身保管的钉钉企业内部应用机器人凭据，向绑定成员的员工 `user_id` 发送单聊卡片消息。插件不接触平台数据库、用户 JWT、平台管理凭据或用户列表。

## 能力与接口

- **扩展点与协议**：`notification_channel`（`yoao-notification-channel/v1`）
- **支持能力**：`deliver`、`verify_address`
- **收件地址格式**：`{"user_id": "manager1234"}`（1 至 128 个字符，不含空白或控制字符）
- **允许出站主机**：`api.dingtalk.com`

| 接口 | 鉴权 | 说明 |
| --- | --- | --- |
| `GET /health` | 无 | 存活检查，返回 `{"status": "ok"}` |
| `GET /setup` | Bearer 令牌 | 返回通道元信息、能力列表与 `address_schema` |
| `POST /deliver` | Bearer 令牌 | 发送 ActionCard 或 Markdown 消息，内置基于 `delivery_id` 的内存幂等去重 |
| `POST /verify-address` | Bearer 令牌 | 发送地址验证消息以确认成员的 `user_id` |

## 许可证

采用 [MIT](../../../LICENSE) 许可证。
