# 飞书私信通知渠道插件

[English](README.md) | 简体中文 | [安装指南](INSTALL.zh-CN.md)

`yoao-feishu-dm`（`channel_id: "feishu_dm"`）是零依赖的 Node.js（`>=20`）原生 ESM 通知渠道插件，实现 `yoao-notification-channel/v1` 协议与 `yoao-extension-manifest/v1` 清单规范。

插件接收 YOAO 平台投递的脱敏 5 字段事件信封，使用自身保管的飞书企业自建应用凭据，向绑定用户的飞书 `open_id` 发送交互式卡片消息。插件不接触平台数据库、用户 JWT、平台管理凭据或用户列表。

## 能力与接口

- **扩展点与协议**：`notification_channel`（`yoao-notification-channel/v1`）
- **支持能力**：`deliver`、`verify_address`
- **收件地址格式**：`{"open_id": "ou_..."}`（4 至 128 个字符，不含空白或控制字符）
- **允许出站主机**：`open.feishu.cn`

| 接口 | 鉴权 | 说明 |
| --- | --- | --- |
| `GET /health` | 无 | 存活检查，返回 `{"status": "ok"}` |
| `GET /setup` | Bearer 令牌 | 返回通道元信息、能力列表与 `address_schema` |
| `POST /deliver` | Bearer 令牌 | 发送通知卡片，内置基于 `delivery_id` 的内存幂等去重 |
| `POST /verify-address` | Bearer 令牌 | 发送地址验证卡片以确认用户的 `open_id` |

## 许可证

采用 [MIT](../../../LICENSE) 许可证。
