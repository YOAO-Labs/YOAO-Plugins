# WeCom DM Notification Channel Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-wecom-dm` (`channel_id: "wecom_dm"`) is a zero-dependency Node.js (`>=20`) ESM notification channel plugin implementing `yoao-notification-channel/v1` and `yoao-extension-manifest/v1`.

It receives sanitized 5-field notification envelopes from YOAO and delivers WeCom custom application `textcard` or `text` messages to a bound member's `userid`. When the organization enables WeCom's official WeChat Plugin, members receive these notifications directly inside personal WeChat without installing the WeCom app. The plugin has no access to the platform database, user JWTs, admin credentials, or user lists.

## Capabilities and endpoints

- **Extension point and protocol**: `notification_channel` (`yoao-notification-channel/v1`)
- **Capabilities**: `deliver`, `verify_address`
- **Recipient address schema**: `{"userid": "ZhangSan"}` (1 to 64 characters, no whitespace, `|`, control characters, or `@all`)
- **Allowed egress host**: `qyapi.weixin.qq.com`

| Endpoint | Auth | Description |
| --- | --- | --- |
| `GET /health` | None | Liveness probe returning `{"status": "ok"}` |
| `GET /setup` | Bearer token | Returns channel metadata, capabilities, and `address_schema` |
| `POST /deliver` | Bearer token | Sends a `textcard` or `text` message with in-memory `delivery_id` deduplication |
| `POST /verify-address` | Bearer token | Sends a verification message to confirm a member's `userid` |

## License

Licensed under [MIT](../../../LICENSE).
