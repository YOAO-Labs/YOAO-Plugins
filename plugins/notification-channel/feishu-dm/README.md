# Feishu DM Notification Channel Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-feishu-dm` (`channel_id: "feishu_dm"`) is a zero-dependency Node.js (`>=20`) ESM notification channel plugin implementing `yoao-notification-channel/v1` and `yoao-extension-manifest/v1`.

It receives sanitized 5-field notification envelopes from YOAO and delivers interactive Feishu cards to a bound user's `open_id` using its own Feishu enterprise app credentials. The plugin has no access to the platform database, user JWTs, admin credentials, or user lists.

## Capabilities and endpoints

- **Extension point and protocol**: `notification_channel` (`yoao-notification-channel/v1`)
- **Capabilities**: `deliver`, `verify_address`
- **Recipient address schema**: `{"open_id": "ou_..."}` (4 to 128 characters, no whitespace or control characters)
- **Allowed egress host**: `open.feishu.cn`

| Endpoint | Auth | Description |
| --- | --- | --- |
| `GET /health` | None | Liveness probe returning `{"status": "ok"}` |
| `GET /setup` | Bearer token | Returns channel metadata, capabilities, and `address_schema` |
| `POST /deliver` | Bearer token | Sends an interactive notification card with in-memory `delivery_id` deduplication |
| `POST /verify-address` | Bearer token | Sends a verification card to confirm a user's `open_id` |

## License

Licensed under [MIT](../../../LICENSE).
