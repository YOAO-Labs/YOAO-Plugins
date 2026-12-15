# DingTalk DM Notification Channel Plugin

English | [简体中文](README.zh-CN.md) | [Installation Guide](INSTALL.md)

`yoao-dingtalk-dm` (`channel_id: "dingtalk_dm"`) is a zero-dependency Node.js (`>=20`) ESM notification channel plugin implementing `yoao-notification-channel/v1` and `yoao-extension-manifest/v1`.

It receives sanitized 5-field notification envelopes from YOAO and delivers DingTalk robot single-chat cards to a bound member's `user_id` using its own enterprise internal app credentials. The plugin has no access to the platform database, user JWTs, admin credentials, or user lists.

## Capabilities and endpoints

- **Extension point and protocol**: `notification_channel` (`yoao-notification-channel/v1`)
- **Capabilities**: `deliver`, `verify_address`
- **Recipient address schema**: `{"user_id": "manager1234"}` (1 to 128 characters, no whitespace or control characters)
- **Allowed egress host**: `api.dingtalk.com`

| Endpoint | Auth | Description |
| --- | --- | --- |
| `GET /health` | None | Liveness probe returning `{"status": "ok"}` |
| `GET /setup` | Bearer token | Returns channel metadata, capabilities, and `address_schema` |
| `POST /deliver` | Bearer token | Sends an ActionCard or Markdown message with in-memory `delivery_id` deduplication |
| `POST /verify-address` | Bearer token | Sends a verification message to confirm a member's `user_id` |

## License

Licensed under [MIT](../../../LICENSE).
