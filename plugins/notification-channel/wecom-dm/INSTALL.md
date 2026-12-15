# WeCom DM Notification Channel Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

## WeCom prerequisites and personal WeChat delivery

1. Open the WeCom Admin Console and record your **CorpID** under **My Company**.
2. Open **Apps Management -> Custom -> Create App**, create a custom app, and set its visibility scope to include target members.
3. Record the custom app's numeric **AgentId** and **Secret**, and add the plugin host's egress IP to the app's **Enterprise Trusted IP** allowlist.
4. To receive notifications directly inside personal WeChat, open **My Company -> WeChat Plugin** in the WeCom Admin Console, copy the invitation QR code, and ask each member to scan it with personal WeChat. Enable **Receive notifications in WeChat** in the plugin settings.
5. Record each recipient's member **UserID** from **Contacts** in the WeCom Admin Console.

## One-click Plugin Market deployment

1. Open **Admin -> Plugin Market** in YOAO and select **WeCom DM** (`yoao-wecom-dm`).
2. Fill in the `config_schema` fields: `corp_id`, `agent_id`, `corp_secret`, and optionally `public_base_url`.
3. Deploy the managed container. YOAO injects `YOAO_CHANNEL_AUTH_TOKEN_FILE` and `WECOM_CORP_SECRET_FILE` as read-only secret files and registers the `wecom_dm` channel automatically.
4. Members open **Notification Preferences** in YOAO, enter their WeCom `userid`, and run address verification.

## Manual deployment

Generate a random Bearer token (`YOAO_CHANNEL_AUTH_TOKEN`) shared with YOAO during manual channel registration.

**Bare Node.js process:**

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

**Hardened OCI container:**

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

Register the endpoint URL and `YOAO_CHANNEL_AUTH_TOKEN` in YOAO's admin notification-channel settings (`/api/v1/admin/notification-channels`), enable `wecom_dm`, then let members bind and verify their `userid` in notification preferences.

## Configuration

Secret variables accept either direct values or `*_FILE` paths pointing to read-only files (configure only one of each pair).

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `YOAO_CHANNEL_HOST` | No | `127.0.0.1` (`0.0.0.0` in image) | HTTP listen host |
| `YOAO_CHANNEL_PORT` | No | `8090` | HTTP listen port (`0` to `65535`) |
| `YOAO_CHANNEL_AUTH_TOKEN` / `*_FILE` | Yes | None | Bearer token required from YOAO |
| `WECOM_CORP_ID` / `*_FILE` | Yes | None | WeCom enterprise CorpID |
| `WECOM_AGENT_ID` | Yes | None | Numeric WeCom custom app AgentId |
| `WECOM_CORP_SECRET` / `*_FILE` | Yes | None | WeCom custom app Secret |
| `WECOM_API_BASE` | No | `https://qyapi.weixin.qq.com` | WeCom API base URL |
| `YOAO_PUBLIC_BASE_URL` | No | Empty | Public YOAO base URL used for `textcard` links (falls back to plain `text` when empty) |
| `WECOM_HTTP_TIMEOUT_MS` | No | `8000` | Shared WeCom upstream timeout per delivery in ms (`500` to `9000`) |
| `WECOM_DEDUP_TTL_MS` | No | `86400000` | In-memory `delivery_id` deduplication TTL in ms (`1000` to `604800000`) |
| `WECOM_DEDUP_MAX_ENTRIES` | No | `10000` | Maximum entries in the deduplication cache (`10` to `100000`) |

## Runtime requirements

- **Runtime**: Node.js `>=20.0.0` (container image uses `node:22-alpine`), zero third-party npm dependencies
- **Resources and container**: `manifest.json` declares `memory_mb: 128`; runs as non-root with a read-only root filesystem
- **Tests**: run `node --test test/*.test.mjs` inside `plugins/notification-channel/wecom-dm`
