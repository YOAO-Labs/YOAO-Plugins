# DingTalk DM Notification Channel Installation

English | [简体中文](INSTALL.zh-CN.md) | [Plugin Overview](README.md)

## DingTalk Open Platform prerequisites

1. Open the DingTalk Open Platform console and create an enterprise internal application.
2. Add the **Robot** capability to the application, configure its name and description, and publish a version so target organization members can receive messages.
3. Grant the `qyapi_robot_sendmsg` (or enterprise robot single-chat send) API permission under **Permission Management**.
4. Record `AppKey` (`Client ID`), `AppSecret` (`Client Secret`), and `RobotCode` (usually identical to `AppKey`).
5. Find each recipient's `user_id` in the DingTalk Admin Console under **Contacts** member details.

## One-click Plugin Market deployment

1. Open **Admin -> Plugin Market** in YOAO and select **DingTalk DM** (`yoao-dingtalk-dm`).
2. Fill in the `config_schema` fields: `app_key`, `app_secret`, `robot_code`, and optionally `public_base_url`.
3. Deploy the managed container. YOAO injects `YOAO_CHANNEL_AUTH_TOKEN_FILE` and `DINGTALK_APP_SECRET_FILE` as read-only secret files and registers the `dingtalk_dm` channel automatically.
4. Members open **Notification Preferences** in YOAO, enter their DingTalk `user_id`, and run address verification.

## Manual deployment

Generate a random Bearer token (`YOAO_CHANNEL_AUTH_TOKEN`) shared with YOAO during manual channel registration.

**Bare Node.js process:**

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

**Hardened OCI container:**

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

Register the endpoint URL and `YOAO_CHANNEL_AUTH_TOKEN` in YOAO's admin notification-channel settings (`/api/v1/admin/notification-channels`), enable `dingtalk_dm`, then let members bind and verify their `user_id` in notification preferences.

## Configuration

Secret variables accept either direct values or `*_FILE` paths pointing to read-only files (configure only one of each pair).

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `YOAO_CHANNEL_HOST` | No | `127.0.0.1` (`0.0.0.0` in image) | HTTP listen host |
| `YOAO_CHANNEL_PORT` | No | `8090` | HTTP listen port (`0` to `65535`) |
| `YOAO_CHANNEL_AUTH_TOKEN` / `*_FILE` | Yes | None | Bearer token required from YOAO |
| `DINGTALK_APP_KEY` / `*_FILE` | Yes | None | DingTalk enterprise internal app AppKey |
| `DINGTALK_APP_SECRET` / `*_FILE` | Yes | None | DingTalk enterprise internal app AppSecret |
| `DINGTALK_ROBOT_CODE` / `*_FILE` | Yes | None | DingTalk robot RobotCode |
| `DINGTALK_API_BASE` | No | `https://api.dingtalk.com` | DingTalk Open Platform API base URL |
| `YOAO_PUBLIC_BASE_URL` | No | Empty | Public YOAO base URL used to build ActionCard links |
| `DINGTALK_HTTP_TIMEOUT_MS` | No | `8000` | Shared DingTalk upstream timeout per delivery in ms (`500` to `9000`) |
| `DINGTALK_DEDUP_TTL_MS` | No | `86400000` | In-memory `delivery_id` deduplication TTL in ms (`1000` to `604800000`) |
| `DINGTALK_DEDUP_MAX_ENTRIES` | No | `10000` | Maximum entries in the deduplication cache (`10` to `100000`) |

## Runtime requirements

- **Runtime**: Node.js `>=20.0.0` (container image uses `node:22-alpine`), zero third-party npm dependencies
- **Resources and container**: `manifest.json` declares `memory_mb: 128`; runs as non-root with a read-only root filesystem
- **Tests**: run `node --test test/*.test.mjs` inside `plugins/notification-channel/dingtalk-dm`
