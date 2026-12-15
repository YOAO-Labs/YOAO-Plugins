import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  buildNotificationMessage,
  buildVerifyAddressMessage,
  escapeMarkdown,
} from "../src/cards.mjs";
import { loadConfig } from "../src/config.mjs";
import { DingTalkClient } from "../src/dingtalk_client.mjs";
import {
  CHANNEL_ID,
  PROTOCOL_VERSION,
  ServerState,
  createPluginServer,
} from "../src/server.mjs";

const PLUGIN_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
);

function listen(server) {
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve(addr.port);
    });
  });
}

function close(server) {
  return new Promise((resolve) => server.close(() => resolve()));
}

function createFakeDingTalkServer() {
  const state = {
    tokenCalls: 0,
    messageCalls: [],
    tokenResponse: null,
    messageHandler: null,
    messageResponses: [],
    defaultMessageResponse: {
      status: 200,
      body: { processQueryKey: "dt_pqk_001" },
    },
  };

  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) {
      chunks.push(c);
    }
    const raw = Buffer.concat(chunks).toString("utf8");
    const body = raw ? JSON.parse(raw) : {};
    const url = new URL(req.url, "http://127.0.0.1");

    if (req.method === "POST" && url.pathname === "/v1.0/oauth2/accessToken") {
      state.tokenCalls += 1;
      const spec = state.tokenResponse ?? {
        status: 200,
        body: {
          accessToken: `dt-fake-token-${state.tokenCalls}`,
          expireIn: 7200,
        },
      };
      const payload = JSON.stringify(spec.body);
      res.writeHead(spec.status, {
        "Content-Type": "application/json",
        ...(spec.headers ?? {}),
      });
      res.end(payload);
      return;
    }

    if (
      req.method === "POST" &&
      url.pathname === "/v1.0/robot/oToMessages/batchSend"
    ) {
      const call = {
        accessToken: req.headers["x-acs-dingtalk-access-token"],
        body,
      };
      state.messageCalls.push(call);
      const spec = state.messageHandler
        ? state.messageHandler(call)
        : state.messageResponses.length > 0
          ? state.messageResponses.shift()
          : state.defaultMessageResponse;
      const payload = JSON.stringify(spec.body);
      res.writeHead(spec.status, {
        "Content-Type": "application/json",
        ...(spec.headers ?? {}),
      });
      res.end(payload);
      return;
    }

    res.writeHead(404, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ code: "NotFound", message: "not found" }));
  });

  return { server, state };
}

test("loadConfig enforces required secrets, file secrets, and rejects conflicts", () => {
  assert.throws(() => loadConfig({}), /YOAO_CHANNEL_AUTH_TOKEN/);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "yoao-dingtalk-cfg-"));
  try {
    const tokFile = path.join(tmpDir, "tok");
    const keyFile = path.join(tmpDir, "app_key");
    const secretFile = path.join(tmpDir, "app_secret");
    const robotFile = path.join(tmpDir, "robot_code");
    fs.writeFileSync(tokFile, "channel-token-from-file\n", "utf8");
    fs.writeFileSync(keyFile, "ding_app_key_file", "utf8");
    fs.writeFileSync(secretFile, "ding_app_secret_file\n", "utf8");
    fs.writeFileSync(robotFile, "ding_robot_code_file", "utf8");

    const cfg = loadConfig({
      YOAO_CHANNEL_AUTH_TOKEN_FILE: tokFile,
      DINGTALK_APP_KEY_FILE: keyFile,
      DINGTALK_APP_SECRET_FILE: secretFile,
      DINGTALK_ROBOT_CODE_FILE: robotFile,
      YOAO_PUBLIC_BASE_URL: "https://yoao.example.com/",
      DINGTALK_HTTP_TIMEOUT_MS: "4000",
    });
    assert.equal(cfg.channelAuthToken, "channel-token-from-file");
    assert.equal(cfg.appKey, "ding_app_key_file");
    assert.equal(cfg.appSecret, "ding_app_secret_file");
    assert.equal(cfg.robotCode, "ding_robot_code_file");
    assert.equal(cfg.apiBase, "https://api.dingtalk.com");
    assert.equal(cfg.publicBaseUrl, "https://yoao.example.com");
    assert.equal(cfg.httpTimeoutMs, 4000);

    assert.throws(
      () =>
        loadConfig({
          YOAO_CHANNEL_AUTH_TOKEN: "inline",
          YOAO_CHANNEL_AUTH_TOKEN_FILE: tokFile,
          DINGTALK_APP_KEY: "ding_key",
          DINGTALK_APP_SECRET: "ding_secret",
          DINGTALK_ROBOT_CODE: "ding_robot",
        }),
      /Configure only one/,
    );
    assert.throws(
      () =>
        loadConfig({
          YOAO_CHANNEL_AUTH_TOKEN: "tok",
          DINGTALK_APP_KEY: "ding_key",
          DINGTALK_APP_SECRET: "ding_secret",
          DINGTALK_ROBOT_CODE: "ding_robot",
          DINGTALK_API_BASE: "ftp://api.dingtalk.com",
        }),
      /http:\/\/ or https:\/\//,
    );
    assert.throws(
      () =>
        loadConfig({
          YOAO_CHANNEL_AUTH_TOKEN: "tok",
          DINGTALK_APP_KEY: "ding_key",
          DINGTALK_APP_SECRET: "ding_secret",
          DINGTALK_ROBOT_CODE: "ding_robot",
          YOAO_PUBLIC_BASE_URL: "https://yoao.example.com?x=1",
        }),
      /query, or fragment/,
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("message builders escape markdown, respect locale, and guard action_url", () => {
  assert.equal(escapeMarkdown("[A]*_B"), "\\[A\\]\\*\\_B");

  const zhMsg = buildNotificationMessage({
    locale: "zh-CN",
    publicBaseUrl: "https://yoao.example.com",
    envelope: {
      event_version: "1.0",
      event: "task.rejected",
      delivery_id: "11111111-1111-4111-8111-111111111111",
      occurred_at: "2026-11-24T09:00:00Z",
      data: {
        target_type: "task",
        target_id: "22222222-2222-4222-8222-222222222222",
        task_display_id: "T-123",
        project_name: "Road*Det",
        reject_reason_type: "missing_label",
        actor_name: "Reviewer",
        action_url: "/projects/p1/workbench/t1",
      },
    },
  });
  assert.equal(zhMsg.title, "任务被驳回");
  assert.match(zhMsg.text, /T\\-123/);
  assert.match(zhMsg.text, /Road\\\*Det/);
  assert.equal(
    zhMsg.actionUrl,
    "https://yoao.example.com/projects/p1/workbench/t1",
  );
  assert.equal(zhMsg.buttonText, "打开工作台");

  const enMsgNoUrl = buildNotificationMessage({
    locale: "en-US",
    publicBaseUrl: "https://yoao.example.com",
    envelope: {
      event_version: "1.0",
      event: "export.ready",
      delivery_id: "33333333-3333-4333-8333-333333333333",
      occurred_at: "2026-11-24T09:00:00Z",
      data: {
        target_type: "export",
        target_id: "44444444-4444-4444-8444-444444444444",
        project_display_id: "P-9",
        action_url: "//evil.example.com/phish",
      },
    },
  });
  assert.equal(enMsgNoUrl.title, "Export ready");
  assert.equal(enMsgNoUrl.actionUrl, null);
  assert.equal(enMsgNoUrl.buttonText, null);

  const protoMsg = buildNotificationMessage({
    locale: "zh-CN",
    publicBaseUrl: "https://yoao.example.com",
    envelope: {
      event_version: "1.0",
      event: "constructor",
      delivery_id: "55555555-5555-4555-8555-555555555554",
      occurred_at: "2026-11-24T09:00:00Z",
      data: {
        target_type: "task",
        target_id: "44444444-4444-4444-8444-444444444445",
        action_url: "/projects/../admin",
      },
    },
  });
  assert.equal(protoMsg.title, "YOAO 通知：constructor");
  assert.equal(protoMsg.actionUrl, null);

  const verifyMsg = buildVerifyAddressMessage({
    locale: "en-US",
    verificationId: "55555555-5555-4555-8555-555555555555",
  });
  assert.equal(verifyMsg.title, "YOAO DingTalk Notification Verification");
  assert.equal(verifyMsg.actionUrl, null);
  assert.match(verifyMsg.text, /55555555\\-5555\\-4555\\-8555\\-555555555555/);
});

test("plugin HTTP endpoints enforce auth, cache tokens, deduplicate delivery_id, refresh expired tokens, and classify DingTalk outcomes", async () => {
  const fakeDingTalk = createFakeDingTalkServer();
  const fakePort = await listen(fakeDingTalk.server);
  const config = loadConfig({
    YOAO_CHANNEL_HOST: "127.0.0.1",
    YOAO_CHANNEL_PORT: "0",
    YOAO_CHANNEL_AUTH_TOKEN: "channel-secret-token",
    DINGTALK_APP_KEY: "ding_key_test",
    DINGTALK_APP_SECRET: "ding_secret_test",
    DINGTALK_ROBOT_CODE: "ding_robot_test",
    DINGTALK_API_BASE: `http://127.0.0.1:${fakePort}`,
    YOAO_PUBLIC_BASE_URL: "https://yoao.example.com",
  });
  const pluginServer = createPluginServer({ config });
  const pluginPort = await listen(pluginServer);
  const baseUrl = `http://127.0.0.1:${pluginPort}`;
  const authHeader = { Authorization: "Bearer channel-secret-token" };

  try {
    const healthRes = await fetch(`${baseUrl}/health`);
    assert.equal(healthRes.status, 200);
    assert.deepEqual(await healthRes.json(), { status: "ok" });

    const unauthSetup = await fetch(`${baseUrl}/setup`);
    assert.equal(unauthSetup.status, 401);

    const badTokenSetup = await fetch(`${baseUrl}/setup`, {
      headers: { Authorization: "Bearer wrong-token" },
    });
    assert.equal(badTokenSetup.status, 401);

    const setupRes = await fetch(`${baseUrl}/setup`, { headers: authHeader });
    assert.equal(setupRes.status, 200);
    const setupBody = await setupRes.json();
    assert.equal(setupBody.protocol_version, PROTOCOL_VERSION);
    assert.equal(setupBody.channel_id, CHANNEL_ID);
    assert.deepEqual(setupBody.capabilities, ["deliver", "verify_address"]);
    assert.equal(setupBody.address_schema.additionalProperties, false);

    const deliverPayload = (deliveryId, extraData = {}) => ({
      protocol_version: PROTOCOL_VERSION,
      channel_id: CHANNEL_ID,
      locale: "zh-CN",
      recipient_address: { user_id: "manager1234" },
      envelope: {
        event_version: "1.0",
        event: "task.rejected",
        delivery_id: deliveryId,
        occurred_at: "2026-11-24T09:10:00Z",
        data: {
          target_type: "task",
          target_id: "aaaa0000-0000-4000-8000-000000000001",
          task_display_id: "T-007",
          project_name: "Demo",
          action_url: "/projects/p1/workbench/t7",
          ...extraData,
        },
      },
    });

    const d1 = "11111111-1111-4111-8111-111111111111";
    const r1 = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(deliverPayload(d1)),
    });
    assert.equal(r1.status, 200);
    assert.deepEqual(await r1.json(), {
      status: "delivered",
      provider_message_id: "dt_pqk_001",
    });
    assert.equal(fakeDingTalk.state.tokenCalls, 1);
    assert.equal(fakeDingTalk.state.messageCalls.length, 1);
    assert.equal(
      fakeDingTalk.state.messageCalls[0].accessToken,
      "dt-fake-token-1",
    );
    assert.equal(
      fakeDingTalk.state.messageCalls[0].body.robotCode,
      "ding_robot_test",
    );
    assert.deepEqual(fakeDingTalk.state.messageCalls[0].body.userIds, [
      "manager1234",
    ]);
    assert.equal(
      fakeDingTalk.state.messageCalls[0].body.msgKey,
      "sampleActionCard",
    );
    const cardParam = JSON.parse(
      fakeDingTalk.state.messageCalls[0].body.msgParam,
    );
    assert.equal(
      cardParam.singleURL,
      "https://yoao.example.com/projects/p1/workbench/t7",
    );

    const r1Dup = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(deliverPayload(d1)),
    });
    assert.equal(r1Dup.status, 200);
    assert.deepEqual(await r1Dup.json(), {
      status: "delivered",
      provider_message_id: "dt_pqk_001",
    });
    assert.equal(fakeDingTalk.state.messageCalls.length, 1);

    const d2 = "22222222-2222-4222-8222-222222222222";
    const r2 = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(deliverPayload(d2, { action_url: undefined })),
    });
    assert.equal(r2.status, 200);
    assert.equal(fakeDingTalk.state.tokenCalls, 1);
    assert.equal(fakeDingTalk.state.messageCalls.length, 2);
    assert.equal(
      fakeDingTalk.state.messageCalls[1].body.msgKey,
      "sampleMarkdown",
    );

    fakeDingTalk.state.messageResponses.push(
      {
        status: 401,
        body: { code: "InvalidAuthentication", message: "token expired" },
      },
      { status: 200, body: { processQueryKey: "dt_pqk_refreshed" } },
    );
    const d3 = "33333333-3333-4333-8333-333333333333";
    const r3 = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(deliverPayload(d3)),
    });
    assert.equal(r3.status, 200);
    assert.deepEqual(await r3.json(), {
      status: "delivered",
      provider_message_id: "dt_pqk_refreshed",
    });
    assert.equal(fakeDingTalk.state.tokenCalls, 2);
    assert.equal(
      fakeDingTalk.state.messageCalls[
        fakeDingTalk.state.messageCalls.length - 1
      ].accessToken,
      "dt-fake-token-2",
    );

    fakeDingTalk.state.messageResponses.push({
      status: 200,
      body: {
        processQueryKey: "dt_pqk_invalid",
        invalidStaffIdList: ["manager1234"],
      },
    });
    const d4 = "44444444-4444-4444-8444-444444444444";
    const r4 = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(deliverPayload(d4)),
    });
    assert.equal(r4.status, 422);
    assert.deepEqual(await r4.json(), {
      status: "permanent",
      reason: "dingtalk_invalid_user_id",
    });

    fakeDingTalk.state.messageResponses.push({
      status: 403,
      body: {
        code: "Forbidden.AccessDenied.AccessTokenPermissionDenied",
        message: "robot permission missing",
      },
    });
    const d4b = "44444444-4444-4444-8444-444444444445";
    const r4b = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(deliverPayload(d4b)),
    });
    assert.equal(r4b.status, 422);
    assert.deepEqual(await r4b.json(), {
      status: "permanent",
      reason:
        "dingtalk_code_Forbidden.AccessDenied.AccessTokenPermissionDenied",
    });

    fakeDingTalk.state.messageResponses.push({
      status: 429,
      headers: { "Retry-After": "45" },
      body: { code: "Throttling", message: "rate limited" },
    });
    const d5 = "55555555-5555-4555-8555-555555555555";
    const r5 = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(deliverPayload(d5)),
    });
    assert.equal(r5.status, 503);
    assert.equal(r5.headers.get("retry-after"), "45");
    assert.deepEqual(await r5.json(), {
      status: "retryable",
      reason: "dingtalk_rate_limited",
      retry_after_seconds: 45,
    });

    fakeDingTalk.state.messageResponses.push({
      status: 200,
      body: {
        processQueryKey: "dt_pqk_flow",
        flowControlledStaffIdList: ["manager1234"],
      },
    });
    const d5b = "55555555-5555-4555-8555-555555555556";
    const r5b = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(deliverPayload(d5b)),
    });
    assert.equal(r5b.status, 503);
    assert.deepEqual(await r5b.json(), {
      status: "retryable",
      reason: "dingtalk_rate_limited",
      retry_after_seconds: 30,
    });

    fakeDingTalk.state.messageResponses.push({
      status: 503,
      body: { code: "ServiceUnavailable", message: "upstream down" },
    });
    const d6 = "66666666-6666-4666-8666-666666666666";
    const r6 = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(deliverPayload(d6)),
    });
    assert.equal(r6.status, 503);
    assert.deepEqual(await r6.json(), {
      status: "retryable",
      reason: "dingtalk_code_ServiceUnavailable",
    });

    const badAddr = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify({
        ...deliverPayload("77777777-7777-4777-8777-777777777777"),
        recipient_address: { user_id: "manager1234", extra: "bad" },
      }),
    });
    assert.equal(badAddr.status, 422);

    const oversized = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: "x".repeat(40 * 1024),
    });
    assert.equal(oversized.status, 413);
    assert.equal(oversized.headers.get("connection"), "close");

    fakeDingTalk.state.messageResponses.push({
      status: 200,
      body: { processQueryKey: "dt_verify_1" },
    });
    const verifyRes = await fetch(`${baseUrl}/verify-address`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify({
        protocol_version: PROTOCOL_VERSION,
        channel_id: CHANNEL_ID,
        verification_id: "88888888-8888-4888-8888-888888888888",
        recipient_address: { user_id: "manager1234" },
        locale: "zh-CN",
      }),
    });
    assert.equal(verifyRes.status, 200);
    assert.deepEqual(await verifyRes.json(), {
      status: "delivered",
      provider_message_id: "dt_verify_1",
    });
  } finally {
    await close(pluginServer);
    await close(fakeDingTalk.server);
  }
});

test("app auth failure on accessToken endpoint maps to retryable, never permanent", async () => {
  const fakeDingTalk = createFakeDingTalkServer();
  fakeDingTalk.state.tokenResponse = {
    status: 400,
    body: { code: "InvalidClientSecret", message: "invalid secret" },
  };
  const fakePort = await listen(fakeDingTalk.server);
  const config = loadConfig({
    YOAO_CHANNEL_HOST: "127.0.0.1",
    YOAO_CHANNEL_PORT: "0",
    YOAO_CHANNEL_AUTH_TOKEN: "tok",
    DINGTALK_APP_KEY: "ding_bad",
    DINGTALK_APP_SECRET: "sec_bad",
    DINGTALK_ROBOT_CODE: "ding_bad",
    DINGTALK_API_BASE: `http://127.0.0.1:${fakePort}`,
  });
  const pluginServer = createPluginServer({ config });
  const pluginPort = await listen(pluginServer);
  try {
    const res = await fetch(`http://127.0.0.1:${pluginPort}/deliver`, {
      method: "POST",
      headers: {
        Authorization: "Bearer tok",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        protocol_version: PROTOCOL_VERSION,
        channel_id: CHANNEL_ID,
        locale: "zh-CN",
        recipient_address: { user_id: "manager1234" },
        envelope: {
          event_version: "1.0",
          event: "task.approved",
          delivery_id: "99999999-9999-4999-8999-999999999999",
          occurred_at: "2026-11-24T09:15:00Z",
          data: {
            target_type: "task",
            target_id: "bbbb0000-0000-4000-8000-000000000001",
            task_display_id: "T-009",
          },
        },
      }),
    });
    assert.equal(res.status, 503);
    assert.deepEqual(await res.json(), {
      status: "retryable",
      reason: "dingtalk_app_auth_InvalidClientSecret",
      retry_after_seconds: 60,
    });
  } finally {
    await close(pluginServer);
    await close(fakeDingTalk.server);
  }
});

test("concurrent expired-token failures coalesce into one refresh and handler traps unexpected throws", async () => {
  const fakeDingTalk = createFakeDingTalkServer();
  const fakePort = await listen(fakeDingTalk.server);
  const config = loadConfig({
    YOAO_CHANNEL_HOST: "127.0.0.1",
    YOAO_CHANNEL_PORT: "0",
    YOAO_CHANNEL_AUTH_TOKEN: "tok",
    DINGTALK_APP_KEY: "ding_coal",
    DINGTALK_APP_SECRET: "sec_coal",
    DINGTALK_ROBOT_CODE: "ding_coal",
    DINGTALK_API_BASE: `http://127.0.0.1:${fakePort}`,
  });
  const pluginServer = createPluginServer({ config });
  const pluginPort = await listen(pluginServer);

  const crashingServer = createPluginServer({
    config,
    dingtalkClient: {
      sendSingleChat() {
        return Promise.reject(new Error("boom"));
      },
    },
  });
  const crashingPort = await listen(crashingServer);

  const deliver = (port, deliveryId) =>
    fetch(`http://127.0.0.1:${port}/deliver`, {
      method: "POST",
      headers: {
        Authorization: "Bearer tok",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        protocol_version: PROTOCOL_VERSION,
        channel_id: CHANNEL_ID,
        locale: "zh-CN",
        recipient_address: { user_id: "user_coal" },
        envelope: {
          event_version: "1.0",
          event: "task.approved",
          delivery_id: deliveryId,
          occurred_at: "2026-11-24T09:20:00Z",
          data: {
            target_type: "task",
            target_id: "cccc0000-0000-4000-8000-000000000001",
          },
        },
      }),
    });

  try {
    const warm = await deliver(
      pluginPort,
      "aaaaaaaa-0000-4000-8000-000000000001",
    );
    assert.equal(warm.status, 200);
    assert.equal(fakeDingTalk.state.tokenCalls, 1);

    fakeDingTalk.state.messageHandler = (call) => {
      if (call.accessToken === "dt-fake-token-1") {
        return {
          status: 401,
          body: { code: "InvalidAuthentication", message: "expired" },
        };
      }
      return {
        status: 200,
        body: { processQueryKey: "dt_coal_ok" },
      };
    };
    const results = await Promise.all([
      deliver(pluginPort, "aaaaaaaa-0000-4000-8000-000000000002"),
      deliver(pluginPort, "aaaaaaaa-0000-4000-8000-000000000003"),
      deliver(pluginPort, "aaaaaaaa-0000-4000-8000-000000000004"),
    ]);
    for (const r of results) {
      assert.equal(r.status, 200);
    }
    assert.equal(fakeDingTalk.state.tokenCalls, 2);

    const crashed = await deliver(
      crashingPort,
      "aaaaaaaa-0000-4000-8000-000000000005",
    );
    assert.equal(crashed.status, 500);
    assert.equal(crashed.headers.get("connection"), "close");
    assert.deepEqual(await crashed.json(), {
      status: "retryable",
      reason: "internal_error",
    });
  } finally {
    await close(pluginServer);
    await close(crashingServer);
    await close(fakeDingTalk.server);
  }
});

test("manifest.json and Dockerfile io.yoao.plugin.manifest label stay identical", () => {
  const manifestRaw = JSON.parse(
    fs.readFileSync(path.join(PLUGIN_ROOT, "manifest.json"), "utf8"),
  );
  const dockerfile = fs.readFileSync(
    path.join(PLUGIN_ROOT, "Dockerfile"),
    "utf8",
  );
  const match = dockerfile.match(
    /^LABEL\s+io\.yoao\.plugin\.manifest='(.+)'$/m,
  );
  assert.ok(
    match,
    "Dockerfile must define LABEL io.yoao.plugin.manifest='...'",
  );
  const labelRaw = JSON.parse(match[1]);
  assert.deepEqual(labelRaw, manifestRaw);
  assert.equal(manifestRaw.manifest_schema, "yoao-extension-manifest/v1");
  assert.equal(manifestRaw.extension_point, "notification_channel");
  assert.equal(manifestRaw.protocol_version, PROTOCOL_VERSION);
  assert.equal(manifestRaw.extension.channel_id, CHANNEL_ID);
  assert.equal(
    manifestRaw.extension.address_schema.additionalProperties,
    false,
  );
  const configSchema = manifestRaw.extension.config_schema;
  assert.equal(configSchema.type, "object");
  assert.equal(configSchema.additionalProperties, false);
  assert.deepEqual(configSchema.required, [
    "app_key",
    "app_secret",
    "robot_code",
  ]);
  assert.equal(configSchema.properties.app_key.env, "DINGTALK_APP_KEY");
  assert.equal(configSchema.properties.app_secret.secret, true);
  assert.equal(
    configSchema.properties.app_secret.file_env,
    "DINGTALK_APP_SECRET_FILE",
  );
  assert.equal(configSchema.properties.robot_code.env, "DINGTALK_ROBOT_CODE");
  assert.equal(
    configSchema.properties.public_base_url.default_from_host,
    "public_base_url",
  );
});

test("short-budget caller does not poison shared token refresh, epoch guards stale writeback, and second rejection evicts cache", async () => {
  const tokenResolvers = [];
  let tokenCalls = 0;
  let msgCalls = 0;

  const fakeFetch = async (url, opts) => {
    if (url.includes("/v1.0/oauth2/accessToken")) {
      tokenCalls += 1;
      const callNum = tokenCalls;
      return await new Promise((resolve, reject) => {
        opts.signal?.addEventListener("abort", () => {
          const e = new Error("aborted");
          e.name = "AbortError";
          reject(e);
        });
        tokenResolvers.push(() =>
          resolve({
            status: 200,
            headers: new Headers(),
            text: async () =>
              JSON.stringify({
                accessToken: `tok-${callNum}`,
                expireIn: 7200,
              }),
          }),
        );
      });
    }
    msgCalls += 1;
    return {
      status: 401,
      headers: new Headers(),
      text: async () =>
        JSON.stringify({ code: "InvalidAuthentication", message: "expired" }),
    };
  };

  const clock = 1000;
  const client = new DingTalkClient({
    appKey: "ding_a",
    appSecret: "sec_a",
    robotCode: "ding_a",
    httpTimeoutMs: 5000,
    fetchImpl: fakeFetch,
    now: () => clock,
  });

  const shortPromise = client.getAccessToken({ deadlineMs: clock + 15 });
  const healthyPromise = client.getAccessToken({ deadlineMs: clock + 2000 });

  await assert.rejects(shortPromise, (err) => err.name === "AbortError");
  assert.equal(tokenCalls, 1);

  tokenResolvers.shift()();
  const token = await healthyPromise;
  assert.equal(token, "tok-1");
  assert.equal(client._cachedToken, "tok-1");

  client.invalidateToken("tok-1");
  const epochRefresh = client.getAccessToken({ deadlineMs: clock + 2000 });
  client.invalidateToken();
  tokenResolvers.shift()();
  await epochRefresh;
  assert.equal(client._cachedToken, null);

  const sendPromise = client.sendSingleChat({
    userId: "u_1",
    title: "Test",
    text: "Hello",
    actionUrl: null,
    buttonText: null,
  });
  await new Promise((r) => setTimeout(r, 10));
  tokenResolvers.shift()();
  await new Promise((r) => setTimeout(r, 10));
  tokenResolvers.shift()();
  const rejected = await sendPromise;
  assert.equal(rejected.reason, "dingtalk_token_rejected");
  assert.equal(client._cachedToken, null);
  assert.equal(msgCalls, 2);
});

test("idempotency payload conflict returns 409 and double shutdown drains in-flight delivery safely", async () => {
  let releaseInflight;
  const inflightGate = new Promise((resolve) => {
    releaseInflight = resolve;
  });
  let slowMode = false;
  const sentCalls = [];
  const stubClient = {
    async sendSingleChat(args) {
      sentCalls.push(args);
      if (slowMode) {
        await inflightGate;
      }
      return {
        status: "delivered",
        provider_message_id: `dt_${sentCalls.length}`,
      };
    },
  };

  const config = loadConfig({
    YOAO_CHANNEL_HOST: "127.0.0.1",
    YOAO_CHANNEL_PORT: "0",
    YOAO_CHANNEL_AUTH_TOKEN: "tok-409",
    DINGTALK_APP_KEY: "ding_x",
    DINGTALK_APP_SECRET: "sec_x",
    DINGTALK_ROBOT_CODE: "ding_x",
  });
  const server = createPluginServer({ config, dingtalkClient: stubClient });
  const port = await listen(server);
  const baseUrl = `http://127.0.0.1:${port}`;
  const headers = {
    Authorization: "Bearer tok-409",
    "Content-Type": "application/json",
  };

  const makeBody = (deliveryId, userId, taskDisplayId = "T-1") =>
    JSON.stringify({
      protocol_version: PROTOCOL_VERSION,
      channel_id: CHANNEL_ID,
      locale: "zh-CN",
      recipient_address: { user_id: userId },
      envelope: {
        event_version: "1.0",
        event: "task.approved",
        delivery_id: deliveryId,
        occurred_at: "2026-11-24T09:10:00Z",
        data: {
          target_type: "task",
          target_id: "aaaa0000-0000-4000-8000-000000000001",
          task_display_id: taskDisplayId,
        },
      },
    });

  const idA = "dddd0000-0000-4000-8000-000000000001";
  const r1 = await fetch(`${baseUrl}/deliver`, {
    method: "POST",
    headers,
    body: makeBody(idA, "user_1", "T-1"),
  });
  assert.equal(r1.status, 200);

  const conflictRecipient = await fetch(`${baseUrl}/deliver`, {
    method: "POST",
    headers,
    body: makeBody(idA, "user_2", "T-1"),
  });
  assert.equal(conflictRecipient.status, 409);
  assert.equal(
    (await conflictRecipient.json()).reason,
    "idempotency_payload_conflict",
  );

  const conflictContent = await fetch(`${baseUrl}/deliver`, {
    method: "POST",
    headers,
    body: makeBody(idA, "user_1", "T-999"),
  });
  assert.equal(conflictContent.status, 409);

  slowMode = true;
  assert.equal(server.getLifecycleState(), ServerState.RUNNING);
  const inflightReq = fetch(`${baseUrl}/deliver`, {
    method: "POST",
    headers,
    body: makeBody("cccc0000-0000-4000-8000-000000000099", "user_1", "T-slow"),
  });
  await new Promise((r) => setTimeout(r, 20));
  const sd1 = server.gracefulShutdown();
  const sd2 = server.gracefulShutdown();
  assert.equal(server.getLifecycleState(), ServerState.DRAINING);
  assert.strictEqual(sd1, sd2);

  releaseInflight();
  const slowRes = await inflightReq;
  assert.equal(slowRes.status, 200);
  await slowRes.json();
  await sd1;
  assert.equal(server.getLifecycleState(), ServerState.STOPPED);
  await server.gracefulShutdown();
});
