import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  buildNotificationCard,
  buildVerifyAddressCard,
  escapeHtml,
} from "../src/cards.mjs";
import { loadConfig } from "../src/config.mjs";
import {
  CHANNEL_ID,
  PROTOCOL_VERSION,
  ServerState,
  createPluginServer,
} from "../src/server.mjs";
import { WeComClient } from "../src/wecom_client.mjs";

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

function createFakeWeComServer() {
  const state = {
    tokenCalls: 0,
    tokenQueries: [],
    messageCalls: [],
    tokenResponse: null,
    messageHandler: null,
    messageResponses: [],
    defaultMessageResponse: {
      status: 200,
      body: { errcode: 0, errmsg: "ok", msgid: "wc_msg_001" },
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

    if (req.method === "GET" && url.pathname === "/cgi-bin/gettoken") {
      state.tokenCalls += 1;
      state.tokenQueries.push({
        corpid: url.searchParams.get("corpid"),
        corpsecret: url.searchParams.get("corpsecret"),
      });
      const spec = state.tokenResponse ?? {
        status: 200,
        body: {
          errcode: 0,
          errmsg: "ok",
          access_token: `wc-fake-token-${state.tokenCalls}`,
          expires_in: 7200,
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

    if (req.method === "POST" && url.pathname === "/cgi-bin/message/send") {
      const call = {
        accessToken: url.searchParams.get("access_token"),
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
    res.end(JSON.stringify({ errcode: 404, errmsg: "not found" }));
  });

  return { server, state };
}

test("loadConfig enforces required secrets, positive agentId, file secrets, and rejects conflicts", () => {
  assert.throws(() => loadConfig({}), /YOAO_CHANNEL_AUTH_TOKEN/);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "yoao-wecom-cfg-"));
  try {
    const tokFile = path.join(tmpDir, "tok");
    const corpFile = path.join(tmpDir, "corp_id");
    const secretFile = path.join(tmpDir, "corp_secret");
    fs.writeFileSync(tokFile, "channel-token-from-file\n", "utf8");
    fs.writeFileSync(corpFile, "ww_file_corp", "utf8");
    fs.writeFileSync(secretFile, "wc_secret_from_file\n", "utf8");

    const cfg = loadConfig({
      YOAO_CHANNEL_AUTH_TOKEN_FILE: tokFile,
      WECOM_CORP_ID_FILE: corpFile,
      WECOM_AGENT_ID: "1000002",
      WECOM_CORP_SECRET_FILE: secretFile,
      YOAO_PUBLIC_BASE_URL: "https://yoao.example.com/",
      WECOM_HTTP_TIMEOUT_MS: "4500",
    });
    assert.equal(cfg.channelAuthToken, "channel-token-from-file");
    assert.equal(cfg.corpId, "ww_file_corp");
    assert.equal(cfg.agentId, 1000002);
    assert.equal(cfg.corpSecret, "wc_secret_from_file");
    assert.equal(cfg.apiBase, "https://qyapi.weixin.qq.com");
    assert.equal(cfg.publicBaseUrl, "https://yoao.example.com");
    assert.equal(cfg.httpTimeoutMs, 4500);

    assert.throws(
      () =>
        loadConfig({
          YOAO_CHANNEL_AUTH_TOKEN: "tok",
          WECOM_CORP_ID: "ww_x",
          WECOM_AGENT_ID: "not-a-number",
          WECOM_CORP_SECRET: "sec_x",
        }),
      /positive integer/,
    );
    assert.throws(
      () =>
        loadConfig({
          YOAO_CHANNEL_AUTH_TOKEN: "inline",
          YOAO_CHANNEL_AUTH_TOKEN_FILE: tokFile,
          WECOM_CORP_ID: "ww_x",
          WECOM_AGENT_ID: "1000002",
          WECOM_CORP_SECRET: "sec_x",
        }),
      /Configure only one/,
    );
    assert.throws(
      () =>
        loadConfig({
          YOAO_CHANNEL_AUTH_TOKEN: "tok",
          WECOM_CORP_ID: "ww_x",
          WECOM_AGENT_ID: "1000002",
          WECOM_CORP_SECRET: "sec_x",
          WECOM_API_BASE: "ftp://qyapi.weixin.qq.com",
        }),
      /http:\/\/ or https:\/\//,
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("card builders escape HTML, respect locale, guard action_url, and support text fallback", () => {
  assert.equal(
    escapeHtml('<script>"A&B\'</script>'),
    "&lt;script&gt;&quot;A&amp;B&#39;&lt;/script&gt;",
  );

  const zhCard = buildNotificationCard({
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
        project_name: "Road<Det>",
        reject_reason_type: "missing_label",
        actor_name: "Reviewer",
        action_url: "/projects/p1/workbench/t1",
      },
    },
  });
  assert.equal(zhCard.title, "任务被驳回");
  assert.match(zhCard.description, /Road&lt;Det&gt;/);
  assert.equal(
    zhCard.url,
    "https://yoao.example.com/projects/p1/workbench/t1",
  );
  assert.equal(zhCard.btntxt, "查看详情");

  const enFallbackBase = buildNotificationCard({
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
  assert.equal(enFallbackBase.title, "Export ready");
  assert.equal(enFallbackBase.url, "https://yoao.example.com");

  const noUrlCard = buildNotificationCard({
    locale: "zh-CN",
    publicBaseUrl: "",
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
  assert.equal(noUrlCard.title, "YOAO 通知：constructor");
  assert.equal(noUrlCard.url, null);

  const verifyCard = buildVerifyAddressCard({
    locale: "en-US",
    verificationId: "55555555-5555-4555-8555-555555555555",
  });
  assert.equal(verifyCard.title, "YOAO WeCom Notification Verification");
  assert.equal(verifyCard.url, null);
  assert.match(verifyCard.plainText, /55555555-5555-4555-8555-555555555555/);
});

test("plugin HTTP endpoints enforce auth, cache tokens, deduplicate delivery_id, refresh expired tokens, and classify WeCom outcomes", async () => {
  const fakeWeCom = createFakeWeComServer();
  const fakePort = await listen(fakeWeCom.server);
  const config = loadConfig({
    YOAO_CHANNEL_HOST: "127.0.0.1",
    YOAO_CHANNEL_PORT: "0",
    YOAO_CHANNEL_AUTH_TOKEN: "channel-secret-token",
    WECOM_CORP_ID: "ww_test_corp",
    WECOM_AGENT_ID: "1000002",
    WECOM_CORP_SECRET: "wc_test_secret",
    WECOM_API_BASE: `http://127.0.0.1:${fakePort}`,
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

    const deliverPayload = (deliveryId) => ({
      protocol_version: PROTOCOL_VERSION,
      channel_id: CHANNEL_ID,
      locale: "zh-CN",
      recipient_address: { userid: "ZhangSan" },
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
      provider_message_id: "wc_msg_001",
    });
    assert.equal(fakeWeCom.state.tokenCalls, 1);
    assert.deepEqual(fakeWeCom.state.tokenQueries[0], {
      corpid: "ww_test_corp",
      corpsecret: "wc_test_secret",
    });
    assert.equal(fakeWeCom.state.messageCalls.length, 1);
    assert.equal(fakeWeCom.state.messageCalls[0].body.touser, "ZhangSan");
    assert.equal(fakeWeCom.state.messageCalls[0].body.msgtype, "textcard");
    assert.equal(fakeWeCom.state.messageCalls[0].body.agentid, 1000002);
    assert.equal(
      fakeWeCom.state.messageCalls[0].body.enable_duplicate_check,
      1,
    );
    assert.equal(
      fakeWeCom.state.messageCalls[0].body.duplicate_check_interval,
      1800,
    );
    assert.equal(
      fakeWeCom.state.messageCalls[0].body.textcard.url,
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
      provider_message_id: "wc_msg_001",
    });
    assert.equal(fakeWeCom.state.messageCalls.length, 1);

    for (const expiredCode of [40014, 42001]) {
      fakeWeCom.state.messageResponses.push(
        { status: 200, body: { errcode: expiredCode, errmsg: "token expired" } },
        {
          status: 200,
          body: { errcode: 0, errmsg: "ok", msgid: `wc_refreshed_${expiredCode}` },
        },
      );
      const res = await fetch(`${baseUrl}/deliver`, {
        method: "POST",
        headers: { ...authHeader, "Content-Type": "application/json" },
        body: JSON.stringify(
          deliverPayload(
            `33333333-3333-4333-8333-${String(expiredCode).padStart(12, "0")}`,
          ),
        ),
      });
      assert.equal(res.status, 200);
      assert.deepEqual(await res.json(), {
        status: "delivered",
        provider_message_id: `wc_refreshed_${expiredCode}`,
      });
    }
    assert.equal(fakeWeCom.state.tokenCalls, 3);

    for (const permCode of [60111, 81013, 40003, 40056, 48002, 60020]) {
      fakeWeCom.state.messageResponses.push({
        status: 200,
        body: { errcode: permCode, errmsg: "permanent failure" },
      });
      const res = await fetch(`${baseUrl}/deliver`, {
        method: "POST",
        headers: { ...authHeader, "Content-Type": "application/json" },
        body: JSON.stringify(
          deliverPayload(
            `44444444-4444-4444-8444-${String(permCode).padStart(12, "0")}`,
          ),
        ),
      });
      assert.equal(res.status, 422);
      assert.deepEqual(await res.json(), {
        status: "permanent",
        reason: `wecom_errcode_${permCode}`,
      });
    }

    fakeWeCom.state.messageResponses.push({
      status: 200,
      body: { errcode: 0, errmsg: "ok", invaliduser: "ZhangSan" },
    });
    const invalidUserRes = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(
        deliverPayload("44444444-4444-4444-8444-999999999999"),
      ),
    });
    assert.equal(invalidUserRes.status, 422);
    assert.deepEqual(await invalidUserRes.json(), {
      status: "permanent",
      reason: "wecom_invalid_userid",
    });

    fakeWeCom.state.messageResponses.push({
      status: 200,
      headers: { "Retry-After": "40" },
      body: { errcode: 45009, errmsg: "api freq out of limit" },
    });
    const rateRes = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify(
        deliverPayload("55555555-5555-4555-8555-555555555555"),
      ),
    });
    assert.equal(rateRes.status, 503);
    assert.equal(rateRes.headers.get("retry-after"), "40");
    assert.deepEqual(await rateRes.json(), {
      status: "retryable",
      reason: "wecom_rate_limited",
      retry_after_seconds: 40,
    });

    for (const badRecipient of [
      { userid: "ZhangSan", extra: "bad" },
      { userid: "ZhangSan|LiSi" },
      { userid: "@all" },
    ]) {
      const badAddr = await fetch(`${baseUrl}/deliver`, {
        method: "POST",
        headers: { ...authHeader, "Content-Type": "application/json" },
        body: JSON.stringify({
          ...deliverPayload("77777777-7777-4777-8777-777777777777"),
          recipient_address: badRecipient,
        }),
      });
      assert.equal(badAddr.status, 422);
    }

    const oversized = await fetch(`${baseUrl}/deliver`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: "x".repeat(40 * 1024),
    });
    assert.equal(oversized.status, 413);
    assert.equal(oversized.headers.get("connection"), "close");

    fakeWeCom.state.messageResponses.push({
      status: 200,
      body: { errcode: 0, errmsg: "ok", msgid: "wc_verify_1" },
    });
    const verifyRes = await fetch(`${baseUrl}/verify-address`, {
      method: "POST",
      headers: { ...authHeader, "Content-Type": "application/json" },
      body: JSON.stringify({
        protocol_version: PROTOCOL_VERSION,
        channel_id: CHANNEL_ID,
        verification_id: "88888888-8888-4888-8888-888888888888",
        recipient_address: { userid: "ZhangSan" },
        locale: "zh-CN",
      }),
    });
    assert.equal(verifyRes.status, 200);
    assert.deepEqual(await verifyRes.json(), {
      status: "delivered",
      provider_message_id: "wc_verify_1",
    });
  } finally {
    await close(pluginServer);
    await close(fakeWeCom.server);
  }
});

test("sends plain text message when YOAO_PUBLIC_BASE_URL is empty", async () => {
  const fakeWeCom = createFakeWeComServer();
  const fakePort = await listen(fakeWeCom.server);
  const config = loadConfig({
    YOAO_CHANNEL_HOST: "127.0.0.1",
    YOAO_CHANNEL_PORT: "0",
    YOAO_CHANNEL_AUTH_TOKEN: "tok",
    WECOM_CORP_ID: "ww_text",
    WECOM_AGENT_ID: "1000003",
    WECOM_CORP_SECRET: "sec_text",
    WECOM_API_BASE: `http://127.0.0.1:${fakePort}`,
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
        recipient_address: { userid: "LiSi" },
        envelope: {
          event_version: "1.0",
          event: "task.approved",
          delivery_id: "99999999-9999-4999-8999-999999999998",
          occurred_at: "2026-11-24T09:15:00Z",
          data: {
            target_type: "task",
            target_id: "bbbb0000-0000-4000-8000-000000000001",
            task_display_id: "T-009",
          },
        },
      }),
    });
    assert.equal(res.status, 200);
    assert.equal(fakeWeCom.state.messageCalls.length, 1);
    assert.equal(fakeWeCom.state.messageCalls[0].body.msgtype, "text");
    assert.match(fakeWeCom.state.messageCalls[0].body.text.content, /T-009/);
  } finally {
    await close(pluginServer);
    await close(fakeWeCom.server);
  }
});

test("app auth failure on gettoken endpoint maps to retryable, never permanent", async () => {
  const fakeWeCom = createFakeWeComServer();
  fakeWeCom.state.tokenResponse = {
    status: 200,
    body: { errcode: 40001, errmsg: "invalid credential" },
  };
  const fakePort = await listen(fakeWeCom.server);
  const config = loadConfig({
    YOAO_CHANNEL_HOST: "127.0.0.1",
    YOAO_CHANNEL_PORT: "0",
    YOAO_CHANNEL_AUTH_TOKEN: "tok",
    WECOM_CORP_ID: "ww_bad",
    WECOM_AGENT_ID: "1000002",
    WECOM_CORP_SECRET: "sec_bad",
    WECOM_API_BASE: `http://127.0.0.1:${fakePort}`,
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
        recipient_address: { userid: "ZhangSan" },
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
      reason: "wecom_app_auth_40001",
      retry_after_seconds: 60,
    });
  } finally {
    await close(pluginServer);
    await close(fakeWeCom.server);
  }
});

test("concurrent expired-token failures coalesce into one refresh and handler traps unexpected throws", async () => {
  const fakeWeCom = createFakeWeComServer();
  const fakePort = await listen(fakeWeCom.server);
  const config = loadConfig({
    YOAO_CHANNEL_HOST: "127.0.0.1",
    YOAO_CHANNEL_PORT: "0",
    YOAO_CHANNEL_AUTH_TOKEN: "tok",
    WECOM_CORP_ID: "ww_coal",
    WECOM_AGENT_ID: "1000002",
    WECOM_CORP_SECRET: "sec_coal",
    WECOM_API_BASE: `http://127.0.0.1:${fakePort}`,
  });
  const pluginServer = createPluginServer({ config });
  const pluginPort = await listen(pluginServer);

  const crashingServer = createPluginServer({
    config,
    wecomClient: {
      sendTextCard() {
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
        recipient_address: { userid: "user_coal" },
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
    assert.equal(fakeWeCom.state.tokenCalls, 1);

    fakeWeCom.state.messageHandler = (call) => {
      if (call.accessToken === "wc-fake-token-1") {
        return {
          status: 200,
          body: { errcode: 42001, errmsg: "access_token expired" },
        };
      }
      return {
        status: 200,
        body: { errcode: 0, errmsg: "ok", msgid: "wc_coal_ok" },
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
    assert.equal(fakeWeCom.state.tokenCalls, 2);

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
    await close(fakeWeCom.server);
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
    "corp_id",
    "agent_id",
    "corp_secret",
  ]);
  assert.equal(configSchema.properties.corp_id.env, "WECOM_CORP_ID");
  assert.equal(configSchema.properties.agent_id.env, "WECOM_AGENT_ID");
  assert.equal(configSchema.properties.corp_secret.secret, true);
  assert.equal(
    configSchema.properties.corp_secret.file_env,
    "WECOM_CORP_SECRET_FILE",
  );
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
    if (url.includes("/cgi-bin/gettoken")) {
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
                errcode: 0,
                errmsg: "ok",
                access_token: `tok-${callNum}`,
                expires_in: 7200,
              }),
          }),
        );
      });
    }
    msgCalls += 1;
    return {
      status: 200,
      headers: new Headers(),
      text: async () =>
        JSON.stringify({ errcode: 42001, errmsg: "token expired" }),
    };
  };

  const clock = 1000;
  const client = new WeComClient({
    corpId: "ww_a",
    agentId: 1000002,
    corpSecret: "sec_a",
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

  const sendPromise = client.sendTextCard({
    userid: "u_1",
    title: "Test",
    description: "Hello",
    url: "https://yoao.example.com",
    btntxt: "View",
    plainText: "Test\nHello",
  });
  await new Promise((r) => setTimeout(r, 10));
  tokenResolvers.shift()();
  await new Promise((r) => setTimeout(r, 10));
  tokenResolvers.shift()();
  const rejected = await sendPromise;
  assert.equal(rejected.reason, "wecom_token_rejected");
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
    async sendTextCard(args) {
      sentCalls.push(args);
      if (slowMode) {
        await inflightGate;
      }
      return {
        status: "delivered",
        provider_message_id: `wc_${sentCalls.length}`,
      };
    },
  };

  const config = loadConfig({
    YOAO_CHANNEL_HOST: "127.0.0.1",
    YOAO_CHANNEL_PORT: "0",
    YOAO_CHANNEL_AUTH_TOKEN: "tok-409",
    WECOM_CORP_ID: "ww_x",
    WECOM_AGENT_ID: "1000002",
    WECOM_CORP_SECRET: "sec_x",
  });
  const server = createPluginServer({ config, wecomClient: stubClient });
  const port = await listen(server);
  const baseUrl = `http://127.0.0.1:${port}`;
  const headers = {
    Authorization: "Bearer tok-409",
    "Content-Type": "application/json",
  };

  const makeBody = (deliveryId, userid, taskDisplayId = "T-1") =>
    JSON.stringify({
      protocol_version: PROTOCOL_VERSION,
      channel_id: CHANNEL_ID,
      locale: "zh-CN",
      recipient_address: { userid },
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
    body: makeBody(idA, "ZhangSan", "T-1"),
  });
  assert.equal(r1.status, 200);

  const conflictRecipient = await fetch(`${baseUrl}/deliver`, {
    method: "POST",
    headers,
    body: makeBody(idA, "LiSi", "T-1"),
  });
  assert.equal(conflictRecipient.status, 409);
  assert.equal(
    (await conflictRecipient.json()).reason,
    "idempotency_payload_conflict",
  );

  const conflictContent = await fetch(`${baseUrl}/deliver`, {
    method: "POST",
    headers,
    body: makeBody(idA, "ZhangSan", "T-999"),
  });
  assert.equal(conflictContent.status, 409);

  slowMode = true;
  assert.equal(server.getLifecycleState(), ServerState.RUNNING);
  const inflightReq = fetch(`${baseUrl}/deliver`, {
    method: "POST",
    headers,
    body: makeBody("cccc0000-0000-4000-8000-000000000099", "ZhangSan", "T-slow"),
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
