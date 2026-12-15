import fs from "node:fs";

function readSecret(env, valueKey, fileKey) {
  const direct = (env[valueKey] ?? "").trim();
  const filePath = (env[fileKey] ?? "").trim();
  if (direct && filePath) {
    throw new Error(`Configure only one of ${valueKey} or ${fileKey}`);
  }
  if (filePath) {
    const content = fs.readFileSync(filePath, "utf8").trim();
    if (!content) {
      throw new Error(`${fileKey} is empty`);
    }
    return content;
  }
  if (!direct) {
    throw new Error(`${valueKey} or ${fileKey} is required`);
  }
  return direct;
}

function normalizeBaseUrl(raw, name, { allowEmpty = false } = {}) {
  const value = (raw ?? "").trim();
  if (!value) {
    if (allowEmpty) {
      return "";
    }
    throw new Error(`${name} is required`);
  }
  if (
    /[\x00-\x1f\x7f\s]/.test(value) ||
    value.includes("?") ||
    value.includes("#")
  ) {
    throw new Error(
      `${name} must not contain whitespace, control characters, query, or fragment`,
    );
  }
  let parsed;
  try {
    parsed = new URL(value);
  } catch {
    throw new Error(`${name} must be a valid URL`);
  }
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new Error(`${name} must use http:// or https://`);
  }
  if (parsed.username || parsed.password || parsed.search || parsed.hash) {
    throw new Error(`${name} must not contain credentials, query, or fragment`);
  }
  const cleanPath = parsed.pathname.replace(/\/+$/, "");
  return `${parsed.origin}${cleanPath}`;
}

function parseIntInRange(raw, fallback, min, max, name) {
  if (raw === undefined || raw === null || String(raw).trim() === "") {
    return fallback;
  }
  const n = Number(raw);
  if (!Number.isInteger(n) || n < min || n > max) {
    throw new Error(`${name} must be an integer between ${min} and ${max}`);
  }
  return n;
}

export function loadConfig(env = process.env) {
  const host = (env.YOAO_CHANNEL_HOST ?? "127.0.0.1").trim() || "127.0.0.1";
  const port = parseIntInRange(
    env.YOAO_CHANNEL_PORT,
    8090,
    0,
    65535,
    "YOAO_CHANNEL_PORT",
  );
  const channelAuthToken = readSecret(
    env,
    "YOAO_CHANNEL_AUTH_TOKEN",
    "YOAO_CHANNEL_AUTH_TOKEN_FILE",
  );
  const appKey = readSecret(env, "DINGTALK_APP_KEY", "DINGTALK_APP_KEY_FILE");
  const appSecret = readSecret(
    env,
    "DINGTALK_APP_SECRET",
    "DINGTALK_APP_SECRET_FILE",
  );
  const robotCode = readSecret(
    env,
    "DINGTALK_ROBOT_CODE",
    "DINGTALK_ROBOT_CODE_FILE",
  );
  const apiBase = normalizeBaseUrl(
    env.DINGTALK_API_BASE ?? "https://api.dingtalk.com",
    "DINGTALK_API_BASE",
  );
  const publicBaseUrl = normalizeBaseUrl(
    env.YOAO_PUBLIC_BASE_URL ?? "",
    "YOAO_PUBLIC_BASE_URL",
    {
      allowEmpty: true,
    },
  );
  const httpTimeoutMs = parseIntInRange(
    env.DINGTALK_HTTP_TIMEOUT_MS,
    8000,
    500,
    9000,
    "DINGTALK_HTTP_TIMEOUT_MS",
  );
  const dedupTtlMs = parseIntInRange(
    env.DINGTALK_DEDUP_TTL_MS,
    86_400_000,
    1000,
    604_800_000,
    "DINGTALK_DEDUP_TTL_MS",
  );
  const dedupMaxEntries = parseIntInRange(
    env.DINGTALK_DEDUP_MAX_ENTRIES,
    10_000,
    10,
    100_000,
    "DINGTALK_DEDUP_MAX_ENTRIES",
  );

  return Object.freeze({
    host,
    port,
    channelAuthToken,
    appKey,
    appSecret,
    robotCode,
    apiBase,
    publicBaseUrl,
    httpTimeoutMs,
    dedupTtlMs,
    dedupMaxEntries,
  });
}
