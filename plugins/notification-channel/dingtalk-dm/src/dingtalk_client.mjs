import { performance } from "node:perf_hooks";

const TOKEN_EXPIRED_CODES = new Set([
  "InvalidAuthentication",
  "InvalidAccessToken",
  "MissingAccessToken",
]);

function makeTimeoutError() {
  const err = new Error("dingtalk_request_timeout");
  err.name = "AbortError";
  return err;
}

function sanitizeCode(raw) {
  const cleaned = String(raw ?? "")
    .replace(/[^A-Za-z0-9_.-]/g, "_")
    .slice(0, 64);
  return cleaned || "unknown";
}

function isRateLimitCode(code) {
  if (typeof code !== "string") {
    return false;
  }
  return /throttl|flowlimit|ratelimit|too_many/i.test(code);
}

function clampRetryAfter(raw, fallback = 30) {
  const n = Number.parseInt(String(raw ?? ""), 10);
  if (Number.isFinite(n) && n > 0) {
    return Math.max(5, Math.min(3600, n));
  }
  return fallback;
}

function readRateLimitDelay(headers, fallback = 30) {
  const raw =
    headers?.get?.("retry-after") ?? headers?.get?.("x-ratelimit-reset");
  return clampRetryAfter(raw, fallback);
}

async function fetchJsonWithTimeout(fetchImpl, url, options, timeoutMs) {
  if (timeoutMs <= 0) {
    throw makeTimeoutError();
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetchImpl(url, {
      ...options,
      signal: controller.signal,
      redirect: "error",
    });
    const text = await response.text();
    let json = null;
    try {
      json = text ? JSON.parse(text) : null;
    } catch {
      json = null;
    }
    return {
      status: response.status,
      headers: response.headers,
      json,
    };
  } finally {
    clearTimeout(timer);
  }
}

export class DingTalkClient {
  constructor({
    appKey,
    appSecret,
    robotCode,
    apiBase = "https://api.dingtalk.com",
    httpTimeoutMs = 8000,
    fetchImpl = globalThis.fetch,
    now = () => performance.now(),
  }) {
    this._appKey = appKey;
    this._appSecret = appSecret;
    this._robotCode = robotCode;
    this._apiBase = apiBase.replace(/\/+$/, "");
    this._httpTimeoutMs = httpTimeoutMs;
    this._fetch = fetchImpl;
    this._now = now;
    this._cachedToken = null;
    this._expiresAtMs = 0;
    this._inflightToken = null;
    this._tokenEpoch = 0;
  }

  invalidateToken(expectedToken) {
    if (expectedToken === undefined || this._cachedToken === expectedToken) {
      this._tokenEpoch += 1;
      this._cachedToken = null;
      this._expiresAtMs = 0;
    }
  }

  _waitWithDeadline(promise, deadlineMs) {
    if (deadlineMs === null) {
      return promise;
    }
    const remainingMs = deadlineMs - this._now();
    if (remainingMs <= 0) {
      return Promise.reject(makeTimeoutError());
    }
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        reject(makeTimeoutError());
      }, remainingMs);
      promise.then(
        (value) => {
          clearTimeout(timer);
          resolve(value);
        },
        (err) => {
          clearTimeout(timer);
          reject(err);
        },
      );
    });
  }

  async getAccessToken({ failedToken = null, deadlineMs = null } = {}) {
    if (failedToken !== null && this._cachedToken === failedToken) {
      this._tokenEpoch += 1;
      this._cachedToken = null;
      this._expiresAtMs = 0;
    }
    if (this._cachedToken && this._now() < this._expiresAtMs) {
      return this._cachedToken;
    }
    if (deadlineMs !== null && deadlineMs - this._now() <= 0) {
      throw makeTimeoutError();
    }
    if (!this._inflightToken) {
      const refreshEpoch = this._tokenEpoch;
      const promise = this._fetchAccessToken(
        this._httpTimeoutMs,
        refreshEpoch,
      );
      this._inflightToken = promise;
      promise
        .finally(() => {
          if (this._inflightToken === promise) {
            this._inflightToken = null;
          }
        })
        .catch(() => {});
    }
    return this._waitWithDeadline(this._inflightToken, deadlineMs);
  }

  async _fetchAccessToken(timeoutMs, refreshEpoch) {
    const url = `${this._apiBase}/v1.0/oauth2/accessToken`;
    const res = await fetchJsonWithTimeout(
      this._fetch,
      url,
      {
        method: "POST",
        headers: { "Content-Type": "application/json; charset=utf-8" },
        body: JSON.stringify({
          appKey: this._appKey,
          appSecret: this._appSecret,
        }),
      },
      timeoutMs,
    );

    const code =
      res.json && typeof res.json === "object" ? res.json.code : undefined;

    if (res.status === 429 || isRateLimitCode(code)) {
      const err = new Error("dingtalk_rate_limited");
      err.outcome = {
        status: "retryable",
        reason: "dingtalk_rate_limited",
        retry_after_seconds: readRateLimitDelay(res.headers, 30),
      };
      throw err;
    }
    if (res.status >= 500 || !res.json || typeof res.json !== "object") {
      const err = new Error(`dingtalk_token_http_${res.status}`);
      err.outcome = {
        status: "retryable",
        reason: `dingtalk_token_http_${res.status}`,
      };
      throw err;
    }
    if (
      res.status !== 200 ||
      typeof res.json.accessToken !== "string" ||
      !res.json.accessToken
    ) {
      const reasonCode = code ? sanitizeCode(code) : String(res.status);
      const err = new Error(`dingtalk_app_auth_${reasonCode}`);
      err.outcome = {
        status: "retryable",
        reason: `dingtalk_app_auth_${reasonCode}`,
        retry_after_seconds: 60,
      };
      throw err;
    }

    const expireSec =
      typeof res.json.expireIn === "number" && res.json.expireIn > 0
        ? res.json.expireIn
        : 7200;
    const ttlSec =
      expireSec > 300
        ? expireSec - 300
        : Math.max(1, Math.floor(expireSec / 2));
    const freshToken = res.json.accessToken;
    if (refreshEpoch === this._tokenEpoch) {
      this._cachedToken = freshToken;
      this._expiresAtMs = this._now() + ttlSec * 1000;
    }
    return freshToken;
  }

  async sendSingleChat({ userId, title, text, actionUrl, buttonText }) {
    const deadlineMs = this._now() + this._httpTimeoutMs;
    try {
      const token = await this.getAccessToken({ deadlineMs });
      let result = await this._postSingleChat({
        token,
        userId,
        title,
        text,
        actionUrl,
        buttonText,
        timeoutMs: deadlineMs - this._now(),
      });
      let activeToken = token;
      if (result._retryWithFreshToken) {
        const refreshed = await this.getAccessToken({
          failedToken: token,
          deadlineMs,
        });
        activeToken = refreshed;
        result = await this._postSingleChat({
          token: refreshed,
          userId,
          title,
          text,
          actionUrl,
          buttonText,
          timeoutMs: deadlineMs - this._now(),
        });
      }
      if (result._retryWithFreshToken) {
        this.invalidateToken(activeToken);
        return {
          status: "retryable",
          reason: "dingtalk_token_rejected",
          retry_after_seconds: 60,
        };
      }
      return result;
    } catch (err) {
      if (err && err.outcome) {
        return err.outcome;
      }
      if (err && err.name === "AbortError") {
        return { status: "retryable", reason: "dingtalk_request_timeout" };
      }
      return { status: "retryable", reason: "dingtalk_network_error" };
    }
  }

  async _postSingleChat({
    token,
    userId,
    title,
    text,
    actionUrl,
    buttonText,
    timeoutMs,
  }) {
    const url = `${this._apiBase}/v1.0/robot/oToMessages/batchSend`;
    const msgKey = actionUrl ? "sampleActionCard" : "sampleMarkdown";
    const msgParam = actionUrl
      ? JSON.stringify({
          title,
          text,
          singleTitle: buttonText || "Open",
          singleURL: actionUrl,
        })
      : JSON.stringify({ title, text });
    const res = await fetchJsonWithTimeout(
      this._fetch,
      url,
      {
        method: "POST",
        headers: {
          "x-acs-dingtalk-access-token": token,
          "Content-Type": "application/json; charset=utf-8",
        },
        body: JSON.stringify({
          robotCode: this._robotCode,
          userIds: [userId],
          msgKey,
          msgParam,
        }),
      },
      timeoutMs,
    );

    const code =
      res.json && typeof res.json === "object" ? res.json.code : undefined;

    if (res.status === 429 || isRateLimitCode(code)) {
      return {
        status: "retryable",
        reason: "dingtalk_rate_limited",
        retry_after_seconds: readRateLimitDelay(res.headers, 30),
      };
    }

    if (
      res.status === 401 ||
      (typeof code === "string" && TOKEN_EXPIRED_CODES.has(code))
    ) {
      return { _retryWithFreshToken: true };
    }

    if (res.status === 408 || res.status >= 500) {
      return {
        status: "retryable",
        reason: code
          ? `dingtalk_code_${sanitizeCode(code)}`
          : `dingtalk_http_${res.status}`,
      };
    }

    if (res.status === 200 && res.json && typeof res.json === "object" && !code) {
      if (
        Array.isArray(res.json.invalidStaffIdList) &&
        res.json.invalidStaffIdList.includes(userId)
      ) {
        return {
          status: "permanent",
          reason: "dingtalk_invalid_user_id",
        };
      }
      if (
        Array.isArray(res.json.flowControlledStaffIdList) &&
        res.json.flowControlledStaffIdList.includes(userId)
      ) {
        return {
          status: "retryable",
          reason: "dingtalk_rate_limited",
          retry_after_seconds: readRateLimitDelay(res.headers, 30),
        };
      }
      const queryKey = res.json.processQueryKey;
      return {
        status: "delivered",
        ...(typeof queryKey === "string" && queryKey
          ? { provider_message_id: queryKey.slice(0, 256) }
          : {}),
      };
    }

    if (res.status >= 400 && res.status < 500) {
      return {
        status: "permanent",
        reason: code
          ? `dingtalk_code_${sanitizeCode(code)}`
          : `dingtalk_http_${res.status}`,
      };
    }

    return {
      status: "retryable",
      reason: code
        ? `dingtalk_code_${sanitizeCode(code)}`
        : `dingtalk_http_${res.status}`,
    };
  }
}
