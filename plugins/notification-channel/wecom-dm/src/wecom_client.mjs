import { performance } from "node:perf_hooks";

const TOKEN_EXPIRED_WECOM_CODES = new Set([40014, 42001]);

const RATE_LIMIT_WECOM_CODES = new Set([45009]);

const PERMANENT_WECOM_CODES = new Set([
  60111, 81013, 40003, 40056, 48002, 60020,
]);

function makeTimeoutError() {
  const err = new Error("wecom_request_timeout");
  err.name = "AbortError";
  return err;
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

export class WeComClient {
  constructor({
    corpId,
    agentId,
    corpSecret,
    apiBase = "https://qyapi.weixin.qq.com",
    httpTimeoutMs = 8000,
    fetchImpl = globalThis.fetch,
    now = () => performance.now(),
  }) {
    this._corpId = corpId;
    this._agentId = Number(agentId);
    this._corpSecret = corpSecret;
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
    const query = new URLSearchParams({
      corpid: this._corpId,
      corpsecret: this._corpSecret,
    });
    const url = `${this._apiBase}/cgi-bin/gettoken?${query.toString()}`;
    const res = await fetchJsonWithTimeout(
      this._fetch,
      url,
      { method: "GET" },
      timeoutMs,
    );

    const errcode =
      res.json && typeof res.json === "object" ? res.json.errcode : undefined;

    if (
      res.status === 429 ||
      (typeof errcode === "number" && RATE_LIMIT_WECOM_CODES.has(errcode))
    ) {
      const err = new Error("wecom_rate_limited");
      err.outcome = {
        status: "retryable",
        reason: "wecom_rate_limited",
        retry_after_seconds: readRateLimitDelay(res.headers, 30),
      };
      throw err;
    }
    if (res.status >= 500 || !res.json || typeof res.json !== "object") {
      const err = new Error(`wecom_token_http_${res.status}`);
      err.outcome = {
        status: "retryable",
        reason: `wecom_token_http_${res.status}`,
      };
      throw err;
    }
    if (
      errcode !== 0 ||
      typeof res.json.access_token !== "string" ||
      !res.json.access_token
    ) {
      const code = typeof errcode === "number" ? errcode : res.status;
      const err = new Error(`wecom_app_auth_${code}`);
      err.outcome = {
        status: "retryable",
        reason: `wecom_app_auth_${code}`,
        retry_after_seconds: 60,
      };
      throw err;
    }

    const expireSec =
      typeof res.json.expires_in === "number" && res.json.expires_in > 0
        ? res.json.expires_in
        : 7200;
    const ttlSec =
      expireSec > 300
        ? expireSec - 300
        : Math.max(1, Math.floor(expireSec / 2));
    const freshToken = res.json.access_token;
    if (refreshEpoch === this._tokenEpoch) {
      this._cachedToken = freshToken;
      this._expiresAtMs = this._now() + ttlSec * 1000;
    }
    return freshToken;
  }

  async sendTextCard({ userid, title, description, url, btntxt, plainText }) {
    const deadlineMs = this._now() + this._httpTimeoutMs;
    try {
      const token = await this.getAccessToken({ deadlineMs });
      let result = await this._postMessage({
        token,
        userid,
        title,
        description,
        url,
        btntxt,
        plainText,
        timeoutMs: deadlineMs - this._now(),
      });
      let activeToken = token;
      if (result._retryWithFreshToken) {
        const refreshed = await this.getAccessToken({
          failedToken: token,
          deadlineMs,
        });
        activeToken = refreshed;
        result = await this._postMessage({
          token: refreshed,
          userid,
          title,
          description,
          url,
          btntxt,
          plainText,
          timeoutMs: deadlineMs - this._now(),
        });
      }
      if (result._retryWithFreshToken) {
        this.invalidateToken(activeToken);
        return {
          status: "retryable",
          reason: "wecom_token_rejected",
          retry_after_seconds: 60,
        };
      }
      return result;
    } catch (err) {
      if (err && err.outcome) {
        return err.outcome;
      }
      if (err && err.name === "AbortError") {
        return { status: "retryable", reason: "wecom_request_timeout" };
      }
      return { status: "retryable", reason: "wecom_network_error" };
    }
  }

  async _postMessage({
    token,
    userid,
    title,
    description,
    url,
    btntxt,
    plainText,
    timeoutMs,
  }) {
    const endpoint = `${this._apiBase}/cgi-bin/message/send?access_token=${encodeURIComponent(token)}`;
    const payload = url
      ? {
          touser: userid,
          msgtype: "textcard",
          agentid: this._agentId,
          textcard: {
            title,
            description,
            url,
            btntxt: btntxt || "View",
          },
          enable_duplicate_check: 1,
          duplicate_check_interval: 1800,
        }
      : {
          touser: userid,
          msgtype: "text",
          agentid: this._agentId,
          text: {
            content: plainText || `${title}\n${description}`,
          },
          enable_duplicate_check: 1,
          duplicate_check_interval: 1800,
        };

    const res = await fetchJsonWithTimeout(
      this._fetch,
      endpoint,
      {
        method: "POST",
        headers: { "Content-Type": "application/json; charset=utf-8" },
        body: JSON.stringify(payload),
      },
      timeoutMs,
    );

    const errcode =
      res.json && typeof res.json === "object" ? res.json.errcode : undefined;

    if (
      res.status === 429 ||
      (typeof errcode === "number" && RATE_LIMIT_WECOM_CODES.has(errcode))
    ) {
      return {
        status: "retryable",
        reason: "wecom_rate_limited",
        retry_after_seconds: readRateLimitDelay(res.headers, 30),
      };
    }

    if (typeof errcode === "number" && TOKEN_EXPIRED_WECOM_CODES.has(errcode)) {
      return { _retryWithFreshToken: true };
    }

    if (res.status === 200 && errcode === 0) {
      const invalidUsers =
        typeof res.json.invaliduser === "string" && res.json.invaliduser
          ? res.json.invaliduser.split("|")
          : [];
      if (invalidUsers.includes(userid)) {
        return {
          status: "permanent",
          reason: "wecom_invalid_userid",
        };
      }
      const msgId = res.json.msgid;
      return {
        status: "delivered",
        ...(typeof msgId === "string" && msgId
          ? { provider_message_id: msgId.slice(0, 256) }
          : {}),
      };
    }

    if (typeof errcode === "number" && PERMANENT_WECOM_CODES.has(errcode)) {
      return {
        status: "permanent",
        reason: `wecom_errcode_${errcode}`,
      };
    }

    return {
      status: "retryable",
      reason:
        typeof errcode === "number"
          ? `wecom_errcode_${errcode}`
          : `wecom_http_${res.status}`,
    };
  }
}
