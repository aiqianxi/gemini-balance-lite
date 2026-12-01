// Gemini 上游 API 的公共工具：URL、API Key 提取与轮换、请求头、错误判断。
// 该文件同时被边缘函数（Cloudflare / Deno / Vercel / Netlify）和 Node 测试使用，
// 因此只依赖标准 Web API（fetch / Headers / URL / Request）。

export const GEMINI_BASE_URL = "https://generativelanguage.googleapis.com";
export const API_VERSION = "v1beta";

/** 供健康检查展示的 API 版本路径。 */
export const apiVersionPath = `/${API_VERSION}`;

/** 默认对话模型：客户端没有指定、或指定了非 Gemini 模型时使用。 */
export const DEFAULT_MODEL = "gemini-2.5-flash";

/** 一次请求最多尝试几个 API Key（避免把失败放大成 N 倍上游调用）。 */
export const MAX_KEY_ATTEMPTS = 3;

function splitKeys(raw) {
  if (!raw || typeof raw !== "string") return [];
  return raw
    .split(",")
    .map((key) => key.trim())
    .filter(Boolean);
}

function dedupe(keys) {
  const seen = new Set();
  const result = [];
  for (const key of keys) {
    if (seen.has(key)) continue;
    seen.add(key);
    result.push(key);
  }
  return result;
}

/**
 * 从请求中提取 API Key，兼容四种常见写法：
 * - `x-goog-api-key: key1,key2`（Gemini 原生 / DeepSeek Harness 的 Gemini 协议）
 * - `Authorization: Bearer key1,key2`（OpenAI 兼容客户端）
 * - `x-api-key: key`（部分 Anthropic 风格客户端）
 * - `?key=key1,key2`（Gemini 原生 query 写法）
 *
 * 多个来源会合并去重，保持出现顺序。
 * @param {Request} request
 * @param {URL} [url]
 * @returns {string[]}
 */
export function extractApiKeys(request, url) {
  const header =
    request.headers.get("x-goog-api-key") || request.headers.get("x-api-key") || "";
  const auth = request.headers.get("authorization") || "";
  const bearer = /^bearer\s+/i.test(auth) ? auth.replace(/^bearer\s+/i, "") : "";
  const query = url ? url.searchParams.get("key") || "" : "";
  return dedupe([...splitKeys(header), ...splitKeys(bearer), ...splitKeys(query)]);
}

/**
 * 随机打乱后取前 N 个 Key，实现“多 Key 负载均衡 + 失败轮换”。
 * 没有 Key 时返回 [undefined]，表示匿名请求（由上游返回 403）。
 * @param {string[]} keys
 * @param {number} [limit]
 * @returns {(string|undefined)[]}
 */
export function pickAttemptKeys(keys, limit = MAX_KEY_ATTEMPTS) {
  if (!Array.isArray(keys) || keys.length === 0) return [undefined];
  const shuffled = [...keys];
  for (let i = shuffled.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled.slice(0, Math.min(Math.max(limit, 1), shuffled.length));
}

/** 日志里只输出脱敏后的 Key。 */
export function maskKey(key) {
  if (!key) return "(anonymous)";
  if (key.length <= 8) return `${key.slice(0, 2)}***`;
  return `${key.slice(0, 6)}***${key.slice(-4)}`;
}

/**
 * 构造 Gemini 上游 URL：去掉客户端放在 query 里的 `key`，
 * 改由 `x-goog-api-key` 头传递，避免多 Key 时把整串 Key 发给 Google。
 * @param {string} pathname
 * @param {string} [search]
 */
export function upstreamUrl(pathname, search = "") {
  const url = new URL(`${GEMINI_BASE_URL}${pathname}${search}`);
  url.searchParams.delete("key");
  return url.toString();
}

/**
 * 转发给 Gemini 的请求头。只保留必要字段，去掉浏览器 / 客户端带来的认证头。
 * @param {Request} request
 * @param {string|undefined} apiKey
 */
export function upstreamHeaders(request, apiKey) {
  const headers = new Headers();
  headers.set("accept", request.headers.get("accept") || "application/json");
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  // 这些头对 Google 有用（客户端标识、超时），透传不会造成安全问题。
  for (const name of ["x-goog-api-client", "user-agent", "x-server-timeout"]) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  if (apiKey) headers.set("x-goog-api-key", apiKey);
  return headers;
}

/** 判断请求是否可能带 body。 */
export function hasRequestBody(method) {
  const normalized = String(method || "GET").toUpperCase();
  return normalized !== "GET" && normalized !== "HEAD";
}

/**
 * 某个上游状态码是否值得换一个 Key 重试。
 * 400 只在明确是 API Key 失效时重试（Google 对无效 Key 返回 400 INVALID_ARGUMENT）。
 * @param {number} status
 * @param {string} [text]
 */
export function isRetryableStatus(status, text = "") {
  if ([401, 403, 408, 429, 500, 502, 503, 504].includes(status)) return true;
  if (status === 400 && /api[\s_-]?key not valid|api_key_invalid|invalid api key/i.test(text)) {
    return true;
  }
  return false;
}

/**
 * 从 Gemini 错误响应体中提取可读信息。
 * @param {string} text
 * @returns {{message: string, status: string, code: number|null}}
 */
export function parseGeminiError(text) {
  try {
    const body = JSON.parse(text);
    const error = body?.error;
    if (error && typeof error === "object") {
      return {
        message: String(error.message || text || "Gemini API error"),
        status: String(error.status || ""),
        code: typeof error.code === "number" ? error.code : null,
      };
    }
  } catch {
    // 不是 JSON，按纯文本处理。
  }
  return { message: String(text || "Gemini API error"), status: "", code: null };
}

/**
 * 把 Gemini 上游错误状态映射成 OpenAI 风格错误类型。
 * @param {number} status
 * @param {string} [geminiStatus]
 */
export function openAIErrorType(status, geminiStatus = "") {
  const upper = geminiStatus.toUpperCase();
  if (status === 401 || upper === "UNAUTHENTICATED") return "authentication_error";
  if (status === 403 || upper === "PERMISSION_DENIED") return "permission_error";
  if (status === 404 || upper === "NOT_FOUND") return "not_found_error";
  if (status === 429 || upper === "RESOURCE_EXHAUSTED") return "rate_limit_error";
  if (status >= 400 && status < 500) return "invalid_request_error";
  return "api_error";
}

/** 生成短随机 ID（用于 chatcmpl-xxx / call_xxx）。 */
export function randomId(length = 24) {
  const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  let id = "";
  const cryptoObject = globalThis.crypto;
  if (cryptoObject?.getRandomValues) {
    const bytes = new Uint8Array(length);
    cryptoObject.getRandomValues(bytes);
    for (const byte of bytes) id += alphabet[byte % alphabet.length];
    return id;
  }
  for (let i = 0; i < length; i += 1) {
    id += alphabet[Math.floor(Math.random() * alphabet.length)];
  }
  return id;
}
