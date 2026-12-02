// 请求路由。
//
// 支持的四类端点：
// 1. 原生 Gemini：/v1beta/**（透传，支持多 Key、流式和失败轮换）
// 2. OpenAI 兼容：/v1/chat/completions、/v1/embeddings 等
// 3. 模型列表：/v1/models（OpenAI 格式）与 /v1beta/models（Gemini 格式）
// 4. 辅助：/、/healthz、/verify

import {
  apiVersionPath,
  extractApiKeys,
  hasRequestBody,
  isRetryableStatus,
  pickAttemptKeys,
  upstreamHeaders,
  upstreamUrl,
} from "./gemini_api.js";
import {
  catalogSize,
  findGeminiModel,
  geminiModels,
  openAIModels,
} from "./model_catalog.js";
import openai from "./openai.mjs";
import {
  errorResponse,
  jsonResponse,
  preflightResponse,
  textResponse,
  withCors,
} from "./response.js";
import { handleVerification } from "./verify_keys.js";

export const VERSION = "2.1.1";

const OPENAI_SUFFIXES = [
  "/chat/completions",
  "/completions",
  "/embeddings",
  "/responses",
];

/**
 * @param {Request} request
 * @returns {Promise<Response>}
 */
export async function handleRequest(request) {
  try {
    return await routeRequest(request);
  } catch (error) {
    console.error("[gemini-balance-lite] 未处理异常:", error);
    return withCors(
      errorResponse(error?.message ?? "Internal error", 500, "api_error"),
    );
  }
}

async function routeRequest(request) {
  const url = new URL(request.url);
  const pathname = normalizePath(url.pathname);

  if (request.method === "OPTIONS") return preflightResponse();

  if (pathname === "/" || pathname === "/index.html") {
    return textResponse(landingPage(), { contentType: "text/html; charset=utf-8" });
  }

  if (pathname === "/healthz" || pathname === "/health") {
    return jsonResponse({
      status: "ok",
      version: VERSION,
      apiVersion: apiVersionPath,
      models: catalogSize(),
      timestamp: new Date().toISOString(),
    });
  }

  if (pathname === "/verify" && request.method === "POST") {
    return withCors(await handleVerification(request));
  }

  const keys = extractApiKeys(request, url);

  // OpenAI 兼容的对话 / 向量 / 响应端点。
  if (OPENAI_SUFFIXES.some((suffix) => pathname.endsWith(suffix))) {
    return withCors(await openai.fetch(request, keys));
  }

  // Gemini 原生模型列表（支持 pageToken 透传）。
  if (pathname === "/v1beta/models" && request.method === "GET") {
    if (url.searchParams.get("pageToken")) {
      return withCors(await proxyGemini(request, keys));
    }
    const listed = await geminiModels(keys);
    return withCors(
      jsonResponse(listed.body, { headers: { "x-model-source": listed.source } }),
    );
  }

  // Gemini 原生模型详情。
  if (
    request.method === "GET" &&
    pathname.startsWith("/v1beta/models/") &&
    !pathname.includes(":")
  ) {
    const id = decodeURIComponent(pathname.slice("/v1beta/models/".length));
    const found = await findGeminiModel(keys, id);
    if (!found) {
      return withCors(
        geminiErrorResponse(`Model not found: ${id}`, 404, "NOT_FOUND"),
      );
    }
    return withCors(
      jsonResponse(found.model, { headers: { "x-model-source": found.source } }),
    );
  }

  // OpenAI 模型列表。
  if (pathname === "/models" || pathname.endsWith("/v1/models") || pathname.endsWith("/openai/models")) {
    const listed = await openAIModels(keys);
    return withCors(
      jsonResponse(listed.body, { headers: { "x-model-source": listed.source } }),
    );
  }

  // OpenAI 模型详情（/v1/models/{id}）。
  if (request.method === "GET" && !pathname.startsWith("/v1beta/models")) {
    const match = /\/models\/([^/:]+)$/.exec(pathname);
    if (match) {
      const id = decodeURIComponent(match[1]);
      const listed = await openAIModels(keys);
      const model = listed.body.data.find((item) => item.id === id);
      if (!model) {
        return withCors(errorResponse(`Model not found: ${id}`, 404, "not_found_error"));
      }
      return withCors(jsonResponse(model));
    }
  }

  // 其余请求全部按 Gemini 原生接口透传。
  return withCors(await proxyGemini(request, keys));
}

function normalizePath(pathname) {
  const normalized = String(pathname || "/").replace(/\/+/g, "/");
  if (normalized.length > 1 && normalized.endsWith("/")) {
    return normalized.slice(0, -1);
  }
  return normalized || "/";
}

/**
 * 透传到 Google，并在 Key 失效 / 限流 / 5xx 时换一个 Key 重试。
 * @param {Request} request
 * @param {string[]} keys
 */
async function proxyGemini(request, keys) {
  const url = new URL(request.url);
  const target = upstreamUrl(normalizePath(url.pathname), url.search);
  const attempts = pickAttemptKeys(keys);
  let lastText = "";
  let lastStatus = 502;
  let lastType = "application/json";

  for (let index = 0; index < attempts.length; index += 1) {
    const attempt = request.clone();
    const init = {
      method: attempt.method,
      headers: upstreamHeaders(attempt, attempts[index]),
      redirect: "follow",
    };
    if (hasRequestBody(attempt.method) && attempt.body) {
      init.body = attempt.body;
      // Node 的 fetch 对流式 body 要求 duplex；Workers / Deno 会忽略这个字段。
      init.duplex = "half";
    }

    let response;
    try {
      response = await fetch(target, init);
    } catch (error) {
      return errorResponse(
        `Failed to reach Gemini: ${error?.message ?? error}`,
        502,
        "api_error",
      );
    }

    if (response.ok) return passthrough(response);

    lastText = await response.text().catch(() => "");
    lastStatus = response.status;
    lastType = response.headers.get("content-type") || "application/json";
    if (index >= attempts.length - 1) break;
    if (!isRetryableStatus(response.status, lastText)) break;
  }

  return new Response(lastText, {
    status: lastStatus,
    headers: { "content-type": lastType },
  });
}

function passthrough(response) {
  const headers = new Headers(response.headers);
  for (const name of [
    "transfer-encoding",
    "connection",
    "keep-alive",
    "content-encoding",
    "content-length",
  ]) {
    headers.delete(name);
  }
  headers.set("Referrer-Policy", "no-referrer");
  return new Response(response.body, { status: response.status, headers });
}

function geminiErrorResponse(message, status, statusText) {
  return jsonResponse(
    { error: { code: status, message, status: statusText } },
    { status },
  );
}

function landingPage() {
  return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Gemini Balance Lite</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
         max-width: 780px; margin: 40px auto; padding: 0 20px; line-height: 1.65; }
  h1 { font-size: 1.6rem; margin-bottom: .2rem; }
  .muted { opacity: .65; }
  code { background: rgba(127,127,127,.16); padding: .1rem .35rem; border-radius: 4px; }
  li { margin: .35rem 0; }
  .ok { color: #2e9e5b; font-weight: 600; }
  pre { background: rgba(127,127,127,.12); padding: 12px 14px; border-radius: 8px; overflow-x: auto; }
</style>
</head>
<body>
  <h1>Gemini Balance Lite <span class="ok">运行中</span></h1>
  <p class="muted">Gemini API 代理 / 多 Key 负载均衡 / OpenAI 兼容 / DeepSeek Harness 兼容</p>
  <h2>端点</h2>
  <ul>
    <li><code>GET /v1beta/models</code> — Gemini 原生模型列表（实时 + 内置兜底）</li>
    <li><code>GET /v1/models</code> — OpenAI 格式模型列表（含上下文窗口信息）</li>
    <li><code>POST /v1beta/models/{model}:generateContent</code> — Gemini 原生调用</li>
    <li><code>POST /v1/chat/completions</code> — OpenAI 兼容调用（支持流式 / 工具 / 推理）</li>
    <li><code>POST /v1/embeddings</code> — OpenAI 兼容向量</li>
    <li><code>POST /verify</code> — 批量校验 API Key</li>
  </ul>
  <h2>DeepSeek Harness 接入</h2>
  <p>设置 → 模型 → 添加模型提供商 → 自定义模型 API：</p>
  <ul>
    <li>协议选 <b>OpenAI Chat Completions</b>，Base URL 填 <code>https://&lt;你的域名&gt;/v1</code></li>
    <li>或协议选 <b>Gemini API</b>，Base URL 填 <code>https://&lt;你的域名&gt;/v1beta</code></li>
    <li>API Key 填 Gemini Key，多个用英文逗号分隔</li>
  </ul>
  <p class="muted">版本 ${VERSION} · 内置模型 ${catalogSize()} 个 ·
  项目地址 <a href="https://github.com/aiqianxi/gemini-balance-lite">github.com/aiqianxi/gemini-balance-lite</a></p>
</body>
</html>`;
}
