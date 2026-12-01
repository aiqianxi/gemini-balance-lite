// 统一的响应与 CORS 处理。
// 本项目同时面向浏览器客户端（Cherry Studio、Open WebUI 等）和服务端客户端
// （DeepSeek Harness、Claude Code 等），因此所有响应都带上宽松的 CORS 头。

export const CORS_HEADERS = {
  "access-control-allow-origin": "*",
  "access-control-allow-methods": "GET, POST, PUT, PATCH, DELETE, OPTIONS",
  "access-control-allow-headers":
    "Authorization, Content-Type, Accept, x-goog-api-key, x-api-key, x-goog-api-client, x-request-id",
  "access-control-expose-headers": "x-model-source, x-request-id",
  "access-control-max-age": "86400",
};

/**
 * 给任意 Response 补齐 CORS 头。流式响应只改头，不碰 body。
 * @param {Response} response
 * @returns {Response}
 */
export function withCors(response) {
  if (!response) return response;
  // 204/304 不允许带 body，原样返回即可（预检响应自己已经设置过头）。
  if (response.status === 204 || response.status === 304) return response;
  const headers = new Headers(response.headers);
  for (const [name, value] of Object.entries(CORS_HEADERS)) {
    if (!headers.has(name)) headers.set(name, value);
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

/**
 * JSON 响应。
 * @param {unknown} body
 * @param {{status?: number, headers?: Record<string,string>}} [options]
 */
export function jsonResponse(body, options = {}) {
  const headers = new Headers(options.headers);
  headers.set("content-type", "application/json; charset=utf-8");
  for (const [name, value] of Object.entries(CORS_HEADERS)) headers.set(name, value);
  return new Response(JSON.stringify(body), {
    status: options.status ?? 200,
    headers,
  });
}

/** HTML / 文本响应。 */
export function textResponse(body, options = {}) {
  const headers = new Headers(options.headers);
  headers.set("content-type", options.contentType ?? "text/plain; charset=utf-8");
  for (const [name, value] of Object.entries(CORS_HEADERS)) headers.set(name, value);
  return new Response(body, { status: options.status ?? 200, headers });
}

/** 预检响应。 */
export function preflightResponse() {
  return new Response(null, { status: 204, headers: new Headers(CORS_HEADERS) });
}

/**
 * OpenAI 风格的错误响应。Gemini 上游错误也会被归一化成这个形状，
 * 这样 DeepSeek Harness / Cherry Studio 等客户端能直接展示可读信息。
 * @param {string} message
 * @param {number} [status]
 * @param {string} [type]
 * @param {string|null} [code]
 */
export function errorResponse(message, status = 500, type = "api_error", code = null) {
  return jsonResponse(
    {
      error: {
        message: String(message || "Unknown error"),
        type,
        param: null,
        code,
      },
    },
    { status },
  );
}
