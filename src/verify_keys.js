// API Key 校验端点。
//
// POST /verify
//   x-goog-api-key: key1,key2        （也支持 Authorization: Bearer 与 ?key=）
//   ?format=json                     返回 JSON；默认返回 SSE 流
//   ?model=gemini-2.5-flash          用指定模型校验（可选）
//
// 返回每个 Key 的状态：GOOD / BAD / ERROR，并只展示脱敏后的 Key。

import {
  API_VERSION,
  DEFAULT_MODEL,
  GEMINI_BASE_URL,
  extractApiKeys,
} from "./gemini_api.js";
import { jsonResponse } from "./response.js";

export async function handleVerification(request) {
  const url = new URL(request.url);
  const keys = extractApiKeys(request, url);
  if (keys.length === 0) {
    return jsonResponse(
      { error: "Missing API key. Send x-goog-api-key, Authorization: Bearer, or ?key=." },
      { status: 400 },
    );
  }
  const model = url.searchParams.get("model") || DEFAULT_MODEL;
  const acceptsJson =
    url.searchParams.get("format") === "json" ||
    (request.headers.get("accept") || "").includes("application/json");

  if (acceptsJson) {
    const results = await Promise.all(keys.map((key) => verifyKey(key, model)));
    return jsonResponse({ results });
  }

  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    async start(controller) {
      await Promise.all(
        keys.map(async (key) => {
          const result = await verifyKey(key, model);
          controller.enqueue(encoder.encode(`data: ${JSON.stringify(result)}\n\n`));
        }),
      );
      controller.enqueue(encoder.encode("data: [DONE]\n\n"));
      controller.close();
    },
  });

  return new Response(stream, {
    status: 200,
    headers: {
      "content-type": "text/event-stream; charset=utf-8",
      "cache-control": "no-cache, no-transform",
      connection: "keep-alive",
    },
  });
}

async function verifyKey(key, model) {
  const masked = maskKey(key);
  try {
    const response = await fetch(
      `${GEMINI_BASE_URL}/${API_VERSION}/models/${encodeURIComponent(model)}:generateContent`,
      {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-goog-api-key": key,
        },
        body: JSON.stringify({
          contents: [{ role: "user", parts: [{ text: "Hello" }] }],
        }),
      },
    );
    if (response.ok) {
      await response.text();
      return { key: masked, status: "GOOD" };
    }
    const data = await response.json().catch(() => null);
    return {
      key: masked,
      status: "BAD",
      error: data?.error?.message || `HTTP ${response.status}`,
    };
  } catch (error) {
    return {
      key: masked,
      status: "ERROR",
      error: error?.message ?? String(error),
    };
  }
}

function maskKey(key) {
  if (key.length <= 12) return `${key.slice(0, 2)}***`;
  return `${key.slice(0, 7)}......${key.slice(-7)}`;
}
