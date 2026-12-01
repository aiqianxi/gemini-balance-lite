import assert from "node:assert/strict";
import { test } from "node:test";

import { handleRequest } from "../src/handle_request.js";
import { headerValue, json, mockFetch } from "./helpers.js";

test("OPTIONS 预检返回 204 与 CORS 头", async () => {
  const response = await handleRequest(
    new Request("https://proxy.example/v1/chat/completions", { method: "OPTIONS" }),
  );
  assert.equal(response.status, 204);
  assert.equal(response.headers.get("access-control-allow-origin"), "*");
});

test("Gemini 原生请求透传：query 里的 key 改为请求头，保留 alt=sse", async () => {
  const fetchMock = mockFetch((url, init) => {
    assert.equal(
      url,
      "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:streamGenerateContent?alt=sse",
    );
    assert.equal(headerValue(init, "x-goog-api-key"), "native-key");
    return new Response('data: {"candidates":[]}\n\n', {
      status: 200,
      headers: { "content-type": "text/event-stream" },
    });
  });
  try {
    const response = await handleRequest(
      new Request(
        "https://proxy.example/v1beta/models/gemini-3.5-flash:streamGenerateContent?alt=sse&key=native-key",
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: "hi" }] }] }),
        },
      ),
    );
    assert.equal(response.status, 200);
    assert.match(response.headers.get("content-type"), /text\/event-stream/);
    assert.equal(await response.text(), 'data: {"candidates":[]}\n\n');
    assert.equal(fetchMock.calls.length, 1);
  } finally {
    fetchMock.restore();
  }
});

test("Gemini 原生请求遇到 429 会换 Key 重试", async () => {
  const fetchMock = mockFetch((url, init, index) => {
    if (index > 0) return json({ files: [] });
    return json(
      { error: { code: 429, message: "Quota exceeded", status: "RESOURCE_EXHAUSTED" } },
      429,
    );
  });
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1beta/files?pageToken=abc", {
        headers: { authorization: "Bearer bad-key,good-key" },
      }),
    );
    assert.equal(response.status, 200);
    const body = await response.json();
    assert.deepEqual(body, { files: [] });
    assert.equal(fetchMock.calls.length, 2);
    assert.notEqual(
      headerValue(fetchMock.calls[0].init, "x-goog-api-key"),
      headerValue(fetchMock.calls[1].init, "x-goog-api-key"),
    );
  } finally {
    fetchMock.restore();
  }
});

test("Gemini 原生错误原样返回状态码与消息", async () => {
  const fetchMock = mockFetch(() =>
    json(
      {
        error: {
          code: 404,
          message: "models/nope is not found",
          status: "NOT_FOUND",
        },
      },
      404,
    ),
  );
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1beta/models/nope:generateContent", {
        method: "POST",
        headers: { "content-type": "application/json", "x-goog-api-key": "key" },
        body: "{}",
      }),
    );
    assert.equal(response.status, 404);
    const body = await response.json();
    assert.equal(body.error.status, "NOT_FOUND");
    assert.match(body.error.message, /not found/);
  } finally {
    fetchMock.restore();
  }
});

test("POST /verify?format=json 批量校验 Key", async () => {
  const fetchMock = mockFetch((url, init) => {
    if (headerValue(init, "x-goog-api-key") === "good-key") {
      return json({ candidates: [{ content: { parts: [{ text: "Hello" }] } }] });
    }
    return json({ error: { message: "API key not valid", status: "INVALID_ARGUMENT" } }, 400);
  });
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/verify?format=json", {
        method: "POST",
        headers: { "x-goog-api-key": "good-key,bad-key" },
      }),
    );
    assert.equal(response.status, 200);
    const body = await response.json();
    assert.equal(body.results.length, 2);
    assert.deepEqual(
      body.results.map((item) => item.status).sort(),
      ["BAD", "GOOD"],
    );
    assert.ok(body.results.every((item) => !item.key.includes("good-key")));
  } finally {
    fetchMock.restore();
  }
});

test("POST /verify 没有 Key 时返回 400", async () => {
  const response = await handleRequest(
    new Request("https://proxy.example/verify", { method: "POST" }),
  );
  assert.equal(response.status, 400);
});
