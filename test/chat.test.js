import assert from "node:assert/strict";
import { test } from "node:test";

import { handleRequest, VERSION } from "../src/handle_request.js";
import { processCompletion, sanitizeSchema } from "../src/openai.mjs";
import {
  headerValue,
  json,
  mockFetch,
  readSSE,
  sse,
} from "./helpers.js";

const COMPLETION = {
  candidates: [
    {
      index: 0,
      content: {
        role: "model",
        parts: [
          { text: "先想一下", thought: true },
          { text: "你好，我是 Gemini。" },
          {
            functionCall: {
              id: "call_1",
              name: "get_weather",
              args: { city: "上海" },
              thoughtSignature: "SIG-ABC",
            },
          },
        ],
      },
      finishReason: "STOP",
    },
  ],
  usageMetadata: {
    promptTokenCount: 12,
    candidatesTokenCount: 30,
    thoughtsTokenCount: 8,
    cachedContentTokenCount: 4,
    totalTokenCount: 42,
  },
  modelVersion: "gemini-3.5-flash",
};

function chatPayload(overrides = {}) {
  return {
    model: "gemini-3.5-flash",
    stream: false,
    max_completion_tokens: 1024,
    reasoning_effort: "high",
    messages: [{ role: "user", content: "你好" }],
    ...overrides,
  };
}

test("POST /v1/chat/completions 把 developer 角色、工具与 thinking 转换为 Gemini 请求", async () => {
  const fetchMock = mockFetch((url) => {
    assert.match(url, /models\/gemini-3\.5-flash:generateContent$/);
    return json(COMPLETION);
  });
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: "Bearer gemini-key",
        },
        body: JSON.stringify(
          chatPayload({
            messages: [
              { role: "developer", content: [{ type: "text", text: "你是助手" }] },
              { role: "user", content: "调用工具" },
            ],
            tools: [
              {
                type: "function",
                strict: true,
                function: {
                  name: "get_weather",
                  description: "查询天气",
                  parameters: {
                    type: "object",
                    properties: { city: { type: "string" } },
                    required: ["city"],
                    additionalProperties: false,
                  },
                },
              },
            ],
            tool_choice: "auto",
          }),
        ),
      }),
    );

    assert.equal(response.status, 200);
    const body = await response.json();
    assert.equal(body.object, "chat.completion");
    assert.equal(body.model, "gemini-3.5-flash");
    assert.equal(body.choices[0].message.content, "你好，我是 Gemini。");
    assert.equal(body.choices[0].message.reasoning_content, "先想一下");
    assert.equal(body.choices[0].finish_reason, "tool_calls");
    const toolCall = body.choices[0].message.tool_calls[0];
    assert.equal(toolCall.id, "call_1");
    assert.equal(toolCall.function.name, "get_weather");
    assert.deepEqual(JSON.parse(toolCall.function.arguments), { city: "上海" });
    assert.equal(toolCall.extra_content.google.thought_signature, "SIG-ABC");
    assert.equal(body.usage.total_tokens, 42);
    assert.equal(body.usage.completion_tokens, 38);
    assert.equal(body.usage.completion_tokens_details.reasoning_tokens, 8);
    assert.equal(body.usage.prompt_tokens_details.cached_tokens, 4);

    const sent = JSON.parse(fetchMock.calls[0].init.body);
    assert.equal(sent.systemInstruction.parts[0].text, "你是助手");
    assert.equal(sent.contents.at(-1).role, "user");
    assert.equal(sent.generationConfig.maxOutputTokens, 1024);
    assert.deepEqual(sent.generationConfig.thinkingConfig, {
      includeThoughts: true,
      thinkingLevel: "HIGH",
    });
    assert.equal(sent.toolConfig.functionCallingConfig.mode, "AUTO");
    const declaration = sent.tools[0].functionDeclarations[0];
    assert.equal(declaration.name, "get_weather");
    assert.equal(declaration.parameters.additionalProperties, undefined);
    assert.equal(declaration.parameters.type, "object");
    assert.deepEqual(declaration.parameters.required, ["city"]);
  } finally {
    fetchMock.restore();
  }
});

test("assistant 的 reasoning_content / null content 与工具结果都能回放", async () => {
  const fetchMock = mockFetch(() =>
    json({
      candidates: [
        { index: 0, content: { parts: [{ text: "好的" }] }, finishReason: "STOP" },
      ],
    }),
  );
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", "x-goog-api-key": "key-a" },
        body: JSON.stringify({
          model: "gemini-3.5-flash",
          messages: [
            { role: "system", content: "系统提示" },
            { role: "user", content: "北京天气？" },
            {
              role: "assistant",
              content: null,
              reasoning_content: "需要调用天气工具",
              tool_calls: [
                {
                  id: "call_abc",
                  type: "function",
                  function: {
                    name: "get_weather",
                    arguments: '{"city":"北京"}',
                  },
                  extra_content: { google: { thought_signature: "SIG-REPLAY" } },
                },
              ],
            },
            { role: "tool", tool_call_id: "call_abc", content: '{"temp":20}' },
            { role: "user", content: "谢谢" },
          ],
        }),
      }),
    );
    assert.equal(response.status, 200);

    const sent = JSON.parse(fetchMock.calls[0].init.body);
    const assistant = sent.contents.find((item) => item.role === "model");
    assert.ok(assistant);
    assert.deepEqual(assistant.parts[0].functionCall, {
      id: "call_abc",
      name: "get_weather",
      args: { city: "北京" },
    });
    assert.equal(assistant.parts[0].thoughtSignature, "SIG-REPLAY");
    assert.equal(
      assistant.parts.some((part) => part.text === "需要调用天气工具"),
      false,
      "reasoning_content 不应作为普通文本回放",
    );

    const toolBlock = sent.contents.find((item) =>
      item.parts?.some((part) => part.functionResponse),
    );
    assert.ok(toolBlock);
    assert.equal(toolBlock.role, "user");
    assert.deepEqual(toolBlock.parts[0].functionResponse, {
      id: "call_abc",
      name: "get_weather",
      response: { temp: 20 },
    });
  } finally {
    fetchMock.restore();
  }
});

test("流式响应输出 reasoning_content / tool_calls / finish_reason / usage", async () => {
  const events = [
    {
      candidates: [
        {
          index: 0,
          content: { role: "model", parts: [{ text: "思考内容", thought: true }] },
        },
      ],
    },
    {
      candidates: [
        { index: 0, content: { parts: [{ text: "你好" }] } },
      ],
    },
    {
      candidates: [
        {
          index: 0,
          content: {
            parts: [
              {
                functionCall: {
                  id: "call_1",
                  name: "get_weather",
                  args: { city: "上海" },
                  thoughtSignature: "SIG-STREAM",
                },
              },
            ],
          },
          finishReason: "STOP",
        },
      ],
      usageMetadata: {
        promptTokenCount: 10,
        candidatesTokenCount: 5,
        thoughtsTokenCount: 2,
        totalTokenCount: 15,
      },
    },
  ];
  const fetchMock = mockFetch(() => sse(events, { chunkSize: 17 }));
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer key" },
        body: JSON.stringify(chatPayload({ stream: true, stream_options: { include_usage: true } })),
      }),
    );
    assert.equal(response.status, 200);
    assert.match(response.headers.get("content-type"), /text\/event-stream/);
    const messages = readSSE(await response.text());
    assert.ok(messages.at(-1).done);

    const chunks = messages.filter((message) => message.choices?.length > 0);
    assert.equal(chunks[0].choices[0].delta.role, "assistant");
    assert.ok(
      chunks.some((message) => message.choices[0].delta.reasoning_content === "思考内容"),
    );
    assert.ok(chunks.some((message) => message.choices[0].delta.content === "你好"));
    const toolChunk = chunks.find((message) => message.choices[0].delta.tool_calls);
    assert.ok(toolChunk);
    const toolCall = toolChunk.choices[0].delta.tool_calls[0];
    assert.equal(toolCall.id, "call_1");
    assert.equal(toolCall.extra_content.google.thought_signature, "SIG-STREAM");
    const finishChunk = chunks.find((message) => message.choices[0].finish_reason);
    assert.equal(finishChunk.choices[0].finish_reason, "tool_calls");

    const usageChunk = messages.find((message) => message.usage);
    assert.ok(usageChunk);
    assert.deepEqual(usageChunk.choices, []);
    assert.equal(usageChunk.usage.total_tokens, 15);

    const sent = JSON.parse(fetchMock.calls[0].init.body);
    assert.equal(sent.generationConfig.thinkingConfig.thinkingLevel, "HIGH");
    assert.match(fetchMock.calls[0].url, /alt=sse$/);
  } finally {
    fetchMock.restore();
  }
});

test("非法 Key 时换下一个 Key 重试", async () => {
  const fetchMock = mockFetch((url, init, index) => {
    if (index > 0) {
      return json({ candidates: [{ index: 0, content: { parts: [{ text: "ok" }] }, finishReason: "STOP" }] });
    }
    return json(
      { error: { message: "API key not valid. Please pass a valid API key.", status: "INVALID_ARGUMENT", code: 400 } },
      400,
    );
  });
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: "Bearer bad-key,good-key",
        },
        body: JSON.stringify(chatPayload()),
      }),
    );
    assert.equal(response.status, 200);
    const body = await response.json();
    assert.equal(body.choices[0].message.content, "ok");
    assert.equal(fetchMock.calls.length, 2);
    assert.notEqual(
      headerValue(fetchMock.calls[0].init, "x-goog-api-key"),
      headerValue(fetchMock.calls[1].init, "x-goog-api-key"),
    );
  } finally {
    fetchMock.restore();
  }
});

test("上游错误被归一化为 OpenAI 错误形状", async () => {
  const fetchMock = mockFetch(() =>
    json(
      {
        error: {
          message: "API key not valid. Please pass a valid API key.",
          status: "INVALID_ARGUMENT",
          code: 400,
        },
      },
      400,
    ),
  );
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer only-bad" },
        body: JSON.stringify(chatPayload()),
      }),
    );
    assert.equal(response.status, 400);
    const body = await response.json();
    assert.equal(body.error.type, "invalid_request_error");
    assert.match(body.error.message, /API key not valid/);
    assert.equal(body.error.code, "INVALID_ARGUMENT");
  } finally {
    fetchMock.restore();
  }
});

test("processCompletion 支持纯文本响应与 blocked prompt", () => {
  const completion = processCompletion(
    {
      candidates: [
        {
          index: 0,
          content: { parts: [{ text: "plain" }] },
          finishReason: "MAX_TOKENS",
        },
      ],
    },
    "gemini-2.5-flash",
  );
  assert.equal(completion.choices[0].message.content, "plain");
  assert.equal(completion.choices[0].finish_reason, "length");
  assert.equal(completion.usage, undefined);

  const blocked = processCompletion(
    { candidates: [], promptFeedback: { blockReason: "SAFETY" } },
    "gemini-2.5-flash",
  );
  assert.equal(blocked.choices[0].finish_reason, "content_filter");
  assert.equal(blocked.choices[0].message.content, null);
});

test("sanitizeSchema 去掉 Gemini 不支持的 JSON Schema 字段", () => {
  const cleaned = sanitizeSchema({
    $schema: "http://json-schema.org/draft-07/schema#",
    type: "object",
    additionalProperties: false,
    properties: {
      city: { type: ["string", "null"], minLength: 1 },
      count: { const: 3 },
      mode: { enum: ["fast", "slow"] },
      flag: { const: "on" },
      nested: {
        type: "object",
        properties: { flag: { type: "boolean" } },
        required: ["flag"],
        additionalProperties: false,
      },
    },
    required: ["city"],
  });
  assert.equal(cleaned.$schema, undefined);
  assert.equal(cleaned.additionalProperties, undefined);
  assert.equal(cleaned.properties.city.type, "string");
  assert.equal(cleaned.properties.city.nullable, true);
  assert.equal(cleaned.properties.count.enum, undefined);
  assert.deepEqual(cleaned.properties.mode.enum, ["fast", "slow"]);
  assert.deepEqual(cleaned.properties.flag.enum, ["on"]);
  assert.equal(cleaned.properties.nested.properties.flag.type, "boolean");
  assert.deepEqual(cleaned.required, ["city"]);
});

test("健康检查与首页可用", async () => {
  const health = await handleRequest(new Request("https://proxy.example/healthz"));
  assert.equal(health.status, 200);
  const body = await health.json();
  assert.equal(body.status, "ok");
  assert.equal(body.version, VERSION);

  const page = await handleRequest(new Request("https://proxy.example/"));
  assert.equal(page.status, 200);
  assert.match(await page.text(), /Gemini Balance Lite/);
});

test("POST /v1/embeddings 转换模型名与 dimensions", async () => {
  const fetchMock = mockFetch((url) => {
    assert.match(url, /models\/text-embedding-004:batchEmbedContents$/);
    return json({
      embeddings: [{ values: [0.1, 0.2] }, { values: [0.3, 0.4] }],
    });
  });
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/embeddings", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer key" },
        body: JSON.stringify({
          model: "text-embedding-004",
          input: ["第一段", "第二段"],
          dimensions: 256,
        }),
      }),
    );
    assert.equal(response.status, 200);
    const body = await response.json();
    assert.equal(body.object, "list");
    assert.equal(body.data.length, 2);
    assert.deepEqual(body.data[0].embedding, [0.1, 0.2]);
    assert.equal(body.data[1].index, 1);
    const sent = JSON.parse(fetchMock.calls[0].init.body);
    assert.equal(sent.requests[0].model, "models/text-embedding-004");
    assert.equal(sent.requests[0].outputDimensionality, 256);
    assert.equal(sent.requests[0].content.parts[0].text, "第一段");
  } finally {
    fetchMock.restore();
  }
});

test("data URL 图片会转换成 Gemini inlineData", async () => {
  const fetchMock = mockFetch(() =>
    json({ candidates: [{ index: 0, content: { parts: [{ text: "ok" }] }, finishReason: "STOP" }] }),
  );
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer key" },
        body: JSON.stringify(
          chatPayload({
            messages: [
              {
                role: "user",
                content: [
                  { type: "text", text: "看图" },
                  { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw0KGgo=" } },
                ],
              },
            ],
          }),
        ),
      }),
    );
    assert.equal(response.status, 200);
    const sent = JSON.parse(fetchMock.calls[0].init.body);
    const parts = sent.contents[0].parts;
    assert.equal(parts[0].text, "看图");
    assert.deepEqual(parts[1].inlineData, {
      mimeType: "image/png",
      data: "iVBORw0KGgo=",
    });
  } finally {
    fetchMock.restore();
  }
});

test("max_completion_tokens 会按模型上限收敛", async () => {
  const fetchMock = mockFetch(() =>
    json({ candidates: [{ index: 0, content: { parts: [{ text: "ok" }] }, finishReason: "STOP" }] }),
  );
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer key" },
        body: JSON.stringify(
          chatPayload({ model: "gemini-4-argon", max_completion_tokens: 128000, reasoning_effort: undefined }),
        ),
      }),
    );
    assert.equal(response.status, 200);
    const sent = JSON.parse(fetchMock.calls[0].init.body);
    assert.equal(sent.generationConfig.maxOutputTokens, 32768);
  } finally {
    fetchMock.restore();
  }
});

test("Gemini 2.5 的工具调用不带 id，Gemini 3 带 id", async () => {
  const payload = (model) => ({
    model,
    messages: [
      { role: "user", content: "天气" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "call_1", type: "function", function: { name: "get_weather", arguments: "{}" } },
        ],
      },
      { role: "tool", tool_call_id: "call_1", content: '{"temp":20}' },
    ],
  });
  const fetchMock = mockFetch(() =>
    json({ candidates: [{ index: 0, content: { parts: [{ text: "ok" }] }, finishReason: "STOP" }] }),
  );
  try {
    await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer key" },
        body: JSON.stringify(payload("gemini-2.5-flash")),
      }),
    );
    const legacy = JSON.parse(fetchMock.calls[0].init.body);
    const legacyCall = legacy.contents.find((item) => item.role === "model").parts[0].functionCall;
    const legacyResponse = legacy.contents
      .flatMap((item) => item.parts ?? [])
      .find((part) => part.functionResponse).functionResponse;
    assert.equal(legacyCall.id, undefined);
    assert.equal(legacyResponse.id, undefined);

    await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer key" },
        body: JSON.stringify(payload("gemini-3.5-flash")),
      }),
    );
    const modern = JSON.parse(fetchMock.calls[1].init.body);
    const modernCall = modern.contents.find((item) => item.role === "model").parts[0].functionCall;
    const modernResponse = modern.contents
      .flatMap((item) => item.parts ?? [])
      .find((part) => part.functionResponse).functionResponse;
    assert.equal(modernCall.id, "call_1");
    assert.equal(modernResponse.id, "call_1");
  } finally {
    fetchMock.restore();
  }
});

test("未收录的 Gemini 4 模型按 65536 收敛输出上限", async () => {
  const fetchMock = mockFetch(() =>
    json({ candidates: [{ index: 0, content: { parts: [{ text: "ok" }] }, finishReason: "STOP" }] }),
  );
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer key" },
        body: JSON.stringify(
          chatPayload({ model: "gemini-4-neon", max_completion_tokens: 128000, reasoning_effort: "high" }),
        ),
      }),
    );
    assert.equal(response.status, 200);
    const sent = JSON.parse(fetchMock.calls[0].init.body);
    assert.equal(sent.generationConfig.maxOutputTokens, 65536);
    assert.deepEqual(sent.generationConfig.thinkingConfig, {
      includeThoughts: true,
      thinkingLevel: "HIGH",
    });
  } finally {
    fetchMock.restore();
  }
});

test("流式请求先返回 SSE 注释，不等上游首字节", async () => {
  let release;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  const fetchMock = mockFetch(async () => {
    await gate;
    return sse([
      { candidates: [{ index: 0, content: { parts: [{ text: "ok" }] }, finishReason: "STOP" }] },
    ]);
  });
  try {
    const startedAt = Date.now();
    const response = await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer key" },
        body: JSON.stringify(chatPayload({ stream: true })),
      }),
    );
    assert.equal(response.status, 200);
    assert.ok(Date.now() - startedAt < 1000, "handleRequest 不应等待上游");

    const reader = response.body.getReader();
    const first = await reader.read();
    assert.match(new TextDecoder().decode(first.value), /^: gemini-balance-lite connected/);

    release();
    const decoder = new TextDecoder();
    let text = decoder.decode(first.value);
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      text += decoder.decode(value, { stream: true });
    }
    assert.match(text, /"content":"ok"/);
    assert.match(text, /data: \[DONE\]/);
  } finally {
    fetchMock.restore();
  }
});

test("流式上游错误以 SSE error 事件返回", async () => {
  const fetchMock = mockFetch(() =>
    json(
      {
        error: {
          message: "API key not valid. Please pass a valid API key.",
          status: "INVALID_ARGUMENT",
          code: 400,
        },
      },
      400,
    ),
  );
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer bad" },
        body: JSON.stringify(chatPayload({ stream: true })),
      }),
    );
    // 已经以 200 开始流式响应，错误通过 SSE 事件传递。
    assert.equal(response.status, 200);
    const text = await response.text();
    assert.match(text, /"error"/);
    assert.match(text, /API key not valid/);
    assert.match(text, /data: \[DONE\]/);
  } finally {
    fetchMock.restore();
  }
});
