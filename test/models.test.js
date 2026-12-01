import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";

import { handleRequest } from "../src/handle_request.js";
import { clearModelCache } from "../src/model_catalog.js";
import { headerValue, json, mockFetch } from "./helpers.js";

const LIVE_MODELS = {
  models: [
    {
      name: "models/gemini-3.5-flash",
      displayName: "Gemini 3.5 Flash",
      description: "Fast model",
      inputTokenLimit: 1048576,
      outputTokenLimit: 65536,
      supportedGenerationMethods: ["generateContent", "countTokens"],
    },
    {
      name: "models/gemini-3.1-pro-preview",
      displayName: "Gemini 3.1 Pro Preview",
      inputTokenLimit: 1048576,
      outputTokenLimit: 65536,
      supportedGenerationMethods: ["generateContent"],
    },
    {
      name: "models/gemini-embedding-001",
      displayName: "Gemini Embedding 001",
      inputTokenLimit: 2048,
      outputTokenLimit: 1,
      supportedGenerationMethods: ["embedContent", "batchEmbedContents"],
    },
  ],
};

beforeEach(() => {
  clearModelCache();
});

test("GET /v1/models 用实时列表并过滤 embedding 模型", async () => {
  const fetchMock = mockFetch((url) => {
    assert.match(url, /\/v1beta\/models\?pageSize=1000/);
    return json(LIVE_MODELS);
  });
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/models", {
        headers: { authorization: "Bearer live-key-a" },
      }),
    );
    assert.equal(response.status, 200);
    assert.equal(response.headers.get("x-model-source"), "live");
    const body = await response.json();
    assert.equal(body.object, "list");
    assert.deepEqual(
      body.data.map((model) => model.id),
      ["gemini-3.5-flash", "gemini-3.1-pro-preview"],
    );
    const flash = body.data[0];
    assert.equal(flash.display_name, "Gemini 3.5 Flash");
    assert.equal(flash.context_window, 1048576);
    assert.equal(flash.max_output_tokens, 65536);
    assert.equal(flash.owned_by, "google");
    assert.equal(headerValue(fetchMock.calls[0].init, "x-goog-api-key"), "live-key-a");
  } finally {
    fetchMock.restore();
  }
});

test("GET /v1/models 没 Key 时回退内置清单", async () => {
  const fetchMock = mockFetch(() => {
    throw new Error("不应该请求上游");
  });
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/models"),
    );
    assert.equal(response.status, 200);
    assert.equal(response.headers.get("x-model-source"), "fallback");
    const body = await response.json();
    assert.ok(body.data.length >= 5);
    const ids = body.data.map((model) => model.id);
    assert.ok(ids.includes("gemini-3.5-flash"));
    assert.ok(ids.includes("gemini-2.5-pro"));
    assert.ok(!ids.includes("gemini-embedding-001"));
    assert.equal(fetchMock.calls.length, 0);
  } finally {
    fetchMock.restore();
  }
});

test("GET /v1beta/models 返回 Gemini 原生形状（内置兜底）", async () => {
  const fetchMock = mockFetch(() => {
    throw new Error("不应该请求上游");
  });
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1beta/models"),
    );
    assert.equal(response.status, 200);
    const body = await response.json();
    assert.ok(Array.isArray(body.models));
    const flash = body.models.find((model) => model.name === "models/gemini-3.5-flash");
    assert.ok(flash);
    assert.equal(flash.inputTokenLimit, 1048576);
    assert.ok(flash.supportedGenerationMethods.includes("generateContent"));
  } finally {
    fetchMock.restore();
  }
});

test("GET /v1beta/models 带 Key 时返回实时列表", async () => {
  const fetchMock = mockFetch(() => json(LIVE_MODELS));
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1beta/models", {
        headers: { "x-goog-api-key": "native-key" },
      }),
    );
    assert.equal(response.headers.get("x-model-source"), "live");
    const body = await response.json();
    assert.equal(body.models.length, 3);
    assert.equal(body.models[0].name, "models/gemini-3.5-flash");
  } finally {
    fetchMock.restore();
  }
});

test("GET /v1beta/models/{id} 返回单个模型", async () => {
  const fetchMock = mockFetch(() => json(LIVE_MODELS));
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1beta/models/gemini-3.1-pro-preview", {
        headers: { "x-goog-api-key": "native-key" },
      }),
    );
    assert.equal(response.status, 200);
    const body = await response.json();
    assert.equal(body.name, "models/gemini-3.1-pro-preview");
  } finally {
    fetchMock.restore();
  }
});

test("GET /v1/models/{id} 返回 OpenAI 模型对象", async () => {
  const fetchMock = mockFetch(() => json(LIVE_MODELS));
  try {
    const response = await handleRequest(
      new Request("https://proxy.example/v1/models/gemini-3.5-flash", {
        headers: { authorization: "Bearer native-key" },
      }),
    );
    assert.equal(response.status, 200);
    const body = await response.json();
    assert.equal(body.id, "gemini-3.5-flash");
    assert.equal(body.object, "model");
  } finally {
    fetchMock.restore();
  }
});
