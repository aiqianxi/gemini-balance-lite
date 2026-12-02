// Gemini 模型目录。
//
// 两条数据来源：
// 1. 实时列表：带 API Key 时请求 Google `GET /v1beta/models?pageSize=1000`，结果缓存 5 分钟；
// 2. 内置兜底：没有 Key、Key 失效或网络异常时返回内置清单，保证模型选择器始终可用。
//
// 内置清单同时服务 OpenAI 格式（/v1/models）和 Gemini 原生格式（/v1beta/models）。
// 实时列表优先，内置清单只做兜底，因此 Google 新发布的模型无需改代码即可出现。

import { GEMINI_BASE_URL, API_VERSION } from "./gemini_api.js";

const CACHE_TTL_MS = 5 * 60 * 1000;
const CACHE_MAX_ENTRIES = 16;
const GEMINI_PAGE_SIZE = 1000;

/** 内置模型优先级：越靠前越先出现在模型选择器里。 */
const CATALOG = buildCatalog();

function entry(id, displayName, options = {}) {
  return {
    id,
    displayName,
    description: options.description,
    contextWindow: options.contextWindow ?? 1048576,
    maxOutputTokens: options.maxOutputTokens ?? 65536,
    input: options.input ?? ["text", "image"],
    reasoning: options.reasoning ?? true,
    kind: options.kind ?? "chat",
  };
}

function buildCatalog() {
  const chatMethods = ["generateContent", "streamGenerateContent", "countTokens"];
  const entries = [
    entry("gemini-4-argon", "Gemini 4 Argon", {
      maxOutputTokens: 32768,
      description: "Google 新一代旗舰模型。",
    }),
    entry("gemini-3.8-flash", "Gemini 3.8 Flash"),
    entry("gemini-3.7-flash", "Gemini 3.7 Flash"),
    entry("gemini-3.6-flash", "Gemini 3.6 Flash"),
    entry("gemini-3.5-flash", "Gemini 3.5 Flash"),
    entry("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
    entry("gemini-3.1-pro-preview", "Gemini 3.1 Pro Preview"),
    entry("gemini-3.1-pro-preview-customtools", "Gemini 3.1 Pro Preview Custom Tools"),
    entry("gemini-3.1-flash-lite", "Gemini 3.1 Flash Lite"),
    entry("gemini-3.1-flash-lite-preview", "Gemini 3.1 Flash Lite Preview"),
    entry("gemini-3-flash-preview", "Gemini 3 Flash Preview"),
    entry("gemini-3.1-flash-lite-image", "Nano Banana 2 Lite", {
      contextWindow: 65536,
      maxOutputTokens: 4096,
      description: "图像生成 / 编辑模型。",
    }),
    entry("gemini-2.5-pro", "Gemini 2.5 Pro"),
    entry("gemini-2.5-flash", "Gemini 2.5 Flash"),
    entry("gemini-2.5-flash-lite", "Gemini 2.5 Flash-Lite"),
    entry("gemini-2.5-computer-use-preview-10-2025", "Gemini 2.5 Computer Use Preview", {
      contextWindow: 128000,
      maxOutputTokens: 64000,
    }),
    entry("gemini-flash-latest", "Gemini Flash Latest"),
    entry("gemini-flash-lite-latest", "Gemini Flash-Lite Latest"),
    entry("gemma-4-31b-it", "Gemma 4 31B IT", {
      contextWindow: 262144,
      maxOutputTokens: 32768,
    }),
    entry("gemma-4-26b-a4b-it", "Gemma 4 26B A4B IT", {
      contextWindow: 262144,
      maxOutputTokens: 32768,
    }),
    entry("deep-research-preview-04-2026", "Deep Research Preview", {
      contextWindow: 131072,
      maxOutputTokens: 65536,
    }),
    entry("deep-research-max-preview-04-2026", "Deep Research Max Preview", {
      contextWindow: 131072,
      maxOutputTokens: 65536,
    }),
    entry("gemini-embedding-001", "Gemini Embedding 001", {
      kind: "embedding",
      contextWindow: 2048,
      maxOutputTokens: 1,
      input: ["text"],
      reasoning: false,
    }),
    entry("text-embedding-004", "Text Embedding 004", {
      kind: "embedding",
      contextWindow: 2048,
      maxOutputTokens: 1,
      input: ["text"],
      reasoning: false,
    }),
  ];
  return entries.map((item) => ({
    ...item,
    methods:
      item.kind === "embedding"
        ? ["embedContent", "batchEmbedContents"]
        : chatMethods,
  }));
}

const PRIORITY = new Map(CATALOG.map((item, index) => [item.id, index]));
const CATALOG_BY_ID = new Map(CATALOG.map((item) => [item.id, item]));

/** 模型列表缓存：key 为 API Key 的单向哈希，不保存明文。 */
const liveCache = new Map();

function hashKey(key) {
  let hash = 2166136261;
  for (let i = 0; i < key.length; i += 1) {
    hash ^= key.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return `${(hash >>> 0).toString(36)}:${key.length}`;
}

function trimCache() {
  while (liveCache.size > CACHE_MAX_ENTRIES) {
    const oldest = liveCache.keys().next().value;
    liveCache.delete(oldest);
  }
}

/** 测试用：清空实时列表缓存。 */
export function clearModelCache() {
  liveCache.clear();
}

/** 内置清单大小（用于首页 / 健康检查）。 */
export function catalogSize() {
  return CATALOG.length;
}

/** 模型 id（去掉 `models/` 前缀）。 */
export function modelId(model) {
  const raw = String(model?.name ?? model?.id ?? "");
  return raw.replace(/^models\//, "");
}

/** 是否支持对话生成（用于过滤 embedding 模型）。 */
export function supportsGenerateContent(model) {
  const methods = model?.supportedGenerationMethods;
  if (!Array.isArray(methods) || methods.length === 0) return true;
  return methods.includes("generateContent");
}

function inputModalities(id) {
  const item = CATALOG_BY_ID.get(id);
  return item ? item.input : undefined;
}

function priority(id) {
  return PRIORITY.has(id) ? PRIORITY.get(id) : Number.MAX_SAFE_INTEGER;
}

/** 内置清单的 Gemini 原生形状。 */
export function fallbackGeminiModels() {
  return CATALOG.map((item) => ({
    name: `models/${item.id}`,
    baseModelId: item.id,
    version: "001",
    displayName: item.displayName,
    description: item.description ?? `Gemini model: ${item.displayName}`,
    inputTokenLimit: item.contextWindow,
    outputTokenLimit: item.maxOutputTokens,
    supportedGenerationMethods: item.methods,
    temperature: 1,
    topP: 0.95,
    topK: 64,
  }));
}

/**
 * 读取实时模型列表。失败返回 null，由调用方回退到内置清单。
 * @param {string[]} keys
 * @returns {Promise<{models: any[], nextPageToken?: string}|null>}
 */
export async function liveGeminiModels(keys) {
  if (!Array.isArray(keys) || keys.length === 0) return null;
  // 依次尝试前两个 Key，避免单个 Key 失效导致列表整体不可用。
  for (const key of keys.slice(0, 2)) {
    const cacheKey = hashKey(key);
    const cached = liveCache.get(cacheKey);
    if (cached && Date.now() - cached.at < CACHE_TTL_MS) {
      return { models: cached.models, nextPageToken: cached.nextPageToken };
    }
    try {
      const signal =
        typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function"
          ? AbortSignal.timeout(8000)
          : undefined;
      const response = await fetch(
        `${GEMINI_BASE_URL}/${API_VERSION}/models?pageSize=${GEMINI_PAGE_SIZE}`,
        {
          method: "GET",
          headers: {
            accept: "application/json",
            "x-goog-api-key": key,
          },
          ...(signal ? { signal } : {}),
        },
      );
      if (!response.ok) {
        console.warn(`[gemini-balance-lite] 模型列表请求失败: HTTP ${response.status}`);
        continue;
      }
      const data = await response.json();
      const models = Array.isArray(data?.models) ? data.models : null;
      if (!models || models.length === 0) continue;
      const nextPageToken =
        typeof data.nextPageToken === "string" ? data.nextPageToken : undefined;
      liveCache.set(cacheKey, { at: Date.now(), models, nextPageToken });
      trimCache();
      return { models, nextPageToken };
    } catch (error) {
      console.warn(`[gemini-balance-lite] 模型列表请求异常: ${error?.message ?? error}`);
    }
  }
  return null;
}

/**
 * 得到当前可用的模型列表：实时优先，失败回退内置。
 * @param {string[]} keys
 * @returns {Promise<{models: any[], source: "live"|"fallback", nextPageToken?: string}>}
 */
export async function listModels(keys) {
  const live = await liveGeminiModels(keys);
  if (live && live.models.some((model) => supportsGenerateContent(model))) {
    return {
      models: live.models,
      source: "live",
      nextPageToken: live.nextPageToken,
    };
  }
  return { models: fallbackGeminiModels(), source: "fallback" };
}

/**
 * OpenAI `GET /v1/models` 的响应。
 *
 * `data` 数组是标准 OpenAI 形状；每个条目额外携带
 * `display_name` / `context_window` / `max_output_tokens`，
 * DeepSeek Harness 的自定义模型探测会读取这些字段来填充上下文窗口。
 * @param {string[]} keys
 */
export async function openAIModels(keys) {
  const listed = await listModels(keys);
  const data = listed.models
    .filter((model) => supportsGenerateContent(model))
    .slice()
    .sort((a, b) => priority(modelId(a)) - priority(modelId(b)))
    .map((model) => {
      const id = modelId(model);
      const item = {
        id,
        object: "model",
        created: 0,
        owned_by: "google",
        display_name: model.displayName || id,
      };
      if (Number.isFinite(model.inputTokenLimit)) item.context_window = model.inputTokenLimit;
      if (Number.isFinite(model.outputTokenLimit)) {
        item.max_output_tokens = model.outputTokenLimit;
      }
      if (Array.isArray(model.supportedGenerationMethods)) {
        item.supported_generation_methods = model.supportedGenerationMethods;
      }
      const modalities = inputModalities(id);
      if (modalities) item.input_modalities = modalities;
      return item;
    });
  return {
    body: { object: "list", data },
    source: listed.source,
  };
}

/** Gemini 原生 `GET /v1beta/models` 的响应体。 */
export async function geminiModels(keys) {
  const listed = await listModels(keys);
  return {
    body: {
      models: listed.models,
      ...(listed.nextPageToken ? { nextPageToken: listed.nextPageToken } : {}),
    },
    source: listed.source,
  };
}

/**
 * 单个模型详情，找不到返回 null。
 * @param {string[]} keys
 * @param {string} id
 */
export async function findGeminiModel(keys, id) {
  const listed = await listModels(keys);
  const model = listed.models.find((item) => modelId(item) === id);
  return model ? { model, source: listed.source } : null;
}

/**
 * 该模型是否需要/支持 thinking 配置。
 * @param {string} model
 */
export function isReasoningModel(model) {
  const id = String(model || "").toLowerCase();
  if (!id) return false;
  if (id.startsWith("gemma")) return false;
  return (
    /^gemini-(2\.5|3|4)/.test(id) ||
    id.startsWith("gemini-flash") ||
    id.startsWith("gemini-pro") ||
    id.startsWith("deep-research")
  );
}

/**
 * 已知模型的最大输出 token 数。用于兜底客户端把 max_tokens 设成
 * 128000 这类超过模型上限的值（DeepSeek Harness 未拿到目录时的默认值）。
 * @param {string} model
 */
export function outputTokenLimitFor(model) {
  const id = String(model || "").toLowerCase();
  if (CATALOG_BY_ID.has(id)) return CATALOG_BY_ID.get(id).maxOutputTokens;
  if (/computer-use/.test(id)) return 64000;
  if (/flash-lite-image/.test(id)) return 4096;
  // 目录未收录的 Gemini 4 模型（例如 gemini-4-neon）输出上限是 65536，
  // 不能沿用目录里 gemini-4-argon 的 32768。
  if (/^gemini-(2\.5|3|4)/.test(id) || id.startsWith("gemini-flash") || id.startsWith("gemini-pro")) {
    return 65536;
  }
  return undefined;
}
