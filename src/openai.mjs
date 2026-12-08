// OpenAI Chat Completions -> Gemini API 适配器。
//
// 目标：让 DeepSeek Harness、Cherry Studio、Open WebUI 等 OpenAI 兼容客户端
// 可以直接把本代理当作模型端点使用。重点处理：
// - `developer` / `system` 角色（DeepSeek Harness 的推理模型会发 developer）
// - 流式 SSE、usage、finish_reason
// - 工具调用（含 Gemini 3 的 thoughtSignature 回放）
// - thinking（reasoning_content / reasoning_effort / thinking）
// - JSON Schema 兼容处理（去掉 Gemini 不认识的字段）
//
// 协议细节参考 OpenAI Chat Completions 与 Google Gemini generateContent。

import {
  API_VERSION,
  DEFAULT_MODEL,
  GEMINI_BASE_URL,
  isRetryableStatus,
  openAIErrorType,
  parseGeminiError,
  pickAttemptKeys,
  randomId,
} from "./gemini_api.js";
import { isReasoningModel, outputTokenLimitFor } from "./model_catalog.js";
import { errorResponse, jsonResponse } from "./response.js";

const SAFETY_CATEGORIES = [
  "HARM_CATEGORY_HATE_SPEECH",
  "HARM_CATEGORY_SEXUALLY_EXPLICIT",
  "HARM_CATEGORY_DANGEROUS_CONTENT",
  "HARM_CATEGORY_HARASSMENT",
  "HARM_CATEGORY_CIVIC_INTEGRITY",
];

const DEFAULT_SAFETY_SETTINGS = SAFETY_CATEGORIES.map((category) => ({
  category,
  threshold: "BLOCK_NONE",
}));

/** 2.5 系列 thinkingBudget 的可用档位（Pro 最小 128、Flash 最大 24576）。 */
const THINKING_BUDGETS = {
  minimal: 512,
  low: 1024,
  medium: 8192,
  high: 24576,
  max: 24576,
};

const EMBEDDING_DEFAULT_MODEL = "gemini-embedding-001";
const EMBEDDING_BATCH_SIZE = 100;

class HttpError extends Error {
  constructor(message, status = 500, type = "api_error", code = null) {
    super(message);
    this.name = "HttpError";
    this.status = status;
    this.type = type;
    this.code = code;
  }
}

export default {
  /**
   * @param {Request} request
   * @param {string[]} keys
   */
  async fetch(request, keys = []) {
    try {
      const { pathname } = new URL(request.url);
      if (pathname.endsWith("/chat/completions")) {
        if (request.method !== "POST") {
          throw new HttpError("The specified HTTP method is not allowed", 405);
        }
        const payload = await parseJsonBody(request);
        return await handleCompletions(payload, keys);
      }
      if (pathname.endsWith("/embeddings")) {
        if (request.method !== "POST") {
          throw new HttpError("The specified HTTP method is not allowed", 405);
        }
        const payload = await parseJsonBody(request);
        return await handleEmbeddings(payload, keys);
      }
      if (pathname.endsWith("/completions")) {
        throw new HttpError(
          "Only /v1/chat/completions is supported; use the Chat Completions API.",
          501,
          "not_implemented_error",
        );
      }
      if (pathname.endsWith("/responses")) {
        throw new HttpError(
          "The OpenAI Responses API is not supported. In DeepSeek Harness choose the OpenAI Chat Completions protocol.",
          501,
          "not_implemented_error",
        );
      }
      throw new HttpError("404 Not Found", 404, "not_found_error");
    } catch (error) {
      if (error instanceof HttpError) {
        return errorResponse(error.message, error.status, error.type, error.code);
      }
      console.error("[gemini-balance-lite] OpenAI 适配器异常:", error);
      return errorResponse(error?.message ?? "Internal error", 500, "api_error");
    }
  },
};

async function parseJsonBody(request) {
  try {
    return await request.json();
  } catch {
    throw new HttpError("Invalid JSON body", 400, "invalid_request_error");
  }
}

/**
 * 解析客户端传来的模型名。
 * - 未知模型（gpt-*、claude-* 等）回退到默认 Gemini 模型，兼容旧配置；
 * - `models/` 前缀、`provider/model` 前缀会被去掉；
 * - `:search` / `-search-preview` 会打开 Google Search 工具。
 * @param {unknown} raw
 * @returns {{model: string, wantsSearch: boolean}}
 */
export function resolveModel(raw) {
  let model = typeof raw === "string" ? raw.trim() : "";
  let wantsSearch = false;
  if (!model) return { model: DEFAULT_MODEL, wantsSearch };
  model = model.replace(/^models\//, "");
  if (model.includes("/")) {
    const tail = model.split("/").filter(Boolean).pop();
    if (tail) model = tail;
  }
  if (model.endsWith(":search")) {
    model = model.slice(0, -7);
    wantsSearch = true;
  }
  if (model.endsWith("-search-preview")) wantsSearch = true;
  if (/^(gemini|gemma|learnlm|deep-research|imagen|text-embedding|gemini-embedding)/i.test(model)) {
    return { model, wantsSearch };
  }
  return { model: DEFAULT_MODEL, wantsSearch };
}

async function handleCompletions(payload, keys) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new HttpError("Request body must be a JSON object", 400, "invalid_request_error");
  }
  const { model, wantsSearch } = resolveModel(payload.model);
  const body = await transformRequest(payload, { model, wantsSearch });
  const method = payload.stream ? "streamGenerateContent" : "generateContent";
  const url = `${GEMINI_BASE_URL}/${API_VERSION}/models/${encodeURIComponent(model)}:${method}${
    payload.stream ? "?alt=sse" : ""
  }`;
  if (payload.stream) {
    // 不要在返回 Response 之前 await 上游：Vercel Edge 要求 25 秒内开始响应，
    // 而 Gemini 在长上下文/长思考时首字节可能超过这个时间。
    return streamCompletions(
      () => postGemini(url, body, keys),
      model,
      Boolean(payload.stream_options?.include_usage),
    );
  }
  const upstream = await postGemini(url, body, keys);
  if (!upstream.ok) throw await upstreamToHttpError(upstream);
  return jsonResponse(await jsonCompletion(upstream, model));
}

/**
 * 带 Key 轮换的 POST。只有失败且值得重试时才换下一个 Key。
 * @param {string} url
 * @param {unknown} body
 * @param {string[]} keys
 */
async function postGemini(url, body, keys) {
  const attempts = pickAttemptKeys(keys);
  let last = null;
  for (let index = 0; index < attempts.length; index += 1) {
    const apiKey = attempts[index];
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        accept: "application/json",
        ...(apiKey ? { "x-goog-api-key": apiKey } : {}),
      },
      body: JSON.stringify(body),
    });
    if (response.ok) return response;
    const text = await response.text();
    last = { status: response.status, text, headers: response.headers };
    if (index >= attempts.length - 1) break;
    if (!isRetryableStatus(response.status, text)) break;
  }
  return new Response(last.text, { status: last.status, headers: last.headers });
}

async function upstreamToHttpError(upstream) {
  const text = await upstream.text().catch(() => "");
  const parsed = parseGeminiError(text);
  return new HttpError(
    parsed.message,
    upstream.status,
    openAIErrorType(upstream.status, parsed.status),
    parsed.status || null,
  );
}

async function jsonCompletion(upstream, model) {
  const text = await upstream.text();
  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new HttpError("Gemini returned a non-JSON completion body", 502);
  }
  if (!Array.isArray(data?.candidates) && data?.error) {
    const parsed = parseGeminiError(text);
    throw new HttpError(parsed.message, 502, "api_error", parsed.status || null);
  }
  return processCompletion(data, model);
}

/**
 * Gemini generateContent 响应 -> OpenAI chat.completion。
 * @param {any} data
 * @param {string} model
 */
export function processCompletion(data, model) {
  const id = `chatcmpl-${randomId()}`;
  const choices = (Array.isArray(data?.candidates) ? data.candidates : []).map(
    (candidate, position) => {
      let text = "";
      let reasoning = "";
      let signature = "";
      const message = { role: "assistant", content: null };
      const toolCalls = [];
      const parts = Array.isArray(candidate?.content?.parts) ? candidate.content.parts : [];
      for (const part of parts) {
        if (
          typeof part?.thoughtSignature === "string" &&
          part.thoughtSignature &&
          !signature
        ) {
          signature = part.thoughtSignature;
        }
        if (part?.functionCall) {
          const functionCall = part.functionCall;
          const call = {
            id:
              geminiFunctionCallId(functionCall.id) ||
              `call_${randomId(20)}`,
            type: "function",
            function: {
              name: String(functionCall.name ?? "tool"),
              arguments: JSON.stringify(functionCall.args ?? {}),
            },
          };
          if (
            typeof functionCall.thoughtSignature === "string" &&
            functionCall.thoughtSignature
          ) {
            call.extra_content = {
              google: { thought_signature: functionCall.thoughtSignature },
            };
          }
          toolCalls.push(call);
        } else if (part?.thought) {
          reasoning += String(part.text ?? "");
        } else if (typeof part?.text === "string") {
          text += part.text;
        }
      }
      // Gemini 3 可能只在整个响应的第一个 part 上带 thoughtSignature；
      // 回放时必须把它挂到第一个 tool_call 上，否则下一轮会 400。
      if (toolCalls.length > 0 && !toolCalls[0].extra_content && signature) {
        toolCalls[0].extra_content = { google: { thought_signature: signature } };
      }
      if (text) message.content = text;
      if (reasoning) message.reasoning_content = reasoning;
      if (toolCalls.length > 0) message.tool_calls = toolCalls;
      return {
        index: Number.isInteger(candidate?.index) ? candidate.index : position,
        message,
        logprobs: null,
        finish_reason: toolCalls.length > 0 ? "tool_calls" : mapFinishReason(candidate?.finishReason),
      };
    },
  );

  if (choices.length === 0 && data?.promptFeedback?.blockReason) {
    choices.push({
      index: 0,
      message: { role: "assistant", content: null },
      logprobs: null,
      finish_reason: "content_filter",
    });
  }

  const response = {
    id,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model:
      typeof data?.modelVersion === "string" && data.modelVersion
        ? data.modelVersion
        : model,
    choices,
  };
  if (data?.usageMetadata) response.usage = mapUsage(data.usageMetadata);
  return response;
}

function mapUsage(metadata) {
  const prompt = Number(metadata?.promptTokenCount ?? 0);
  const thoughts = Number(metadata?.thoughtsTokenCount ?? 0);
  // OpenAI 的 completion_tokens 包含推理 token，而 Gemini 的
  // candidatesTokenCount 不含 thoughtsTokenCount，这里对齐语义。
  const completion = Number(metadata?.candidatesTokenCount ?? 0) + thoughts;
  const usage = {
    prompt_tokens: prompt,
    completion_tokens: completion,
    total_tokens: Number(metadata?.totalTokenCount ?? prompt + completion),
  };
  const cached = Number(metadata?.cachedContentTokenCount ?? 0);
  if (cached > 0) usage.prompt_tokens_details = { cached_tokens: cached };
  if (thoughts > 0) usage.completion_tokens_details = { reasoning_tokens: thoughts };
  return usage;
}

function mapFinishReason(reason) {
  switch (reason) {
    case "STOP":
      return "stop";
    case "MAX_TOKENS":
      return "length";
    case "SAFETY":
    case "RECITATION":
    case "BLOCKLIST":
    case "PROHIBITED_CONTENT":
    case "SPII":
    case "IMAGE_SAFETY":
      return "content_filter";
    default:
      // Gemini 的 OTHER / MALFORMED_FUNCTION_CALL / 未指定都归为 stop，
      // 避免 DeepSeek Harness 把未知 finish_reason 当成错误。
      return "stop";
  }
}

function streamCompletions(startUpstream, model, includeUsage) {
  const id = `chatcmpl-${randomId()}`;
  const created = Math.floor(Date.now() / 1000);
  const encoder = new TextEncoder();

  const body = new ReadableStream({
    async start(controller) {
      const send = (payload) => {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(payload)}\n\n`));
      };
      const sendComment = (text) => {
        controller.enqueue(encoder.encode(text));
      };

      // 先写一个 SSE 注释，立刻满足 Vercel Edge 的“25 秒内开始响应”要求。
      // 注释不是 data 事件，OpenAI 兼容客户端会忽略它。
      sendComment(": gemini-balance-lite connected\n\n");
      const keepAlive =
        typeof setInterval === "function"
          ? setInterval(() => {
              try {
                sendComment(": keep-alive\n\n");
              } catch {
                // 客户端已断开；等待主循环清理。
              }
            }, 10000)
          : null;

      let upstream;
      try {
        upstream = await startUpstream();
      } catch (error) {
        if (keepAlive) clearInterval(keepAlive);
        console.error("[gemini-balance-lite] 上游请求失败:", error);
        send({
          error: {
            message: error?.message ?? "Failed to reach Gemini",
            type: "api_error",
            code: null,
          },
        });
        try {
          controller.enqueue(encoder.encode("data: [DONE]\n\n"));
          controller.close();
        } catch {
          // controller 可能已关闭。
        }
        return;
      }
      if (keepAlive) clearInterval(keepAlive);

      if (!upstream.ok) {
        const failure = await upstreamToHttpError(upstream);
        send({
          error: {
            message: failure.message,
            type: failure.type,
            code: failure.code,
          },
        });
        try {
          controller.enqueue(encoder.encode("data: [DONE]\n\n"));
          controller.close();
        } catch {
          // controller 可能已关闭。
        }
        return;
      }

      const state = {
        model,
        usage: null,
        roleSent: new Set(),
        finished: new Set(),
        sawTool: new Set(),
        toolCount: new Map(),
        signature: new Map(),
        failed: false,
      };

      try {
        for await (const event of sseEvents(upstream.body)) {
          if (event?.error) {
            state.failed = true;
            const parsed = parseGeminiError(JSON.stringify(event));
            send({
              error: {
                message: parsed.message,
                type: openAIErrorType(Number(event.error?.code ?? 500), parsed.status),
                code: parsed.status || null,
              },
            });
            break;
          }
          if (typeof event?.modelVersion === "string" && event.modelVersion) {
            state.model = event.modelVersion;
          }
          if (event?.usageMetadata) state.usage = event.usageMetadata;

          const candidates = Array.isArray(event?.candidates) ? event.candidates : [];
          if (candidates.length === 0) {
            if (event?.promptFeedback?.blockReason && state.roleSent.size === 0) {
              state.roleSent.add(0);
              send(chunk(id, created, state.model, 0, {}, "content_filter"));
              state.finished.add(0);
            }
            continue;
          }

          for (const candidate of candidates) {
            const index = Number.isInteger(candidate?.index) ? candidate.index : 0;
            if (!state.roleSent.has(index)) {
              state.roleSent.add(index);
              send(
                chunk(id, created, state.model, index, {
                  role: "assistant",
                  content: "",
                }),
              );
            }

            const parts = Array.isArray(candidate?.content?.parts)
              ? candidate.content.parts
              : [];
            let reasoning = "";
            let content = "";
            const toolCalls = [];
            for (const part of parts) {
              if (
                typeof part?.thoughtSignature === "string" &&
                part.thoughtSignature &&
                !state.signature.has(index)
              ) {
                state.signature.set(index, part.thoughtSignature);
              }
              if (part?.functionCall) {
                toolCalls.push(part);
                state.sawTool.add(index);
              } else if (part?.thought) {
                reasoning += String(part.text ?? "");
              } else if (typeof part?.text === "string") {
                content += part.text;
              }
            }

            if (reasoning) {
              send(
                chunk(id, created, state.model, index, {
                  reasoning_content: reasoning,
                }),
              );
            }
            if (content) {
              send(chunk(id, created, state.model, index, { content }));
            }
            if (toolCalls.length > 0) {
              let toolIndex = state.toolCount.get(index) ?? 0;
              for (const part of toolCalls) {
                const functionCall = part.functionCall;
                const toolCall = {
                  index: toolIndex,
                  id:
                    geminiFunctionCallId(functionCall.id) ||
                    `call_${randomId(20)}`,
                  type: "function",
                  function: {
                    name: String(functionCall.name ?? "tool"),
                    arguments: JSON.stringify(functionCall.args ?? {}),
                  },
                };
                const signature =
                  functionCall.thoughtSignature ||
                  (toolIndex === 0 ? state.signature.get(index) : undefined);
                if (typeof signature === "string" && signature) {
                  toolCall.extra_content = {
                    google: { thought_signature: signature },
                  };
                }
                send(
                  chunk(id, created, state.model, index, {
                    tool_calls: [toolCall],
                  }),
                );
                toolIndex += 1;
              }
              state.toolCount.set(index, toolIndex);
            }

            if (candidate.finishReason && !state.finished.has(index)) {
              send(
                chunk(
                  id,
                  created,
                  state.model,
                  index,
                  {},
                  state.sawTool.has(index)
                    ? "tool_calls"
                    : mapFinishReason(candidate.finishReason),
                ),
              );
              state.finished.add(index);
            }
          }
        }

        // 某些上游不发 finishReason，这里补一个，DeepSeek Harness 需要它来结束回合。
        for (const index of state.failed ? [] : state.roleSent) {
          if (state.finished.has(index)) continue;
          send(
            chunk(
              id,
              created,
              state.model,
              index,
              {},
              state.sawTool.has(index) ? "tool_calls" : "stop",
            ),
          );
          state.finished.add(index);
        }

        if (!state.failed && includeUsage && state.usage) {
          send({
            id,
            object: "chat.completion.chunk",
            created,
            model: state.model,
            choices: [],
            usage: mapUsage(state.usage),
          });
        }
        controller.enqueue(encoder.encode("data: [DONE]\n\n"));
      } catch (error) {
        console.error("[gemini-balance-lite] 流式转换异常:", error);
        try {
          send({
            error: {
              message: error?.message ?? "Stream error",
              type: "api_error",
              code: null,
            },
          });
          controller.enqueue(encoder.encode("data: [DONE]\n\n"));
        } catch {
          // controller 可能已经关闭。
        }
      } finally {
        try {
          controller.close();
        } catch {
          // 忽略重复 close。
        }
      }
    },
  });

  return new Response(body, {
    status: 200,
    headers: {
      "content-type": "text/event-stream; charset=utf-8",
      "cache-control": "no-cache, no-transform",
      connection: "keep-alive",
      "x-accel-buffering": "no",
    },
  });
}

function chunk(id, created, model, index, delta, finishReason = null) {
  return {
    id,
    object: "chat.completion.chunk",
    created,
    model,
    choices: [
      {
        index,
        delta,
        logprobs: null,
        finish_reason: finishReason,
      },
    ],
  };
}

/**
 * 解析 Gemini 的 SSE 流，容忍任意分块位置。
 * @param {ReadableStream<Uint8Array>|null} body
 */
async function* sseEvents(body) {
  if (!body) return;
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      buffer = buffer.replace(/\r\n/g, "\n");
      let separator = buffer.indexOf("\n\n");
      while (separator >= 0) {
        const block = buffer.slice(0, separator);
        buffer = buffer.slice(separator + 2);
        const payload = dataPayload(block);
        if (payload) {
          try {
            yield JSON.parse(payload);
          } catch {
            // 忽略不完整的非 JSON 事件。
          }
        }
        separator = buffer.indexOf("\n\n");
      }
    }
    buffer += decoder.decode();
    buffer = buffer.replace(/\r\n/g, "\n");
    for (const block of buffer.split("\n\n")) {
      const payload = dataPayload(block);
      if (!payload) continue;
      try {
        yield JSON.parse(payload);
      } catch {
        // 忽略尾部残留。
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

function dataPayload(block) {
  if (!block) return "";
  const lines = block.split("\n");
  const data = [];
  for (const line of lines) {
    if (!line.startsWith("data:")) continue;
    data.push(line.slice(5).replace(/^ /, ""));
  }
  const payload = data.join("\n").trim();
  if (!payload || payload === "[DONE]") return "";
  return payload;
}

async function handleEmbeddings(payload, keys) {
  if (!payload || typeof payload !== "object") {
    throw new HttpError("Request body must be a JSON object", 400, "invalid_request_error");
  }
  let model = typeof payload.model === "string" ? payload.model.trim() : "";
  model = model.replace(/^models\//, "");
  if (!/^(gemini-embedding|text-embedding)/i.test(model)) {
    model = EMBEDDING_DEFAULT_MODEL;
  }
  if (payload.input === undefined || payload.input === null) {
    throw new HttpError("input is required", 400, "invalid_request_error");
  }
  const inputs = Array.isArray(payload.input) ? payload.input : [payload.input];
  const texts = inputs.map((input) => {
    if (typeof input === "string") return input;
    if (Array.isArray(input)) return input.join(" ");
    return String(input ?? "");
  });
  if (texts.length === 0) {
    throw new HttpError("input is required", 400, "invalid_request_error");
  }

  const values = [];
  for (let start = 0; start < texts.length; start += EMBEDDING_BATCH_SIZE) {
    const batch = texts.slice(start, start + EMBEDDING_BATCH_SIZE);
    const url = `${GEMINI_BASE_URL}/${API_VERSION}/models/${encodeURIComponent(
      model,
    )}:batchEmbedContents`;
    const body = {
      requests: batch.map((text) => ({
        model: `models/${model}`,
        content: { parts: [{ text }] },
        ...(Number.isInteger(payload.dimensions)
          ? { outputDimensionality: payload.dimensions }
          : {}),
      })),
    };
    const upstream = await postGemini(url, body, keys);
    if (!upstream.ok) throw await upstreamToHttpError(upstream);
    const data = await upstream.json().catch(() => ({}));
    const embeddings = Array.isArray(data?.embeddings) ? data.embeddings : [];
    for (const item of embeddings) values.push(item.values ?? []);
  }

  return jsonResponse({
    object: "list",
    data: values.map((embedding, index) => ({
      object: "embedding",
      index,
      embedding,
    })),
    model,
  });
}

/**
 * OpenAI 请求 -> Gemini generateContent 请求体。
 * @param {any} payload
 * @param {{model: string, wantsSearch: boolean}} options
 */
export async function transformRequest(payload, { model, wantsSearch }) {
  const messages = Array.isArray(payload.messages) ? payload.messages : [];
  if (messages.length === 0) {
    throw new HttpError("messages is required", 400, "invalid_request_error");
  }
  const { systemInstruction, contents } = await transformMessages(messages, model);
  const body = {
    contents,
    generationConfig: transformConfig(payload, model),
    safetySettings: Array.isArray(payload.safety_settings)
      ? payload.safety_settings
      : DEFAULT_SAFETY_SETTINGS,
  };
  if (systemInstruction) body.systemInstruction = systemInstruction;

  const { tools, toolConfig } = transformTools(payload, { model, wantsSearch });
  if (tools.length > 0) body.tools = tools;
  if (toolConfig) body.toolConfig = toolConfig;

  const googleExtra = payload.extra_body?.google;
  if (googleExtra && typeof googleExtra === "object") {
    if (Array.isArray(googleExtra.safety_settings)) {
      body.safetySettings = googleExtra.safety_settings;
    }
    if (typeof googleExtra.cached_content === "string" && googleExtra.cached_content) {
      body.cachedContent = googleExtra.cached_content;
    }
    if (Array.isArray(googleExtra.response_modalities)) {
      body.generationConfig.responseModalities = googleExtra.response_modalities;
    }
  }
  return body;
}

async function transformMessages(messages, model) {
  const contents = [];
  const systemTexts = [];
  let pendingCalls = new Map();
  let functionParts = null;

  const flushFunctions = () => {
    if (!functionParts || functionParts.length === 0) {
      functionParts = null;
      return;
    }
    const parts = functionParts
      .slice()
      .sort((a, b) => a.order - b.order)
      .map((item) => item.part);
    // Gemini 的 Content.role 只接受 user/model；函数结果用 user 角色回填。
    contents.push({ role: "user", parts });
    functionParts = null;
  };

  for (const message of messages) {
    if (!message || typeof message !== "object") continue;
    switch (message.role) {
      case "system":
      case "developer": {
        flushFunctions();
        const text = contentToText(message.content);
        if (text.trim()) systemTexts.push(text);
        pendingCalls = new Map();
        break;
      }
      case "user": {
        flushFunctions();
        const parts = await contentToParts(message.content);
        if (parts.length > 0) contents.push({ role: "user", parts });
        pendingCalls = new Map();
        break;
      }
      case "assistant": {
        flushFunctions();
        pendingCalls = new Map();
        const parts = [];
        const text = contentToText(message.content);
        if (text) parts.push({ text });
        const toolCalls = Array.isArray(message.tool_calls) ? message.tool_calls : [];
        for (let index = 0; index < toolCalls.length; index += 1) {
          const call = toolCalls[index];
          const name = call?.function?.name;
          if (typeof name !== "string" || !name) continue;
          const functionCall = {
            name,
            args: parseToolArguments(call.function?.arguments),
          };
          const callId = geminiFunctionCallId(call.id);
          if (callId && supportsToolCallId(model)) functionCall.id = callId;
          const part = { functionCall };
          const signature =
            call?.extra_content?.google?.thought_signature ?? call?.thought_signature;
          if (typeof signature === "string" && signature) {
            part.thoughtSignature = signature;
          }
          parts.push(part);
          if (callId) pendingCalls.set(callId, { name, index });
        }
        if (parts.length > 0) contents.push({ role: "model", parts });
        break;
      }
      case "tool":
      case "function": {
        const id = typeof message.tool_call_id === "string" ? message.tool_call_id : "";
        const pending = pendingCalls.get(id);
        const functionResponse = {
          name:
            pending?.name ??
            (typeof message.name === "string" && message.name ? message.name : "tool"),
          response: normalizeFunctionResponse(message.content),
        };
        const callId = geminiFunctionCallId(id);
        if (callId && supportsToolCallId(model)) functionResponse.id = callId;
        if (!functionParts) functionParts = [];
        functionParts.push({
          part: { functionResponse },
          order: pending?.index ?? Number.MAX_SAFE_INTEGER,
        });
        break;
      }
      default:
        // 未知 role 直接跳过，避免因为客户端历史里的自定义 role 让整个请求失败。
        break;
    }
  }
  flushFunctions();

  const systemInstruction =
    systemTexts.length > 0
      ? { parts: [{ text: systemTexts.join("\n\n") }] }
      : undefined;
  return { systemInstruction, contents };
}

function contentToText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item.text === "string") return item.text;
        return "";
      })
      .join("");
  }
  if (content && typeof content === "object" && typeof content.text === "string") {
    return content.text;
  }
  return "";
}

/**
 * OpenAI content（字符串或数组）-> Gemini parts。
 * @param {unknown} content
 */
async function contentToParts(content) {
  if (typeof content === "string") {
    return content ? [{ text: content }] : [];
  }
  if (!Array.isArray(content)) {
    const text = contentToText(content);
    return text ? [{ text }] : [];
  }

  const parts = [];
  let hasText = false;
  for (const item of content) {
    if (typeof item === "string") {
      parts.push({ text: item });
      hasText = true;
      continue;
    }
    if (!item || typeof item !== "object") continue;
    switch (item.type) {
      case "text":
      case "input_text":
      case "output_text": {
        parts.push({ text: String(item.text ?? "") });
        hasText = true;
        break;
      }
      case "image_url":
      case "image": {
        parts.push(await parseImage(item.image_url ?? item.url ?? item.image_url?.url));
        break;
      }
      case "input_audio": {
        const audio = item.input_audio ?? {};
        const format = typeof audio.format === "string" ? audio.format : "wav";
        if (typeof audio.data === "string" && audio.data) {
          parts.push({
            inlineData: { mimeType: `audio/${format}`, data: audio.data },
          });
        }
        break;
      }
      case "file": {
        const file = item.file ?? {};
        const raw = file.file_data ?? file.file_url ?? file.url;
        if (typeof raw === "string" && raw.startsWith("data:")) {
          parts.push(await parseImage(raw));
        }
        break;
      }
      case "refusal": {
        parts.push({ text: String(item.refusal ?? "") });
        hasText = true;
        break;
      }
      default: {
        // 兼容非标准字段；忽略 reasoning 等 Gemini 不接受的类型。
        if (typeof item.text === "string") {
          parts.push({ text: item.text });
          hasText = true;
        } else if (item.image_url) {
          parts.push(await parseImage(item.image_url?.url ?? item.image_url));
        }
        break;
      }
    }
  }
  // 纯图片请求补一个空文本，避免 Gemini 报“必须包含 text 参数”。
  if (parts.length > 0 && !hasText) parts.push({ text: "" });
  return parts;
}

/**
 * data URL 或 http(s) 图片 -> Gemini inlineData。
 * @param {unknown} source
 */
async function parseImage(source) {
  const url = typeof source === "string" ? source : source?.url;
  if (typeof url !== "string" || !url) {
    throw new HttpError("Invalid image_url", 400, "invalid_request_error");
  }
  if (url.startsWith("data:")) {
    const match = /^data:([^;,]*)(;base64)?,([\s\S]*)$/.exec(url);
    if (!match) throw new HttpError("Invalid data URL image", 400, "invalid_request_error");
    const mimeType = match[1] || "image/jpeg";
    if (match[2]) {
      return { inlineData: { mimeType, data: match[3] } };
    }
    const decoded = decodeURIComponent(match[3]);
    return {
      inlineData: {
        mimeType,
        data: toBase64(new TextEncoder().encode(decoded)),
      },
    };
  }
  if (/^https?:\/\//i.test(url)) {
    const response = await fetch(url);
    if (!response.ok) {
      throw new HttpError(
        `Failed to fetch image (${response.status}): ${url}`,
        400,
        "invalid_request_error",
      );
    }
    const mimeType = response.headers.get("content-type") || "image/jpeg";
    const bytes = new Uint8Array(await response.arrayBuffer());
    return { inlineData: { mimeType, data: toBase64(bytes) } };
  }
  throw new HttpError(`Unsupported image URL: ${url}`, 400, "invalid_request_error");
}

function toBase64(bytes) {
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
  }
  return btoa(binary);
}

function parseToolArguments(raw) {
  if (raw === undefined || raw === null || raw === "") return {};
  if (typeof raw === "object") return raw;
  if (typeof raw !== "string") return {};
  try {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed;
    return { value: parsed };
  } catch {
    throw new HttpError(
      `Invalid function arguments: ${raw.slice(0, 200)}`,
      400,
      "invalid_request_error",
    );
  }
}

function normalizeFunctionResponse(content) {
  if (content === undefined || content === null) return { result: "" };
  if (Array.isArray(content)) {
    const isTextOnly = content.every(
      (item) => typeof item === "string" || item?.type === "text",
    );
    const text = content
      .map((item) => (typeof item === "string" ? item : item?.text ?? ""))
      .join("\n");
    if (isTextOnly) return textToStruct(text);
    return { result: content };
  }
  if (typeof content === "string") return textToStruct(content);
  if (typeof content === "object") return content;
  return { result: String(content) };
}

function textToStruct(text) {
  const trimmed = String(text).trim();
  if (trimmed) {
    try {
      const parsed = JSON.parse(trimmed);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed;
      return { result: parsed };
    } catch {
      // 普通文本结果。
    }
  }
  return { result: String(text) };
}

/**
 * Gemini 3 起才需要/支持 functionCall.id；2.5 及更早按名称与顺序匹配。
 * 与 DeepSeek Harness 的 Gemini 适配器保持一致的判定。
 * @param {string} model
 */
function supportsToolCallId(model) {
  const match = /^gemini(?:-live)?-(\d+)/i.exec(String(model || ""));
  return match ? Number.parseInt(match[1], 10) >= 3 : false;
}

/**
 * Gemini functionCall.id 只接受字母数字、下划线、连字符，且不能太长。
 * 不合法时省略 id，退化为按顺序匹配 functionResponse。
 * @param {unknown} id
 */
function geminiFunctionCallId(id) {
  if (typeof id !== "string") return "";
  const value = id.trim();
  if (!value) return "";
  if (value.length > 63) return "";
  return /^[A-Za-z0-9_-]+$/.test(value) ? value : "";
}

function transformTools(payload, { model, wantsSearch }) {
  const declarations = [];
  let hasGoogleSearch = false;
  const tools = Array.isArray(payload.tools) ? payload.tools : [];
  for (const tool of tools) {
    if (tool?.type !== "function" || !tool.function?.name) continue;
    if (tool.function.name === "googleSearch") {
      hasGoogleSearch = true;
      continue;
    }
    const parameters = sanitizeSchema(tool.function.parameters);
    declarations.push({
      name: String(tool.function.name),
      ...(typeof tool.function.description === "string" && tool.function.description
        ? { description: tool.function.description }
        : {}),
      parameters:
        parameters && Object.keys(parameters).length > 0
          ? parameters
          : { type: "object", properties: {} },
    });
  }

  const result = [];
  if (declarations.length > 0) result.push({ functionDeclarations: declarations });
  const search =
    wantsSearch ||
    hasGoogleSearch ||
    (typeof model === "string" && model.endsWith("-search-preview"));
  if (search) result.push({ googleSearch: {} });

  return { tools: result, toolConfig: transformToolChoice(payload.tool_choice) };
}

function transformToolChoice(choice) {
  let mode;
  let allowedFunctionNames;
  if (typeof choice === "string") {
    const normalized = choice.toLowerCase();
    if (normalized === "auto") mode = "AUTO";
    else if (normalized === "none") mode = "NONE";
    else if (normalized === "required" || normalized === "any") mode = "ANY";
  } else if (choice && typeof choice === "object" && choice.type === "function") {
    const name = choice.function?.name;
    if (typeof name === "string" && name) {
      mode = "ANY";
      allowedFunctionNames = [name];
    }
  }
  if (!mode) return undefined;
  return {
    functionCallingConfig: {
      mode,
      ...(allowedFunctionNames ? { allowedFunctionNames } : {}),
    },
  };
}

function transformConfig(payload, model) {
  const config = {};
  const setNumber = (key, value) => {
    if (typeof value === "number" && Number.isFinite(value)) config[key] = value;
  };
  setNumber("temperature", payload.temperature);
  setNumber("topP", payload.top_p);
  setNumber("topK", payload.top_k);
  setNumber("presencePenalty", payload.presence_penalty);
  setNumber("frequencyPenalty", payload.frequency_penalty);
  if (Number.isInteger(payload.seed)) config.seed = payload.seed;
  if (Number.isInteger(payload.n) && payload.n > 1) config.candidateCount = payload.n;

  const maxTokens = payload.max_completion_tokens ?? payload.max_tokens;
  if (typeof maxTokens === "number" && Number.isFinite(maxTokens) && maxTokens > 0) {
    const limit = outputTokenLimitFor(model);
    config.maxOutputTokens = Math.floor(
      limit ? Math.min(maxTokens, limit) : maxTokens,
    );
  }

  const stop = payload.stop;
  if (typeof stop === "string" && stop) config.stopSequences = [stop];
  else if (Array.isArray(stop)) {
    const sequences = stop.filter((item) => typeof item === "string" && item);
    if (sequences.length > 0) config.stopSequences = sequences;
  }

  if (payload.response_format) applyResponseFormat(payload, config);

  const thinking = buildThinkingConfig(payload, model);
  if (thinking) config.thinkingConfig = thinking;

  return config;
}

function applyResponseFormat(payload, config) {
  const format = payload.response_format;
  if (!format || typeof format !== "object") return;
  switch (format.type) {
    case "json_schema": {
      const schema = sanitizeSchema(format.json_schema?.schema ?? format.json_schema);
      if (!schema) {
        throw new HttpError(
          "response_format.json_schema.schema is required",
          400,
          "invalid_request_error",
        );
      }
      config.responseMimeType = schema.enum ? "text/x.enum" : "application/json";
      config.responseSchema = schema;
      break;
    }
    case "json_object":
      config.responseMimeType = "application/json";
      break;
    case "text":
      config.responseMimeType = "text/plain";
      break;
    default:
      throw new HttpError(
        `Unsupported response_format.type: ${format.type}`,
        400,
        "invalid_request_error",
      );
  }
}

function normalizeEffort(value) {
  if (typeof value !== "string") return undefined;
  const effort = value.toLowerCase();
  if (effort === "none" || effort === "disabled") return "off";
  if (effort === "xhigh" || effort === "x-high" || effort === "maximum") return "max";
  if (["minimal", "low", "medium", "high", "max", "off"].includes(effort)) return effort;
  return undefined;
}

function buildThinkingConfig(payload, model) {
  const googleExtra = payload.extra_body?.google;
  if (googleExtra?.thinking_config && typeof googleExtra.thinking_config === "object") {
    return googleExtra.thinking_config;
  }
  if (!isReasoningModel(model)) return undefined;

  let effort = normalizeEffort(payload.reasoning_effort ?? payload.reasoning?.effort);
  let enabled;
  const thinking = payload.thinking;
  if (thinking && typeof thinking === "object") {
    if (thinking.type === "disabled") {
      effort = "off";
      enabled = false;
    } else if (thinking.type === "enabled") {
      enabled = true;
    }
  }
  if (enabled === undefined) {
    if (effort === "off") enabled = false;
    else if (effort !== undefined) enabled = true;
  }
  if (enabled === undefined) return undefined;

  const config = { includeThoughts: enabled };
  if (enabled) {
    if (/^gemini-(3|4)/i.test(model)) {
      // 3.x/4.x 用 thinkingLevel（REST 枚举是大写）；
      // 只发 LOW/HIGH，避免不同子型号不接受 MEDIUM/MINIMAL。
      if (effort) {
        config.thinkingLevel = THINKING_BUDGETS[effort] <= 1024 ? "LOW" : "HIGH";
      }
    } else if (/^gemini-2\.5/i.test(model)) {
      if (effort && effort !== "off") {
        config.thinkingBudget = THINKING_BUDGETS[effort] ?? THINKING_BUDGETS.high;
      }
    }
    // 别名（gemini-flash-latest 等）与 deep-research 只传 includeThoughts，
    // 不猜测其底层是 2.5 还是 3.x，避免预算/档位参数被拒。
  } else {
    if (/^gemini-(3|4)/i.test(model)) {
      // Gemini 3 无法完全关闭 thinking，退到最低档并隐藏思考内容。
      config.thinkingLevel = "LOW";
      config.includeThoughts = false;
    } else if (/^gemini-2\.5.*(flash|flash-lite)/i.test(model)) {
      config.thinkingBudget = 0;
      config.includeThoughts = false;
    } else {
      // 2.5 Pro 不能关闭 thinking，只隐藏思考内容。
      config.includeThoughts = false;
    }
  }
  return config;
}

/**
 * 把 OpenAI / JSON Schema 清洗成 Gemini Schema 能接受的子集。
 * Gemini 对未知字段会直接 400，因此这里采用白名单策略。
 * @param {unknown} schema
 * @returns {Record<string, unknown>|undefined}
 */
export function sanitizeSchema(schema) {
  if (!schema || typeof schema !== "object") return undefined;
  if (Array.isArray(schema)) {
    const list = schema.map((item) => sanitizeSchema(item)).filter(Boolean);
    return list.length > 0 ? { anyOf: list } : undefined;
  }

  const out = {};
  for (const [key, value] of Object.entries(schema)) {
    switch (key) {
      case "type": {
        if (Array.isArray(value)) {
          const types = value.filter(
            (item) => typeof item === "string" && item !== "null",
          );
          if (types.length > 0) out.type = types[0];
          if (value.includes("null")) out.nullable = true;
        } else if (typeof value === "string") {
          out.type = value;
        }
        break;
      }
      case "properties": {
        if (value && typeof value === "object" && !Array.isArray(value)) {
          const properties = {};
          for (const [name, child] of Object.entries(value)) {
            properties[name] = sanitizeSchema(child) ?? {};
          }
          out.properties = properties;
        }
        break;
      }
      case "items": {
        const items = sanitizeSchema(value);
        if (items) out.items = items;
        break;
      }
      case "anyOf":
      case "oneOf": {
        const list = (Array.isArray(value) ? value : [])
          .map((item) => sanitizeSchema(item))
          .filter(Boolean);
        if (list.length > 0) out.anyOf = list;
        break;
      }
      case "enum": {
        // Gemini 的 Schema.enum 只接受字符串；混入数字/布尔会 400，
        // 这种情况下直接省略约束而不是改变值的类型。
        if (Array.isArray(value) && value.length > 0) {
          if (value.every((item) => typeof item === "string")) out.enum = value;
        }
        break;
      }
      case "const":
        if (typeof value === "string") out.enum = [value];
        break;
      case "required":
        if (Array.isArray(value)) {
          out.required = value.filter((item) => typeof item === "string");
        }
        break;
      case "description":
      case "title":
      case "format":
      case "pattern":
      case "example":
      case "default": {
        if (value !== undefined && value !== null) out[key] = value;
        break;
      }
      case "minimum":
      case "maximum":
      case "minLength":
      case "maxLength":
      case "minItems":
      case "maxItems":
      case "minProperties":
      case "maxProperties": {
        if (typeof value === "number") out[key] = value;
        break;
      }
      case "nullable":
      case "uniqueItems": {
        if (key === "nullable" && typeof value === "boolean") out.nullable = value;
        break;
      }
      case "propertyOrdering": {
        if (Array.isArray(value)) out.propertyOrdering = value;
        break;
      }
      default:
        // strict / additionalProperties / $ref / $defs / allOf / if-then-else 等
        // Gemini Schema 不支持，直接丢弃。
        break;
    }
  }
  if (!out.type && out.properties) out.type = "object";
  return out;
}
