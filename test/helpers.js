export function json(body, status = 200, headers = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", ...headers },
  });
}

export function sse(events, { chunkSize = 0 } = {}) {
  const text = events
    .map((event) => `data: ${JSON.stringify(event)}\n\n`)
    .join("");
  if (chunkSize <= 0) {
    return new Response(text, {
      status: 200,
      headers: { "content-type": "text/event-stream" },
    });
  }
  const encoder = new TextEncoder();
  let offset = 0;
  const stream = new ReadableStream({
    pull(controller) {
      if (offset >= text.length) {
        controller.close();
        return;
      }
      const slice = text.slice(offset, offset + chunkSize);
      offset += chunkSize;
      controller.enqueue(encoder.encode(slice));
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "content-type": "text/event-stream" },
  });
}

/**
 * 替换全局 fetch 并记录调用。
 * @param {(url: string, init: RequestInit, index: number) => Response|Promise<Response>} handler
 */
export function mockFetch(handler) {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : input.url;
    calls.push({ url, init });
    return handler(url, init, calls.length - 1);
  };
  return {
    calls,
    restore() {
      globalThis.fetch = original;
    },
  };
}

export function readSSE(text) {
  const messages = [];
  for (const block of text.split("\n\n")) {
    const line = block
      .split("\n")
      .find((item) => item.startsWith("data:"));
    if (!line) continue;
    const payload = line.slice(5).trim();
    if (!payload) continue;
    if (payload === "[DONE]") {
      messages.push({ done: true });
      continue;
    }
    messages.push(JSON.parse(payload));
  }
  return messages;
}

export function headerValue(init, name) {
  const headers = init?.headers;
  if (!headers) return undefined;
  if (headers instanceof Headers) return headers.get(name);
  for (const [key, value] of Object.entries(headers)) {
    if (key.toLowerCase() === name.toLowerCase()) return value;
  }
  return undefined;
}
