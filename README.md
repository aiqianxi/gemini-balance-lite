# Gemini Balance Lite

Gemini API 代理 / 多 Key 负载均衡 / 边缘函数轻量版。

在原版基础上做了 **DeepSeek Harness 兼容升级**：

- **OpenAI Chat Completions 协议**：流式 SSE、工具调用、`developer` 角色、`reasoning_content`、`reasoning_effort` 全部适配，DeepSeek Harness 可直接作为「自定义模型 API」接入。
- **Gemini 原生协议**：`/v1beta/**` 透传，DeepSeek Harness 也可以选 Gemini API 协议接入。
- **模型列表**：`/v1/models`（OpenAI 格式）和 `/v1beta/models`（Gemini 原生格式）都支持；有 Key 时实时读取 Google 列表并缓存 5 分钟，没 Key 或请求失败时回退内置清单，模型选择器始终有内容。
- **多 Key 负载均衡**：随机选 Key；遇到 401/403/429/5xx 或无效 Key 时自动换下一个 Key 重试。
- **统一 CORS**：浏览器客户端、服务端客户端都能直接调用。

> 原作者：技术爬爬虾（B 站 / YouTube / 抖音 / 公众号同名）。本仓库为升级维护版，MIT License。

---

## 特性一览

| 能力 | 说明 |
| --- | --- |
| Gemini 原生代理 | `/v1beta/models/{model}:generateContent`、`:streamGenerateContent?alt=sse`、`files`、`cachedContents` 等全部透传 |
| OpenAI 兼容 | `/v1/chat/completions`、`/v1/embeddings` |
| 模型列表 | `/v1/models`、`/v1beta/models`、`/v1/models/{id}`、`/v1beta/models/{id}` |
| 工具调用 | OpenAI `tools` / `tool_choice` ↔ Gemini `functionDeclarations` / `functionCallingConfig` |
| 思考内容 | Gemini `thought` part → OpenAI `reasoning_content`（流式 + 非流式） |
| Gemini 3 签名回放 | `thoughtSignature` ↔ `tool_calls[].extra_content.google.thought_signature` |
| 多 Key | 逗号分隔，随机负载均衡 + 失败轮换（最多 3 个 Key） |
| Key 校验 | `POST /verify`，支持 SSE 和 JSON |
| 流式 | SSE 逐块转发，不缓冲整段响应 |
| 部署 | Vercel / Cloudflare Workers / Deno Deploy / Netlify |

---

## 部署

### Vercel（推荐）

[![Deploy to Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https://github.com/aiqianxi/gemini-balance-lite)

1. 点击部署按钮一键部署。
2. 国内使用建议绑定自定义域名。
3. 去 [AI Studio](https://aistudio.google.com) 申请免费 Gemini API Key。

### Cloudflare Workers

[![Deploy to Cloudflare Workers](https://deploy.workers.cloudflare.com/button)](https://deploy.workers.cloudflare.com/?url=https://github.com/aiqianxi/gemini-balance-lite)

- 广东地区不建议使用 Cloudflare Worker（可能分配到不允许的 CDN 节点）。
- 部署后可在 `wrangler.toml` 中改 `name`，再用 `npm run deploy` 重新发布。

### Deno Deploy

1. Fork 本仓库。
2. 登录 <https://dash.deno.com/>，创建项目并选择本仓库。
3. Entrypoint 填 `src/deno_index.ts`，其他留空。
4. 点击 Deploy Project。

### Netlify

[![Deploy to Netlify](https://www.netlify.com/img/deploy/button.svg)](https://app.netlify.com/start/deploy?repository=https://github.com/aiqianxi/gemini-balance-lite)

免费分配域名，国内可直连，但稳定性一般。

### 本地开发

```bash
npm install
npm run dev     # wrangler dev，默认 http://localhost:8787
npm test        # Node 内置测试运行器
```

> 本地调试也可以用 `vercel dev`。

---

## API 说明

所有请求都可以用下面任意一种方式携带 API Key：

| 方式 | 示例 |
| --- | --- |
| Gemini 原生头 | `x-goog-api-key: key1,key2` |
| OpenAI 兼容头 | `Authorization: Bearer key1,key2` |
| Query 参数 | `?key=key1,key2` |

多个 Key 用英文逗号分隔。代理会随机挑一个使用；失败时自动换下一个。

### 模型列表

#### OpenAI 格式：`GET /v1/models`

```bash
curl 'https://<YOUR_DOMAIN>/v1/models' \
  -H 'Authorization: Bearer <YOUR_GEMINI_API_KEY>'
```

返回标准 OpenAI 列表，并额外携带上下文信息（DeepSeek Harness 的自定义模型探测会读取这些字段）：

```json
{
  "object": "list",
  "data": [
    {
      "id": "gemini-3.5-flash",
      "object": "model",
      "created": 0,
      "owned_by": "google",
      "display_name": "Gemini 3.5 Flash",
      "context_window": 1048576,
      "max_output_tokens": 65536,
      "supported_generation_methods": ["generateContent", "streamGenerateContent", "countTokens"],
      "input_modalities": ["text", "image"]
    }
  ]
}
```

- 有 Key：实时请求 Google `GET /v1beta/models?pageSize=1000`，缓存 5 分钟。
- 无 Key / 请求失败：返回内置 Gemini 模型清单。
- 响应头 `x-model-source: live|fallback` 标明来源。
- 只返回支持 `generateContent` 的对话模型（embedding 模型不会出现在这里）。

#### Gemini 原生格式：`GET /v1beta/models`

```bash
curl 'https://<YOUR_DOMAIN>/v1beta/models?pageSize=1000' \
  -H 'x-goog-api-key: <YOUR_GEMINI_API_KEY>'
```

返回 Google 原生 `{ "models": [...] }` 结构，字段包括 `name` / `displayName` / `inputTokenLimit` / `outputTokenLimit` / `supportedGenerationMethods`。这一格式正是 DeepSeek Harness 选择 **Gemini API** 协议时用于「获取可用模型」的格式。

单个模型：`GET /v1beta/models/{model}`、`GET /v1/models/{model}`。

### Gemini 原生代理

```bash
curl -X POST 'https://<YOUR_DOMAIN>/v1beta/models/gemini-2.5-flash:generateContent' \
  -H 'Content-Type: application/json' \
  -H 'x-goog-api-key: key1,key2' \
  -d '{"contents":[{"role":"user","parts":[{"text":"Hello"}]}]}'
```

流式只需加 `?alt=sse`，并使用 `:streamGenerateContent`：

```bash
curl -N -X POST 'https://<YOUR_DOMAIN>/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse' \
  -H 'Content-Type: application/json' \
  -H 'x-goog-api-key: key1,key2' \
  -d '{"contents":[{"role":"user","parts":[{"text":"Hello"}]}]}'
```

### OpenAI 兼容

```bash
curl -X POST 'https://<YOUR_DOMAIN>/v1/chat/completions' \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <YOUR_GEMINI_API_KEY>' \
  -d '{
    "model": "gemini-3.5-flash",
    "stream": true,
    "stream_options": { "include_usage": true },
    "messages": [
      { "role": "developer", "content": "你是一个助手" },
      { "role": "user", "content": "你好" }
    ]
  }'
```

支持的关键字段：

| OpenAI 字段 | Gemini 映射 |
| --- | --- |
| `system` / `developer` | `systemInstruction`（多条会合并） |
| `max_tokens` / `max_completion_tokens` | `generationConfig.maxOutputTokens`（按模型上限收敛） |
| `temperature` / `top_p` / `top_k` | `temperature` / `topP` / `topK` |
| `stop` | `stopSequences` |
| `n` | `candidateCount` |
| `response_format` | `responseMimeType` / `responseSchema`（自动清洗 Schema） |
| `tools` / `tool_choice` | `functionDeclarations` / `functionCallingConfig` |
| `reasoning_effort` | Gemini 2.5 `thinkingBudget` / Gemini 3+ `thinkingLevel` |
| `thinking: {type}` | 显式开启/关闭思考 |
| 图片、音频、data URL | `inlineData` |
| `tool` 消息 | `functionResponse`（按调用顺序回填） |

- 非 Gemini 模型名（例如旧客户端里的 `gpt-3.5-turbo`）会自动回退到默认模型 `gemini-2.5-flash`。
- 模型名以 `:search` 结尾或带 `-search-preview` 时会自动附加 Google Search 工具。
- OpenAI 的 `reasoning_content` 会被识别为思考内容，不会作为普通文本回放给 Gemini。
- Gemini 3 的 `thoughtSignature` 会以 `extra_content.google.thought_signature` 挂在 `tool_calls` 上，客户端原样带回即可继续工具循环。

### 向量

```bash
curl -X POST 'https://<YOUR_DOMAIN>/v1/embeddings' \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer <YOUR_GEMINI_API_KEY>' \
  -d '{"model":"gemini-embedding-001","input":["第一段","第二段"]}'
```

### Key 校验

```bash
# SSE（默认）
curl -N -X POST 'https://<YOUR_DOMAIN>/verify' \
  -H 'x-goog-api-key: key1,key2'

# JSON
curl -X POST 'https://<YOUR_DOMAIN>/verify?format=json' \
  -H 'x-goog-api-key: key1,key2'
```

返回每个 Key 的 `GOOD` / `BAD` / `ERROR`，Key 只展示脱敏后的形式。

### 健康检查

`GET /healthz` 返回服务状态、版本、内置模型数量。

---

## DeepSeek Harness 接入

DeepSeek Harness 的「自定义模型 API」支持四种协议，本代理兼容其中两种：

### 方式 A：OpenAI Chat Completions（推荐）

1. 打开 **设置 → 模型**。
2. 选择 **添加模型提供商**，切到 **自定义模型 API**。
3. 填写：
   - **Provider ID**：例如 `gemini-balance`（保存后不可改）
   - **显示名称**：例如 `Gemini Balance`
   - **API 地址**：`https://<你的域名>/v1`
   - **API 协议**：`OpenAI Chat Completions`
   - **API 密钥**：你的 Gemini Key，多个用英文逗号分隔
4. 在 **模型目录** 点 **获取可用模型**，勾选需要的模型后保存。
5. 在模型选择器里选中模型即可对话。

### 方式 B：Gemini API

1. 同样添加 **自定义模型 API**。
2. **API 地址** 填 `https://<你的域名>/v1beta`（Gemini 协议的 Base URL 必须带 API 版本）。
3. **API 协议** 选 `Gemini API`。
4. **API 密钥** 填 Gemini Key。
5. 仍然可以点 **获取可用模型**，代理会返回 Gemini 原生模型列表。

> 一个提供商只能选一种协议。两种都想用就建两个 Provider（例如 `gemini-balance` 和 `gemini-balance-native`）。

### 图片输入与推理等级

DeepSeek Harness 的模型发现只读取模型 id、显示名、上下文窗口和最大输出，因此：

- 需要图片输入时，在模型编辑页的 **模型选项** 里勾选 **图片**。
- 推理等级不会自动出现，需要按下面的步骤手动声明。

DeepSeek Harness 的自定义模型默认不声明推理等级，因此模型菜单里不会出现「推理等级」。需要时：

1. 编辑该 Provider → **自定义设置** → 展开模型 → **模型选项** → 打开 **推理等级**。
2. 保留 `off`、`low`、`medium`、`high` 等档位，保存。
3. 选择等级后，DeepSeek Harness 会发送 `reasoning_effort`，代理转换为：
   - Gemini 2.5：`thinkingConfig.thinkingBudget`（`off` → 0，`low` → 1024，`medium` → 8192，`high/max` → 24576）
   - Gemini 3.x / 4.x：`thinkingConfig.thinkingLevel`（`low` 或 `high`）
   - `off` 对 Gemini 3 无法完全关闭思考，会退到最低档并隐藏思考内容。

也可以直接编辑 `$DSH_HOME/profiles/<profile>/cordis.patch.yml`：

```yaml
- id: llm-pi-ai
  config:
    providers:
      gemini-balance:
        apiKeyEnv: GEMINI_API_KEY
        api: openai-completions
        baseURL: https://<你的域名>/v1
        models:
          - id: gemini-3.5-flash
            name: Gemini 3.5 Flash
            contextWindow: 1048576
            maxTokens: 65536
            reasoningEfforts:
              off:
              low: low
              high: high
```

### 工具调用

DeepSeek Harness 的工具 Schema 会包含 `strict`、`additionalProperties` 等字段，Gemini 不接受。代理会自动清洗成 Gemini Schema 支持的子集，并在响应里保留 `finish_reason: "tool_calls"`、工具 id 与参数，因此 Bash / 读写文件等工具循环可以直接工作。

Gemini 3 的 `thoughtSignature` 会通过 `tool_calls[].extra_content.google.thought_signature` 完整往返。注意：OpenAI 兼容格式没有承载“文本 part 签名”的字段，因此重度使用 Gemini 3 工具循环时，**Gemini 原生协议（方式 B）的保真度最高**；OpenAI 协议已覆盖工具调用签名这一最关键场景。

---

## 目录结构

```
src/
  index.js           Cloudflare Workers 入口
  deno_index.ts      Deno Deploy 入口
  handle_request.js  路由：模型列表、原生透传、健康检查
  openai.mjs         OpenAI Chat Completions <-> Gemini 适配器
  model_catalog.js   实时模型列表 + 内置兜底 + 缓存
  gemini_api.js      Key 提取/轮换、上游 URL 与请求头
  verify_keys.js     /verify 实现
  response.js        CORS / JSON / 错误响应
test/                node:test 测试（模拟 Google 上游）
api/vercel_index.js  Vercel Edge Function 入口
netlify/functions/   Netlify Function 入口
```

## 测试

```bash
npm test
```

测试覆盖：模型列表（实时/兜底/过滤/缓存）、OpenAI 请求转换、工具调用与 `thoughtSignature` 回放、流式 SSE、Key 轮换、错误归一化、Gemini 原生透传、CORS、`/verify`。

## 注意事项

- 内置模型清单只是兜底，Google 新发布的模型以实时列表为准。
- 不支持 OpenAI 的 `/v1/completions`（旧版文本补全）与 `/v1/responses`（Responses API）；请使用 `/v1/chat/completions`。
- 本代理不保存你的 API Key；Key 只在单次请求内使用，模型列表缓存只保存 Key 的哈希。
- 请遵守 Google Gemini API 的使用条款，不要用于滥用免费额度。

## License

[MIT](LICENSE)
