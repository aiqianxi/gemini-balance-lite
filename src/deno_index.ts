import { handleRequest } from "./handle_request.js";

// Deno Deploy 默认监听 80；本地可用 PORT 覆盖。没有 --allow-env 时忽略环境变量。
let port = 80;
try {
  const configured = Number(Deno.env.get("PORT"));
  if (Number.isInteger(configured) && configured > 0) port = configured;
} catch {
  // 未授予 --allow-env，使用默认端口。
}

Deno.serve({ port }, (request: Request) => handleRequest(request));
