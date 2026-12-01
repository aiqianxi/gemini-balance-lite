import { handleRequest } from "./handle_request.js";

export default {
  async fetch(request) {
    return handleRequest(request);
  },
};
