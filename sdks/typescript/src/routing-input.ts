/** Provider request shape to use when a message or item list is ambiguous. */
export type RouterInputFormat = "openai_chat" | "openai_responses" | "anthropic" | "gemini";

/** A Chat Completions or Anthropic Messages request. Anthropic instructions go in `system`. */
export interface RouterMessagesRequest {
  readonly messages: readonly object[];
  readonly system?: string | readonly object[] | undefined;
}

/** A Responses request. Routing requires inline input, including any earlier turns to route on. */
export interface RouterResponsesRequest {
  readonly input?: string | readonly object[] | undefined;
  readonly instructions?: string | null | undefined;
}

type GeminiContents = string | object | readonly (string | object)[];

/** A Gemini GenerateContent request. Gemini instructions go in `config.systemInstruction`. */
export interface RouterGeminiRequest {
  readonly contents: GeminiContents;
  readonly config?: object | undefined;
}

export type RouterInput = string | readonly (string | object)[] | RouterMessagesRequest | RouterResponsesRequest | RouterGeminiRequest;

/** The input includes a shape or content that the router cannot represent. No request was sent. */
export class RouterInputError extends TypeError {
  constructor(path: string, reason: string) {
    super(`Cannot route ${path}: ${reason}.`);
    this.name = "RouterInputError";
  }
}

type RecordValue = Record<string, unknown>;
type Text = { type: "text"; text: string };
type Content = string | Text[];
type Call = { id: string; type: "function"; function: { name: string; arguments: string } };
type Block = Text | { type: "call"; call: Call } | { type: "result"; id: string; content: Content };

const isObject = (value: unknown): value is RecordValue => value !== null && typeof value === "object" && !Array.isArray(value);

const object = (value: unknown, path: string): RecordValue => {
  if (!isObject(value)) throw new RouterInputError(path, "expected an object");
  return value;
};

const array = (value: unknown, path: string, nonempty = false): readonly unknown[] => {
  if (!Array.isArray(value) || (nonempty && value.length === 0)) throw new RouterInputError(path, `expected a${nonempty ? " non-empty" : "n"} array`);
  return value;
};

const string = (value: unknown, path: string): string => {
  if (typeof value !== "string") throw new RouterInputError(path, "expected a string");
  return value;
};

const identifier = (value: unknown, path: string): string => {
  if (typeof value !== "string" || value.trim() === "") throw new RouterInputError(path, "expected a non-empty string");
  return value;
};

const text = (value: unknown, path: string): Text => ({ type: "text", text: string(value, path) });

const canonicalText = (pieces: Text[]): Content =>
  pieces.length <= 1 ? pieces[0]?.text ?? "" : pieces;

const textContent = (value: unknown, path: string, types: readonly string[] = ["text"]): Content => {
  if (typeof value === "string") return value;
  return canonicalText(array(value, path).map((part, i) => {
    const at = `${path}[${i}]`;
    const block = object(part, at);
    if (typeof block.type !== "string" || !types.includes(block.type)) throw new RouterInputError(at, "unsupported content block; only text is routable here");
    return text(block.text, `${at}.text`);
  }));
};

const toolCall = (id: string, name: string, args: string): Call => ({ id, type: "function", function: { name, arguments: args } });

const toolResult = (id: string, content: Content): RecordValue => ({ role: "tool", tool_call_id: id, content });

const jsonValue = (value: unknown, path: string, ancestors: Set<object>): string => {
  if (value === null || typeof value === "string" || typeof value === "boolean" || (typeof value === "number" && Number.isFinite(value))) {
    return JSON.stringify(value);
  }
  if (typeof value !== "object" || ancestors.has(value)) throw new RouterInputError(path, "expected a JSON value");
  ancestors.add(value);
  try {
    if (Array.isArray(value)) return `[${Array.from(value, (item, i) => jsonValue(item, `${path}[${i}]`, ancestors)).join(",")}]`;
    if (Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null) throw new RouterInputError(path, "expected a plain JSON object");
    const entry = object(value, path);
    return `{${Object.keys(entry).sort().map((key) => `${JSON.stringify(key)}:${jsonValue(entry[key], path, ancestors)}`).join(",")}}`;
  } finally {
    ancestors.delete(value);
  }
};

const jsonObject = (value: unknown, path: string): string => jsonValue(object(value, path), path, new Set());

/** Split interleaved providers' text, calls, and results into ordered Chat messages. */
const appendTurn = (state: RecordValue[], role: "user" | "assistant", blocks: readonly Block[]): void => {
  let content: Text[] = [];
  let calls: Call[] = [];
  const flush = () => {
    if (content.length > 0 || calls.length > 0) {
      state.push({ role, content: content.length === 0 ? null : canonicalText(content), ...(calls.length > 0 ? { tool_calls: calls } : {}) });
    }
    content = [];
    calls = [];
  };
  for (const block of blocks) {
    switch (block.type) {
      case "text":
        if (calls.length > 0) flush();
        content.push(block);
        break;
      case "call":
        calls.push(block.call);
        break;
      case "result":
        flush();
        state.push(toolResult(block.id, block.content));
        break;
    }
  }
  if (blocks.length === 0) state.push({ role, content: [] });
  else flush();
};

const openAIChat = (messages: unknown): RecordValue[] => array(messages, "messages", true).map((item, i) => {
  const at = `messages[${i}]`;
  const msg = object(item, at);
  const role = string(msg.role, `${at}.role`);
  if (!["system", "developer", "user", "assistant", "tool"].includes(role)) throw new RouterInputError(`${at}.role`, "unsupported Chat Completions message role");
  if (role === "tool") return toolResult(identifier(msg.tool_call_id, `${at}.tool_call_id`), textContent(msg.content, `${at}.content`));
  if (msg.function_call != null || (typeof msg.refusal === "string" && msg.refusal.length > 0)) throw new RouterInputError(at, "deprecated function calls and refusals are not supported");
  const calls = role === "assistant" && msg.tool_calls != null ? array(msg.tool_calls, `${at}.tool_calls`).map((item, k) => {
    const callAt = `${at}.tool_calls[${k}]`;
    const call = object(item, callAt);
    if (call.type !== "function") throw new RouterInputError(callAt, "only function tool calls are supported");
    const func = object(call.function, `${callAt}.function`);
    return toolCall(identifier(call.id, `${callAt}.id`), identifier(func.name, `${callAt}.function.name`), string(func.arguments, `${callAt}.function.arguments`));
  }) : [];
  const content = role === "assistant" && msg.content == null && calls.length > 0 ? null : textContent(msg.content, `${at}.content`);
  return { role, content, ...(msg.name !== undefined ? { name: string(msg.name, `${at}.name`) } : {}), ...(calls.length > 0 ? { tool_calls: calls } : {}) };
});

const openAIResponses = (input: unknown, instructions: unknown): RecordValue[] => {
  const state: RecordValue[] = [];
  if (instructions != null) state.push({ role: "system", content: string(instructions, "instructions") });
  if (typeof input === "string") return [...state, { role: "user", content: input }];

  const types = ["input_text", "output_text", "text"];
  for (const [i, item] of array(input, "input", true).entries()) {
    const at = `input[${i}]`;
    const response = object(item, at);
    switch (response.type) {
      case undefined:
      case "message": {
        const role = string(response.role, `${at}.role`);
        if (!["system", "developer", "user", "assistant"].includes(role)) throw new RouterInputError(`${at}.role`, "unsupported Responses message role");
        state.push({ role, content: textContent(response.content, `${at}.content`, types) });
        break;
      }
      case "input_text":
        state.push({ role: "user", content: string(response.text, `${at}.text`) });
        break;
      case "function_call": {
        const call = toolCall(identifier(response.call_id, `${at}.call_id`), identifier(response.name, `${at}.name`), string(response.arguments, `${at}.arguments`));
        const last = state.at(-1);
        if (last?.role === "assistant") {
          const calls = Array.isArray(last.tool_calls) ? last.tool_calls : [];
          last.tool_calls = [...calls, call];
        } else state.push({ role: "assistant", content: null, tool_calls: [call] });
        break;
      }
      case "function_call_output":
        state.push(toolResult(identifier(response.call_id, `${at}.call_id`), textContent(response.output, `${at}.output`, types)));
        break;
      default:
        throw new RouterInputError(at, "unsupported Responses item; provide inline text messages and function call history");
    }
  }
  return state;
};

const errorContent = (content: Content): Content => {
  if (typeof content === "string") return `Tool error: ${content}`;
  return canonicalText([{ type: "text", text: "Tool error: " }, ...content]);
};

const anthropic = (messages: unknown, system: unknown): RecordValue[] => {
  const state: RecordValue[] = [];
  if (system !== undefined) state.push({ role: "system", content: textContent(system, "system") });
  for (const [i, item] of array(messages, "messages", true).entries()) {
    const at = `messages[${i}]`;
    const message = object(item, at);
    const { role, content } = message;
    if (role === "system") {
      state.push({ role, content: textContent(content, `${at}.content`) });
      continue;
    }
    if (role !== "user" && role !== "assistant") throw new RouterInputError(`${at}.role`, "expected system, user or assistant");
    if (typeof content === "string") {
      state.push({ role, content });
      continue;
    }
    const blocks = array(content, `${at}.content`).map((item, k): Block => {
      const pos = `${at}.content[${k}]`;
      const block = object(item, pos);
      if (block.type === "text") return text(block.text, `${pos}.text`);
      if (block.type === "tool_use" && role === "assistant") {
        return { type: "call", call: toolCall(identifier(block.id, `${pos}.id`), identifier(block.name, `${pos}.name`), jsonObject(block.input, `${pos}.input`)) };
      }
      if (block.type === "tool_result" && role === "user") {
        const output = block.content === undefined ? "" : textContent(block.content, `${pos}.content`);
        return { type: "result", id: identifier(block.tool_use_id, `${pos}.tool_use_id`), content: block.is_error === true ? errorContent(output) : output };
      }
      throw new RouterInputError(pos, "unsupported Anthropic block or role; use text, assistant tool_use or user tool_result");
    });
    appendTurn(state, role, blocks);
  }
  return state;
};

const geminiParts = (value: unknown, path: string): readonly unknown[] => Array.isArray(value) ? array(value, path, true) : [value];
const isGeminiContent = (value: unknown): value is RecordValue => isObject(value) && Array.isArray(value.parts);
const unsupportedGeminiParts = ["inlineData", "fileData", "executableCode", "codeExecutionResult", "toolCall", "toolResponse"];

const geminiPart = (item: unknown, path: string): RecordValue => {
  if (typeof item === "string") return { text: item };
  const part = object(item, path);
  if (part.thought === true || unsupportedGeminiParts.some((key) => part[key] !== undefined)) throw new RouterInputError(path, "unsupported Gemini media, reasoning or code part");
  const included = ["text", "functionCall", "functionResponse"].filter((key) => part[key] !== undefined);
  if (included.length !== 1) throw new RouterInputError(path, "expected exactly one text, functionCall or functionResponse payload");
  return part;
};

const gemini = (contents: unknown, instruction: unknown): RecordValue[] => {
  const state: RecordValue[] = [];
  if (instruction !== undefined) {
    const parts = geminiParts(isGeminiContent(instruction) ? instruction.parts : instruction, "systemInstruction");
    state.push({ role: "system", content: canonicalText(parts.map((part, i) => text(geminiPart(part, `systemInstruction[${i}]`).text, `systemInstruction[${i}].text`))) });
  }
  const values = geminiParts(contents, "contents");
  const turns: RecordValue[] = [];
  let group: { role: string; parts: unknown[] } | undefined;
  for (const value of values) {
    if (isGeminiContent(value)) {
      turns.push(value);
      group = undefined;
      continue;
    }
    const role = isObject(value) && value.functionCall !== undefined ? "model" : "user";
    if (group?.role !== role) {
      group = { role, parts: [] };
      turns.push(group);
    }
    group.parts.push(value);
  }
  const used = new Set<string>();
  const pending = new Map<string, string>();
  let callCount = 0;
  for (const [i, item] of turns.entries()) {
    const at = `contents[${i}]`;
    const turn = object(item, at);
    const role = turn.role === "model" ? "assistant" : turn.role === "user" || turn.role === "tool" || turn.role === undefined ? "user" : undefined;
    if (role === undefined) throw new RouterInputError(`${at}.role`, "expected user, model or tool");
    const blocks = array(turn.parts, `${at}.parts`, true).map((item, k): Block => {
      const pos = `${at}.parts[${k}]`;
      const part = geminiPart(item, pos);
      if (turn.role === "tool" && part.functionResponse === undefined) throw new RouterInputError(pos, "Gemini tool role requires a function response");
      if (part.text !== undefined) return text(part.text, `${pos}.text`);
      if (part.functionCall !== undefined && role === "assistant") {
        const call = object(part.functionCall, `${pos}.functionCall`);
        if (call.partialArgs !== undefined || call.willContinue === true) throw new RouterInputError(pos, "streaming function calls are not supported");
        const name = identifier(call.name, `${pos}.functionCall.name`);
        callCount += 1;
        const id = call.id === undefined ? `gemini_call_${callCount}` : identifier(call.id, `${pos}.functionCall.id`);
        if (used.has(id)) throw new RouterInputError(pos, "duplicate function call ID");
        used.add(id);
        pending.set(id, name);
        return { type: "call", call: toolCall(id, name, jsonObject(call.args === undefined ? {} : call.args, `${pos}.functionCall.args`)) };
      }
      if (part.functionResponse !== undefined && role === "user") {
        const response = object(part.functionResponse, `${pos}.functionResponse`);
        const name = identifier(response.name, `${pos}.functionResponse.name`);
        if (response.willContinue === true || (response.parts !== undefined && array(response.parts, `${pos}.functionResponse.parts`).length > 0)) throw new RouterInputError(pos, "multipart or streaming function responses are not supported");
        const explicit = response.id !== undefined ? identifier(response.id, `${pos}.functionResponse.id`) : undefined;
        const matching = explicit === undefined ? [...pending].filter(([, callName]) => callName === name).map(([id]) => id) : [explicit];
        if (matching.length !== 1 || pending.get(matching[0]!) !== name) throw new RouterInputError(pos, "function response has no unique matching call; include its call ID");
        const id = matching[0]!;
        pending.delete(id);
        return { type: "result", id, content: jsonObject(response.response, `${pos}.functionResponse.response`) };
      }
      throw new RouterInputError(pos, "functionCall parts require model role and functionResponse parts require user role");
    });
    appendTurn(state, role, blocks);
  }
  return state;
};

const inputFormats = new Set<RouterInputFormat>(["openai_chat", "openai_responses", "anthropic", "gemini"]);

const hasAnthropicTools = (messages: unknown): boolean => Array.isArray(messages) && messages.some((message) =>
  isObject(message) && Array.isArray(message.content) && message.content.some((block) =>
    isObject(block) && (block.type === "tool_use" || block.type === "tool_result"),
  ),
);

export const routingState = (input: unknown, format: RouterInputFormat | undefined): RecordValue[] => {
  if (format !== undefined && !inputFormats.has(format)) throw new RouterInputError("format", "expected openai_chat, openai_responses, anthropic or gemini");
  if (format === undefined && Array.isArray(input)) {
    if (hasAnthropicTools(input)) return anthropic(input, undefined);
    return array(input, "messages", true).map((message, i) => object(message, `messages[${i}]`));
  }
  const request = isObject(input) ? input : undefined;
  const fields = request === undefined ? [] : ["messages", "input", "contents"].filter((field) => field in request);
  if (format === undefined && fields.length > 1) throw new RouterInputError("request", "ambiguous provider fields; pass an explicit format");
  const responsesReference = request?.previous_response_id != null || request?.conversation != null || request?.prompt != null;
  const responses = fields[0] === "input" || (fields.length === 0 && (request?.instructions !== undefined || responsesReference));
  format ??= typeof input === "string" || responses ? "openai_responses"
    : fields[0] === "contents" ? "gemini"
    : request?.system !== undefined || hasAnthropicTools(request?.messages) ? "anthropic" : "openai_chat";
  switch (format) {
    case "openai_chat":
      if (request?.system !== undefined) throw new RouterInputError("system", "separate system instructions require anthropic format");
      return openAIChat(request?.messages ?? input);
    case "openai_responses":
      if (responsesReference) throw new RouterInputError("input", "previous responses, conversations and prompt references must be supplied inline");
      return openAIResponses(request?.input ?? input, request?.instructions);
    case "anthropic":
      return anthropic(request?.messages ?? input, request?.system);
    case "gemini": {
      const config = request?.config === undefined ? undefined : object(request.config, "config");
      if (config?.cachedContent != null) throw new RouterInputError("contents", "cached content must be supplied inline");
      return gemini(request?.contents ?? input, config?.systemInstruction);
    }
  }
};
