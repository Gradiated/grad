import {
  messageText,
  type ChatMessage,
  type DatasetRecord,
  type ReasoningEffort,
} from "./contracts.js";
import { DEFAULT_CHARS_PER_TOKEN } from "./catalog.js";
import { invalid } from "./errors.js";
import {
  ESTIMATED_TOKENS_PER_AUDIO,
  ESTIMATED_TOKENS_PER_IMAGE,
} from "./media.js";
import { recordConversation } from "./records.js";

/**
 * Chat-template rendering and token estimates: what a record looks like to
 * the trainer (ChatML, loss masks) and about how many tokens it is. The
 * planner sizes runs with it and the dataset render previews it; the
 * trainer tokenizes for real.
 */

/**
 * Rough text token estimate (chars / the base tokenizer's characters per
 * token, 4 by default); plans label counts as estimates. At 4 it errs high for
 * English prose (Qwen3 averages about 4.6 characters a token there) and low
 * for code-free CJK text.
 */
export const estimateTextTokens = (
  text: string,
  charsPerToken = DEFAULT_CHARS_PER_TOKEN,
): number => {
  const trimmed = text.trim();
  if (!trimmed) return 0;

  return Math.max(1, Math.ceil(trimmed.length / charsPerToken));
};

export interface RenderOptions {
  templateRevision: string;
  train_on: "last" | "all_assistant";
  thinking: "auto" | "on" | "off";
  preserve_thinking: boolean;
  reasoning_effort?: ReasoningEffort | undefined;
  /** The base tokenizer's characters per token (catalog; default 4). */
  charsPerToken?: number;
}

/** `<|im_start|>`, the role and its newline. */
const HEADER_TOKENS = 3;
/** The generation header the trainer appends to router/classifier prompts. */
const GENERATION_HEADER_TOKENS = 3;

/** OpenAI-style `tool_calls` and tools as the template's `tojson` writes them (Python's json.dumps). */
const toJson = (value: unknown): string => {
  if (Array.isArray(value)) return `[${value.map(toJson).join(", ")}]`;
  if (value !== null && typeof value === "object") {
    const entries = Object.entries(value).filter(([, v]) => v !== undefined);

    return `{${entries.map(([k, v]) => `${JSON.stringify(k)}: ${toJson(v)}`).join(", ")}}`;
  }

  return JSON.stringify(value) ?? "null";
};

const stripNewlines = (text: string, end: "start" | "end" | "both"): string => {
  let out = text;
  if (end !== "end") out = out.replace(/^\n+/, "");
  if (end !== "start") out = out.replace(/\n+$/, "");

  return out;
};

/** (reasoning, answer): `reasoning_content`, else what comes before a `</think>`. */
const splitReasoning = (message: ChatMessage): [string, string] => {
  const content = messageText(message);
  const fields = message as {
    reasoning_content?: unknown;
    reasoning?: unknown;
  };
  const reasoning =
    typeof fields.reasoning_content === "string"
      ? fields.reasoning_content
      : fields.reasoning;
  if (typeof reasoning === "string") return [reasoning, content];
  if (!content.includes("</think>")) return ["", content];

  const before = stripNewlines(content.split("</think>")[0] as string, "end");

  return [
    stripNewlines(before.split("<think>").at(-1) as string, "start"),
    stripNewlines(content.split("</think>").at(-1) as string, "start"),
  ];
};

const toolCallsText = (
  recordId: string,
  calls: ChatMessage["tool_calls"],
  content: string,
): string =>
  (calls ?? [])
    .map((call, i) => {
      if (typeof call !== "object" || call === null || Array.isArray(call)) {
        throw invalid(
          "render_conflict",
          `Record '${recordId}': tool_calls entries must be objects.`,
        );
      }
      const fn = (call.function ?? call) as Record<string, unknown>;
      const args = fn.arguments ?? {};
      const name = String(fn.name ?? "");
      const text = `<tool_call>\n{"name": "${name}", "arguments": ${typeof args === "string" ? args : toJson(args)}}\n</tool_call>`;

      return (i === 0 && content) || i > 0 ? `\n${text}` : text;
    })
    .join("");

/** The last user turn that isn't a tool response (the template's `last_query_index`). */
const lastQueryIndex = (messages: readonly ChatMessage[]): number => {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const m = messages[i] as ChatMessage;
    const text = m.content;
    if (
      m.role === "user" &&
      typeof text === "string" &&
      !(text.startsWith("<tool_response>") && text.endsWith("</tool_response>"))
    ) {
      return i;
    }
  }

  return messages.length - 1;
};

/** Qwen3.5 / 3.6 / 3.8 and Gemma 4 (large, E-series) template revisions. */
const QWEN35_REVISIONS: Record<string, number> = {
  "qwen3.5@1": 35,
  "qwen3.6@1": 36,
  "qwen3.8@1": 38,
};
const GEMMA4_REVISIONS: Record<string, boolean> = {
  "gemma4@1": false,
  "gemma4-e@1": true,
};

type Emit = (text: string, trained?: boolean) => void;

interface Turn {
  trained: boolean;
  reasoning: string;
  content: string;
}

/** Python's `str.strip()` (Jinja's `trim`): its whitespace set, not JavaScript's. */
const pyStrip = (text: string): string =>
  text.replace(
    /^[\t\n\v\f\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+|[\t\n\v\f\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+$/g,
    "",
  );

/** Jinja's `|string` of a JSON value: Python's `str` (True, None). */
const pyString = (value: unknown): string =>
  typeof value === "string"
    ? value
    : value === true
      ? "True"
      : value === false
        ? "False"
        : value === null || value === undefined
          ? "None"
          : String(value);

/** Every assistant message's reasoning, content and whether it trains (templates.py `_assistant_turns`). */
const assistantTurns = (
  recordId: string,
  messages: readonly ChatMessage[],
  options: RenderOptions,
): Map<number, Turn> => {
  let last = -1;
  messages.forEach((m, i) => {
    if (m.role === "assistant") last = i;
  });
  const turns = new Map<number, Turn>();
  messages.forEach((message, i) => {
    if (message.role !== "assistant") {
      if (message.train === true) {
        throw invalid(
          "render_conflict",
          `Record '${recordId}': only assistant turns can be trained (message ${i} is '${message.role}').`,
        );
      }
      return;
    }
    const trained =
      message.train ?? (options.train_on === "all_assistant" || i === last);
    const [rawReasoning, content] = splitReasoning(message);
    const reasoning = pyStrip(rawReasoning);
    if (trained && options.thinking === "off" && reasoning) {
      throw invalid(
        "render_conflict",
        `Record '${recordId}' message ${i} contains reasoning but thinking='off'.`,
      );
    }
    if (trained && options.thinking === "on" && !reasoning) {
      throw invalid(
        "render_conflict",
        `Record '${recordId}' message ${i} has no <think> reasoning but thinking='on'.`,
      );
    }
    turns.set(i, { trained, reasoning, content: pyStrip(content) });
  });

  return turns;
};

/** The served request's `enable_thinking`: on when the trained answer reasons (auto) or thinking is on. */
const enableThinking = (
  turns: Map<number, Turn>,
  options: RenderOptions,
): boolean =>
  options.thinking === "auto"
    ? [...turns.values()].some((t) => t.trained && t.reasoning)
    : options.thinking === "on";

const toolCallParts = (
  recordId: string,
  call: Record<string, unknown>,
): [string, unknown] => {
  if (typeof call !== "object" || call === null || Array.isArray(call)) {
    throw invalid(
      "render_conflict",
      `Record '${recordId}': tool_calls entries must be objects.`,
    );
  }
  const fn = (call.function ?? call) as Record<string, unknown>;
  let args = fn.arguments;
  if (typeof args === "string" && args.trim()) {
    try {
      args = JSON.parse(args);
    } catch {
      throw invalid(
        "render_conflict",
        `Record '${recordId}': tool call arguments are not JSON.`,
      );
    }
  }

  return [String(fn.name ?? ""), args];
};

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const QWEN35_TOOLS =
  "# Tools\n\nYou have access to the following functions:\n\n<tools>{tools}\n</tools>\n\nIf you choose to call a " +
  "function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n" +
  "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for " +
  "the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n" +
  "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be " +
  "nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide " +
  "optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If " +
  "there is no function call available, answer the question like normal with your current knowledge and do not " +
  "tell the user about function calls\n</IMPORTANT>";
const QWEN38_REASONING =
  "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider " +
  "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const QWEN38_REASONING_EFFORTS: Record<ReasoningEffort, string> = {
  xhigh: QWEN38_REASONING,
  medium: "",
  low:
    "Reasoning effort is set to low. Keep your thinking brief and focused, " +
    "moving directly to the conclusion without unnecessary elaboration.",
};

const isToolResponse = (text: string): boolean =>
  text.startsWith("<tool_response>") && text.endsWith("</tool_response>");

const renderQwen35Content = (message: ChatMessage): string => {
  const { content } = message;
  if (typeof content === "string") return pyStrip(content);
  if (!Array.isArray(content)) return "";
  const out = content
    .map((part) => {
      if (!isRecord(part)) return "";
      if (part.type === "image_url") {
        return "<|vision_start|><|image_pad|><|vision_end|>";
      }

      return typeof part.text === "string" ? part.text : "";
    })
    .join("");

  return pyStrip(out);
};

const renderGemma4UserContent = (
  message: ChatMessage,
  small: boolean,
): string => {
  const { content } = message;
  if (typeof content === "string") return pyStrip(content);
  if (!Array.isArray(content)) return "";

  return content
    .map((part) => {
      if (!isRecord(part)) return "";
      if (part.type === "text") {
        return pyStrip(typeof part.text === "string" ? part.text : "");
      }
      if (part.type === "image_url") return "<|image|>";
      if (part.type === "input_audio" && small) return "<|audio|>";

      return "";
    })
    .join("");
};

const renderGemma4ToolMedia = (
  message: ChatMessage,
  small: boolean,
): string => {
  if (!Array.isArray(message.content)) return "";

  return message.content
    .map((part) => {
      if (!isRecord(part)) return "";
      if (part.type === "image_url") return "<|image|>";
      if (part.type === "input_audio" && small) return "<|audio|>";

      return "";
    })
    .join("");
};

/** templates.py `_render_qwen35`: Qwen3.5 / 3.6 / 3.8's chat_template.jinja. */
const renderQwen35 = (
  recordId: string,
  messages: readonly ChatMessage[],
  options: RenderOptions,
  version: number,
  emit: Emit,
  tools?: ReadonlyArray<Record<string, unknown>>,
): void => {
  const turns = assistantTurns(recordId, messages, options);
  const text = messages.map((m) => renderQwen35Content(m));
  const effort: ReasoningEffort = options.reasoning_effort ?? "xhigh";
  const instructions =
    version >= 38 && enableThinking(turns, options)
      ? QWEN38_REASONING_EFFORTS[effort]
      : "";
  const firstIsSystem = messages[0]?.role === "system";
  const system = firstIsSystem ? (text[0] as string) : "";
  if (tools && tools.length > 0) {
    const listed = tools.map((tool) => `\n${toJson(tool)}`).join("");
    emit(
      `<|im_start|>system\n${instructions ? `${instructions}\n\n` : ""}${QWEN35_TOOLS.replace("{tools}", listed)}${system ? `\n\n${system}` : ""}<|im_end|>\n`,
    );
  } else if (version < 38 && firstIsSystem) {
    emit(`<|im_start|>system\n${system}<|im_end|>\n`);
  } else if (system || instructions) {
    emit(
      `<|im_start|>system\n${[instructions, system].filter(Boolean).join("\n\n")}<|im_end|>\n`,
    );
  }

  let lastQuery = -1;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i]?.role === "user" && !isToolResponse(text[i] as string)) {
      lastQuery = i;
      break;
    }
  }
  if (lastQuery < 0) {
    throw invalid(
      "render_conflict",
      `Record '${recordId}' has no user message.`,
    );
  }
  const n = messages.length;
  messages.forEach((message, i) => {
    const { role } = message;
    if (role === "system") {
      if (i !== 0) {
        throw invalid(
          "render_conflict",
          `Record '${recordId}': a system message must come first (message ${i}).`,
        );
      }
    } else if (role === "user") {
      emit(`<|im_start|>user\n${text[i] as string}<|im_end|>\n`);
    } else if (role === "tool") {
      if (i > 0 && messages[i - 1]?.role !== "tool") emit("<|im_start|>user");
      emit(`\n<tool_response>\n${text[i] as string}\n</tool_response>`);
      if (i === n - 1 || messages[i + 1]?.role !== "tool") emit("<|im_end|>\n");
    } else {
      const turn = turns.get(i) as Turn;
      emit("<|im_start|>assistant\n");
      if (i > lastQuery || options.preserve_thinking || version >= 38) {
        if (turn.trained && turn.reasoning.length > 0) {
          emit("<think>\n");
          emit(`${turn.reasoning}\n</think>\n\n`, true);
        } else {
          emit(`<think>\n${turn.reasoning}\n</think>\n\n`, false);
        }
      }
      const calls = (message.tool_calls ?? []).map((call, k) => {
        const [name, args] = toolCallParts(recordId, call);
        const head = k === 0 ? (turn.content ? "\n\n" : "") : "\n";
        const params = isRecord(args)
          ? Object.entries(args)
              .map(([key, value]) => {
                const shown =
                  typeof value === "string"
                    ? value
                    : version >= 36 ||
                        (typeof value === "object" && value !== null)
                      ? toJson(value)
                      : pyString(value);

                return `<parameter=${key}>\n${shown}\n</parameter>\n`;
              })
              .join("")
          : "";

        return `${head}<tool_call>\n<function=${name}>\n${params}</function>\n</tool_call>`;
      });
      emit(`${turn.content}${calls.join("")}<|im_end|>`, turn.trained);
      emit("\n");
    }
  });
};

/** Jinja's `dictsort`: by key, case-insensitively. */
const dictsort = (value: Record<string, unknown>): Array<[string, unknown]> =>
  Object.entries(value).sort(([a], [b]) => {
    const x = a.toLowerCase();
    const y = b.toLowerCase();

    return x < y ? -1 : x > y ? 1 : 0;
  });

const Q = '<|"|>';

/** Gemma 4's `format_argument` macro. */
const gemmaArg = (value: unknown, escapeKeys = true): string => {
  if (value === null || value === undefined) return "null";
  if (typeof value === "string") return `${Q}${value}${Q}`;
  if (typeof value === "boolean") return value ? "true" : "false";
  if (Array.isArray(value))
    return `[${value.map((v) => gemmaArg(v, escapeKeys)).join(",")}]`;
  if (isRecord(value)) {
    return `{${dictsort(value)
      .map(
        ([k, v]) =>
          `${escapeKeys ? `${Q}${k}${Q}` : k}:${gemmaArg(v, escapeKeys)}`,
      )
      .join(",")}}`;
  }

  return String(value);
};

const quotedList = (items: unknown): string =>
  `[${(Array.isArray(items) ? items : []).map((r) => `${Q}${String(r)}${Q}`).join(",")}]`;

const GEMMA_STANDARD_KEYS = new Set([
  "description",
  "type",
  "properties",
  "required",
  "nullable",
]);

/** Gemma 4's `format_parameters` macro. */
const gemmaParameters = (
  properties: Record<string, unknown>,
  filterKeys = false,
): string =>
  dictsort(properties)
    .filter(([key]) => !(filterKeys && GEMMA_STANDARD_KEYS.has(key)))
    .map(([key, raw]) => {
      const value = isRecord(raw) ? raw : {};
      const kind = String(value.type ?? "").toUpperCase();
      const fields: string[] = [];
      if (value.description)
        fields.push(`description:${Q}${String(value.description)}${Q}`);
      if (kind === "STRING" && value.enum) {
        fields.push(`enum:${gemmaArg(value.enum)}`);
      } else if (
        kind === "ARRAY" &&
        isRecord(value.items) &&
        Object.keys(value.items).length > 0
      ) {
        const parts = dictsort(value.items)
          .filter(([, v]) => v !== null && v !== undefined)
          .map(([itemKey, itemValue]) => {
            if (itemKey === "properties")
              return `properties:{${isRecord(itemValue) ? gemmaParameters(itemValue) : ""}}`;
            if (itemKey === "required")
              return `required:${quotedList(itemValue)}`;
            if (itemKey === "type") {
              return `type:${gemmaArg(
                typeof itemValue === "string"
                  ? itemValue.toUpperCase()
                  : (itemValue as unknown[]).map((t) =>
                      String(t).toUpperCase(),
                    ),
              )}`;
            }

            return `${itemKey}:${gemmaArg(itemValue)}`;
          });
        fields.push(`items:{${parts.join(",")}}`);
      }
      if (value.nullable) fields.push("nullable:true");
      if (kind === "OBJECT") {
        fields.push(
          `properties:{${isRecord(value.properties) ? gemmaParameters(value.properties) : gemmaParameters(value, true)}}`,
        );
        if (Array.isArray(value.required) && value.required.length > 0)
          fields.push(`required:${quotedList(value.required)}`);
      }
      fields.push(`type:${Q}${kind}${Q}`);

      return `${key}:{${fields.join(",")}}`;
    })
    .join(",");

/** Gemma 4's `format_function_declaration` macro. */
const gemmaTool = (tool: Record<string, unknown>): string => {
  const fn = isRecord(tool.function) ? tool.function : {};
  let out = `declaration:${String(fn.name ?? "")}{description:${Q}${String(fn.description ?? "")}${Q}`;
  const params = fn.parameters;
  if (isRecord(params) && Object.keys(params).length > 0) {
    out += ",parameters:{";
    if (
      isRecord(params.properties) &&
      Object.keys(params.properties).length > 0
    )
      out += `properties:{${gemmaParameters(params.properties)}},`;
    if (Array.isArray(params.required) && params.required.length > 0)
      out += `required:${quotedList(params.required)},`;
    if (params.type)
      out += `type:${Q}${String(params.type).toUpperCase()}${Q}}`;
  }
  if ("response" in fn) {
    const response = isRecord(fn.response) ? fn.response : {};
    out += ",response:{";
    if (response.description)
      out += `description:${Q}${String(response.description)}${Q},`;
    if (String(response.type ?? "").toUpperCase() === "OBJECT")
      out += `type:${Q}${String(response.type).toUpperCase()}${Q}}`;
  }

  return pyStrip(`${out}}`);
};

const gemmaStripThinking = (text: string): string =>
  pyStrip(
    text
      .split("<channel|>")
      .map((p) =>
        p.includes("<|channel>") ? (p.split("<|channel>")[0] as string) : p,
      )
      .join(""),
  );

/** templates.py `_render_gemma4`: Gemma 4's chat_template.jinja. */
const renderGemma4 = (
  recordId: string,
  messages: readonly ChatMessage[],
  options: RenderOptions,
  small: boolean,
  emit: Emit,
  tools?: ReadonlyArray<Record<string, unknown>>,
): void => {
  const turns = assistantTurns(recordId, messages, options);
  const thinkingOn = enableThinking(turns, options);
  emit("<bos>");
  const firstIsSystem = messages[0]?.role === "system";
  if (thinkingOn || (tools && tools.length > 0) || firstIsSystem) {
    emit(
      `<|turn>system\n${thinkingOn ? "<|think|>\n" : ""}${firstIsSystem ? pyStrip(messageText(messages[0] as ChatMessage)) : ""}${(tools ?? []).map((t) => `<|tool>${gemmaTool(t)}<tool|>`).join("")}<turn|>\n`,
    );
  }
  const loop = messages
    .map((message, index) => ({ message, index }))
    .slice(firstIsSystem ? 1 : 0);
  let lastUser = -1;
  loop.forEach(({ message }, k) => {
    if (message.role === "user") lastUser = k;
  });
  let finalTrained = -1;
  turns.forEach((t, i) => {
    if (t.trained) finalTrained = Math.max(finalTrained, i);
  });
  let prevRole: string | null = null;
  loop.forEach(({ message, index }, k) => {
    const { role } = message;
    if (role === "tool") return;
    if (role === "system") {
      throw invalid(
        "render_conflict",
        `Record '${recordId}': a system message must come first (message ${index}).`,
      );
    }
    let prevType: string | null = null;
    const turn = turns.get(index);
    const trained = turn?.trained ?? false;
    if (!(role === "assistant" && prevRole === "assistant")) {
      emit(`<|turn>${role === "assistant" ? "model" : role}\n`);
    }
    const calls = role === "assistant" ? (message.tool_calls ?? []) : [];
    if (turn) {
      if (
        turn.reasoning &&
        (k > lastUser || (options.preserve_thinking && calls.length > 0))
      ) {
        emit(`<|channel>thought\n${turn.reasoning}\n<channel|>`, trained);
      } else if (
        index === finalTrained &&
        !turn.reasoning &&
        !small &&
        prevRole !== "assistant"
      ) {
        emit("<|channel>thought\n<channel|>");
      }
    }
    const names: Array<[unknown, string]> = [];
    if (calls.length > 0) {
      const out = calls.map((call) => {
        const [name, args] = toolCallParts(recordId, call);
        names.push([call.id, name]);
        if (args !== null && args !== undefined && !isRecord(args)) {
          throw invalid(
            "render_conflict",
            `Record '${recordId}': tool call arguments must be a JSON object.`,
          );
        }
        const body = dictsort(isRecord(args) ? args : {})
          .map(([key, v]) => `${key}:${gemmaArg(v, false)}`)
          .join(",");

        return `<|tool_call>call:${name}{${body}}<tool_call|>`;
      });
      emit(out.join(""), trained);
      prevType = "tool_call";
    }
    let answered = false;
    if (calls.length > 0) {
      for (let j = index + 1; j < messages.length; j += 1) {
        const follow = messages[j] as ChatMessage;
        if (follow.role !== "tool") break;
        let name = follow.name || "unknown";
        for (const [id, callName] of names) {
          if (id === follow.tool_call_id) name = callName;
        }
        emit("<|tool_response>", trained);
        emit(
          `response:${name}{value:${gemmaArg(messageText(follow), false)}}<tool_response|>${renderGemma4ToolMedia(follow, small)}`,
        );
        answered = true;
        prevType = "tool_response";
      }
    }
    const content = turn
      ? gemmaStripThinking(turn.content)
      : renderGemma4UserContent(message, small);
    const nextRole =
      loop.slice(k + 1).find(({ message: m }) => m.role !== "tool")?.message
        .role ?? null;
    const continues =
      role === "assistant" &&
      nextRole === "assistant" &&
      (calls.length === 0 || answered);
    emit(content, trained);
    if (prevType === "tool_call" && !answered) {
      emit("<|tool_response>", trained);
    } else if (!continues && !(answered && !content && nextRole === null)) {
      emit("<turn|>", trained);
      emit("\n");
    }
    prevRole = role;
  });
};

/** Special tokens count one each; the rest of a piece is estimated by characters. */
const SPECIAL_TOKEN =
  /<\|[a-z_"]*\|?>|<[a-z_]+\|>|<bos>|<\/?think>|<\/?tool_call>|<\/?tool_response>/g;

/**
 * The trainer's chat rendering (templates.py `render_chat`: the Qwen3
 * template, or Qwen3.5/3.6/3.8 and Gemma 4 by `templateRevision`): the same
 * text and the same trained spans, so the preview shows what trains. Thinking follows it too: reasoning is `reasoning_content` or
 * what comes before a `</think>`; the turns after the last user query keep it
 * (the final answer gets an empty think block without), earlier turns lose
 * it unless `preserve_thinking`. Token counts are estimates (framing exact,
 * text by characters); the trainer tokenizes for real.
 * server/api/test/trainer-parity.test.ts holds it to the trainer.
 */
export const renderMessages = (
  recordId: string,
  messages: readonly ChatMessage[],
  options: RenderOptions,
  tools?: ReadonlyArray<Record<string, unknown>>,
): {
  record_id: string;
  template_revision: string;
  total_tokens: number;
  trained_tokens: number;
  trained_fraction: number;
  spans: Array<{ text: string; trained: boolean; tokens: number }>;
} => {
  const spans: Array<{ text: string; trained: boolean; tokens: number }> = [];
  const emit = (text: string, tokens: number, trained = false) => {
    if (!text) return;
    const last = spans.at(-1);
    if (last && last.trained === trained) {
      last.text += text;
      last.tokens += tokens;
    } else {
      spans.push({ text, trained, tokens });
    }
  };
  const estimate = (text: string) =>
    estimateTextTokens(text, options.charsPerToken);
  const conflict = (detail: string) =>
    invalid("render_conflict", `Record '${recordId}' ${detail}`);

  const version = QWEN35_REVISIONS[options.templateRevision];
  const small = GEMMA4_REVISIONS[options.templateRevision];
  if (version !== undefined || small !== undefined) {
    const estimated: Emit = (text, trained = false) => {
      const imageHits = text.match(/<\|image_pad\|>|<\|image\|>/g)?.length ?? 0;
      const audioHits = text.match(/<\|audio\|>/g)?.length ?? 0;
      const specials =
        (text.match(SPECIAL_TOKEN)?.length ?? 0) - imageHits - audioHits;
      emit(
        text,
        specials +
          imageHits * ESTIMATED_TOKENS_PER_IMAGE +
          audioHits * ESTIMATED_TOKENS_PER_AUDIO +
          estimate(text.replace(SPECIAL_TOKEN, "")),
        trained,
      );
    };
    if (version !== undefined) {
      renderQwen35(recordId, messages, options, version, estimated, tools);
    } else {
      renderGemma4(
        recordId,
        messages,
        options,
        small as boolean,
        estimated,
        tools,
      );
    }

    return summarize(recordId, options.templateRevision, spans);
  }

  const first = messages[0];
  if (tools && tools.length > 0) {
    const intro = first?.role === "system" ? `${messageText(first)}\n\n` : "";
    const body =
      `${intro}# Tools\n\nYou may call one or more functions to assist with the user query.\n\n` +
      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>" +
      tools.map((tool) => `\n${toJson(tool)}`).join("") +
      "\n</tools>\n\nFor each function call, return a json object with function name and " +
      "arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n" +
      '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>';
    emit(
      `<|im_start|>system\n${body}<|im_end|>\n`,
      HEADER_TOKENS + estimate(body) + 2,
    );
  } else if (first?.role === "system") {
    const body = messageText(first);
    emit(
      `<|im_start|>system\n${body}<|im_end|>\n`,
      HEADER_TOKENS + estimate(body) + 2,
    );
  }

  const lastQuery = lastQueryIndex(messages);
  let lastAssistant = -1;
  messages.forEach((m, i) => {
    if (m.role === "assistant") lastAssistant = i;
  });
  const n = messages.length;
  messages.forEach((message, i) => {
    const { role } = message;
    if (message.train === true && role !== "assistant") {
      throw invalid(
        "render_conflict",
        `Record '${recordId}': only assistant turns can be trained (message ${i} is '${role}').`,
      );
    }
    if (role === "user" || (role === "system" && i !== 0)) {
      const body = messageText(message);
      emit(
        `<|im_start|>${role}\n${body}<|im_end|>\n`,
        HEADER_TOKENS + estimate(body) + 2,
      );
    } else if (role === "tool") {
      const body = messageText(message);
      if (i === 0 || messages[i - 1]?.role !== "tool")
        emit("<|im_start|>user", 2);
      emit(`\n<tool_response>\n${body}\n</tool_response>`, estimate(body) + 5);
      if (i === n - 1 || messages[i + 1]?.role !== "tool")
        emit("<|im_end|>\n", 2);
    } else if (role === "assistant") {
      const trained =
        message.train ??
        (options.train_on === "all_assistant" || i === lastAssistant);
      const [reasoning, content] = splitReasoning(message);
      const hasReasoning = reasoning.trim().length > 0;
      if (trained && options.thinking === "off" && hasReasoning) {
        throw conflict(`message ${i} contains reasoning but thinking='off'.`);
      }
      if (trained && options.thinking === "on" && !hasReasoning) {
        throw conflict(
          `message ${i} has no <think> reasoning but thinking='on'.`,
        );
      }
      emit("<|im_start|>assistant\n", HEADER_TOKENS);
      const showThink =
        (i > lastQuery && (i === n - 1 || reasoning.length > 0)) ||
        (options.preserve_thinking && hasReasoning);
      let body = content;
      if (showThink) {
        const think = stripNewlines(reasoning, "both");
        emit(
          `<think>\n${think}\n</think>\n\n`,
          4 + estimate(think),
          trained && hasReasoning,
        );
        body = stripNewlines(content, "start");
      }
      const answer =
        body + toolCallsText(recordId, message.tool_calls, content);
      emit(`${answer}<|im_end|>`, estimate(answer) + 1, trained);
      emit("\n", 1);
    }
  });

  return summarize(recordId, options.templateRevision, spans);
};

type Span = { text: string; trained: boolean; tokens: number };

const summarize = (
  recordId: string,
  templateRevision: string,
  spans: Span[],
) => {
  const totalTokens = spans.reduce((sum, s) => sum + s.tokens, 0);
  const trainedTokens = spans.reduce(
    (sum, s) => sum + (s.trained ? s.tokens : 0),
    0,
  );

  return {
    record_id: recordId,
    template_revision: templateRevision,
    total_tokens: totalTokens,
    trained_tokens: trainedTokens,
    trained_fraction: totalTokens > 0 ? trainedTokens / totalTokens : 0,
    spans,
  };
};

const textOf = (value: unknown): string =>
  typeof value === "string"
    ? value
    : Array.isArray(value)
      ? value.map((m) => messageText(m as ChatMessage)).join("\n")
      : value === undefined
        ? ""
        : JSON.stringify(value);

export const estimateRecordTokens = (
  record: DatasetRecord,
  options: RenderOptions,
): { total: number; trained: number } => {
  const conversation = recordConversation(record);
  if (conversation.length > 0) {
    const rendered = renderMessages(
      record.id ?? "record",
      conversation,
      options,
      record.tools,
    );

    return { total: rendered.total_tokens, trained: rendered.trained_tokens };
  }

  const text = [
    textOf(record.prompt),
    textOf(record.chosen),
    textOf(record.rejected),
    record.query ?? "",
    record.positive ?? "",
    ...(record.negatives ?? []),
    record.state === undefined ? "" : JSON.stringify(record.state),
    record.expected_output === undefined
      ? ""
      : JSON.stringify(record.expected_output),
  ].join("\n");
  const total = Math.max(16, estimateTextTokens(text, options.charsPerToken));

  return { total, trained: Math.max(8, Math.round(total * 0.4)) };
};

export const estimateEmbeddingRecordTokens = (
  record: DatasetRecord,
  options: {
    charsPerToken?: number | undefined;
    maxSeqLen: number;
    queryPrefix?: string | undefined;
    docPrefix?: string | undefined;
  },
): { total: number; trained: number; truncated: number } | null => {
  const rawQuery =
    record.query !== undefined
      ? record.query
      : typeof record.prompt === "string"
        ? record.prompt
        : undefined;
  const rawPositive =
    typeof record.positive === "string" ? record.positive : undefined;
  if (
    typeof rawQuery !== "string" ||
    !rawQuery.trim() ||
    !rawPositive?.trim()
  ) {
    return null;
  }

  const qPrefix = options.queryPrefix ?? "";
  const dPrefix = options.docPrefix ?? "";
  const texts = [
    `${qPrefix}${rawQuery}`,
    `${dPrefix}${rawPositive}`,
    ...(record.negatives ?? [])
      .filter(
        (n): n is string =>
          typeof n === "string" && n.trim().length > 0 && n !== rawPositive,
      )
      .map((n) => `${dPrefix}${n}`),
  ];

  let total = 0;
  let truncated = 0;
  for (const text of texts) {
    const raw = estimateTextTokens(text, options.charsPerToken) + 2;
    total += Math.min(raw, options.maxSeqLen);
    if (raw > options.maxSeqLen) truncated += 1;
  }

  return { total, trained: total, truncated };
};

/** Tokens of a prompt rendered with the generation header (the trainer's `encode_prompt`). */
export const promptTokens = (
  prompt: readonly ChatMessage[],
  options: RenderOptions,
): number =>
  renderMessages("prompt", prompt, { ...options, train_on: "last" })
    .total_tokens + GENERATION_HEADER_TOKENS;
