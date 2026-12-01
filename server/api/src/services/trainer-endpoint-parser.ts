import { randomBytes } from "node:crypto";

export interface ParsedToolCall {
  id: string;
  type: "function";
  function: {
    name: string;
    arguments: string;
  };
}

export type StreamTagEvent =
  | { kind: "reasoning"; text: string }
  | { kind: "content"; text: string }
  | { kind: "tool_call"; call: ParsedToolCall };

export interface ParsedAssistantOutput {
  reasoning: string;
  content: string;
  toolCalls: ParsedToolCall[];
  malformedToolCall: boolean;
}

const THINK_OPEN = "<think>";
const THINK_CLOSE = "</think>";
const GEMMA_THOUGHT_OPEN = "<|channel>thought";
const GEMMA_THOUGHT_CLOSE = "<channel|>";
const TOOL_OPEN = "<tool_call>";
const TOOL_CLOSE = "</tool_call>";
const STOP_MARKERS = [
  "<|im_end|>",
  "<|endoftext|>",
  "<turn|>",
  "<|tool_response>",
] as const;

export const generateToolCallId = (prefix: "call_" | "toolu_"): string =>
  prefix === "toolu_"
    ? `toolu_${randomBytes(8).toString("hex")}`
    : `call_${randomBytes(6).toString("hex")}`;

const partialTagSuffix = (text: string, tags: readonly string[]): number => {
  let maxTag = 0;
  for (const tag of tags) {
    if (tag.length > maxTag) maxTag = tag.length;
  }
  const maxLen = Math.min(text.length, maxTag - 1);
  for (let k = maxLen; k >= 1; k -= 1) {
    const suffix = text.slice(text.length - k);
    for (const tag of tags) {
      if (tag.length > k && tag.startsWith(suffix)) {
        return k;
      }
    }
  }

  return 0;
};

const stripLeadingNewlines = (text: string): string => text.replace(/^\n+/, "");

const splitTrailingNewlines = (text: string): [string, string] => {
  let i = text.length;
  while (i > 0 && text.charCodeAt(i - 1) === 10) i -= 1;

  return [text.slice(0, i), text.slice(i)];
};

const parseToolCallBody = (
  rawBody: string,
  idPrefix: "call_" | "toolu_",
): ParsedToolCall | null => {
  const stripped = rawBody.trim();
  if (!stripped) return null;

  // 1. Qwen3 JSON form: {"name": "...", "arguments": {...}}
  try {
    const parsed: unknown = JSON.parse(stripped);
    if (
      parsed &&
      typeof parsed === "object" &&
      !Array.isArray(parsed) &&
      typeof (parsed as Record<string, unknown>).name === "string" &&
      Boolean((parsed as Record<string, unknown>).name) &&
      typeof (parsed as Record<string, unknown>).arguments === "object" &&
      (parsed as Record<string, unknown>).arguments !== null &&
      !Array.isArray((parsed as Record<string, unknown>).arguments)
    ) {
      const obj = parsed as {
        name: string;
        arguments: Record<string, unknown>;
      };
      const head = `{"name": ${JSON.stringify(obj.name)}, "arguments": `;
      let argsStr = JSON.stringify(obj.arguments);
      if (stripped.startsWith(head) && stripped.endsWith("}")) {
        const candidate = stripped.slice(head.length, -1);
        try {
          JSON.parse(candidate);
          argsStr = candidate;
        } catch {
          // fall back to canonical JSON
        }
      }

      return {
        id: generateToolCallId(idPrefix),
        type: "function",
        function: { name: obj.name, arguments: argsStr },
      };
    }
  } catch {
    // try Qwen3.5 XML form below
  }

  // 2. Qwen3.5+ XML form: <function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>
  if (stripped.startsWith("<function=") && stripped.includes("</function>")) {
    const afterPrefix = stripped.slice("<function=".length);
    const nl = afterPrefix.indexOf("\n");
    if (nl < 0) return null;
    const header = afterPrefix.slice(0, nl);
    if (!header.endsWith(">") || header.length < 2) return null;
    const name = header.slice(0, -1);
    const rest = afterPrefix.slice(nl + 1);
    const endFn = rest.lastIndexOf("</function>");
    if (endFn < 0) return null;
    let body = rest.slice(0, endFn);
    const args: Record<string, unknown> = {};
    while (body.length > 0) {
      const trimmed = stripLeadingNewlines(body);
      if (!trimmed) break;
      if (!trimmed.startsWith("<parameter=")) return null;
      const afterParam = trimmed.slice("<parameter=".length);
      const knl = afterParam.indexOf("\n");
      if (knl < 0) return null;
      const keyHdr = afterParam.slice(0, knl);
      if (!keyHdr.endsWith(">") || keyHdr.length < 2) return null;
      const key = keyHdr.slice(0, -1);
      const afterKey = afterParam.slice(knl + 1);
      const vsep = afterKey.indexOf("\n</parameter>");
      if (vsep < 0) return null;
      const rawVal = afterKey.slice(0, vsep);
      body = afterKey.slice(vsep + "\n</parameter>".length);
      try {
        args[key] = JSON.parse(rawVal);
      } catch {
        args[key] = rawVal;
      }
    }

    return {
      id: generateToolCallId(idPrefix),
      type: "function",
      function: { name, arguments: JSON.stringify(args) },
    };
  }

  return null;
};

export interface StreamTagParserOptions {
  startInThink?: boolean | undefined;
  idPrefix?: "call_" | "toolu_" | undefined;
  stopSequences?: readonly string[] | undefined;
}

/**
 * Unified incremental parser shared between streaming and non-streaming responses.
 * Splits model output into `reasoning`, `content`, and structured `tool_call` events
 * without ever leaking raw `<think>` or `<tool_call>` markup (including on `max_tokens` truncation).
 */
export class StreamTagParser {
  private state:
    | "think_open_check"
    | "think"
    | "gemma_think"
    | "content"
    | "tool_call";
  private buf = "";
  private thinkStripLeadingNl = true;
  private thinkPendingNl = "";
  private skipLeadingNl = false;
  private contentPendingNl = "";
  private readonly idPrefix: "call_" | "toolu_";
  private readonly stopSequences: readonly string[];
  private readonly contentTags: readonly string[];
  readonly toolCalls: ParsedToolCall[] = [];
  malformedToolCall = false;

  constructor(options: StreamTagParserOptions = {}) {
    this.state = options.startInThink ? "think_open_check" : "content";
    this.idPrefix = options.idPrefix ?? "call_";
    this.stopSequences = (options.stopSequences ?? []).filter(
      (s) => s.length > 0,
    );
    this.contentTags = [
      THINK_OPEN,
      THINK_CLOSE,
      GEMMA_THOUGHT_OPEN,
      GEMMA_THOUGHT_CLOSE,
      TOOL_OPEN,
      ...STOP_MARKERS,
      ...this.stopSequences,
    ];
  }

  private emitReasoning(text: string, events: StreamTagEvent[]): void {
    if (!text) return;
    let cur = text;
    if (this.thinkStripLeadingNl) {
      cur = stripLeadingNewlines(cur);
      if (!cur) return;
      this.thinkStripLeadingNl = false;
    }
    const [stripped, trailing] = splitTrailingNewlines(cur);
    if (stripped) {
      const out = this.thinkPendingNl + stripped;
      this.thinkPendingNl = trailing;
      events.push({ kind: "reasoning", text: out });
    } else {
      this.thinkPendingNl += trailing;
    }
  }

  private emitContent(text: string, events: StreamTagEvent[]): void {
    if (!text) return;
    const [stripped, trailing] = splitTrailingNewlines(text);
    if (stripped) {
      const out = this.contentPendingNl + stripped;
      this.contentPendingNl = trailing;
      events.push({ kind: "content", text: out });
    } else {
      this.contentPendingNl += trailing;
    }
  }

  feed(chunk: string): StreamTagEvent[] {
    if (!chunk) return [];
    this.buf += chunk;
    const events: StreamTagEvent[] = [];

    while (this.buf.length > 0) {
      if (this.state === "think_open_check") {
        if (this.buf.startsWith(THINK_OPEN)) {
          this.buf = this.buf.slice(THINK_OPEN.length);
          this.state = "think";
          this.thinkStripLeadingNl = true;
          continue;
        }
        if (THINK_OPEN.startsWith(this.buf)) {
          break;
        }
        this.state = "think";
        this.thinkStripLeadingNl = true;
        continue;
      }

      if (this.state === "think" || this.state === "gemma_think") {
        const closeTag =
          this.state === "gemma_think" ? GEMMA_THOUGHT_CLOSE : THINK_CLOSE;
        const closeTags = [closeTag, ...STOP_MARKERS];
        let bestPos = -1;
        let bestTag = "";
        for (const tag of closeTags) {
          const p = this.buf.indexOf(tag);
          if (p >= 0 && (bestPos < 0 || p < bestPos)) {
            bestPos = p;
            bestTag = tag;
          }
        }
        if (bestPos >= 0) {
          this.emitReasoning(this.buf.slice(0, bestPos), events);
          this.thinkPendingNl = "";
          this.buf = this.buf.slice(bestPos + bestTag.length);
          if (bestTag === closeTag) {
            this.state = "content";
            this.skipLeadingNl = true;
          }
          continue;
        }
        const hold = partialTagSuffix(this.buf, closeTags);
        const safe = hold > 0 ? this.buf.slice(0, -hold) : this.buf;
        this.buf = hold > 0 ? this.buf.slice(-hold) : "";
        this.emitReasoning(safe, events);
        break;
      }

      if (this.state === "tool_call") {
        const pos = this.buf.indexOf(TOOL_CLOSE);
        if (pos >= 0) {
          const rawBody = this.buf.slice(0, pos);
          this.buf = this.buf.slice(pos + TOOL_CLOSE.length);
          const tc = parseToolCallBody(rawBody, this.idPrefix);
          if (tc) {
            this.toolCalls.push(tc);
            events.push({ kind: "tool_call", call: tc });
          } else {
            this.malformedToolCall = true;
          }
          this.state = "content";
          this.skipLeadingNl = true;
          continue;
        }
        break;
      }

      // content state
      if (this.skipLeadingNl) {
        this.buf = stripLeadingNewlines(this.buf);
        if (!this.buf) break;
        this.skipLeadingNl = false;
      }
      let bestPos = -1;
      let bestTag = "";
      for (const tag of this.contentTags) {
        const p = this.buf.indexOf(tag);
        if (p >= 0 && (bestPos < 0 || p < bestPos)) {
          bestPos = p;
          bestTag = tag;
        }
      }
      if (bestPos >= 0) {
        const before = this.buf.slice(0, bestPos);
        this.buf = this.buf.slice(bestPos + bestTag.length);
        if (bestTag === TOOL_OPEN) {
          this.emitContent(before, events);
          if (this.contentPendingNl.endsWith("\n")) {
            this.contentPendingNl = this.contentPendingNl.slice(0, -1);
          }
          if (this.contentPendingNl) {
            events.push({ kind: "content", text: this.contentPendingNl });
            this.contentPendingNl = "";
          }
          this.state = "tool_call";
        } else if (bestTag === THINK_OPEN || bestTag === GEMMA_THOUGHT_OPEN) {
          this.emitContent(before, events);
          if (this.contentPendingNl) {
            events.push({ kind: "content", text: this.contentPendingNl });
            this.contentPendingNl = "";
          }
          this.state = bestTag === GEMMA_THOUGHT_OPEN ? "gemma_think" : "think";
          this.thinkStripLeadingNl = true;
          this.thinkPendingNl = "";
        } else if (bestTag === THINK_CLOSE || bestTag === GEMMA_THOUGHT_CLOSE) {
          this.emitContent(before, events);
          this.skipLeadingNl = true;
        } else {
          // Stop marker or matched stop_sequence: emit preceding text and drop the marker.
          this.emitContent(before, events);
        }
        continue;
      }

      const hold = partialTagSuffix(this.buf, this.contentTags);
      const safe = hold > 0 ? this.buf.slice(0, -hold) : this.buf;
      this.buf = hold > 0 ? this.buf.slice(-hold) : "";
      this.emitContent(safe, events);
      break;
    }

    return events;
  }

  finish(): StreamTagEvent[] {
    const events: StreamTagEvent[] = [];
    if (
      this.state === "think" ||
      this.state === "gemma_think" ||
      this.state === "think_open_check"
    ) {
      let rem = this.thinkPendingNl + this.buf;
      this.thinkPendingNl = "";
      this.buf = "";
      if (this.thinkStripLeadingNl) {
        rem = stripLeadingNewlines(rem);
      }
      const [stripped] = splitTrailingNewlines(rem);
      if (stripped) {
        events.push({ kind: "reasoning", text: stripped });
      }
    } else if (this.state === "content") {
      const rem = this.contentPendingNl + this.buf;
      this.contentPendingNl = "";
      this.buf = "";
      if (rem && !(this.toolCalls.length > 0 && !rem.trim())) {
        events.push({ kind: "content", text: rem });
      }
    } else if (this.state === "tool_call") {
      if (this.buf.trim()) {
        this.malformedToolCall = true;
      }
      this.buf = "";
    }

    return events;
  }
}

export const parseCompletionText = (
  rawText: string,
  options: StreamTagParserOptions = {},
): ParsedAssistantOutput => {
  const parser = new StreamTagParser(options);
  const events = [...parser.feed(rawText), ...parser.finish()];
  let reasoning = "";
  let content = "";
  for (const ev of events) {
    if (ev.kind === "reasoning") reasoning += ev.text;
    else if (ev.kind === "content") content += ev.text;
  }

  return {
    reasoning,
    content,
    toolCalls: parser.toolCalls,
    malformedToolCall: parser.malformedToolCall,
  };
};

export const missingSuffix = (
  finalText: string,
  emittedText: string,
): string => {
  if (!finalText) return "";
  if (!emittedText) return finalText;
  if (finalText.startsWith(emittedText)) {
    return finalText.slice(emittedText.length);
  }
  const trimmedFinal = stripLeadingNewlines(finalText);
  const trimmedEmitted = stripLeadingNewlines(emittedText);
  if (
    trimmedFinal.length > trimmedEmitted.length &&
    trimmedFinal.startsWith(trimmedEmitted)
  ) {
    return trimmedFinal.slice(trimmedEmitted.length);
  }

  return "";
};
