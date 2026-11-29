import { useEffect, useState } from "react";

import type { EvalTrajectory } from "@sdk/generated/models.js";

import { compact, int } from "../lib/format.js";
import { IconChevron, IconRefresh } from "./icons.js";
import { Badge, Banner, type Tone } from "./ui.js";

const PREVIEW_CHARS = 1_500;
const MAX_CHARS = 100_000;

export interface ParsedToolCall {
  id: string | null;
  name: string;
  argumentsText: string;
}

export interface ParsedTrajectoryMessage {
  role: string;
  content: string;
  reasoning: string | null;
  toolCalls: ParsedToolCall[];
  toolName: string | null;
  toolCallId: string | null;
}

const isRecord = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === "object" && !Array.isArray(v);

const asText = (c: unknown): string => {
  if (typeof c === "string") return c;
  if (Array.isArray(c)) {
    return c
      .map((p) => (isRecord(p) && "text" in p ? String(p.text ?? "") : typeof p === "string" ? p : JSON.stringify(p)))
      .join("");
  }
  if (c === null || c === undefined) return "";
  return JSON.stringify(c, null, 2);
};

const prettyJson = (value: unknown): string => {
  if (typeof value === "string") {
    const trimmed = value.trim();
    if ((trimmed.startsWith("{") && trimmed.endsWith("}")) || (trimmed.startsWith("[") && trimmed.endsWith("]"))) {
      try {
        return JSON.stringify(JSON.parse(trimmed), null, 2);
      } catch {
        return value;
      }
    }
    return value;
  }
  if (value === null || value === undefined) return "";
  return JSON.stringify(value, null, 2);
};

const parseToolCall = (raw: unknown): ParsedToolCall => {
  if (!isRecord(raw)) return { id: null, name: "tool", argumentsText: asText(raw) };
  const fn = isRecord(raw.function) ? raw.function : null;
  const name = typeof fn?.name === "string" ? fn.name : typeof raw.name === "string" ? raw.name : "tool";
  const id = typeof raw.id === "string" ? raw.id : null;
  const args = fn && "arguments" in fn ? fn.arguments : raw.arguments;
  return { id, name, argumentsText: prettyJson(args) };
};

export const parseTrajectoryMessage = (msg: Record<string, unknown>): ParsedTrajectoryMessage => {
  const role = typeof msg.role === "string" && msg.role ? msg.role : "message";
  const content = asText(msg.content);
  const rawReasoning = msg.reasoning_content ?? msg.reasoningContent;
  const reasoning = typeof rawReasoning === "string" && rawReasoning.length > 0 ? rawReasoning : null;
  const rawCalls = msg.tool_calls ?? msg.toolCalls;
  const toolCalls = Array.isArray(rawCalls) ? rawCalls.map(parseToolCall) : [];
  const toolName = typeof msg.name === "string" && msg.name ? msg.name : null;
  const rawCallId = msg.tool_call_id ?? msg.toolCallId;
  const toolCallId = typeof rawCallId === "string" && rawCallId ? rawCallId : null;
  return { role, content, reasoning, toolCalls, toolName, toolCallId };
};

/** Accepts either camelCase SDK-decoded or snake_case S3 wire trajectory JSON. */
export const normalizeTrajectory = (raw: unknown): EvalTrajectory => {
  if (!isRecord(raw) || !Array.isArray(raw.messages)) throw new Error("Invalid trajectory payload.");
  const messages = raw.messages.filter(isRecord);
  const turns = typeof raw.turns === "number" && Number.isFinite(raw.turns) ? raw.turns : 0;
  const rawReason = raw.finishReason ?? raw.finish_reason;
  const finishReason = typeof rawReason === "string" && rawReason ? rawReason : "unknown";
  const policy = isRecord(raw.policy) ? raw.policy : undefined;
  const error = typeof raw.error === "string" ? raw.error : null;
  return {
    messages,
    turns,
    finishReason,
    ...(policy ? { policy } : {}),
    error,
  };
};

export const finishReasonTone = (reason: string): Tone => {
  if (reason === "stop" || reason === "done") return "green";
  if (reason === "length" || reason === "max_turns" || reason === "context_full") return "amber";
  if (reason === "error" || reason === "timeout") return "red";
  return "";
};

const ROLE_TONE: Record<string, Tone> = {
  system: "",
  user: "blue",
  assistant: "accent",
  tool: "amber",
};

const isSafeFetchUrl = (url: string): boolean => {
  if (url.startsWith("/") && !url.startsWith("//")) return true;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
};

const ClampedText = ({ text, mono }: { text: string; mono?: boolean }) => {
  const [expanded, setExpanded] = useState(false);
  const long = text.length > PREVIEW_CHARS || text.split("\n", 12).length > 11;
  const shown = text.slice(0, expanded ? MAX_CHARS : PREVIEW_CHARS);
  return (
    <div className="traj-text-wrap">
      {mono ? (
        <pre className={`traj-pre${long && !expanded ? " clamped" : ""}`}>
          {shown}
          {text.length > shown.length ? "…" : ""}
        </pre>
      ) : (
        <div className={`traj-text${long && !expanded ? " clamped" : ""}`}>
          {shown}
          {text.length > shown.length ? "…" : ""}
        </div>
      )}
      {long && (
        <button type="button" className="btn ghost sm traj-more" aria-expanded={expanded} onClick={() => setExpanded((v) => !v)}>
          {expanded ? "Show less" : `Show all ${text.length > 9_999 ? compact(text.length) : int(text.length)} characters`}
        </button>
      )}
    </div>
  );
};

const TrajectoryMessageRow = ({ message }: { message: ParsedTrajectoryMessage }) => {
  const [showThinking, setShowThinking] = useState(false);
  const isTool = message.role === "tool";
  const toolContent = isTool ? prettyJson(message.content) : message.content;

  return (
    <div className={`traj-msg role-${message.role}`}>
      <div className="traj-msg-meta">
        <Badge tone={ROLE_TONE[message.role] ?? ""}>{message.role}</Badge>
        {message.toolName && <span className="chip mono">{message.toolName}</span>}
        {message.toolCallId && <span className="faint mono small" title={message.toolCallId}>{message.toolCallId}</span>}
      </div>
      <div className="traj-msg-body">
        {message.reasoning && (
          <div className="traj-thinking">
            <button type="button" className="btn ghost sm" aria-expanded={showThinking} onClick={() => setShowThinking((v) => !v)}>
              <IconChevron className={`traj-chev${showThinking ? " open" : ""}`} width={12} height={12} />
              {showThinking ? "Hide reasoning" : `Reasoning (${compact(message.reasoning.length)} chars)`}
            </button>
            {showThinking && <ClampedText text={message.reasoning} />}
          </div>
        )}
        {toolContent && <ClampedText text={toolContent} mono={isTool} />}
        {message.toolCalls.length > 0 && (
          <div className="traj-calls">
            {message.toolCalls.map((call, idx) => (
              <div key={call.id ?? `${call.name}-${idx}`} className="traj-call">
                <div className="traj-call-head">
                  <span className="mono">{call.name}</span>
                  {call.id && <span className="faint mono small">{call.id}</span>}
                </div>
                {call.argumentsText && <ClampedText text={call.argumentsText} mono />}
              </div>
            ))}
          </div>
        )}
        {!toolContent && !message.reasoning && message.toolCalls.length === 0 && <span className="faint small">(empty message)</span>}
      </div>
    </div>
  );
};

export interface TrajectoryViewerProps {
  trajectory?: EvalTrajectory | null | undefined;
  trajectoryUrl?: string | null | undefined;
  fetchImpl?: typeof fetch | undefined;
}

export const TrajectoryViewer = ({ trajectory, trajectoryUrl, fetchImpl }: TrajectoryViewerProps) => {
  const [open, setOpen] = useState(false);
  const [loaded, setLoaded] = useState<EvalTrajectory | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    setLoaded(null);
    setError(null);
    setLoading(false);
  }, [trajectoryUrl]);

  const active = trajectory ?? loaded;

  useEffect(() => {
    if (!open || active || !trajectoryUrl) return;
    if (!isSafeFetchUrl(trajectoryUrl)) {
      setError("Refused to load trajectory from an unsupported URL.");
      return;
    }
    const ctrl = new AbortController();
    const doFetch = fetchImpl ?? ((input: RequestInfo | URL, init?: RequestInit) => globalThis.fetch(input, init));
    setLoading(true);
    setError(null);
    doFetch(trajectoryUrl, { signal: ctrl.signal, credentials: "omit" })
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status} loading trajectory`);
        return normalizeTrajectory(await res.json());
      })
      .then((traj) => {
        if (ctrl.signal.aborted) return;
        setLoaded(traj);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (ctrl.signal.aborted) return;
        setError(err instanceof Error ? err.message : String(err));
        setLoading(false);
      });
    return () => ctrl.abort();
  }, [open, active, trajectoryUrl, fetchImpl, attempt]);

  if (!trajectory && !trajectoryUrl) return null;

  const summaryTraj = active;
  const policyLabel = summaryTraj?.policy && typeof summaryTraj.policy.label === "string" ? summaryTraj.policy.label : null;
  const policyStep = summaryTraj?.policy && typeof summaryTraj.policy.step === "number" ? summaryTraj.policy.step : null;

  return (
    <div className="traj">
      <div className="traj-bar">
        <button type="button" className="btn ghost sm traj-toggle" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
          <IconChevron className={`traj-chev${open ? " open" : ""}`} width={12} height={12} />
          {open ? "Hide trajectory" : "Show trajectory"}
        </button>
        {summaryTraj ? (
          <div className="chips">
            <span className="chip">
              <b>{int(summaryTraj.turns)}</b> {summaryTraj.turns === 1 ? "turn" : "turns"}
            </span>
            <Badge tone={finishReasonTone(summaryTraj.finishReason)}>{summaryTraj.finishReason}</Badge>
            {policyLabel && (
              <span className="chip mono">
                {policyLabel}
                {policyStep !== null ? ` @step ${int(policyStep)}` : ""}
              </span>
            )}
            {summaryTraj.error && <Badge tone="red">error</Badge>}
          </div>
        ) : (
          <span className="chip">remote trajectory</span>
        )}
      </div>

      {open && (
        <div className="traj-panel">
          {loading && (
            <div className="traj-loading muted small" role="status">
              <span className="spinner" /> Loading trajectory…
            </div>
          )}
          {error && (
            <Banner
              tone="error"
              action={
                <button type="button" className="btn sm" onClick={() => setAttempt((n) => n + 1)}>
                  <IconRefresh /> Retry
                </button>
              }
            >
              Couldn&apos;t load trajectory: {error}
            </Banner>
          )}
          {summaryTraj && (
            <>
              {summaryTraj.error && <Banner tone="error">{summaryTraj.error}</Banner>}
              {summaryTraj.messages.length === 0 ? (
                <div className="muted small">No messages recorded.</div>
              ) : (
                <div className="traj-messages">
                  {summaryTraj.messages.map((m, idx) => (
                    <TrajectoryMessageRow key={idx} message={parseTrajectoryMessage(m)} />
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
};
