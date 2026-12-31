"""Context compaction for long-horizon multi-turn agent rollouts.

When a multi-turn trajectory grows close to the model's context window, :class:`ContextCompactor`
shrinks older history while keeping the system prompt, initial user task and most recent turns
intact. Wired into :class:`grad.ToolsEnvironment` (or any :class:`grad.Environment`), compaction
starts a clean new :class:`grad.TokenSegment` (incrementing ``compaction_resets`` and ``resets``)
so every generated token keeps exact token-aligned ``sampling_logprobs`` for RL.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "CompactionResult",
    "CompactionStrategy",
    "ContextCompactor",
    "estimate_tokens",
]

CompactionStrategy = Literal["truncate_tools", "sliding_window", "summarize"]
_VALID_STRATEGIES = frozenset({"truncate_tools", "sliding_window", "summarize"})
_MEDIA_PART_TOKENS = 256
_COMPACTED_TOOL_PREFIX = "[compacted tool output: "
_COMPACTED_SUMMARY_PREFIX = "[Conversation summary]\n"
_COMPACTED_HISTORY_PREFIX = "[Conversation history compacted:"
_COMPACTED_SUMMARY_PREFIXES = (_COMPACTED_SUMMARY_PREFIX, _COMPACTED_HISTORY_PREFIX)
_COMPACTED_MARKER_RE = re.compile(
    r"\[Conversation history compacted: (\d+) earlier messages "
    r"\((\d+) assistant turns, (\d+) tool results(?:; tools used: ([^\]]+))?\) omitted\.\]"
)


def _is_compaction_marker(msg: Mapping[str, Any]) -> bool:
    content = msg.get("content")
    return msg.get("role") == "user" and isinstance(content, str) and content.startswith(_COMPACTED_SUMMARY_PREFIXES)


def _parse_marker_stats(text: str) -> tuple[int, int, int, list[str]] | None:
    match = _COMPACTED_MARKER_RE.search(text)
    if not match:
        return None
    msgs = int(match.group(1))
    assts = int(match.group(2))
    tools = int(match.group(3))
    raw_names = match.group(4)
    names = [n.strip() for n in raw_names.split(",") if n.strip()] if raw_names else []
    return msgs, assts, tools, names


def _strip_embedded_marker(
    msg: dict[str, Any],
) -> tuple[dict[str, Any], tuple[int, int, int, list[str]] | None, str | None]:
    """Remove trailing compaction marker/summary footers from a ``role='user'`` prefix.

    Returns the cleaned message, any prior omitted-count stats, and the text of a
    prior ``[Conversation summary]`` footer, so a later compaction can preserve it
    instead of silently dropping what the earlier summary recorded.
    """
    content = msg.get("content")
    if isinstance(content, str):
        stats: tuple[int, int, int, list[str]] | None = None
        prior_summary: str | None = None
        text = content
        parsed = _parse_marker_stats(text)
        if parsed is not None:
            idx = text.rfind(f"\n\n{_COMPACTED_HISTORY_PREFIX}")
            if idx >= 0:
                stats, text = parsed, text[:idx]
            elif text.startswith(_COMPACTED_HISTORY_PREFIX):
                stats, text = parsed, ""
        idx_sum = text.rfind(f"\n\n{_COMPACTED_SUMMARY_PREFIX}")
        if idx_sum >= 0:
            prior_summary = text[idx_sum + len(f"\n\n{_COMPACTED_SUMMARY_PREFIX}") :].strip() or None
            text = text[:idx_sum]
        elif text.startswith(_COMPACTED_SUMMARY_PREFIX):
            prior_summary = text[len(_COMPACTED_SUMMARY_PREFIX) :].strip() or None
            text = ""
        if stats is None and prior_summary is None and text == content:
            return msg, None, None
        cleaned = dict(msg)
        cleaned["content"] = text
        return cleaned, stats, prior_summary
    if isinstance(content, list) and content:
        parts = [copy.deepcopy(p) for p in content]
        stats = None
        prior_summary = None
        while parts:
            last = parts[-1]
            if not (isinstance(last, Mapping) and last.get("type") == "text" and isinstance(last.get("text"), str)):
                break
            text = last["text"]
            parsed = _parse_marker_stats(text)
            if parsed is not None and text.startswith(_COMPACTED_HISTORY_PREFIX):
                stats = parsed
            elif text.startswith(_COMPACTED_SUMMARY_PREFIX):
                prior_summary = text[len(_COMPACTED_SUMMARY_PREFIX) :].strip() or None
            else:
                break
            parts = parts[:-1]
        if stats is not None or prior_summary is not None:
            cleaned = dict(msg)
            cleaned["content"] = parts
            return cleaned, stats, prior_summary
    return msg, None, None


def _attach_marker(prefix: list[dict[str, Any]], marker_text: str) -> list[dict[str, Any]]:
    """Attach a compaction marker without creating two consecutive ``role='user'`` messages."""
    if prefix and prefix[-1].get("role") == "user":
        updated_prefix = list(prefix)
        last = dict(updated_prefix[-1])
        content = last.get("content")
        if isinstance(content, list):
            parts = [copy.deepcopy(p) for p in content]
            parts.append({"type": "text", "text": marker_text})
            last["content"] = parts
        else:
            base = str(content or "")
            last["content"] = f"{base}\n\n{marker_text}" if base else marker_text
        updated_prefix[-1] = last
        return updated_prefix
    return [*prefix, {"role": "user", "content": marker_text, "train": False}]


def _part_text_length(content: Any) -> tuple[int, int]:
    """Return ``(char_count, extra_media_tokens)`` for a message's ``content``."""
    if content is None:
        return 0, 0
    if isinstance(content, str):
        return len(content), 0
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        chars = 0
        media = 0
        for part in content:
            if isinstance(part, str):
                chars += len(part)
            elif isinstance(part, Mapping):
                ptype = str(part.get("type") or "")
                if isinstance(part.get("text"), str):
                    chars += len(part["text"])
                elif ptype in ("image_url", "input_audio", "image", "audio", "video_url"):
                    media += _MEDIA_PART_TOKENS
                else:
                    chars += len(json.dumps(part, default=str))
            else:
                chars += len(str(part))
        return chars, media
    return len(str(content)), 0


def estimate_tokens(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> int:
    """Fast calibrated token estimator (~4 chars/token plus per-message chat overhead and optional tool schemas)."""
    if not messages and not tools:
        return 0
    total = 2 if messages else 0  # generation priming header
    for msg in messages:
        total += 4  # role + turn delimiters
        chars, media = _part_text_length(msg.get("content"))
        total += media
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            chars += len(reasoning)
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)):
            for tc in tool_calls:
                if isinstance(tc, Mapping):
                    fn = tc.get("function")
                    if isinstance(fn, Mapping):
                        chars += len(str(fn.get("name") or ""))
                        args = fn.get("arguments")
                        chars += len(args) if isinstance(args, str) else len(json.dumps(args, default=str))
                        total += 4
        if chars > 0:
            total += math.ceil(chars / 4)
    if tools:
        tools_json = json.dumps(list(tools), default=str)
        total += math.ceil(len(tools_json) / 4)
    return total


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of :meth:`ContextCompactor.compact`."""

    messages: list[dict[str, Any]]
    compacted: bool
    tokens_before: int
    tokens_after: int
    strategy: str


class ContextCompactor:
    """Compact multi-turn message history when it crosses ``max_context_tokens * compact_at``.

    ``keep_recent_turns`` counts **assistant-turn groups** (each assistant message together with
    all of its following ``role="tool"`` results), and turn boundaries are enforced across all
    strategies including ``"truncate_tools"`` so brand-new parallel tool outputs are never
    truncated before the model reads them.

    Strategies:

    * ``"truncate_tools"`` (default): preserves the system prompt, initial user message and last
      ``keep_recent_turns`` assistant-turn groups intact, truncating older verbose ``role="tool"``
      outputs to a concise preview. Set ``fallback_to_sliding_window=True`` to fall back to
      ``"sliding_window"`` when truncating tool outputs alone cannot bring context under budget.
    * ``"sliding_window"``: replaces all older middle turns with a cumulative summary marker
      (merged into the initial user turn to avoid consecutive ``role="user"`` messages) while
      preserving the system prompt, initial user prompt and last ``keep_recent_turns`` turns.
    * ``"summarize"``: calls ``summarizer(older_messages)`` to produce a concise replacement for
      older middle turns (falling back cleanly to ``"sliding_window"`` if ``summarizer`` is
      omitted, raises, or returns empty text).
    """

    def __init__(
        self,
        max_context_tokens: int,
        *,
        compact_at: float = 0.8,
        keep_recent_turns: int = 4,
        max_tool_output_chars: int = 1000,
        strategy: CompactionStrategy = "truncate_tools",
        fallback_to_sliding_window: bool = False,
        summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
        token_counter: Callable[[list[dict[str, Any]]], int] | None = None,
    ) -> None:
        if isinstance(max_context_tokens, bool) or not isinstance(max_context_tokens, int) or max_context_tokens < 1:
            raise ValueError(f"max_context_tokens must be a positive integer, got {max_context_tokens!r}.")
        if (
            isinstance(compact_at, bool)
            or not isinstance(compact_at, (int, float))
            or not math.isfinite(compact_at)
            or not 0.0 < float(compact_at) <= 1.0
        ):
            raise ValueError(f"compact_at must be a finite number in (0, 1], got {compact_at!r}.")
        if isinstance(keep_recent_turns, bool) or not isinstance(keep_recent_turns, int) or keep_recent_turns < 0:
            raise ValueError(f"keep_recent_turns must be a non-negative integer, got {keep_recent_turns!r}.")
        if isinstance(max_tool_output_chars, bool) or not isinstance(max_tool_output_chars, int) or max_tool_output_chars < 1:
            raise ValueError(f"max_tool_output_chars must be a positive integer, got {max_tool_output_chars!r}.")
        if strategy not in _VALID_STRATEGIES:
            raise ValueError(f"strategy must be one of {sorted(_VALID_STRATEGIES)}, got {strategy!r}.")
        if not isinstance(fallback_to_sliding_window, bool):
            raise TypeError(f"fallback_to_sliding_window must be a bool, got {type(fallback_to_sliding_window).__name__}.")
        if summarizer is not None and not callable(summarizer):
            raise TypeError(f"summarizer must be callable or None, got {type(summarizer).__name__}.")
        if token_counter is not None and not callable(token_counter):
            raise TypeError(f"token_counter must be callable or None, got {type(token_counter).__name__}.")

        self.max_context_tokens = max_context_tokens
        self.compact_at = float(compact_at)
        self.keep_recent_turns = keep_recent_turns
        self.max_tool_output_chars = max_tool_output_chars
        self.strategy: CompactionStrategy = strategy
        self.fallback_to_sliding_window = fallback_to_sliding_window
        self.summarizer = summarizer
        self.token_counter = token_counter

    def __repr__(self) -> str:
        return (
            f"ContextCompactor(max_context_tokens={self.max_context_tokens}, "
            f"strategy={self.strategy!r}, compact_at={self.compact_at:g}, "
            f"keep_recent_turns={self.keep_recent_turns})"
        )

    @property
    def threshold_tokens(self) -> int:
        """Token count at or above which compaction triggers."""
        return max(1, int(self.max_context_tokens * self.compact_at))

    def count_tokens(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        segment_tokens: int | None = None,
    ) -> int:
        """Count (or estimate) tokens in ``messages`` (including optional ``tools`` schemas and prior ``segment_tokens``)."""
        msg_list = [dict(m) for m in messages]
        if self.token_counter is not None:
            est = int(self.token_counter(msg_list))
        else:
            est = estimate_tokens(msg_list, tools=tools)
        if segment_tokens is not None:
            return max(est, int(segment_tokens))
        return est

    def should_compact(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        segment_tokens: int | None = None,
    ) -> bool:
        """True when ``count_tokens(messages, tools=tools, segment_tokens=segment_tokens)`` meets or exceeds threshold."""
        return self.count_tokens(messages, tools=tools, segment_tokens=segment_tokens) >= self.threshold_tokens

    def config_summary(self) -> dict[str, Any]:
        """Serializable summary included in :meth:`grad.Environment.fingerprint`."""
        summary: dict[str, Any] = {
            "max_context_tokens": self.max_context_tokens,
            "compact_at": self.compact_at,
            "keep_recent_turns": self.keep_recent_turns,
            "max_tool_output_chars": self.max_tool_output_chars,
            "strategy": self.strategy,
        }
        if self.fallback_to_sliding_window:
            summary["fallback_to_sliding_window"] = True
        return summary

    def compact(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        force: bool = False,
        tools: Sequence[Mapping[str, Any]] | None = None,
        segment_tokens: int | None = None,
    ) -> CompactionResult:
        """Compact ``messages`` if above threshold (or when ``force=True``)."""
        msg_list = [dict(m) for m in messages]
        tokens_before = self.count_tokens(msg_list, tools=tools, segment_tokens=segment_tokens)
        if not force and tokens_before < self.threshold_tokens:
            return CompactionResult(
                messages=msg_list,
                compacted=False,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                strategy=self.strategy,
            )

        prefix_end, suffix_start = self._split_bounds(msg_list)
        middle = msg_list[prefix_end:suffix_start]
        if not middle:
            return CompactionResult(
                messages=msg_list,
                compacted=False,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                strategy=self.strategy,
            )

        prefix = msg_list[:prefix_end]
        suffix = msg_list[suffix_start:]

        if self.strategy == "truncate_tools":
            compacted_middle, changed = self._compact_truncate_tools(middle)
            if changed:
                out = prefix + compacted_middle + suffix
                tokens_after = self.count_tokens(out, tools=tools)
                if not self.fallback_to_sliding_window or tokens_after < self.threshold_tokens:
                    return CompactionResult(
                        messages=out,
                        compacted=True,
                        tokens_before=tokens_before,
                        tokens_after=tokens_after,
                        strategy="truncate_tools",
                    )
            elif not self.fallback_to_sliding_window:
                return CompactionResult(
                    messages=msg_list,
                    compacted=False,
                    tokens_before=tokens_before,
                    tokens_after=tokens_before,
                    strategy="truncate_tools",
                )

        if len(middle) == 1 and _is_compaction_marker(middle[0]):
            return CompactionResult(
                messages=msg_list,
                compacted=False,
                tokens_before=tokens_before,
                tokens_after=tokens_before,
                strategy=self.strategy,
            )

        clean_prefix = list(prefix)
        prior_stats: tuple[int, int, int, list[str]] | None = None
        prior_summary: str | None = None
        if clean_prefix and clean_prefix[-1].get("role") == "user":
            clean_prefix[-1], prior_stats, prior_summary = _strip_embedded_marker(clean_prefix[-1])

        if self.strategy == "summarize":
            older = middle
            if prior_summary:
                # Fold the earlier summary into the new one instead of dropping it.
                older = [{"role": "user", "content": f"{_COMPACTED_SUMMARY_PREFIX}{prior_summary}"}, *middle]
            summary_text = self._run_summarizer(older)
            if summary_text:
                out = _attach_marker(clean_prefix, f"{_COMPACTED_SUMMARY_PREFIX}{summary_text}") + suffix
                return CompactionResult(
                    messages=out,
                    compacted=True,
                    tokens_before=tokens_before,
                    tokens_after=self.count_tokens(out, tools=tools),
                    strategy="summarize",
                )

        # sliding_window (or fallback from summarize / truncate_tools)
        marker_text = self._sliding_window_marker_text(middle, prior_stats=prior_stats)
        if prior_summary:
            clean_prefix = _attach_marker(clean_prefix, f"{_COMPACTED_SUMMARY_PREFIX}{prior_summary}")
        out = _attach_marker(clean_prefix, marker_text) + suffix
        return CompactionResult(
            messages=out,
            compacted=True,
            tokens_before=tokens_before,
            tokens_after=self.count_tokens(out, tools=tools),
            strategy="sliding_window",
        )

    def _split_bounds(self, messages: list[dict[str, Any]]) -> tuple[int, int]:
        """Compute ``(prefix_end, suffix_start)`` protecting system + initial user + recent assistant turns."""
        n = len(messages)
        prefix_end = 0
        while prefix_end < n and messages[prefix_end].get("role") == "system":
            prefix_end += 1
        if prefix_end < n and messages[prefix_end].get("role") == "user":
            prefix_end += 1

        if self.keep_recent_turns == 0:
            suffix_start = n
        else:
            asst_indices = [i for i in range(prefix_end, n) if messages[i].get("role") == "assistant"]
            if asst_indices:
                if len(asst_indices) <= self.keep_recent_turns:
                    suffix_start = prefix_end
                else:
                    suffix_start = asst_indices[-self.keep_recent_turns]
            else:
                suffix_start = max(prefix_end, n - self.keep_recent_turns)

        # Always align suffix_start to turn boundaries across ALL strategies (including truncate_tools)
        # so an assistant(tool_calls) message and all of its tool results stay together.
        while suffix_start < n and suffix_start > prefix_end and messages[suffix_start].get("role") == "tool":
            suffix_start -= 1

        return prefix_end, suffix_start

    def _compact_truncate_tools(self, middle: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        changed = False
        out: list[dict[str, Any]] = []
        limit = self.max_tool_output_chars
        for msg in middle:
            if msg.get("role") == "tool":
                raw = msg.get("content")
                text = raw if isinstance(raw, str) else json.dumps(raw, default=str)
                if text.startswith(_COMPACTED_TOOL_PREFIX):
                    out.append(msg)
                    continue
                if len(text) > limit:
                    head = text[:limit]
                    omitted = len(text) - limit
                    compact_text = f"{_COMPACTED_TOOL_PREFIX}{head} ... ({omitted} chars omitted)]"
                    if len(compact_text) < len(text):
                        compact_msg = dict(msg)
                        compact_msg["content"] = compact_text
                        out.append(compact_msg)
                        changed = True
                        continue
            out.append(msg)
        return out, changed

    def _run_summarizer(self, middle: list[dict[str, Any]]) -> str | None:
        if self.summarizer is None:
            return None
        try:
            summary = self.summarizer([dict(m) for m in middle])
        except Exception:
            return None
        if isinstance(summary, str) and summary.strip():
            return summary.strip()
        return None

    @staticmethod
    def _sliding_window_marker_text(
        middle: list[dict[str, Any]],
        *,
        prior_stats: tuple[int, int, int, list[str]] | None = None,
    ) -> str:
        omitted_msgs = prior_stats[0] if prior_stats else 0
        assistant_turns = prior_stats[1] if prior_stats else 0
        tool_results = prior_stats[2] if prior_stats else 0
        tool_names: list[str] = list(prior_stats[3]) if prior_stats else []

        for m in middle:
            if _is_compaction_marker(m):
                parsed = _parse_marker_stats(str(m.get("content") or ""))
                if parsed is not None:
                    omitted_msgs += parsed[0]
                    assistant_turns += parsed[1]
                    tool_results += parsed[2]
                    for name in parsed[3]:
                        if name not in tool_names:
                            tool_names.append(name)
                    continue
            omitted_msgs += 1
            if m.get("role") == "assistant":
                assistant_turns += 1
            elif m.get("role") == "tool":
                tool_results += 1
            for tc in m.get("tool_calls") or ():
                if isinstance(tc, Mapping):
                    fn = tc.get("function")
                    if isinstance(fn, Mapping):
                        name = str(fn.get("name") or "")
                        if name and name not in tool_names:
                            tool_names.append(name)

        tools_note = f"; tools used: {', '.join(tool_names[:8])}" if tool_names else ""
        return (
            f"[Conversation history compacted: {omitted_msgs} earlier messages "
            f"({assistant_turns} assistant turns, {tool_results} tool results{tools_note}) omitted.]"
        )
