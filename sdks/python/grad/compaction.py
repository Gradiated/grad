"""Context compaction for long-horizon multi-turn agent rollouts.

When a multi-turn trajectory grows close to the model's context window, :class:`ContextCompactor`
shrinks older history while keeping the system prompt, initial user task and most recent turns
intact. Wired into :class:`grad.ToolsEnvironment` (or any :class:`grad.Environment`), compaction
starts a clean new :class:`grad.TokenSegment` (incrementing ``resets``) so every generated token
keeps exact token-aligned ``sampling_logprobs`` for RL.
"""

from __future__ import annotations

import json
import math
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
_COMPACTED_SUMMARY_PREFIXES = ("[Conversation summary]\n", "[Conversation history compacted:")


def _is_compaction_marker(msg: Mapping[str, Any]) -> bool:
    content = msg.get("content")
    return msg.get("role") == "user" and isinstance(content, str) and content.startswith(_COMPACTED_SUMMARY_PREFIXES)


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


def estimate_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Fast calibrated token estimator (~4 chars/token plus per-message chat overhead)."""
    if not messages:
        return 0
    total = 2  # generation priming header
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

    Strategies:

    * ``"truncate_tools"`` (default): preserves the system prompt, initial user message and last
      ``keep_recent_turns`` messages intact, truncating older verbose ``role="tool"`` outputs to
      a concise preview.
    * ``"sliding_window"``: replaces all older middle turns with one compact summary marker while
      preserving the system prompt, initial user prompt and last ``keep_recent_turns`` messages.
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
        if summarizer is not None and not callable(summarizer):
            raise TypeError(f"summarizer must be callable or None, got {type(summarizer).__name__}.")
        if token_counter is not None and not callable(token_counter):
            raise TypeError(f"token_counter must be callable or None, got {type(token_counter).__name__}.")

        self.max_context_tokens = max_context_tokens
        self.compact_at = float(compact_at)
        self.keep_recent_turns = keep_recent_turns
        self.max_tool_output_chars = max_tool_output_chars
        self.strategy: CompactionStrategy = strategy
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

    def count_tokens(self, messages: Sequence[Mapping[str, Any]]) -> int:
        """Count (or estimate) tokens in ``messages``."""
        msg_list = [dict(m) for m in messages]
        if self.token_counter is not None:
            return int(self.token_counter(msg_list))
        return estimate_tokens(msg_list)

    def should_compact(self, messages: Sequence[Mapping[str, Any]]) -> bool:
        """True when ``count_tokens(messages)`` meets or exceeds the trigger threshold."""
        return self.count_tokens(messages) >= self.threshold_tokens

    def config_summary(self) -> dict[str, Any]:
        """Serializable summary included in :meth:`grad.Environment.fingerprint`."""
        return {
            "max_context_tokens": self.max_context_tokens,
            "compact_at": self.compact_at,
            "keep_recent_turns": self.keep_recent_turns,
            "max_tool_output_chars": self.max_tool_output_chars,
            "strategy": self.strategy,
        }

    def compact(self, messages: Sequence[Mapping[str, Any]], *, force: bool = False) -> CompactionResult:
        """Compact ``messages`` if above threshold (or when ``force=True``)."""
        msg_list = [dict(m) for m in messages]
        tokens_before = self.count_tokens(msg_list)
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
            if not changed:
                return CompactionResult(
                    messages=msg_list,
                    compacted=False,
                    tokens_before=tokens_before,
                    tokens_after=tokens_before,
                    strategy="truncate_tools",
                )
            out = prefix + compacted_middle + suffix
            return CompactionResult(
                messages=out,
                compacted=True,
                tokens_before=tokens_before,
                tokens_after=self.count_tokens(out),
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

        if self.strategy == "summarize":
            summary_text = self._run_summarizer(middle)
            if summary_text:
                out = prefix + [{"role": "user", "content": f"[Conversation summary]\n{summary_text}", "train": False}] + suffix
                return CompactionResult(
                    messages=out,
                    compacted=True,
                    tokens_before=tokens_before,
                    tokens_after=self.count_tokens(out),
                    strategy="summarize",
                )

        # sliding_window (or fallback from summarize)
        marker = self._sliding_window_marker(middle)
        out = prefix + [marker] + suffix
        return CompactionResult(
            messages=out,
            compacted=True,
            tokens_before=tokens_before,
            tokens_after=self.count_tokens(out),
            strategy="sliding_window",
        )

    def _split_bounds(self, messages: list[dict[str, Any]]) -> tuple[int, int]:
        """Compute ``(prefix_end, suffix_start)`` protecting system + initial user + recent turns."""
        n = len(messages)
        prefix_end = 0
        while prefix_end < n and messages[prefix_end].get("role") == "system":
            prefix_end += 1
        if prefix_end < n and messages[prefix_end].get("role") == "user":
            prefix_end += 1

        if self.keep_recent_turns == 0:
            suffix_start = n
        else:
            suffix_start = max(prefix_end, n - self.keep_recent_turns)

        # Keep assistant(tool_calls) paired with any trailing tool results in sliding_window/summarize
        # so the compacted chat never opens its suffix with an orphaned role="tool" turn.
        if self.strategy != "truncate_tools":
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
    def _sliding_window_marker(middle: list[dict[str, Any]]) -> dict[str, Any]:
        assistant_turns = sum(1 for m in middle if m.get("role") == "assistant")
        tool_results = sum(1 for m in middle if m.get("role") == "tool")
        tool_names: list[str] = []
        for m in middle:
            for tc in m.get("tool_calls") or ():
                if isinstance(tc, Mapping):
                    fn = tc.get("function")
                    if isinstance(fn, Mapping):
                        name = str(fn.get("name") or "")
                        if name and name not in tool_names:
                            tool_names.append(name)
        tools_note = f"; tools used: {', '.join(tool_names[:8])}" if tool_names else ""
        return {
            "role": "user",
            "content": (
                f"[Conversation history compacted: {len(middle)} earlier messages "
                f"({assistant_turns} assistant turns, {tool_results} tool results{tools_note}) omitted.]"
            ),
            "train": False,
        }
