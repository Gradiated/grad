"""Held-out examples a run reports with its completion (router and decision runs).

A recipe's task may define ``report_examples() -> list[dict]``: held-out examples with labels and
the trained model's predictions (``RunExample`` in spec/openapi.yaml; docs/RUN_REPORTS.md). The
runner calls it after ``final_report()`` and ``bound_examples`` keeps them within the server's
bounds, so a recipe can pass whole conversations.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Iterable, Sequence

log = logging.getLogger(__name__)

#: The server's bounds (server/api/src/contracts/run-examples.ts).
MAX_EXAMPLES = 500
MAX_MESSAGES = 24
MAX_CONTENT_CHARS = 4000
MAX_EXAMPLE_BYTES = 32 * 1024
MAX_TOTAL_BYTES = 4 * 1024 * 1024
ELLIPSIS = "…"


def message_text(content: Any) -> str:
    """A message's content as text: strings as they are, content parts joined (media as a marker)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                kind = part.get("type")
                if kind in (None, "text", "input_text", "output_text"):
                    parts.append(str(part.get("text") or ""))
                else:
                    parts.append(f"[{kind}]")
        return "\n".join(p for p in parts if p)
    return json.dumps(content, ensure_ascii=False, default=str)


def _truncate(text: str, limit: int, *, keep_end: bool = False) -> str:
    # The server checks string lengths in UTF-16 code units. Drop a split
    # surrogate pair at the boundary so the trimmed string stays valid.
    if limit <= 0:
        return ""
    encoded = text.encode("utf-16-le")
    return (encoded[-2 * limit:] if keep_end else encoded[:2 * limit]).decode("utf-16-le", errors="ignore")


def _shorten(text: str, limit: int, keep_end: bool) -> tuple[str, bool]:
    if len(text.encode("utf-16-le")) <= 2 * limit:
        return text, False
    if limit <= 0:
        return "", True
    clipped = _truncate(text, limit - 1, keep_end=keep_end)
    return (ELLIPSIS + clipped if keep_end else clipped + ELLIPSIS), True


def bound_messages(messages: Sequence[dict[str, Any]], content_chars: int = MAX_CONTENT_CHARS) -> tuple[list[dict[str, str]], bool]:
    """Messages as ``{role, content}`` text, at most MAX_MESSAGES (a leading system message and the
    latest others) and ``content_chars`` each: the last message keeps its end, others their start."""
    clean = [{"role": _truncate(str(m.get("role") or "user"), 40), "content": message_text(m.get("content"))} for m in messages]
    truncated = False
    if len(clean) > MAX_MESSAGES:
        head = clean[:1] if clean[0]["role"] == "system" else []
        clean = head + clean[-(MAX_MESSAGES - len(head)) :]
        truncated = True
    out = []
    for i, m in enumerate(clean):
        text, cut = _shorten(m["content"], content_chars, keep_end=i == len(clean) - 1)
        truncated = truncated or cut
        out.append({"role": m["role"], "content": text})
    return out, truncated


def _size(example: dict[str, Any]) -> int:
    return len(json.dumps(example, ensure_ascii=False, separators=(",", ":")).encode())


def bound_example(example: dict[str, Any]) -> dict[str, Any] | None:
    """One example within MAX_EXAMPLE_BYTES (messages shortened further as needed); None if even
    its labels and predictions don't fit."""
    out = {
        "id": _truncate(str(example["id"]), 64),
        "record_id": None if example.get("record_id") is None else _truncate(str(example["record_id"]), 512),
        "session_id": None if example.get("session_id") is None else _truncate(str(example["session_id"]), 512),
        "fold": example.get("fold") or "report",
        "router": example.get("router"),
        "decision": example.get("decision"),
    }
    chars = MAX_CONTENT_CHARS
    while True:
        messages, truncated = bound_messages(example.get("messages") or [], chars)
        candidate = {**out, "messages": messages, "truncated": truncated or bool(example.get("truncated"))}
        if _size(candidate) <= MAX_EXAMPLE_BYTES:
            return candidate
        if chars <= 64:
            candidate["messages"] = []
            candidate["truncated"] = True
            return candidate if _size(candidate) <= MAX_EXAMPLE_BYTES else None
        chars //= 2


def bound_examples(examples: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """At most MAX_EXAMPLES examples, each bounded, MAX_TOTAL_BYTES in all (later ones dropped)."""
    out: list[dict[str, Any]] = []
    total = 0
    for example in examples:
        if len(out) >= MAX_EXAMPLES:
            break
        bounded = bound_example(example)
        if bounded is None:
            log.warning("dropped held-out example %s: its predictions alone exceed %d bytes", example.get("id"), MAX_EXAMPLE_BYTES)
            continue
        size = _size(bounded)
        if total + size > MAX_TOTAL_BYTES:
            break
        total += size
        out.append(bounded)
    return out


def collect_examples(task: Any) -> list[dict[str, Any]]:
    """The task's bounded ``report_examples()``, or ``[]`` when it has none or they fail: held-out
    examples are optional report data and never fail a run that trained."""
    report_examples = getattr(task, "report_examples", None)
    if report_examples is None:
        return []
    try:
        return bound_examples(report_examples())
    except Exception:  # noqa: BLE001 - optional data; the run's weights and report stand
        log.warning("report_examples() failed; the run completes without held-out examples", exc_info=True)
        return []
