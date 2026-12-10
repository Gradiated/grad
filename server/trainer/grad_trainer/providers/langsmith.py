"""LangSmith: root runs from ``POST /api/v2/runs/query`` and feedback from ``GET /api/v1/feedback``.

Secret: an API key with read access (``x-api-key``). ``project`` is a tracing project name or
UUID (default ``default``). In LangSmith a run's ``session_id`` is the *project*; the
conversation is ``thread_id`` (or ``metadata.thread_id`` / ``metadata.session_id``).

Filters: ``min_start_time``/``max_start_time`` and a ``filter`` expression (``has(tags, ..)`` for
each tag, ``in(name, [..])``, plus the source's own ``filter`` key, a LangSmith filter
expression AND-ed with the rest). The other keys match run metadata after fetching.
Docs: https://docs.langchain.com/langsmith/smith-api/runs/query-runs
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from functools import cached_property
from typing import Any

from ..errors import SourceUnavailableError
from ..records import coerce_messages, coerce_scores, record_metadata, score_value
from .base import UUID_RE, Page, Provider, Raw, ScoreUpdate, iso, iso_or_none, parse_time
from .filters import COMMON_FILTERS

SELECTS = [
    "ID",
    "TRACE_ID",
    "THREAD_ID",
    "NAME",
    "RUN_TYPE",
    "STATUS",
    "ERROR",
    "START_TIME",
    "END_TIME",
    "INPUTS",
    "OUTPUTS",
    "METADATA",
    "EXTRA",
    "TAGS",
    "FEEDBACK_STATS",
    "PROMPT_TOKENS",
    "COMPLETION_TOKENS",
    "TOTAL_TOKENS",
    "TOTAL_COST",
]
# LangSmith /api/v2/runs/query rejects time_range durations > 401 days (and compares
# min_start_time against now when max_start_time is omitted). 400 days matches LangSmith's
# maximum extended retention while staying safely below the 401-day API limit.
MAX_LOOKBACK = timedelta(days=400)
FEEDBACK_LIMIT = 100


class LangSmithProvider(Provider):
    name = "langsmith"
    default_host = "https://api.smith.langchain.com"
    page_size = 1000  # runs: up to 1000 (feedback pages are at most FEEDBACK_LIMIT)
    requests_per_minute = 600  # runs query allows 300 per 10 s per key
    filter_keys = COMMON_FILTERS | {"filter"}
    pushdown_filters = frozenset({"tags", "name", "from", "to", "filter"})

    def auth_headers(self, secret: str) -> dict[str, str]:
        return {"x-api-key": secret}

    @cached_property
    def project_id(self) -> str:
        project = self.spec.project or "default"
        if UUID_RE.match(project):
            return project
        found = self.items({"list": self.http.get("/api/v1/sessions", name=project, limit=1)}, "list")
        if not found or not found[0].get("id"):
            raise SourceUnavailableError(f"LangSmith has no tracing project named '{project}'.")
        return str(found[0]["id"])

    def _effective_end(self) -> datetime:
        real_now = datetime.now(timezone.utc)
        now_ref = min(parse_time(self.sync_window_end()) or real_now, real_now)
        raw_end = parse_time(self.window_end())
        return min(raw_end, now_ref) if raw_end is not None else now_ref

    def _min_start_time(self, since: str | None) -> str:
        floor = self._effective_end() - MAX_LOOKBACK
        start = parse_time(self.window_start(since))
        if start is not None and start < floor:
            self.note(
                f"Grad reads at most {MAX_LOOKBACK.days} days per LangSmith query; clamped query start from {iso(start)} to {iso(floor)}."
            )
        return iso(max(start, floor) if start is not None else floor)

    def fetch_traces(self, since: str | None, cursor: str | None) -> Page:
        raw_cursor: str | None = None
        pinned_min: str | None = None
        pinned_max: str | None = None
        has_pinned_max = False
        if cursor:
            try:
                decoded = json.loads(cursor)
                if isinstance(decoded, list) and len(decoded) == 4 and decoded[0] == "ls":
                    pinned_min, pinned_max, raw_cursor = decoded[1], decoded[2], decoded[3]
                    has_pinned_max = True
                elif isinstance(decoded, list) and len(decoded) == 3 and decoded[0] == "ls":
                    pinned_min, raw_cursor = decoded[1], decoded[2]
            except ValueError:
                pass
            # Unwrapped pre-upgrade cursors belong to a different min_start_time query; restart cleanly.
        min_start = pinned_min or self._min_start_time(since)
        max_start = pinned_max if has_pinned_max else (iso(self._effective_end()) if self.window_end() else None)
        if max_start:
            lo, hi = parse_time(min_start), parse_time(max_start)
            if lo is not None and hi is not None and lo >= hi:
                return Page([])
        body = self.http.post(
            "/api/v2/runs/query",
            {
                "project_ids": [self.project_id],
                "is_root": True,
                "min_start_time": min_start,
                "selects": SELECTS,
                "page_size": self.page_size,
                **({"max_start_time": max_start} if max_start else {}),
                **({"filter": self._filter()} if self._filter() else {}),
                **({"cursor": raw_cursor} if raw_cursor else {}),
            },
        )
        next_cursor = body.get("next_cursor")
        wrapped = json.dumps(["ls", min_start, max_start, next_cursor]) if next_cursor else None
        return Page(self.items(body, "items"), wrapped)

    def _filter(self) -> str | None:
        f = self.query_filters
        terms = [f"has(tags, {json.dumps(tag)})" for tag in f.get("tags")]
        if f.get("name"):
            terms.append(f"in(name, {json.dumps(list(f.get('name')))})")
        if isinstance(f.raw.get("filter"), str) and f.raw["filter"].strip():
            terms.append(f.raw["filter"].strip())
        return terms[0] if len(terms) == 1 else f"and({', '.join(terms)})" if terms else None

    def fetch_scores(self, since: str | None, cursor: str | None) -> Page:
        offset, limit = int(cursor or 0), min(self.page_size, FEEDBACK_LIMIT)
        body = self.http.get("/api/v1/feedback", session=self.project_id, min_created_at=since, limit=limit, offset=offset)
        rows = self.items({"list": body}, "list")
        return Page(rows, str(offset + len(rows)) if len(rows) == limit else None)

    def object_project(self, raw: Raw) -> str:
        return self.__dict__.get("project_id") or super().object_project(raw)

    @classmethod
    def detect(cls, row: Raw) -> bool:
        return "inputs" in row and "outputs" in row

    def to_record(self, raw: Raw) -> Raw | None:
        inputs = raw.get("inputs") or {}
        outputs = raw.get("outputs") or {}
        messages = coerce_messages(inputs.get("messages", inputs) if isinstance(inputs, dict) else inputs, default_role="user")
        gens = outputs.get("generations") if isinstance(outputs, dict) else None
        if isinstance(gens, list) and gens:
            first = gens[0][0] if isinstance(gens[0], list) and gens[0] else gens[0]
            if isinstance(first, dict):
                messages += coerce_messages(first.get("message") or first.get("text"), default_role="assistant")
        else:
            messages += _output_messages(outputs)
        extra = raw.get("extra") if isinstance(raw.get("extra"), dict) else {}
        meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else extra.get("metadata") or {}
        record: Raw = {"messages": messages}
        if raw.get("id"):
            record["id"] = str(raw["id"])
        thread = raw.get("thread_id") or meta.get("thread_id") or meta.get("session_id") or meta.get("conversation_id")
        if thread:
            record["session_id"] = str(thread)
        timestamp = iso_or_none(raw.get("start_time"))
        if timestamp:
            record["timestamp"] = timestamp
        scores = coerce_scores(raw.get("feedback_stats"))
        if scores:
            record["scores"] = scores
        own_meta = dict(meta)
        if own_meta.get("ls_provider") and "provider" not in own_meta:
            own_meta["provider"] = own_meta["ls_provider"]
        record["metadata"] = record_metadata(
            "langsmith",
            own_meta,
            model=meta.get("model") or meta.get("ls_model_name"),
            tags=raw.get("tags") or None,
            name=raw.get("name"),
        )
        # Match braintrust.py and providers/README.md: unprefixed cost_usd/token metrics belong to
        # a single LLM generation (for router cost attribution), while non-LLM root runs (chain,
        # agent) carry rolled-up totals under trace_*.
        prefix = "" if raw.get("run_type") == "llm" else "trace_"
        metric_fields = {
            "input_tokens": "prompt_tokens",
            "output_tokens": "completion_tokens",
            "total_tokens": "total_tokens",
            "cost_usd": "total_cost",
        }
        mapped_metrics: dict[str, float] = {}
        for key, field in metric_fields.items():
            val = _number(raw.get(field))
            if val is not None and val >= 0:
                mapped_metrics[f"{prefix}{key}"] = val
        if mapped_metrics:
            record["metrics"] = mapped_metrics
        return record

    def to_score_update(self, raw: Raw) -> ScoreUpdate | None:
        trace_id = raw.get("trace_id") or raw.get("run_id")  # a root run's id is its trace id
        if not trace_id:
            return None
        value = score_value(raw.get("score"))
        scores = {str(raw["key"]): value} if value is not None and raw.get("key") else {}
        return ScoreUpdate(
            str(trace_id),
            scores,
            _correction(raw.get("correction")),
            iso_or_none(raw.get("modified_at") or raw.get("created_at")),
        )


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            f = float(value)
        except OverflowError:
            return None
        return value if math.isfinite(f) else None
    if isinstance(value, str):
        try:
            parsed = float(value)
        except (ValueError, OverflowError):
            return None
        return parsed if math.isfinite(parsed) else None
    return None


def _output_messages(outputs: Any) -> list[dict[str, Any]]:
    """A run's ``outputs`` as assistant turns; a single named text output (``{"answer": "..."}``)
    is that text, the way LangSmith shows it."""
    if isinstance(outputs, dict) and len(outputs) == 1:
        (key, value), = outputs.items()
        if isinstance(value, str) and key not in ("role", "content"):
            outputs = value
    return coerce_messages(outputs, default_role="assistant")


def _correction(correction: Any) -> Any:
    """A feedback ``correction`` (``{"outputs": {...}}``, the fixed run outputs) as an
    ``expected_output``: the text of a single answer, else the assistant turns."""
    if correction is None or correction == {}:
        return None
    if isinstance(correction, dict) and "outputs" in correction:
        correction = correction["outputs"]
    turns = _output_messages(correction)
    if len(turns) == 1 and isinstance(turns[0].get("content"), str) and set(turns[0]) == {"role", "content"}:
        return turns[0]["content"]
    return turns or None
