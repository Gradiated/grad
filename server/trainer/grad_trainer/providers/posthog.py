"""PostHog: ``$ai_generation`` events and ``survey sent`` feedback events through the HogQL query
API, ``POST /api/projects/{project}/query/``, paged by time and event UUID.

A trace's record is its latest generation (each generation carries the conversation so far),
keyed by ``$ai_trace_id``. PostHog's LLM feedback survey starts with a thumbs question
(1 = up, 2 = down): that answer becomes the score ``thumbs`` (1.0 / 0.0). Any other numeric
answer keeps its value under its question id; text answers are not scores. Feedback is filtered on ``created_at`` (ingestion time), so
a late event with an old client timestamp still lands within the re-scan window.

Filters go into the HogQL ``WHERE``: ``$ai_model``, ``$ai_span_name`` (the trace name),
``$ai_session_id``, ``distinct_id`` (the user), the ``environment`` and ``release`` custom
properties, ``properties.<key>`` for the ``metadata`` filter, and ``timestamp`` for from/to.
Tags and version (custom properties) are applied after fetching.

Secret: a personal API key with Query Read (Bearer). ``project`` is the numeric project id
(required). Host: the app host (us.posthog.com / eu.posthog.com), not the ``i.`` ingestion host.
Docs: https://posthog.com/docs/api/queries, https://posthog.com/docs/ai-observability
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from ..errors import SourceAPIChangedError, SourceUnavailableError
from ..records import coerce_messages, maybe_json, record_metadata, score_value
from .base import Page, Provider, Raw, ScoreUpdate, identifier, iso, iso_or_none, parse_time
from .raw import ProviderObject

EVENTS_COLUMNS = "uuid, event, timestamp, created_at, distinct_id, properties"
AI_EVENTS_COLUMNS = (
    "uuid, event, timestamp, distinct_id, properties, "
    "trace_id, session_id, span_name, model, provider, "
    "input_tokens, output_tokens, total_tokens, total_cost_usd, latency, "
    "is_error, error, input, output, output_choices, input_state, output_state, tools"
)
_AI_EVENTS_RAW_KEYS = frozenset({
    "properties", "event", "uuid", "timestamp", "created_at", "distinct_id",
    "trace_id", "session_id", "span_name", "model", "provider",
    "input_tokens", "output_tokens", "total_tokens", "total_cost_usd", "latency",
    "is_error", "error", "input", "output", "output_choices", "input_state", "output_state", "tools",
})
_AI_EVENTS_RETENTION = timedelta(days=29)  # PostHog Cloud retains ai_events for 30 days
_LEGACY_HAS_CONTENT = (
    "(properties.$ai_input IS NOT NULL"
    " OR properties.$ai_output_choices IS NOT NULL"
    " OR properties.$ai_output IS NOT NULL)"
)
COLUMNS = EVENTS_COLUMNS
THUMBS = {1: 1.0, 2: 0.0}
IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
# grad filter key -> HogQL expression of the $ai_generation event
COLUMNS_BY_FILTER = {
    "model": "properties.$ai_model",
    "name": "properties.$ai_span_name",
    "session_id": "properties.$ai_session_id",
    "user_id": "distinct_id",
    "environment": "properties.environment",
    "release": "properties.release",
}
AI_EVENTS_COLUMNS_BY_FILTER = {
    **COLUMNS_BY_FILTER,
    "model": "coalesce(nullIf(model, ''), properties.$ai_model)",
    "name": "coalesce(nullIf(span_name, ''), properties.$ai_span_name)",
    "session_id": "coalesce(nullIf(session_id, ''), properties.$ai_session_id)",
}


def _quote(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _literal(value: str | None) -> str:
    """A HogQL UTC datetime literal; an RFC 3339 offset is converted, not dropped."""
    when = parse_time(value)
    return when.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f") if when else "1970-01-01 00:00:00.000000"


class PostHogProvider(Provider):
    name = "posthog"
    default_host = "https://us.posthog.com"
    page_size = 1000  # HogQL allows 50k; events carry whole conversations
    requests_per_minute = 40  # 2400 queries per hour per project
    pushdown_filters = frozenset({*COLUMNS_BY_FILTER, "metadata", "from", "to"})
    _use_events_fallback: bool = False
    _ai_events_populated: bool | None = None

    def auth_headers(self, secret: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {secret}"}

    def fetch_traces(self, since: str | None, cursor: str | None) -> Page:
        # PostHog routes full $ai_input / $ai_output_choices payloads to posthog.ai_events
        # (30-day retention on PostHog Cloud) and strips them from the standard events table.
        # Fall back to events (filtering to rows carrying $ai_input/$ai_output*) if
        # posthog.ai_events is unavailable, empty for a self-hosted project, or when the
        # window extends past ai_events' 30-day retention and older events still hold content.
        window_start = self.window_start(since)
        window_end = self.window_end()
        mode: str | None = None
        inner_cursor = cursor
        if cursor:
            parsed_cursor = json.loads(cursor)
            if isinstance(parsed_cursor, list) and len(parsed_cursor) >= 2 and parsed_cursor[0] == "events_legacy":
                legacy_until = parsed_cursor[1] if len(parsed_cursor) == 4 else window_end
                inner_cursor = json.dumps(parsed_cursor[-2:]) if len(parsed_cursor) >= 3 else None
                where = " AND ".join(["event = '$ai_generation'", _LEGACY_HAS_CONTENT, *self._where("events")])
                page = self._events(where, "timestamp", window_start, legacy_until, inner_cursor, table="events")
                next_c = json.dumps(["events_legacy", *json.loads(page.cursor)]) if page.cursor else None
                return Page(page.items, next_c)
            if isinstance(parsed_cursor, list) and len(parsed_cursor) in (3, 4) and parsed_cursor[0] == "ai":
                mode = "ai"
                inner_cursor = json.dumps(parsed_cursor[-2:])
            elif isinstance(parsed_cursor, list) and len(parsed_cursor) == 3 and parsed_cursor[0] == "events":
                mode = "events"
                inner_cursor = json.dumps(parsed_cursor[1:])
            elif isinstance(parsed_cursor, list) and len(parsed_cursor) == 2:
                # Pre-upgrade MergeSync batches saved bare [timestamp, uuid] cursors from events.
                mode = "events"
                inner_cursor = cursor

        table = "events" if (mode == "events" or (mode != "ai" and self._use_events_fallback)) else "posthog.ai_events"
        where = " AND ".join(["event = '$ai_generation'", *self._where(table)])
        try:
            page = self._events(where, "timestamp", window_start, window_end, inner_cursor, table=table)
        except SourceAPIChangedError as exc:
            # Only fall back to the legacy events table if the server actually lacks
            # posthog.ai_events (or one of its selected columns); do not mask real filter/query 400s.
            if table == "posthog.ai_events" and "HTTP 400" in str(exc) and not self._supports_ai_events():
                self._use_events_fallback = True
                where = " AND ".join(["event = '$ai_generation'", *self._where("events")])
                ev_page = self._events(where, "timestamp", window_start, window_end, inner_cursor, table="events")
                next_c = json.dumps(["events", *json.loads(ev_page.cursor)]) if ev_page.cursor else None
                return Page(ev_page.items, next_c)
            raise

        if table != "posthog.ai_events":
            next_c = json.dumps(["events", *json.loads(page.cursor)]) if page.cursor else None
            return Page(page.items, next_c)

        if page.items:
            self._ai_events_populated = True

        if page.cursor is not None:
            return Page(page.items, json.dumps(["ai", *json.loads(page.cursor)]))

        # posthog.ai_events stream finished. Also read content-bearing legacy events across the
        # requested window when:
        # (a) the requested start predates the 30-day ai_events retention horizon (checked against
        #     current time, not just a historical repair's window_end), or
        # (b) posthog.ai_events is completely unpopulated (e.g. self-hosted without ai_events).
        sync_end = parse_time(self.sync_window_end())
        now_dt = max(sync_end, datetime.now(timezone.utc)) if sync_end is not None else datetime.now(timezone.utc)
        start_dt = parse_time(window_start)
        spans_before_retention = start_dt is None or start_dt < now_dt - _AI_EVENTS_RETENTION
        unpopulated = not spans_before_retention and cursor is None and not page.items and not self._ai_events_has_rows()
        if not unpopulated and not spans_before_retention:
            return page

        legacy_where = " AND ".join(["event = '$ai_generation'", _LEGACY_HAS_CONTENT, *self._where("events")])
        legacy = self._events(legacy_where, "timestamp", window_start, window_end, None, table="events")
        if legacy.items:
            next_c = json.dumps(["events_legacy", *json.loads(legacy.cursor)]) if legacy.cursor else None
            return Page(page.items + legacy.items, next_c)
        return page

    def _where(self, table: str = "events") -> list[str]:
        f = self.query_filters
        columns = AI_EVENTS_COLUMNS_BY_FILTER if table == "posthog.ai_events" else COLUMNS_BY_FILTER
        where = [f"{column} IN ({', '.join(_quote(v) for v in f.get(key))})" for key, column in columns.items() if f.get(key)]
        where += [f"properties.{k} = {_quote(v)}" for k, v in f.metadata.items() if IDENTIFIER.match(k)]
        return where

    def fetch_scores(self, since: str | None, cursor: str | None) -> Page:
        return self._events(
            "event = 'survey sent' AND properties.$ai_trace_id IS NOT NULL", "created_at", since, self.sync_window_end(), cursor, table="events",
        )

    def _ai_events_has_rows(self) -> bool:
        if self._ai_events_populated is not None:
            return self._ai_events_populated
        project = self.require_project()
        body = self.http.post(
            f"/api/projects/{project}/query/",
            {"query": {"kind": "HogQLQuery", "query": "SELECT 1 FROM posthog.ai_events WHERE event = '$ai_generation' LIMIT 1"}},
        )
        results = body.get("results") if isinstance(body, dict) else None
        self._ai_events_populated = bool(isinstance(results, list) and results)
        return self._ai_events_populated

    def _supports_ai_events(self) -> bool:
        cached = getattr(self, "_ai_events_supported", None)
        if cached is not None:
            return cached
        project = self.require_project()
        try:
            self.http.post(
                f"/api/projects/{project}/query/",
                {"query": {"kind": "HogQLQuery", "query": f"SELECT {AI_EVENTS_COLUMNS} FROM posthog.ai_events LIMIT 0"}},
            )
            self._ai_events_supported = True
            return True
        except SourceAPIChangedError as exc:
            if "HTTP 400" in str(exc):
                self._ai_events_supported = False
                return False
            raise

    def _supports_force_blocking(self) -> bool:
        cached = getattr(self, "_force_blocking_supported", None)
        if cached is not None:
            return cached
        project = self.require_project()
        try:
            self.http.post(
                f"/api/projects/{project}/query/",
                {"query": {"kind": "HogQLQuery", "query": "SELECT 1 FROM events LIMIT 0"}, "refresh": "force_blocking"},
            )
            self._force_blocking_supported = True
            return True
        except SourceAPIChangedError as exc:
            if "HTTP 400" in str(exc):
                self._force_blocking_supported = False
                return False
            raise

    def _events(self, where: str, field: str, since: str | None, until: str | None, cursor: str | None, *, table: str = "events") -> Page:
        project = self.require_project()
        if not project.isdigit():
            raise SourceUnavailableError(f"The PostHog project must be the numeric project id, got '{project}'.")
        if cursor:
            at, event_id = json.loads(cursor)
            time = _literal(at)
            lower = f"({field} > '{time}' OR ({field} = '{time}' AND toString(uuid) > {_quote(event_id)}))"
        else:
            lower = f"{field} >= '{_literal(since)}'"
        upper = f" AND {field} < '{_literal(until)}'" if until else ""
        select_columns = AI_EVENTS_COLUMNS if table == "posthog.ai_events" else EVENTS_COLUMNS
        sql = (
            f"SELECT {select_columns} FROM {table} WHERE {where} AND {lower}{upper} "
            f"ORDER BY {field} ASC, toString(uuid) ASC LIMIT {self.page_size}"
        )
        # force_blocking bypasses PostHog's default HogQL query cache so newly ingested
        # generations and surveys aren't hidden behind stale cached results. Older self-hosted
        # PostHog instances that reject refresh="force_blocking" fall back to omitting refresh.
        payload: dict[str, Any] = {"query": {"kind": "HogQLQuery", "query": sql}}
        if not getattr(self, "_no_force_refresh", False):
            payload["refresh"] = "force_blocking"
        try:
            body = self.http.post(f"/api/projects/{project}/query/", payload)
        except SourceAPIChangedError as exc:
            if "refresh" in payload and "HTTP 400" in str(exc) and not self._supports_force_blocking():
                self._no_force_refresh = True
                payload.pop("refresh", None)
                body = self.http.post(f"/api/projects/{project}/query/", payload)
            else:
                raise
        results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(results, list):
            raise SourceAPIChangedError("posthog query response has no 'results' list")
        columns = body.get("columns") or [c.strip() for c in select_columns.split(",")]
        rows = [dict(zip(columns, row)) for row in results if isinstance(row, list)]
        if len(rows) < self.page_size:
            return Page(rows)
        last = rows[-1]
        if not (iso_or_none(last.get(field)) and identifier(last.get("uuid"))):
            raise SourceAPIChangedError("posthog query page has no timestamp or uuid for its next cursor")
        return Page(rows, json.dumps([last[field], str(last["uuid"])]))

    @classmethod
    def detect(cls, row: Raw) -> bool:
        props = row.get("properties")
        return "$ai_input" in row or row.get("event") == "$ai_generation" or (isinstance(props, dict) and "$ai_input" in props)

    @staticmethod
    def _props(raw: Raw) -> dict[str, Any]:
        # Prefer nested properties when present as a dict/JSON object. For flat JSONL uploads that
        # carry top-level $ai_* fields (even with properties: null), read top-level fields while
        # stripping raw events/ai_events columns so prompts never leak into metadata.
        props = maybe_json(raw.get("properties"))
        if isinstance(props, dict):
            return props
        if any(str(k).startswith("$ai_") for k in raw):
            return {k: v for k, v in raw.items() if k not in _AI_EVENTS_RAW_KEYS}
        if "properties" in raw or "event" in raw or "input" in raw or "output_choices" in raw:
            return {}
        return raw

    def object_revision(self, raw: Raw) -> str | None:
        # Prefer complete conversations (both input and output) over partial or stripped rows for
        # the same event UUID: "m2:{ts}" > ISO timestamps ("2026-...") > None (empty/stripped).
        # This lets a complete ai_events row supersede a stripped legacy events row without ever
        # letting a partial ai_events row overwrite a complete legacy conversation.
        if raw.get("event") == "$ai_generation":
            props = self._props(raw)
            has_in = bool(_first_messages((props.get("$ai_input"), raw.get("input")), "user"))
            has_out = bool(
                _first_messages(
                    (props.get("$ai_output_choices"), raw.get("output_choices"), props.get("$ai_output"), raw.get("output")),
                    "assistant",
                )
            )
            ts = iso_or_none(raw.get("timestamp"))
            if has_in and has_out:
                return f"m2:{ts}" if ts else super().object_revision(raw)
            if not has_in and not has_out:
                return None
            return ts or super().object_revision(raw)
        return super().object_revision(raw)

    def trace_id(self, raw: Raw) -> str | None:
        return identifier(raw.get("trace_id")) or identifier(self._props(raw).get("$ai_trace_id")) or super().trace_id(raw)

    def object_project(self, raw: Raw) -> str:
        return self.spec.project or super().object_project(raw)

    def score_trace_id(self, raw: Raw) -> str | None:
        return identifier(self._props(raw).get("$ai_trace_id"))

    def map_trace(self, objects: list[ProviderObject]) -> Raw | None:
        latest = max(
            (obj for obj in objects if obj.kind == "trace"),
            key=lambda obj: (self.object_time(obj) or "", obj.order), default=None,
        )
        return self.to_record(latest.payload) if latest is not None else None

    def to_record(self, raw: Raw) -> Raw | None:
        props = self._props(raw)
        # PostHog Cloud strips $ai_input / $ai_output_choices from events.properties and exposes
        # them as top-level columns on posthog.ai_events (input, output_choices, output).
        messages = _first_messages((props.get("$ai_input"), raw.get("input")), "user")
        messages += _first_messages(
            (props.get("$ai_output_choices"), raw.get("output_choices"), props.get("$ai_output"), raw.get("output")),
            "assistant",
        )
        record: Raw = {"messages": messages}
        trace_id = raw.get("trace_id") or props.get("$ai_trace_id") or raw.get("uuid") or raw.get("id")
        if trace_id:
            record["id"] = str(trace_id)
        session_id = raw.get("session_id") or props.get("$ai_session_id")
        if session_id:
            record["session_id"] = str(session_id)
        timestamp = iso_or_none(raw.get("timestamp"))
        if timestamp:
            record["timestamp"] = timestamp
        tools = maybe_json(props.get("$ai_tools") if props.get("$ai_tools") is not None else raw.get("tools"))
        if isinstance(tools, list):
            valid_tools = [t for t in tools if isinstance(t, dict)]
            if valid_tools:
                record["tools"] = valid_tools
        own = {k: v for k, v in props.items() if not str(k).startswith("$")}
        provider_name = raw.get("provider") or props.get("$ai_provider")
        if provider_name and "provider" not in own:
            own["provider"] = provider_name
        record["metadata"] = record_metadata(
            "posthog",
            own,
            model=raw.get("model") or props.get("$ai_model"),
            version=own.get("version") or own.get("model_version"),
            user_id=raw.get("distinct_id"),
            name=raw.get("span_name") or props.get("$ai_span_name"),
        )
        metric_sources = (
            ("input_tokens", "input_tokens", "$ai_input_tokens"),
            ("output_tokens", "output_tokens", "$ai_output_tokens"),
            ("total_tokens", "total_tokens", "$ai_total_tokens"),
            ("cost_usd", "total_cost_usd", "$ai_total_cost_usd"),
            ("latency_s", "latency", "$ai_latency"),
        )
        metrics: dict[str, float] = {}
        for key, col, prop in metric_sources:
            col_val = _number(raw.get(col))
            prop_val = _number(props.get(prop))
            # Prefer a positive column value; fall back to properties when a ClickHouse column
            # defaults to 0 or is empty/unparseable while properties carries a real value.
            if col_val is not None and col_val > 0:
                metrics[key] = col_val
            elif prop_val is not None and prop_val >= 0:
                metrics[key] = prop_val
            elif col_val is not None and col_val >= 0:
                metrics[key] = col_val
        if "input_tokens" in metrics and "output_tokens" in metrics:
            derived = metrics["input_tokens"] + metrics["output_tokens"]
            if "total_tokens" not in metrics or (derived > 0 and metrics["total_tokens"] <= 0):
                metrics["total_tokens"] = derived
        if metrics:
            record["metrics"] = metrics
        return record

    def to_score_update(self, raw: Raw) -> ScoreUpdate | None:
        props = self._props(raw)
        if not props.get("$ai_trace_id"):
            return None
        responses: dict[str, float] = {}  # question id ("" = the legacy first-question key) -> number
        for key, value in props.items():
            if str(key).startswith("$survey_response"):
                number = _number(value)
                if number is not None:
                    responses[str(key).removeprefix("$survey_response").lstrip("_")] = number
        thumbs = _thumbs_question(props, responses)
        scores: dict[str, float] = {}
        for question, number in responses.items():
            if question == thumbs and number in THUMBS:
                scores["thumbs"] = THUMBS[int(number)]
            else:
                scores[question or str(props.get("$survey_id") or "survey")] = number
        if not scores:
            return None
        return ScoreUpdate(str(props["$ai_trace_id"]), scores, updated_at=iso_or_none(raw.get("created_at") or raw.get("timestamp")))


def _first_messages(candidates: tuple[Any, ...], default_role: str) -> list[dict[str, Any]]:
    for candidate in candidates:
        if candidate is None or candidate == "":
            continue
        parsed = maybe_json(candidate)
        if not parsed:
            continue
        msgs = coerce_messages(parsed, default_role=default_role)
        if msgs:
            return msgs
    return []


def _number(value: Any) -> float | None:
    number = score_value(value)
    if number is None and isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return None
    return number if number is not None and math.isfinite(number) else None


def _thumbs_question(props: dict[str, Any], responses: dict[str, float]) -> str | None:
    """The thumbs question of an LLM-trace feedback survey: its first question. That is
    ``$survey_questions[0]`` when the event lists the questions (posthog-js does), the legacy
    ``$survey_response`` key, or else the only numeric answer (a manual capture sends the
    thumbs answer and, at most, a follow-up text answer)."""
    questions = maybe_json(props.get("$survey_questions"))
    if isinstance(questions, list) and questions and isinstance(questions[0], dict) and questions[0].get("id"):
        first = str(questions[0]["id"])
        if first in responses:
            responses.pop("", None)  # the legacy key repeats the first answer
            return first
    if "" in responses:
        return ""
    return next(iter(responses)) if len(responses) == 1 else None
