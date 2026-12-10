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
from datetime import timezone
from typing import Any

from ..errors import SourceAPIChangedError, SourceUnavailableError
from ..records import coerce_messages, maybe_json, record_metadata, score_value
from .base import Page, Provider, Raw, ScoreUpdate, identifier, iso_or_none, parse_time
from .raw import ProviderObject

EVENTS_COLUMNS = "uuid, event, timestamp, created_at, distinct_id, properties"
AI_EVENTS_COLUMNS = (
    "uuid, event, timestamp, distinct_id, properties, "
    "trace_id, session_id, span_name, model, provider, "
    "input_tokens, output_tokens, total_tokens, total_cost_usd, latency, "
    "input, output, output_choices"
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

    def auth_headers(self, secret: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {secret}"}

    def fetch_traces(self, since: str | None, cursor: str | None) -> Page:
        where = " AND ".join(["event = '$ai_generation'", *self._where()])
        table = "events" if getattr(self, "_use_events_fallback", False) else "posthog.ai_events"
        try:
            return self._events(where, "timestamp", self.window_start(since), self.window_end(), cursor, table=table)
        except SourceAPIChangedError as exc:
            # Older or self-hosted PostHog instances without the posthog.ai_events table reject
            # it with HTTP 400; fall back to the legacy events table once for this provider instance.
            if table == "posthog.ai_events" and "HTTP 400" in str(exc):
                self._use_events_fallback = True
                return self._events(where, "timestamp", self.window_start(since), self.window_end(), cursor, table="events")
            raise

    def _where(self) -> list[str]:
        f = self.query_filters
        where = [f"{column} IN ({', '.join(_quote(v) for v in f.get(key))})" for key, column in COLUMNS_BY_FILTER.items() if f.get(key)]
        where += [f"properties.{k} = {_quote(v)}" for k, v in f.metadata.items() if IDENTIFIER.match(k)]
        return where

    def fetch_scores(self, since: str | None, cursor: str | None) -> Page:
        return self._events(
            "event = 'survey sent' AND properties.$ai_trace_id IS NOT NULL", "created_at", since, self.sync_window_end(), cursor, table="events",
        )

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
        # generations and surveys aren't hidden behind stale cached results.
        body = self.http.post(
            f"/api/projects/{project}/query/",
            {"query": {"kind": "HogQLQuery", "query": sql}, "refresh": "force_blocking"},
        )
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
        props = maybe_json(raw.get("properties"))
        return props if isinstance(props, dict) else raw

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
        raw_input = props.get("$ai_input") if props.get("$ai_input") is not None else raw.get("input")
        raw_output = props.get("$ai_output_choices") if props.get("$ai_output_choices") is not None else raw.get("output_choices")
        if raw_output is None:
            raw_output = props.get("$ai_output") if props.get("$ai_output") is not None else raw.get("output")
        messages = coerce_messages(maybe_json(raw_input), default_role="user")
        messages += coerce_messages(maybe_json(raw_output), default_role="assistant")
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
            val = _number(raw.get(col)) if raw.get(col) is not None else _number(props.get(prop))
            if val is not None and val >= 0:
                metrics[key] = val
        if "total_tokens" not in metrics and "input_tokens" in metrics and "output_tokens" in metrics:
            metrics["total_tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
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
