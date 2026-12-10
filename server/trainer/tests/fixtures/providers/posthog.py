"""PostHog: POST /api/projects/{id}/query/ with a HogQLQuery (``results`` rows + ``columns``),
paged by time and event UUID. Generations are ``$ai_generation`` events; feedback is
``survey sent`` with ``$ai_trace_id`` and ``$survey_response_<question>`` (1 = up, 2 = down)."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

from .base import Condition, ProviderFixture, Req, iso, parse

COLUMNS = ["uuid", "event", "timestamp", "created_at", "distinct_id", "properties"]


class PostHogFixture(ProviderFixture):
    name = "posthog"
    secret = "phx_0123456789"
    project = "12345"
    metadata_keys = ("model", "version", "user_id", "tags", "environment", "name")

    def add_trace(self, i: int, at: datetime) -> None:
        user, assistant = self.messages(i)
        p = self.remember(i, at)
        props = {
            "$ai_trace_id": self.trace_id(i),
            "$ai_session_id": p["session_id"],
            "$ai_span_name": p["name"],
            "$ai_model": p["model"],
            "$ai_provider": "gradiated",
            "$ai_input": [user],
            "$ai_output_choices": [assistant],
            "model_version": p["version"],
            "environment": p["environment"],
            "tags": p["tags"],
            "tier": p["tier"],
        }
        self.traces.append({"uuid": f"evt-{i}", "event": "$ai_generation", "timestamp": iso(at), "created_at": iso(at), "distinct_id": p["user_id"], "properties": props})

    def synced_score(self, name: str) -> str:
        return "thumbs"  # the LLM feedback survey's first question, whatever its id

    def add_score(self, trace_id: str, name: str, value: float, at: datetime) -> None:
        # The thumbs question (a UUID id, listed first in $survey_questions) and a text follow-up.
        thumbs, why = f"0193-{name}", f"0194-{name}"
        props = {
            "$survey_id": "srv-1",
            "$survey_questions": [{"id": thumbs, "question": "Was this helpful?"}, {"id": why, "question": "What went wrong?"}],
            f"$survey_response_{thumbs}": 1 if value >= 1 else 2,
            f"$survey_response_{why}": "" if value >= 1 else "it made things up",
            "$ai_trace_id": trace_id,
        }
        self.scores.append({"uuid": f"evt-s{len(self.scores)}", "event": "survey sent", "timestamp": iso(at), "created_at": iso(at), "distinct_id": "user-7", "properties": props})

    def __init__(self) -> None:
        super().__init__()
        self.legacy_traces: list[dict[str, Any]] = []

    def respond(self, req: Req) -> tuple[int, Any, dict[str, str]]:
        if req.path != f"/api/projects/{self.project}/query/":
            return 404, {"detail": "not found"}, {}
        query = req.body["query"]
        assert query["kind"] == "HogQLQuery"
        sql = query["query"]
        if "event = '$ai_generation'" in sql:
            # PostHog Cloud strips $ai_input/$ai_output_choices from events for rows already
            # stored in posthog.ai_events; only legacy_traces carry content in the legacy scan.
            if "FROM events " in sql and "properties.$ai_input IS NOT NULL" in sql:
                events = self.legacy_traces
            else:
                events = self.traces
        else:
            events = self.scores
        field = "timestamp" if "event = '$ai_generation'" in sql else "created_at"
        lower = re.search(rf"{field} (?:>=|>) '([^']+)'", sql)
        after = parse(lower.group(1)) if lower else None
        uuid_bound = re.search(r"toString\(uuid\) > '([^']+)'", sql)
        upper = re.search(rf"{field} < '([^']+)'", sql)
        until = parse(upper.group(1)) if upper else None
        limit = int(re.search(r"LIMIT (\d+)", sql).group(1))  # type: ignore[union-attr]
        rows = sorted(events, key=lambda e: (parse(e[field]), e["uuid"]))
        if not self.stuck:
            rows = [e for e in rows if (until is None or parse(e[field]) < until) and (
                after is None or parse(e[field]) > after or (
                    parse(e[field]) == after and (uuid_bound is None or e["uuid"] > uuid_bound.group(1))
                )
            )]
        if "event = '$ai_generation'" in sql:
            if "properties.$ai_input IS NOT NULL" in sql:
                rows = [
                    e for e in rows
                    if e["properties"].get("$ai_input") is not None
                    or e["properties"].get("$ai_output_choices") is not None
                    or e["properties"].get("$ai_output") is not None
                ]
            rows = self.serve(self.admit(rows, lambda e: e["properties"]["$ai_trace_id"], self.conditions(sql))[:limit], lambda e: e["properties"]["$ai_trace_id"])
        rows = rows[:limit]
        # properties come back as a JSON string column
        results = [[e[c] if c != "properties" else json.dumps(e[c]) for c in COLUMNS] for e in rows]
        return 200, {"results": results, "columns": COLUMNS, "types": [], "hogql": sql}, {}

    FIELDS = {
        "properties.$ai_model": "model",
        "properties.$ai_span_name": "name",
        "properties.$ai_session_id": "session_id",
        "span_name": "name",
        "distinct_id": "user_id",
    }

    def conditions(self, sql: str) -> list[Condition]:
        found: list[Condition] = []
        for col_coalesce, col_plain, items in re.findall(
            r"(?:coalesce\(nullIf\(([\w.$]+),\s*''\),\s*[\w.$]+\)|([\w.$]+)) IN \(([^)]*)\)", sql
        ):
            column = col_coalesce or col_plain
            found.append((self.FIELDS.get(column, column.removeprefix("properties.")), "in", re.findall(r"'([^']*)'", items)))
        found += [(key, "=", value) for key, value in re.findall(r"properties\.(\w+) = '([^']*)'", sql)]
        found += [("start", "<", parse(when)) for when in re.findall(r"timestamp < '([^']+)'", sql)]
        return found
