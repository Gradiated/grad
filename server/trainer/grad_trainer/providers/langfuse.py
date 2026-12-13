"""Langfuse: observations from ``GET /api/public/v2/observations`` and scores
from ``GET /api/public/v3/scores``. The v1 ``GET /api/public/traces`` read API was removed from
Langfuse Cloud on 2026-11-16; file exports of v1 trace objects still import through
``to_record``.

Only trace-level conditions (tags, trace name, user, session, environment, time) are pushed
to observations so a child span's own metadata or version cannot hide it. All observations
are fetched for a merge sync, not just roots, for the generations' usage and cost. All common filters run on
the mapped trace.

Secret: ``PUBLIC_KEY:SECRET_KEY`` (HTTP Basic). Keys are scoped to one project.
Docs: https://langfuse.com/docs/api-and-data-platform/features/public-api
"""

from __future__ import annotations

import base64
import json
import math
from functools import cached_property
from typing import Any

from ..errors import InvalidManifestError, SourceAuthError, SourceUnavailableError, SourceUnreachableError
from ..records import BinaryContentError, check_content, coerce_messages, coerce_scores, contains_type, maybe_json, record_metadata, score_value
from .base import Page, Provider, Raw, ScoreUpdate, identifier, iso_or_none
from .raw import OmittedBytes, ProviderObject

OBSERVATION_FIELDS = "core,basic,time,io,metadata,model,usage,prompt,metrics,trace_context"
SCORE_FIELDS = "details,subject,annotation"
# grad filter key -> Langfuse v2 observations filter column (stringOptions, any of)
OPTION_COLUMNS = {"name": "traceName", "user_id": "userId", "session_id": "sessionId"}
FILE_ALIASES = {
    "traceId": "trace_id", "startTime": "start_time", "endTime": "end_time",
    "parentObservationId": "parent_observation_id", "isRootObservation": "is_root_observation",
    "userId": "user_id", "sessionId": "session_id", "traceName": "trace_name",
    "model": "provided_model_name", "usageDetails": "usage_details", "costDetails": "cost_details",
    "totalCost": "total_cost", "dataType": "data_type", "createdAt": "created_at", "updatedAt": "updated_at",
}


class BinaryMappingError(InvalidManifestError):
    """A selected Langfuse field contains a binary placeholder."""


class BinaryObservationError(BinaryMappingError):
    """A later observation in this export may change which field is selected."""


def _location(value: Any, table: str = "observations_v2") -> str:
    if isinstance(value, OmittedBytes) and value.position is not None:
        file, row = value.position
        return f" in {table} export at row {row} (manifest file {file + 1})"
    if isinstance(value, (dict, list)):
        for item in value.values() if isinstance(value, dict) else value:
            if location := _location(item, table):
                return location
    return ""


def _binary_placeholders(value: Any) -> Any:
    # Reuse the message mapper's binary checks without storing the bytes.
    if isinstance(value, OmittedBytes):
        return b"?"
    if isinstance(value, dict):
        return {k: _binary_placeholders(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_binary_placeholders(v) for v in value]
    return value


def _messages(raw: Raw) -> list[Raw]:
    messages = []
    for field, role in (("input", "user"), ("output", "assistant")):
        value = raw.get(field)
        if contains_type(value, (OmittedBytes,)):
            try:
                check_content(coerce_messages(_binary_placeholders(value), default_role=role))
            except BinaryContentError:
                raise BinaryObservationError(f"Binary {field} in selected Langfuse observation{_location(value)}") from None
        messages.extend(coerce_messages(_io(value), default_role=role))
    return messages


class LangfuseProvider(Provider):
    name = "langfuse"
    default_host = "https://cloud.langfuse.com"
    page_size = 1000  # v2 observations max; v3 scores max is 100
    requests_per_minute = 30  # the Hobby tier's general API limit (Core 100, Pro 1000)
    pushdown_filters = frozenset({"tags", "environment", *OPTION_COLUMNS, "from", "to"})

    def auth_headers(self, secret: str) -> dict[str, str]:
        public, sep, private = secret.partition(":")
        if not (sep and public and private):
            raise SourceAuthError("The Langfuse secret must be 'PUBLIC_KEY:SECRET_KEY' (pk-lf-...:sk-lf-...).")
        return {"Authorization": "Basic " + base64.b64encode(f"{public}:{private}".encode()).decode()}

    def fetch_traces(self, since: str | None, cursor: str | None) -> Page:
        body = self.http.get(
            "/api/public/v2/observations",
            isRootObservation=None if self.whole_traces else "true",
            fields=OBSERVATION_FIELDS,
            limit=self.page_size,
            fromStartTime=self.window_start(since),
            toStartTime=self.window_end(),
            environment=list(self.query_filters.get("environment")) or None,
            expandMetadata=",".join(key for key in self.filters.metadata if "," not in key) or None,
            filter=self._conditions(),
            cursor=cursor,
        )
        return Page(self.items(body, "data"), (body.get("meta") or {}).get("cursor"))

    def _conditions(self) -> str | None:
        f = self.query_filters
        conditions: list[dict[str, Any]] = []
        if f.get("tags"):
            conditions.append({"type": "arrayOptions", "column": "tags", "operator": "all of", "value": list(f.get("tags"))})
        for key, column in OPTION_COLUMNS.items():
            if f.get(key):
                conditions.append({"type": "stringOptions", "column": column, "operator": "any of", "value": list(f.get(key))})
        return json.dumps(conditions) if conditions else None

    def fetch_scores(self, since: str | None, cursor: str | None) -> Page:
        body = self.http.get(
            "/api/public/v3/scores", fields=SCORE_FIELDS, limit=100, fromTimestamp=since,
            toTimestamp=self.sync_window_end(), cursor=cursor,
        )
        return Page(self.items(body, "data"), (body.get("meta") or {}).get("cursor"))

    @classmethod
    def detect(cls, row: Raw) -> bool:
        return (
            "sessionId" in row or "traceId" in row or ("trace_id" in row and "start_time" in row)
            or ("input" in row and "output" in row and row.get("schema") is None)
        )

    def trace_id(self, raw: Raw) -> str | None:
        return identifier(_field(raw, "traceId") or raw.get("id"))

    def object_project(self, raw: Raw) -> str:
        # An object without its project belongs to the key's: the same ID a blob export's
        # key names, so the API and an export give a trace one record ID.
        return str(raw.get("projectId") or raw.get("project_id") or self.langfuse_project)

    @cached_property
    def langfuse_project(self) -> str:
        """The Langfuse project of the source's key pair (keys are scoped to one project)."""
        try:
            projects = self.items(self.http.get("/api/public/projects"), "data")
        except SourceAuthError:
            raise
        except SourceUnavailableError as error:
            raise SourceUnreachableError(f"Couldn't read the Langfuse key's project to name its records: {error}") from error
        ids = {str(project["id"]) for project in projects if identifier(project.get("id"))}
        if len(ids) != 1:
            raise SourceUnreachableError("Langfuse didn't name exactly one project for this key, so the sync stopped")
        return ids.pop()

    def trace_object(self, raw: Raw) -> ProviderObject | None:
        trace_id = self.trace_id(raw)
        if not trace_id:
            return None

        kind = "observation" if _field(raw, "traceId") else "trace"
        metadata = _fields(raw.get("metadata"))
        omissions = ("metadata_values_may_be_truncated",) if (
            "traceId" in raw and any(isinstance(v, str) and len(v) >= 200 for v in metadata.values())
        ) else ()
        return self.provider_object(raw, trace_id, kind, omissions=omissions)

    def score_trace_id(self, raw: Raw) -> str | None:
        return identifier(_score_target(raw))

    def object_time(self, obj: ProviderObject) -> str | None:
        raw = obj.payload
        return iso_or_none(raw.get("timestamp")) if obj.kind == "score" else _observation_time(raw)

    def map_trace(self, objects: list[ProviderObject]) -> Raw | None:
        observations = [obj for obj in objects if obj.kind in ("trace", "observation")]
        roots = [obj for obj in observations if _is_root(obj)]
        if not roots:
            return None

        # A v1 trace is only a fallback. Its timestamp cannot break a tie
        # between v2 observation roots and may be absent from the export.
        preferred = [obj for obj in roots if obj.kind == "observation"]
        root = min(preferred or roots, key=lambda obj: (self.object_time(obj) or "", obj.id))
        record = self.to_record(root.payload)
        generations = [obj for obj in observations if _is_generation(obj.payload)]
        candidate = _apply_metrics(record, root, generations)
        # A non-root span may never contribute a label. Even the root's
        # label can be superseded by the selected generation.
        for key in ("model", "name"):
            value = record["metadata"].get(key)
            if contains_type(value, (OmittedBytes,)):
                raise BinaryObservationError(f"Binary {key} in selected Langfuse observation{_location(value)}")
        if candidate is not None and candidate is not root and not record["messages"]:
            record["messages"] = _messages(candidate.payload)
        return record

    def map_scores(self, record: Raw, objects: list[ProviderObject]) -> None:
        super().map_scores(record, objects)
        corrections = [obj for obj in objects if obj.kind == "score" and _score_type(obj.payload) == "CORRECTION"]
        if corrections and not _score_value(max(corrections, key=lambda obj: obj.order).payload):
            record.pop("expected_output", None)

    def to_record(self, raw: Raw) -> Raw:
        """A v2 root observation, or a v1 trace object from an export file."""
        for field in ("version", "release", "environment", "tags", "userId", "sessionId"):
            value = _field(raw, field)
            if contains_type(value, (OmittedBytes,)):
                raise BinaryObservationError(f"Binary {field} in selected Langfuse observation{_location(value)}")
        messages = _messages(raw)
        meta = _fields(raw.get("metadata"), record_metadata_keys=True)
        record: Raw = {"messages": messages}
        trace_id = self.trace_id(raw)
        if trace_id:
            record["id"] = trace_id
        if session_id := _field(raw, "sessionId"):
            record["session_id"] = str(session_id)
        timestamp = _observation_time(raw)
        if timestamp:
            record["timestamp"] = timestamp
        inline = raw.get("scores")
        if contains_type(inline, (OmittedBytes,)):
            try:
                scores = coerce_scores(_binary_placeholders(inline))
            except BinaryContentError:
                raise BinaryObservationError(f"Binary content in selected Langfuse scores{_location(inline)}") from None
        else:
            scores = coerce_scores(inline)
        if scores:
            record["scores"] = scores
        record["metadata"] = record_metadata(
            "langfuse",
            meta,
            model=meta.get("model") or _field(raw, "model"),
            version=raw.get("version"),
            release=raw.get("release"),
            tags=raw.get("tags") or None,
            user_id=_field(raw, "userId"),
            environment=raw.get("environment"),
            name=_field(raw, "traceName") or raw.get("name"),
        )
        return record

    def to_score_update(self, raw: Raw) -> ScoreUpdate | None:
        trace_id = self.score_trace_id(raw)
        if not trace_id:
            return None
        def validate(field: Any) -> None:
            if contains_type(field, (OmittedBytes,)):
                raise BinaryMappingError(f"Binary content in Langfuse score{_location(field, 'scores')}")

        validate(_field(raw, "dataType"))
        data_type = _score_type(raw)
        value = _score_value(raw)
        updated = self.object_revision(raw)
        if data_type == "CORRECTION":
            validate(value)
            return ScoreUpdate(trace_id, expected_output=value if value != "" else None, updated_at=updated)
        if data_type not in ("NUMERIC", "BOOLEAN") or not raw.get("name"):
            return None
        if isinstance(value, (dict, list, tuple)):
            return None
        validate(value)
        number = score_value(value)
        if number is None:
            return None
        validate(raw["name"])
        return ScoreUpdate(trace_id, {str(raw["name"]): number}, updated_at=updated)


def _field(raw: Raw, name: str) -> Any:
    return raw.get(name, raw.get(FILE_ALIASES.get(name, name)))


def _io(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if not stripped:
        return None
    if stripped[0] in ('"', "[", "{"):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return value
        return parsed if parsed != "" else None
    return value


def _score_target(raw: Raw) -> Any:
    subject = raw.get("subject")
    if isinstance(subject, dict):
        if subject.get("kind") == "trace":
            return subject.get("id")
        if subject.get("kind") == "observation":
            return subject.get("traceId")
        return None
    return _field(raw, "traceId")


def _score_type(raw: Raw) -> str:
    return str(_field(raw, "dataType") or "NUMERIC").upper()


def _score_value(raw: Raw) -> Any:
    return raw.get("string_value") if _score_type(raw) in ("CATEGORICAL", "TEXT", "CORRECTION") and "string_value" in raw else raw.get("value")


def _observation_time(raw: Raw) -> str | None:
    value = _field(raw, "startTime") or raw.get("timestamp")
    if contains_type(value, (OmittedBytes,)):
        raise BinaryObservationError(f"Binary content in Langfuse observation time{_location(value)}")
    return iso_or_none(value)


def _is_root(obj: ProviderObject) -> bool:
    if obj.kind == "trace":
        return True
    marker = _field(obj.payload, "isRootObservation")
    return marker is True if marker is not None else not _field(obj.payload, "parentObservationId")


def _is_generation(raw: Raw) -> bool:
    kind = str(raw.get("type") or "").upper()
    return kind == "GENERATION" or (not kind and bool(_field(raw, "model") and _usage(raw, strict=False)))


def _number(*values: Any, strict: bool = True) -> float | None:
    for value in values:
        if value is None or isinstance(value, bool):
            continue
        if contains_type(value, (OmittedBytes,)):
            if not strict:
                continue
            raise BinaryObservationError(f"Binary content in selected Langfuse usage{_location(value)}")
        check_content(value)
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError):
            continue
        if math.isfinite(number) and number >= 0:
            return number
    return None


def _fields(value: Any, *, record_metadata_keys: bool = False) -> Raw:
    value = maybe_json(value)
    if isinstance(value, dict):
        return value
    # Arrow represents a Parquet map as key/value pairs.
    if isinstance(value, list):
        fields = {}
        for entry in value:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                continue
            key, item = entry
            # Check before dictionary insertion. Two omitted keys of the
            # same size compare equal, even to a literal marker string.
            if record_metadata_keys and isinstance(key, OmittedBytes):
                raise BinaryObservationError(f"Binary metadata key in selected Langfuse observation{_location(key)}")
            if isinstance(key, str):
                fields[key] = item
        return fields
    return {}


def _usage(raw: Raw, *, strict: bool = True) -> dict[str, float]:
    # Classification and trace totals can use any reported numeric fields.
    # Only the selected generation must have readable mapped counters.
    def number(primary: Any, fallback: Any) -> float | None:
        return _number(primary, fallback, strict=strict)

    usage = _fields(_field(raw, "usageDetails"))
    cost = _fields(_field(raw, "costDetails"))
    input_tokens = number(raw.get("inputUsage"), usage.get("input"))
    output_tokens = number(raw.get("outputUsage"), usage.get("output"))
    total_tokens = number(raw.get("totalUsage"), usage.get("total"))
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    total_cost = number(_field(raw, "totalCost"), cost.get("total"))
    if total_cost is None:
        input_cost = number(raw.get("inputCost"), cost.get("input"))
        output_cost = number(raw.get("outputCost"), cost.get("output"))
        if input_cost is not None and output_cost is not None:
            total_cost = input_cost + output_cost
    return {key: value for key, value in {
        "input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": total_tokens, "cost_usd": total_cost,
    }.items() if value is not None}


def _apply_metrics(record: Raw, root: ProviderObject, generations: list[ProviderObject]) -> ProviderObject | None:
    if not generations:
        # Older trace exports can carry one aggregated usage object.
        metrics = _usage(root.payload)
        if metrics:
            record["metrics"] = metrics
        return None

    metrics: dict[str, float] = {}
    root_model = record["metadata"].get("model")
    # OmittedBytes subclasses str. A literal label with the same spelling
    # is not evidence that the two models match.
    candidates = []
    for obj in generations:
        model = _field(obj.payload, "model")
        if not root_model or (model == root_model and not contains_type((model, root_model), (OmittedBytes,))):
            candidates.append(obj)
    candidate = root if root in generations else candidates[0] if len(candidates) == 1 else None
    if candidate is not None:
        if model := _field(candidate.payload, "model"):
            record["metadata"]["model"] = model
        metrics.update(_usage(candidate.payload))

    reported = [_usage(obj.payload, strict=False) for obj in generations]
    for key in ("input_tokens", "output_tokens", "total_tokens", "cost_usd"):
        values = [values[key] for values in reported if key in values]
        if values:
            metrics[f"trace_{key}"] = math.fsum(values)
    if metrics:
        record["metrics"] = metrics
    return candidate
