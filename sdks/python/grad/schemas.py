"""Your decision schema (a Pydantic model, or a JSON Schema) as decision questions.

Each field is one question; its description is the question text. Through JSON Schema:

- ``bool`` is a yes/no question (SystemOne ``noul``);
- a ``Literal`` or ``Enum`` of strings is a ``choice``;
- a bounded ``int`` (``Field(ge=1, le=5)``) or an ``IntEnum`` is a ``score`` (ordered levels);
- ``Annotated[Literal[...], grad.ordinal]`` makes string levels a ``score``;
- ``Annotated[..., grad.options(billing="Charges, refunds")]`` describes options.

Anything else (free text, nested objects, unbounded numbers, more than 64 questions) is an
error naming the field. The rules are in docs/MODEL_CONTRACTS.md; every SDK implements them and
checks ``tests/fixtures/contracts/schemas.json``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._errors import GradError
from .contracts import fingerprint

__all__ = ["DecisionSchemaError", "LocalQuestion", "decision_questions", "json_schema_of", "options", "ordinal"]

MAX_QUESTIONS = 64
MAX_OPTIONS = 255
#: Field names a decision result keeps for its metadata (r.id, r.version, ...), in every SDK.
RESERVED_NAMES = ("answers", "data", "fallback", "fallback_reason", "id", "model", "request_id", "server_latency_ms", "usage", "value", "values", "version")
ORDINAL_KEY = "x-grad-ordinal"
OPTIONS_KEY = "x-grad-options"


class DecisionSchemaError(GradError, TypeError):
    """A schema field can't be a decision question (``field`` names it)."""

    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(message, code="invalid_schema")
        self.field = field


class _Annotation:
    """A grad annotation: adds its keys to the field's JSON Schema (Pydantic calls this hook)."""

    def __init__(self, extra: Mapping[str, Any]) -> None:
        self.extra = dict(extra)

    def __get_pydantic_json_schema__(self, core_schema: Any, handler: Any) -> Any:
        schema = handler(core_schema)
        schema.update(self.extra)
        return schema

    def __repr__(self) -> str:
        return f"grad.annotation({self.extra!r})"


ordinal = _Annotation({ORDINAL_KEY: True})
"""``Annotated[Literal["low", "mid", "high"], grad.ordinal]``: ordered string levels (a score question)."""


def options(**descriptions: str | None) -> _Annotation:
    """Per-option descriptions: ``Annotated[Literal["billing", "technical"], grad.options(billing="Charges, refunds")]``.

    For a yes/no field, describe ``true`` and ``false``; for a score, each level (``**{"1": "calm"}``)."""
    for key, value in descriptions.items():
        if value is not None and not isinstance(value, str):
            raise TypeError(f"grad.options({key}=...) must be a string description.")
    return _Annotation({OPTIONS_KEY: dict(descriptions)})


@dataclass(frozen=True)
class LocalQuestion:
    """One question from your schema: SystemOne type, option keys, wording, and the native value of
    each option (``values``: ``True``/``False`` for yes/no, the enum values, the score levels)."""

    name: str
    type: str
    options: tuple[str, ...]
    instructions: str
    criteria: Any
    values: tuple[Any, ...]
    kind: str
    """``yes_no``, ``choice`` or ``score``."""

    def to_json(self) -> dict[str, Any]:
        """The question as SystemOne takes it."""
        out: dict[str, Any] = {"type": self.type, "instructions": self.instructions}
        if self.criteria is not None:
            out["criteria"] = self.criteria
        return out

    def to_recipe_json(self) -> dict[str, Any]:
        """The question as ``DecisionModelRecipe(schema=...)`` trains it: SystemOne's shape plus,
        for a score, ``levels`` (each level's native value, so labels map by value)."""
        out = self.to_json()
        if self.type == "score":
            out["levels"] = list(self.values)
        return out


def json_schema_of(schema: Any) -> Mapping[str, Any]:
    """A JSON Schema from a Pydantic model class (``model_json_schema()``) or a JSON Schema mapping."""
    if isinstance(schema, Mapping):
        return schema
    method = getattr(schema, "model_json_schema", None)
    if callable(method):
        result = method()
        if isinstance(result, Mapping):
            return result
    raise TypeError(
        f"schema must be a Pydantic model class or a JSON Schema mapping, got {getattr(schema, '__name__', type(schema).__name__)}."
    )


def decision_questions(schema: Any, *, require_descriptions: bool = True) -> tuple[LocalQuestion, ...]:
    """Your schema's fields as decision questions, in field order."""
    root = json_schema_of(schema)
    title = root.get("title") or getattr(schema, "__name__", "schema")
    resolved = _resolve(root, root)
    properties = resolved.get("properties")
    if resolved.get("type") not in (None, "object") or not isinstance(properties, Mapping) or not properties:
        raise DecisionSchemaError(f"{title}: a decision schema is an object with at least one field.")
    if len(properties) > MAX_QUESTIONS:
        raise DecisionSchemaError(f"{title} has {len(properties)} fields; a decision model answers at most {MAX_QUESTIONS} questions.")
    return tuple(_question(str(name), prop, root, require_descriptions) for name, prop in properties.items())


def local_fingerprint(questions: Sequence[LocalQuestion]) -> str:
    return fingerprint("decision", {q.name: {"type": q.type, "options": list(q.options)} for q in questions})


def _question(name: str, prop: Any, root: Mapping[str, Any], require_descriptions: bool) -> LocalQuestion:
    if not 1 <= len(name) <= 200 or "." in name:
        raise DecisionSchemaError(f"Field {name!r}: question names are 1 to 200 characters without '.'.", field=name)
    if name in RESERVED_NAMES:
        raise DecisionSchemaError(
            f"Field {name!r} is reserved for a decision's metadata ({', '.join(RESERVED_NAMES)}); rename the field.", field=name
        )
    schema = _resolve(prop, root)
    description = schema.get("description")
    if not isinstance(description, str) or not description.strip():
        if require_descriptions:
            raise DecisionSchemaError(
                f"Field {name!r} needs a description: it is the question the model answers (Field(description=...)).", field=name
            )
        description = ""
    described = schema.get(OPTIONS_KEY) if isinstance(schema.get(OPTIONS_KEY), Mapping) else {}
    assert isinstance(described, Mapping)
    kind = schema.get("type")
    enum = schema.get("enum")
    if enum is None and "const" in schema:
        enum = [schema["const"]]

    if kind == "boolean" and enum is None:
        _known(name, described, ("true", "false"))
        criteria = {k: described[k] for k in ("true", "false") if k in described} or None
        return LocalQuestion(name, "noul", ("true", "false"), description, criteria, (True, False), "yes_no")

    if isinstance(enum, list) and enum and all(isinstance(v, str) for v in enum):
        values = tuple(enum)
        if len(set(values)) != len(values) or not 2 <= len(values) <= MAX_OPTIONS:
            raise DecisionSchemaError(f"Field {name!r}: a choice needs 2 to {MAX_OPTIONS} distinct options.", field=name)
        _known(name, described, values)
        if schema.get(ORDINAL_KEY) is True:
            levels = [described.get(v) or v for v in values]
            return LocalQuestion(name, "score", _levels(len(values)), description, levels, values, "score")
        return LocalQuestion(name, "choice", values, description, {v: described.get(v) for v in values}, values, "choice")

    if isinstance(enum, list) and enum and all(isinstance(v, int) and not isinstance(v, bool) for v in enum):
        values = tuple(sorted(set(enum)))
        return _score(name, description, values, described)

    if kind == "integer":
        low = _bound(schema, "minimum", "exclusiveMinimum", 1)
        high = _bound(schema, "maximum", "exclusiveMaximum", -1)
        if low is None or high is None:
            raise DecisionSchemaError(
                f"Field {name!r}: an int is a score question only with bounds (Field(ge=1, le=5)) or as an IntEnum.", field=name
            )
        if not 2 <= high - low + 1 <= MAX_OPTIONS:
            # Checked before building the range: an unbounded int has billions of levels.
            raise DecisionSchemaError(
                f"Field {name!r}: a score needs 2 to {MAX_OPTIONS} levels, got {high - low + 1}.", field=name
            )
        return _score(name, description, tuple(range(low, high + 1)), described)

    shown = kind or ("object" if "properties" in schema else "this type")
    raise DecisionSchemaError(
        f"Field {name!r} ({shown}) can't be a decision question: use bool (yes/no), a Literal or Enum (choice), "
        "or a bounded int or IntEnum (score).",
        field=name,
    )


def _score(name: str, description: str, values: tuple[int, ...], described: Mapping[str, Any]) -> LocalQuestion:
    if not 2 <= len(values) <= MAX_OPTIONS:
        raise DecisionSchemaError(f"Field {name!r}: a score needs 2 to {MAX_OPTIONS} levels, got {len(values)}.", field=name)
    _known(name, described, tuple(str(v) for v in values))
    levels = [described.get(str(v)) or str(v) for v in values]
    return LocalQuestion(name, "score", _levels(len(values)), description, levels, values, "score")


def _levels(count: int) -> tuple[str, ...]:
    return tuple(str(i) for i in range(count))


def _bound(schema: Mapping[str, Any], inclusive: str, exclusive: str, step: int) -> int | None:
    value = schema.get(inclusive)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer():
        return int(value)
    value = schema.get(exclusive)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer():
        return int(value) + step
    return None


def _known(name: str, described: Mapping[str, Any], keys: Sequence[str]) -> None:
    unknown = [k for k in described if k not in keys]
    if unknown:
        raise DecisionSchemaError(f"Field {name!r}: grad.options names {unknown}, which aren't its options {list(keys)}.", field=name)


def _resolve(schema: Any, root: Mapping[str, Any], depth: int = 0) -> Mapping[str, Any]:
    """``schema`` with ``$ref``s, single-``allOf`` wrappers and nullable ``anyOf``/``oneOf``
    unwrapped; the outer keys (description, grad annotations) win over the referenced schema's."""
    if not isinstance(schema, Mapping) or depth > 16:
        return {}
    outer = {k: v for k, v in schema.items() if k not in ("$ref", "allOf", "anyOf", "oneOf")}
    inner: Mapping[str, Any] = {}
    ref = schema.get("$ref")
    if isinstance(ref, str):
        inner = _resolve(_pointer(root, ref), root, depth + 1)
    for key in ("allOf", "anyOf", "oneOf"):
        parts = schema.get(key)
        if isinstance(parts, list):
            real = [p for p in parts if not (isinstance(p, Mapping) and p.get("type") == "null")]
            if len(real) == 1:
                inner = _resolve(real[0], root, depth + 1)
            elif real:
                return {**outer, "type": "union"}
    if isinstance(outer.get("type"), list):
        types = [t for t in outer["type"] if t != "null"]
        outer["type"] = types[0] if len(types) == 1 else "union"
    return {**inner, **outer}


def _pointer(root: Mapping[str, Any], ref: str) -> Any:
    if not ref.startswith("#/"):
        return {}
    node: Any = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            return {}
        node = node[part]
    return node
