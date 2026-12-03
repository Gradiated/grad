"""A fast validity check for the record schema: the import hot path's validator.

``jsonschema`` takes about 0.7 ms per trace-shaped record (most of an import's CPU). The
record schema (``record.schema.json``) uses a handful of keywords, so ``compile_schema``
turns it once into nested closures that answer *is this valid?* exactly as Draft 2020-12
does for those keywords. Callers still ask ``jsonschema`` why a record is invalid (rare).
A schema with any other keyword is refused (``UnsupportedSchema``), so a schema change can't
silently weaken the check: the caller falls back to ``jsonschema``.
"""

from __future__ import annotations

from typing import Any, Callable

Check = Callable[[Any], bool]

#: The keywords compile_schema implements (annotations are ignored).
SUPPORTED = frozenset(
    {"type", "properties", "additionalProperties", "required", "items", "anyOf", "enum", "minLength", "maxLength", "$ref"}
)
ANNOTATIONS = frozenset({"$comment", "$schema", "$defs", "description", "title", "examples", "default", "deprecated"})


class UnsupportedSchema(ValueError):
    pass


def _is_type(name: str) -> Check:
    # Draft 2020-12 semantics as jsonschema implements them: bool is not a number, and an
    # integer is any number with a zero fractional part.
    if name == "object":
        return lambda v: isinstance(v, dict)
    if name == "array":
        return lambda v: isinstance(v, list)
    if name == "string":
        return lambda v: isinstance(v, str)
    if name == "boolean":
        return lambda v: isinstance(v, bool)
    if name == "null":
        return lambda v: v is None
    if name == "number":
        return lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if name == "integer":
        return lambda v: (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and v.is_integer())
    raise UnsupportedSchema(f"unknown type {name!r}")


def _same(a: Any, b: Any) -> bool:
    """JSON equality (enum): 1 == 1.0, but True != 1."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


def compile_schema(root: dict[str, Any]) -> Check:
    """A predicate equal to ``Draft202012Validator(root).is_valid`` (supported keywords only)."""
    defs = root.get("$defs", {})
    compiled: dict[str, Check] = {}

    def ref(target: str) -> Check:
        prefix = "#/$defs/"
        if not target.startswith(prefix) or target[len(prefix) :] not in defs:
            raise UnsupportedSchema(f"unsupported $ref {target!r}")
        name = target[len(prefix) :]
        if name not in compiled:
            compiled[name] = lambda v: False  # placeholder for recursion
            inner = build(defs[name])
            compiled[name] = inner
        return lambda v: compiled[name](v)

    def build(node: Any) -> Check:
        if node is True:
            return lambda v: True
        if node is False:
            return lambda v: False
        if not isinstance(node, dict):
            raise UnsupportedSchema(f"schema node {node!r}")
        unknown = set(node) - SUPPORTED - ANNOTATIONS
        if unknown:
            raise UnsupportedSchema(f"unsupported keywords {sorted(unknown)}")
        checks: list[Check] = []
        if "$ref" in node:
            checks.append(ref(node["$ref"]))
        if "type" in node:
            names = node["type"] if isinstance(node["type"], list) else [node["type"]]
            types = [_is_type(n) for n in names]
            checks.append(lambda v: any(t(v) for t in types))
        if "enum" in node:
            values = list(node["enum"])
            checks.append(lambda v: any(_same(v, e) for e in values))
        if "minLength" in node:
            lo = int(node["minLength"])
            checks.append(lambda v: not isinstance(v, str) or len(v) >= lo)
        if "maxLength" in node:
            hi = int(node["maxLength"])
            checks.append(lambda v: not isinstance(v, str) or len(v) <= hi)
        if "anyOf" in node:
            options = [build(s) for s in node["anyOf"]]
            checks.append(lambda v: any(o(v) for o in options))
        if "items" in node:
            item = build(node["items"])
            checks.append(lambda v: not isinstance(v, list) or all(item(x) for x in v))
        if "required" in node:
            required = list(node["required"])
            checks.append(lambda v: not isinstance(v, dict) or all(k in v for k in required))
        if "properties" in node or "additionalProperties" in node:
            props = {k: build(s) for k, s in node.get("properties", {}).items()}
            extra = node.get("additionalProperties", True)
            rest = None if extra is True else build(extra)

            def objects(v: Any) -> bool:
                if not isinstance(v, dict):
                    return True
                for k, x in v.items():
                    p = props.get(k)
                    if p is not None:
                        if not p(x):
                            return False
                    elif rest is not None and not rest(x):
                        return False
                return True

            checks.append(objects)
        if not checks:
            return lambda v: True
        if len(checks) == 1:
            return checks[0]
        return lambda v: all(c(v) for c in checks)

    return build(root)
