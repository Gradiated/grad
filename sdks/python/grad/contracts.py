"""Deployed-model contracts: what a version takes and answers, its fingerprint, and the check of
your local typing against it. The format is specified in docs/MODEL_CONTRACTS.md."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ._errors import GradError

__all__ = [
    "Contract",
    "ContractCheck",
    "ContractMismatch",
    "DecisionContractQuestion",
    "canonical_json",
    "fingerprint",
]

KINDS = {"decision_bundle": "decision", "router_bundle": "router", "encoder_safetensors": "embedding"}
INPUTS = {"decision": "state", "router": "messages", "chat": "messages", "embedding": "text"}


def canonical_json(value: Any) -> str:
    """Sorted keys, no whitespace, only ``"``, ``\\`` and control characters escaped."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def fingerprint(kind: str, structure: Any) -> str:
    """The lowercase hex SHA-256 of ``structure``'s canonical JSON (``kind`` is documentation:
    each shape fingerprints its own structure, see :meth:`Contract.structure`)."""
    del kind
    return hashlib.sha256(canonical_json(structure).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DecisionContractQuestion:
    """A trained decision question: type, options in trained order, and the trained wording
    (``defined`` is ``False`` when the wording couldn't be read)."""

    name: str
    type: str
    options: tuple[str, ...]
    instructions: Any = None
    criteria: Any = None
    defined: bool = True
    levels: tuple[Any, ...] | None = None
    """``score`` trained from a schema: each level's native value, in level order (``[1, 2, 3]``,
    ``["low", "mid", "high"]``); labels and answers map by value."""


@dataclass(frozen=True)
class Contract:
    """A deployed version's contract (see docs/MODEL_CONTRACTS.md)."""

    kind: str
    model: str
    version: str
    version_id: str
    fingerprint: str
    input: str
    questions: Mapping[str, DecisionContractQuestion] = field(default_factory=dict)
    """``decision``: the trained questions, in trained order."""
    candidates: tuple[str, ...] = ()
    """``router``: the candidates, in trained order."""
    fallback: str | None = None
    """``router``: the trained fallback model."""
    base_model: str | None = None
    artifact: str | None = None
    """The grad artifact the version serves (``name@version``), when known."""
    served_as: str = ""
    """The gateway model id of this version: ``org/model/version``."""

    embedding: Mapping[str, Any] | None = None

    def structure(self) -> Any:
        """What the fingerprint covers: the shape's structure, never its wording."""
        return structure(self.kind, self.questions, self.candidates, self.fallback, self.base_model, self.embedding)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "model": self.model,
            "version": self.version,
            "version_id": self.version_id,
            "fingerprint": self.fingerprint,
            "input": self.input,
        }
        if self.kind == "decision":
            out["decision"] = {
                "questions": {
                    q.name: {
                        "type": q.type,
                        "options": list(q.options),
                        "instructions": q.instructions,
                        "criteria": q.criteria,
                        **({} if q.levels is None else {"levels": list(q.levels)}),
                    }
                    for q in self.questions.values()
                }
            }
        elif self.kind == "router":
            out["router"] = {"candidates": list(self.candidates), "fallback": self.fallback}
        elif self.kind == "embedding":
            out["embedding"] = dict(self.embedding or {})
        elif self.kind == "chat":
            out["chat"] = {"base_model": self.base_model}
        return out


def structure(
    kind: str,
    questions: Mapping[str, DecisionContractQuestion] | None = None,
    candidates: Sequence[str] = (),
    fallback: str | None = None,
    base_model: str | None = None,
    embedding: Mapping[str, Any] | None = None,
) -> Any:
    if kind == "decision":
        return {q.name: {"type": q.type, "options": list(q.options)} for q in (questions or {}).values()}
    if kind == "router":
        return {"candidates": sorted(candidates), "fallback": fallback}
    if kind == "embedding":
        return embedding
    return {"base_model": base_model}


def _embedding(base_model: str | None, fields: Mapping[str, Any]) -> dict[str, Any]:
    return {"base_model": base_model, **{k: fields.get(k) for k in ("dimensions", "max_seq_length", "normalize", "pooling")}}


def contract_from_version(
    *, model: str, org: str, version: Mapping[str, Any], definitions: Mapping[str, Any] | None = None
) -> Contract:
    """A version's contract: its ``contract`` field when the server sends one, else derived from
    its ``adapter`` (and, for decision wording, ``definitions``: the artifact manifest's questions)."""
    name = str(version.get("name") or version.get("id") or "")
    version_id = str(version.get("id") or "")
    adapter = version.get("adapter") if isinstance(version.get("adapter"), Mapping) else {}
    assert isinstance(adapter, Mapping)
    source = adapter.get("source")
    artifact = source.get("artifact_id") if isinstance(source, Mapping) else None
    artifact = artifact if isinstance(artifact, str) and artifact else None
    served_as = f"{org}/{model}/{name}"
    sent = version.get("contract")
    if isinstance(sent, Mapping) and isinstance(sent.get("kind"), str):
        return _parse(sent, model=model, name=name, version_id=version_id, artifact=artifact, served_as=served_as, definitions=definitions)

    kind = KINDS.get(str(adapter.get("format") or ""), "chat")
    questions: dict[str, DecisionContractQuestion] = {}
    candidates: tuple[str, ...] = ()
    fallback = None
    if kind == "decision":
        raw = adapter.get("questions")
        if not isinstance(raw, Mapping) or not raw:
            raise ContractError(f"{model}'s version {name} lists no trained questions.")
        for qname, q in raw.items():
            questions[str(qname)] = _question(str(qname), q, (definitions or {}).get(qname))
    elif kind == "router":
        raw_candidates = adapter.get("candidates")
        if not isinstance(raw_candidates, Sequence) or isinstance(raw_candidates, str) or not raw_candidates:
            raise ContractError(f"{model}'s version {name} lists no router candidates.")
        candidates = tuple(str(c) for c in raw_candidates)
        fallback = str(adapter.get("fallback_model") or "") or None
    base_model = str(version.get("base_model_id") or "") or None
    embedding = _embedding(base_model, adapter) if kind == "embedding" else None
    return Contract(
        kind=kind,
        model=model,
        version=name,
        version_id=version_id,
        fingerprint=fingerprint(kind, structure(kind, questions, candidates, fallback, base_model, embedding)),
        input=INPUTS.get(kind, "messages"),
        questions=questions,
        candidates=candidates,
        fallback=fallback,
        base_model=base_model,
        embedding=embedding,
        artifact=artifact,
        served_as=served_as,
    )


def _parse(
    sent: Mapping[str, Any],
    *,
    model: str,
    name: str,
    version_id: str,
    artifact: str | None,
    served_as: str,
    definitions: Mapping[str, Any] | None = None,
) -> Contract:
    kind = str(sent["kind"])
    questions: dict[str, DecisionContractQuestion] = {}
    candidates: tuple[str, ...] = ()
    fallback = None
    base_model = None
    embedding = None
    if kind == "decision":
        block = sent.get("decision") if isinstance(sent.get("decision"), Mapping) else {}
        raw = block.get("questions") if isinstance(block, Mapping) else None
        for qname, q in (raw or {}).items():
            questions[str(qname)] = _question(str(qname), q, (definitions or {}).get(qname))
    elif kind == "router":
        block = sent.get("router") if isinstance(sent.get("router"), Mapping) else {}
        assert isinstance(block, Mapping)
        candidates = tuple(str(c) for c in block.get("candidates") or ())
        fallback = block.get("fallback") if isinstance(block.get("fallback"), str) else None
    elif kind in ("chat", "embedding"):
        block = sent.get(kind) if isinstance(sent.get(kind), Mapping) else {}
        assert isinstance(block, Mapping)
        base_model = block.get("base_model") if isinstance(block.get("base_model"), str) else None
        if kind == "embedding":
            base_model = base_model or None
            embedding = _embedding(base_model, block)
    computed = fingerprint(kind, structure(kind, questions, candidates, fallback, base_model, embedding))
    return Contract(
        kind=kind,
        model=model,
        version=str(sent.get("version") or name),
        version_id=str(sent.get("version_id") or version_id),
        fingerprint=computed,
        input=str(sent.get("input") or INPUTS.get(kind, "messages")),
        questions=questions,
        candidates=candidates,
        fallback=fallback,
        base_model=base_model,
        embedding=embedding,
        artifact=artifact,
        served_as=served_as,
    )


def _question(name: str, raw: Any, definition: Any) -> DecisionContractQuestion:
    raw = raw if isinstance(raw, Mapping) else {}
    kind, options = raw.get("type"), raw.get("options")
    if kind not in ("choice", "noul", "score") or not isinstance(options, Sequence) or isinstance(options, str) or not options:
        raise ContractError(f"The deployed question {name!r} is malformed.")
    wording = raw if "criteria" in raw else definition
    levels = raw.get("levels")
    if levels is None and isinstance(definition, Mapping):
        levels = definition.get("levels")
    native: tuple[Any, ...] | None = None
    if levels is not None:
        if kind != "score" or not isinstance(levels, Sequence) or isinstance(levels, str) or len(levels) != len(options):
            # A malformed scale can't be checked; dropping it would pass a mismatch silently.
            raise ContractError(f"The deployed question {name!r} has malformed levels (one per option, score questions only).")
        native = tuple(levels)
    if not isinstance(wording, Mapping) or "criteria" not in wording:
        return DecisionContractQuestion(name, str(kind), tuple(map(str, options)), defined=False, levels=native)
    return DecisionContractQuestion(
        name, str(kind), tuple(map(str, options)), wording.get("instructions"), wording.get("criteria"), levels=native
    )


class ContractError(GradError):
    """A deployed version's metadata is malformed."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="invalid_contract")


@dataclass(frozen=True)
class ContractCheck:
    """Your local typing compared with a deployed contract: ``errors`` are structural differences
    (calls would fail or mis-type), ``warnings`` harmless ones (wording, order, questions you don't ask)."""

    contract: Contract
    local_fingerprint: str
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_for_mismatch(self) -> ContractCheck:
        if self.errors:
            raise ContractMismatch(self)
        return self

    def report(self) -> str:
        head = f"{self.contract.model}@{self.contract.version} ({self.contract.kind}, fingerprint {self.contract.fingerprint[:12]})"
        lines = [f"{'✓' if self.ok else '✗'} {head}"]
        lines += [f"  error: {e}" for e in self.errors]
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)


# Defined here (not in deployed.py) so contracts has no import cycle; re-exported from grad.
class DeployedModelError(GradError):
    """Base of the errors a deployed-model handle raises. ``cause`` is the underlying error."""

    def __init__(self, message: str, *, code: str, status: int | None = None, cause: BaseException | None = None, request_id: str | None = None) -> None:
        super().__init__(message, code=code, status=status, request_id=request_id)
        self.cause = cause


class ContractMismatch(DeployedModelError):
    """Your schema, candidates or labels differ structurally from what the deployed version was
    trained on. ``check`` has the full comparison; ``str()`` lists each difference."""

    def __init__(self, check: ContractCheck) -> None:
        lines = "\n".join(f"  - {e}" for e in check.errors)
        super().__init__(
            f"{check.contract.model}@{check.contract.version} doesn't match your {check.contract.kind} typing:\n{lines}",
            code="contract_mismatch",
        )
        self.check = check
