"""Decision models served on Gradiated Cloud, typed by your own schema.

``client.decision(name, schema=Triage)`` returns a :class:`DecisionModel`; ``decide(x)`` asks the
deployed version your schema's questions about ``x`` and returns a :class:`DecisionResult` whose
fields are typed like your schema (``r.escalate``, ``r.category``), with each answer's
probabilities in ``r.answers`` and ``r.id``/``r.version`` for your logs. The schema is a Pydantic
model (or a JSON Schema): see :mod:`grad.schemas` for how fields map to questions.

It checks your schema against the deployed version's contract on first use (``ContractMismatch``
on structural drift), always sends the trained question wording, retries transient failures
under a hard ``timeout`` and raises typed errors; it falls back only to an explicit ``default=``.
"""

from __future__ import annotations

import asyncio
import json
import re

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, TypeGuard, TypeVar, Union

import httpx

from .contracts import Contract, ContractCheck, DecisionContractQuestion
from .deployed import (
    DEFAULT_CONCURRENCY,
    GENERATION_ID_HEADER,
    ContractMismatch,
    DeadlineExceeded,
    DeployedModel,
    DeployedModelError,
    InvalidInput,
    ModelNotFound,
    RateLimited,
    Unavailable,
    Usage,
    log,
    positive,
    require_inference_key,
    run_async,
    run_many,
    system_one_latency,
    system_one_request_id,
)
from .schemas import DecisionSchemaError, LocalQuestion, decision_questions, local_fingerprint

if TYPE_CHECKING:
    from .client import Grad

__all__ = [
    "DEFAULT_DECISION_TIMEOUT",
    "Answers",
    "ChoiceAnswer",
    "DecisionModel",
    "DecisionResult",
    "ScoreAnswer",
    "YesNoAnswer",
    "check_decision",
]

DEFAULT_DECISION_TIMEOUT = 30.0
"""Seconds a ``decide`` call may take in all: the first contract load, retries and backoff."""

T = TypeVar("T")


@dataclass(frozen=True)
class YesNoAnswer:
    """A yes/no question: ``value`` is ``probability >= threshold`` (0.5 by default)."""

    value: bool
    probability: float


@dataclass(frozen=True)
class ChoiceAnswer:
    """A choice: ``value`` is the most likely option, ``confidence`` its probability."""

    value: Any
    confidence: float
    probabilities: dict[str, float]


@dataclass(frozen=True)
class ScoreAnswer:
    """A score: ``value`` is the most likely level (your schema's level value), ``expected`` the
    probability-weighted mean level when levels are numbers, ``probabilities`` by level."""

    value: Any
    expected: float | None
    confidence: float
    probabilities: dict[str, float]


Answer = Union[YesNoAnswer, ChoiceAnswer, ScoreAnswer]


class Answers(Mapping[str, Answer]):
    """Each answer with its probabilities, by field name: ``r.answers.category.probabilities``."""

    def __init__(self, answers: Mapping[str, Answer]) -> None:
        self._answers = dict(answers)

    def __getattr__(self, name: str) -> Answer:
        try:
            return self._answers[name]
        except KeyError:
            raise AttributeError(f"no answer for {name!r} (asked: {', '.join(self._answers) or 'none'})") from None

    def __getitem__(self, name: str) -> Answer:
        return self._answers[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._answers)

    def __len__(self) -> int:
        return len(self._answers)

    def __repr__(self) -> str:
        return f"Answers({self._answers!r})"


@dataclass(frozen=True)
class DecisionResult(Generic[T]):
    """One decision. Your schema's fields read directly (``r.category``); ``data`` is your schema's
    instance (built without validation, so ``only=`` leaves other fields unset), ``value`` the only
    answer of a one-question call. ``fallback`` is ``True`` when ``default=`` answered."""

    data: T
    values: dict[str, Any]
    answers: Answers
    id: str | None = None
    """The gateway's generation ID: log it beside your own outcome to join answers to traces."""
    version: str | None = None
    """The version that answered."""
    model: str | None = None
    usage: Usage = field(default_factory=Usage)
    fallback: bool = False
    fallback_reason: str | None = None
    request_id: str | None = None
    server_latency_ms: float | None = None

    def __getattr__(self, name: str) -> Any:
        values = self.__dict__.get("values", {})
        if name in values:
            return values[name]
        raise AttributeError(name)

    @property
    def value(self) -> Any:
        """The only answer's value (one-question schemas or ``only=[name]``)."""
        if len(self.values) != 1:
            raise AttributeError(f"value needs exactly one answer; this decision has {', '.join(self.values) or 'none'}.")
        return next(iter(self.values.values()))


class DecisionModel(DeployedModel, Generic[T]):
    """A decision model on Gradiated Cloud, typed by ``schema``; see :meth:`grad.Grad.decision`."""

    _shape = "decision"

    def __init__(
        self,
        client: Grad,
        name: str,
        *,
        schema: type[T] | Any,
        thresholds: Mapping[str, float] | None = None,
        timeout: float = DEFAULT_DECISION_TIMEOUT,
    ) -> None:
        super().__init__(client, name, timeout=timeout)
        self.schema = schema
        self.questions: dict[str, LocalQuestion] = {q.name: q for q in decision_questions(schema, require_descriptions=False)}

        self._thresholds = dict(thresholds or {})
        for field_name, threshold in self._thresholds.items():
            question = self.questions.get(field_name)
            if question is None or question.kind != "yes_no":
                raise ValueError(f"thresholds.{field_name}: must name a boolean question in the schema")
            if not _probability(threshold):
                raise ValueError(f"thresholds.{field_name}: expected a probability from 0 to 1")

    def decide(self, x: Any, *, only: Sequence[str] | None = None, default: T | None = None, timeout: float | None = None) -> DecisionResult[T]:
        """Answer your schema's questions about ``x``: text, a JSON object (a dict, dataclass or
        Pydantic model) or a list such as chat messages.

        ``only`` asks a subset of the fields. Failures raise :class:`grad.ModelNotFound`,
        :class:`grad.ContractMismatch`, :class:`grad.RateLimited`, :class:`grad.Unavailable`
        (``DeadlineExceeded`` past ``timeout``) or :class:`grad.InvalidInput`. ``default`` (an
        instance of your schema) is returned instead, with ``fallback=True`` and a logged warning,
        only when the deployed model can't answer (``ModelNotFound``, ``RateLimited``,
        ``Unavailable``, or ``InvalidInput`` from the server); ``ContractMismatch`` and invalid
        arguments always raise, since a fallback would hide a bug. Inference requires a workspace API key.
        With only a CLI login this raises :class:`grad.DeployedModelError` with code
        ``api_key_required``, even with a default.
        """
        state = _state(x)
        asked = self._asked(only)
        deadline = self._deadline(timeout)
        try:
            contract = self._checked_contract(deadline)
            questions = {name: self._wording(contract, name) for name in asked}
            data, headers = self._post("/v1/systemone", {"model": contract.served_as, "state": state, "questions": questions}, deadline)
            return self._result(data, headers, contract, asked)
        except (ModelNotFound, RateLimited, Unavailable, InvalidInput) as exc:
            # ContractMismatch and argument errors always raise: they're bugs, not outages.
            if default is None or isinstance(exc, ContractMismatch):
                raise
            log.warning("decision model %s failed (%s); using default", self.ref, exc)
            return self._fallback(default, asked, exc)

    def decide_many(
        self,
        xs: Iterable[Any],
        *,
        only: Sequence[str] | None = None,
        default: T | None = None,
        timeout: float | None = None,
        concurrency: int = DEFAULT_CONCURRENCY,
    ) -> list[DecisionResult[T]]:
        """``decide`` for each of ``xs``, ``concurrency`` at a time; results in input order. Each call
        has its own ``timeout``; without ``default`` the first failure raises after all finish."""
        self._slots.at_least(concurrency if isinstance(concurrency, int) else 0)
        return run_many(lambda x: self.decide(x, only=only, default=default, timeout=timeout), xs, concurrency)

    async def adecide(self, x: Any, *, only: Sequence[str] | None = None, default: T | None = None, timeout: float | None = None) -> DecisionResult[T]:
        """``decide`` without blocking the event loop. ``timeout`` is a hard deadline from this call
        (``DeadlineExceeded``, or ``default`` when given)."""
        seconds = positive(timeout if timeout is not None else self.timeout, "timeout")
        asked = self._asked(only)
        require_inference_key(self._client)
        try:
            return await run_async(self.decide, x, only=only, default=default, timeout=seconds, _within=seconds)
        except asyncio.TimeoutError:
            error = DeadlineExceeded(f"{self.ref} didn't answer within the timeout.", code="timeout")
            if default is None:
                raise error from None
            log.warning("decision model %s timed out; using default", self.ref)
            return self._fallback(default, asked, error)

    async def adecide_many(
        self,
        xs: Iterable[Any],
        *,
        only: Sequence[str] | None = None,
        default: T | None = None,
        timeout: float | None = None,
        concurrency: int = DEFAULT_CONCURRENCY,
    ) -> list[DecisionResult[T]]:
        """``decide_many`` without blocking the event loop."""
        return await run_async(self.decide_many, list(xs), only=only, default=default, timeout=timeout, concurrency=concurrency)

    def check(self, *, timeout: float | None = None) -> ContractCheck:
        """Compare your schema with the deployed version's contract (what ``grad check`` runs)."""
        return self._check(self._current_contract(self._deadline(timeout)))

    # -- internals ------------------------------------------------------------------------

    def _check(self, contract: Contract) -> ContractCheck:
        return check_decision(self.questions.values(), contract)

    def _asked(self, only: Sequence[str] | None) -> list[str]:
        if only is None:
            return list(self.questions)
        if isinstance(only, str):
            only = [only]
        names = [str(n) for n in only]
        unknown = [n for n in names if n not in self.questions]
        if unknown or not names or len(set(names)) != len(names):
            raise InvalidInput(
                f"only= must name distinct fields of {getattr(self.schema, '__name__', 'the schema')} "
                f"({', '.join(self.questions)}); got {names}.",
                code="invalid_only",
            )
        return names

    def _wording(self, contract: Contract, name: str) -> dict[str, Any]:
        """The trained wording (instructions, criteria in trained form) for ``name``; your schema's
        when the trained wording couldn't be read."""
        trained = contract.questions[name]
        if trained.defined:
            out: dict[str, Any] = {"type": trained.type}
            if trained.instructions is not None:
                out["instructions"] = trained.instructions
            if trained.criteria is not None:
                out["criteria"] = trained.criteria
            return out
        local = self.questions[name]
        if not local.instructions:
            raise DecisionSchemaError(f"Field {name!r}: trained wording is unavailable for this version; add a field description.", field=name)
        log.warning("%s: the trained wording of %r is unavailable; sending your schema's", self.ref, name)
        return local.to_json()

    def _result(self, data: Any, headers: httpx.Headers, contract: Contract, asked: list[str]) -> DecisionResult[T]:
        answers = data.get("answers") if isinstance(data, Mapping) else None
        if not isinstance(answers, Mapping):
            raise _invalid(self, "the answers are missing")
        parsed = {name: _answer(self, self.questions[name], contract.questions[name], answers.get(name)) for name in asked}
        values = {name: answer.value for name, answer in parsed.items()}
        return DecisionResult(
            data=_construct(self.schema, values),
            values=values,
            answers=Answers(parsed),
            id=headers.get(GENERATION_ID_HEADER),
            request_id=system_one_request_id(headers),
            server_latency_ms=system_one_latency(data, headers),
            version=contract.version,
            model=contract.model,
            usage=Usage.from_api(data.get("usage")),
        )

    def _fallback(self, default: T, asked: list[str], error: BaseException) -> DecisionResult[T]:
        dumped = _dump(default)
        values = {name: dumped.get(name) for name in asked}
        return DecisionResult(data=default, values=values, answers=Answers({}), model=self.ref.model, fallback=True, fallback_reason=str(error), request_id=getattr(error, "request_id", None))


def check_decision(local: Iterable[LocalQuestion], contract: Contract) -> ContractCheck:
    """The structural and wording differences between your schema's questions and ``contract``."""
    local = list(local)
    errors: list[str] = []
    warnings: list[str] = []
    trained_names = list(contract.questions)
    for q in local:
        trained = contract.questions.get(q.name)
        if trained is None:
            errors.append(f"{q.name}: not a question the deployed model was trained on (trained: {', '.join(trained_names)})")
            continue
        if trained.type != q.type:
            errors.append(f"{q.name}: trained as {_kind(trained.type)}, your schema makes it {q.kind}")
            continue
        if q.type == "choice":
            extra = [o for o in q.options if o not in trained.options]
            missing = [o for o in trained.options if o not in q.options]
            errors += [f"{q.name}: {o!r} is not an option the deployed model was trained on" for o in extra]
            errors += [f"{q.name}: the deployed model can answer {o!r}, which your schema doesn't allow" for o in missing]
            if not extra and not missing and tuple(q.options) != trained.options:
                warnings.append(f"{q.name}: options are in another order than training (harmless)")
        elif q.type == "score" and len(q.options) != len(trained.options):
            errors.append(f"{q.name}: trained with {len(trained.options)} levels, your schema has {len(q.options)}")
        elif q.type == "score" and (scale := _scale_error(q, trained)) is not None:
            errors.append(scale)
        elif trained.defined and _wording_differs(q, trained):
            warnings.append(f"{q.name}: the wording differs from training; the trained wording is sent")
        if q.type == "choice" and trained.defined and _wording_differs(q, trained):
            warnings.append(f"{q.name}: the wording differs from training; the trained wording is sent")
    asked = {q.name for q in local}
    for name in trained_names:
        if name not in asked:
            warnings.append(f"{name}: trained, but not in your schema (never asked)")
    return ContractCheck(contract=contract, local_fingerprint=local_fingerprint(local), errors=tuple(errors), warnings=tuple(dict.fromkeys(warnings)))


_NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
_NUMBERED = re.compile(r"(-?[0-9]+(?:\.[0-9]+)?)\s*(?:[-\u2013\u2014:.)]\s+\S.*|\s+\S.*)?", re.DOTALL)


def _level_key(value: Any) -> Any:
    """A level value compared across languages: numbers by value, everything else as text."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and _NUMBER.fullmatch(value):
        return float(value)
    return str(value)


def _level_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _scale_error(local: LocalQuestion, trained: DecisionContractQuestion) -> str | None:
    """A score whose levels mean other values than your schema's (renumbered, reversed, shifted)
    maps every answer to the wrong level: an error, not a wording difference.

    With ``levels`` (a schema-trained model) the trained values are compared with yours. Without
    them, the trained level names are: identical wording in order is the same scale; numeric
    names, or names that start with a number ("1 - calm"), must number the levels as your values
    do; the same names in another order is a reordered scale; and an undescribed string ordinal's
    values are its level names, so they must match in order."""
    mismatch = (
        f"{local.name}: trained on levels {{trained}}, your schema's are {list(local.values)} "
        "(a renumbered or reordered scale maps answers to the wrong level)"
    )
    if trained.levels is not None:
        if [_level_key(v) for v in trained.levels] != [_level_key(v) for v in local.values]:
            return mismatch.format(trained=list(trained.levels))
        return None
    if not trained.defined or not isinstance(trained.criteria, list) or len(trained.criteria) != len(local.values):
        return None
    names = [_level_text(c) for c in trained.criteria]
    local_names = [_level_text(c) for c in local.criteria] if isinstance(local.criteria, list) else None
    if names == local_names:
        return None
    numbered = [m.group(1) if (m := _NUMBERED.fullmatch(n.strip())) else None for n in names]
    if any(n is not None for n in numbered):
        for number, value in zip(numbered, local.values):
            if number is not None and _level_key(number) != _level_key(value):
                return mismatch.format(trained=names)
        return None
    if local_names is not None and sorted(names) == sorted(local_names):
        return mismatch.format(trained=names)
    undescribed = local_names is not None and local_names == [_level_text(v) for v in local.values]
    if undescribed and all(isinstance(v, str) for v in local.values):
        return mismatch.format(trained=names)
    return None


def _wording_differs(local: LocalQuestion, trained: DecisionContractQuestion) -> bool:
    if not local.instructions:
        return False
    if local.instructions != trained.instructions:
        return True
    if local.type == "choice" and isinstance(trained.criteria, Mapping):
        local_criteria = local.criteria if isinstance(local.criteria, Mapping) else {}
        return any(local_criteria.get(o) != trained.criteria.get(o) for o in trained.options)
    if local.type == "noul":
        return (local.criteria or None) != (trained.criteria or None)
    return bool(local.criteria != trained.criteria)


def _kind(kind: str) -> str:
    return {"noul": "yes_no"}.get(kind, kind)


def _answer(handle: DecisionModel[Any], local: LocalQuestion, trained: DecisionContractQuestion, raw: Any) -> Answer:
    def bad(what: str) -> DeployedModelError:
        return _invalid(handle, f"{local.name}'s {what} is invalid")

    if not isinstance(raw, Mapping) or raw.get("type") != trained.type:
        raise bad("answer type")
    if trained.type == "noul":
        p = raw.get("noul")
        if not _probability(p):
            raise bad("probability")
        return YesNoAnswer(value=float(p) >= handle._thresholds.get(local.name, 0.5), probability=float(p))
    confidence = raw.get("confidence")
    probs = raw.get("probabilities")
    if not _probability(confidence) or not isinstance(probs, Mapping) or not probs:
        raise bad("probabilities")
    if not all(k in trained.options and _probability(v) for k, v in probs.items()):
        raise bad("probabilities")
    if trained.type == "choice":
        choice = raw.get("choice")
        if choice not in trained.options or choice not in local.options:
            raise bad("choice")
        return ChoiceAnswer(value=choice, confidence=float(confidence), probabilities={str(k): float(v) for k, v in probs.items()})
    # score: wire keys are trained level indices "0".."K-1"; your levels give their values.
    by_level = {int(k): float(v) for k, v in probs.items()}
    best = max(by_level, key=lambda i: (by_level[i], -i))
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in local.values)
    expected = sum(p * local.values[i] for i, p in by_level.items()) / (sum(by_level.values()) or 1.0) if numeric else None
    return ScoreAnswer(
        value=local.values[best],
        expected=expected,
        confidence=float(confidence),
        probabilities={str(local.values[i]): p for i, p in sorted(by_level.items())},
    )


def _invalid(handle: DeployedModel, what: str) -> DeployedModelError:
    from .deployed import Unavailable

    return Unavailable(f"{handle.ref} answered invalidly: {what}.", code="invalid_answer")


def _probability(value: Any) -> TypeGuard[float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0.0 <= float(value) <= 1.0


def _construct(schema: Any, values: Mapping[str, Any]) -> Any:
    construct = getattr(schema, "model_construct", None)
    if callable(construct):
        return construct(**values)
    return dict(values)


def _dump(instance: Any) -> dict[str, Any]:
    if isinstance(instance, Mapping):
        return dict(instance)
    dump = getattr(instance, "model_dump", None)
    if callable(dump):
        out = dump()
        if isinstance(out, dict):
            return out
    return dict(getattr(instance, "__dict__", {}))


def _state(x: Any) -> Any:
    if isinstance(x, (str, list)):
        return x
    if isinstance(x, Mapping):
        return dict(x)
    dump = getattr(x, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    if hasattr(x, "__dataclass_fields__"):
        import dataclasses

        return dataclasses.asdict(x)
    if isinstance(x, Sequence) and not isinstance(x, (bytes, bytearray)):
        return list(x)
    raise TypeError("decide() takes text, a JSON object (dict, dataclass or Pydantic model) or a list such as chat messages.")
