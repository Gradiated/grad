"""On-Policy Distillation (OPD), Prompt Distillation, and Self-Distillation (SDFT).

Composes directly with :class:`grad.Trainer`, :class:`grad.Snapshot`, :class:`grad.Trajectory`,
:class:`grad.Datum`, :class:`grad.Batch`, and RL losses (``losses.ImportanceSampling``,
``losses.PPO``).

* **On-Policy Distillation (OPD):** student rolls out on prompts, a teacher scores the exact
  student completion tokens, and per-token KL advantages shape the student toward the teacher.
* **Prompt Distillation:** student rolls out *without* a long system prompt (or with a short
  one); the teacher (often the same trainer's ``"base"`` weights — zero extra GPU memory) scores
  the student's completions with the full ``system_prompt`` prepended, baking prompt instructions
  into the student LoRA.
* **Self-Distillation (SDFT):** student rolls out on bare prompts; the teacher (``"initial"`` or
  a periodic snapshot) scores those completions conditioned on ``hint_fn(prompt)`` (solutions,
  demonstrations, or rubrics).
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import inspect
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import httpx

from ._errors import GradError
from ._rl import Batch
from ._rollouts import rollout_metrics
from .records import Task, TokenSegment, Trajectory
from .specs import _FORWARD_WEIGHTS_RE, advantages, losses, optim as optim_specs
from .trainers import (
    SAMPLE_DEADLINE_S,
    Datum,
    ForwardBackwardResult,
    OptimStepResult,
    Snapshot,
    Trainer,
    _values,
)

if TYPE_CHECKING:
    pass

__all__ = [
    "DistillMode",
    "DistillStepResult",
    "OnPolicyDistiller",
    "OpenAITeacher",
    "PromptCompletion",
    "PromptDistiller",
    "SelfDistiller",
    "SnapshotTeacher",
    "TeacherScorer",
    "TrainerTeacher",
    "distillation_advantages",
    "distillation_advantages_async",
]

DistillMode = Literal["reverse_kl", "forward_kl", "jsd"]
PromptCompletion = tuple[Sequence[int], Sequence[int]]

_VALID_MODES = frozenset({"reverse_kl", "forward_kl", "jsd"})
_FORWARD_KL_EXP_CLAMP = 20.0
_DEFAULT_FORWARD_KL_CLIP = 10.0
_LOG2 = math.log(2.0)
_UNSET: Any = object()
_ALLOWED_SAMPLE_KEYS = frozenset({"max_tokens", "num_samples", "temperature", "top_p", "stop", "seed", "thinking"})
_DEFAULT_PREFIX_CACHE_MAX = 4096


def _softplus(x: float) -> float:
    """Numerically stable ``log(1 + exp(x))``."""
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _validate_weights(trainer: Any, weights: str | Snapshot) -> str:
    """Validate teacher ``weights`` and Snapshot-Trainer ownership (matching :class:`grad.KL`)."""
    if isinstance(weights, Snapshot):
        same_trainer = weights.trainer is trainer or (
            getattr(weights.trainer, "id", None) is not None
            and getattr(weights.trainer, "id", None) == getattr(trainer, "id", None)
        )
        if not same_trainer:
            raise ValueError(
                f"Teacher snapshot belongs to trainer {getattr(weights.trainer, 'id', weights.trainer)!r}, "
                f"not {getattr(trainer, 'id', trainer)!r}."
            )
        weights = f"snapshot:{weights.seq}"
    elif not isinstance(weights, str):
        raise TypeError(
            f"weights must be a string ('base', 'initial', 'current', 'snapshot:<seq>') or Snapshot, "
            f"got {type(weights).__name__}."
        )
    if not _FORWARD_WEIGHTS_RE.match(weights):
        raise ValueError(f"weights must be 'base', 'initial', 'current', or 'snapshot:<seq>', got {weights!r}.")
    return weights


def _validate_temp(temperature: float | None, *, name: str = "temperature") -> float | None:
    if temperature is None:
        return None
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or not 0.0 < float(temperature) <= 2.0:
        raise ValueError(f"{name} must be a finite number in (0, 2], got {temperature!r}.")
    return float(temperature)


def _check_finite_nonneg(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or float(value) < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}.")
    return float(value)


def _normalize_pairs(
    prompts_and_completions: Sequence[PromptCompletion],
) -> tuple[list[tuple[list[int], list[int]]], list[int]]:
    """Convert pairs to plain int lists and return indices of entries with non-empty completions."""
    pairs: list[tuple[list[int], list[int]]] = []
    non_empty: list[int] = []
    for idx, pair in enumerate(prompts_and_completions):
        prompt, completion = pair
        p = [int(t) for t in _values(prompt)]
        c = [int(t) for t in _values(completion)]
        pairs.append((p, c))
        if c:
            non_empty.append(idx)
    return pairs, non_empty


# --------------------------------------------------------------------------- TeacherScorer


@runtime_checkable
class TeacherScorer(Protocol):
    """Protocol for scoring completion token log-probabilities under a teacher model.

    Given ``[(prompt_tokens, completion_tokens), ...]``, returns one ``list[float]`` per item
    with length ``len(completion_tokens)`` containing ``log P_teacher(completion[j] | prompt + completion[:j])``.
    """

    def score_logprobs(
        self,
        prompts_and_completions: Sequence[PromptCompletion],
    ) -> list[list[float]]:
        """Score completion token log-probabilities for each ``(prompt_tokens, completion_tokens)`` pair."""
        ...


class TrainerTeacher:
    """Score completions with ``trainer.forward(..., weights=...)``.

    Use ``weights="base"`` (Prompt Distillation), ``weights="initial"`` / ``"snapshot:<seq>"``
    (SDFT) on the student trainer for zero extra GPU memory, or pass a separate teacher
    :class:`grad.Trainer` with ``weights="current"`` / ``"base"``.
    """

    def __init__(
        self,
        trainer: Trainer,
        weights: str | Snapshot = "base",
        *,
        temperature: float | None = None,
    ) -> None:
        if not callable(getattr(trainer, "forward", None)):
            raise TypeError(f"TrainerTeacher requires a Trainer with a forward() method, got {type(trainer).__name__}.")
        self.trainer = trainer
        self.weights = _validate_weights(trainer, weights)
        self.temperature = _validate_temp(temperature)

    def _build_datums(
        self,
        pairs: list[tuple[list[int], list[int]]],
        non_empty: list[int],
    ) -> list[Datum]:
        datums: list[Datum] = []
        for idx in non_empty:
            prompt, completion = pairs[idx]
            full = prompt + completion
            weights = [0.0] * len(prompt) + [1.0] * len(completion)
            if weights:
                weights[0] = 0.0
            datums.append(Datum(tokens=full, weights=weights))
        return datums

    def _extract(
        self,
        pairs: list[tuple[list[int], list[int]]],
        non_empty: list[int],
        raw_logprobs: Sequence[Any],
    ) -> list[list[float]]:
        if len(raw_logprobs) != len(non_empty):
            raise ValueError(
                f"TrainerTeacher.forward returned {len(raw_logprobs)} logprob rows for {len(non_empty)} sequences."
            )
        out: list[list[float]] = [[] for _ in pairs]
        for idx, lp_raw in zip(non_empty, raw_logprobs):
            prompt, completion = pairs[idx]
            full_lp = [float(x) for x in _values(lp_raw)]
            expected = len(prompt) + len(completion)
            if len(full_lp) != expected:
                raise ValueError(
                    f"TrainerTeacher logprob length mismatch on item {idx}: expected {expected}, got {len(full_lp)}."
                )
            out[idx] = full_lp[len(prompt) :]
        return out

    def score_logprobs(
        self,
        prompts_and_completions: Sequence[PromptCompletion],
        *,
        temperature: float | None = None,
    ) -> list[list[float]]:
        pairs, non_empty = _normalize_pairs(prompts_and_completions)
        if not non_empty:
            return [[] for _ in pairs]
        eff_temp = self.temperature if temperature is None else _validate_temp(temperature)
        datums = self._build_datums(pairs, non_empty)
        res = self.trainer.forward(datums, weights=self.weights, temperature=eff_temp).result()
        return self._extract(pairs, non_empty, res.logprobs)

    async def score_logprobs_async(
        self,
        prompts_and_completions: Sequence[PromptCompletion],
        *,
        temperature: float | None = None,
    ) -> list[list[float]]:
        pairs, non_empty = _normalize_pairs(prompts_and_completions)
        if not non_empty:
            return [[] for _ in pairs]
        eff_temp = self.temperature if temperature is None else _validate_temp(temperature)
        datums = self._build_datums(pairs, non_empty)
        res = await self.trainer.forward(datums, weights=self.weights, temperature=eff_temp)
        return self._extract(pairs, non_empty, res.logprobs)


class SnapshotTeacher:
    """Score completions via ``snapshot.sample(..., max_tokens=1, prompt_logprobs=True)``.

    Works with any :class:`grad.Snapshot` without needing ``trainer.forward``. Forwards
    ``temperature`` cleanly to ``snapshot.sample(..., temperature=..., prompt_logprobs=True)``
    so prompt log-probs are scored at the exact student sampling temperature.
    """

    def __init__(
        self,
        snapshot: Snapshot,
        *,
        temperature: float = 1.0,
        deadline_s: int = SAMPLE_DEADLINE_S,
    ) -> None:
        if not callable(getattr(snapshot, "sample", None)):
            raise TypeError(f"SnapshotTeacher requires a Snapshot with a sample() method, got {type(snapshot).__name__}.")
        self.snapshot = snapshot
        eff = _validate_temp(temperature)
        assert eff is not None
        self.temperature = eff
        self.deadline_s = int(deadline_s)

    def _extract(
        self,
        pairs: list[tuple[list[int], list[int]]],
        non_empty: list[int],
        results: Sequence[Any],
    ) -> list[list[float]]:
        if len(results) != len(non_empty):
            raise ValueError(
                f"SnapshotTeacher.sample returned {len(results)} results for {len(non_empty)} sequences."
            )
        out: list[list[float]] = [[] for _ in pairs]
        for idx, res in zip(non_empty, results):
            prompt, completion = pairs[idx]
            if res.prompt_logprobs is None:
                raise ValueError(
                    f"SnapshotTeacher.sample omitted prompt_logprobs on item {idx}; "
                    "ensure the server supports prompt_logprobs=True."
                )
            full_lp = [float(x) for x in _values(res.prompt_logprobs)]
            expected = len(prompt) + len(completion)
            if len(full_lp) != expected:
                raise ValueError(
                    f"SnapshotTeacher prompt_logprobs length mismatch on item {idx}: expected {expected}, got {len(full_lp)}."
                )
            out[idx] = full_lp[len(prompt) :]
        return out

    def score_logprobs(
        self,
        prompts_and_completions: Sequence[PromptCompletion],
        *,
        temperature: float | None = None,
    ) -> list[list[float]]:
        pairs, non_empty = _normalize_pairs(prompts_and_completions)
        if not non_empty:
            return [[] for _ in pairs]
        eff_temp = self.temperature if temperature is None else (_validate_temp(temperature) or self.temperature)
        prompts = [pairs[idx][0] + pairs[idx][1] for idx in non_empty]
        res = self.snapshot.sample(
            prompts,
            max_tokens=1,
            num_samples=1,
            temperature=eff_temp,
            prompt_logprobs=True,
            deadline_s=self.deadline_s,
        ).result()
        return self._extract(pairs, non_empty, res.results)

    async def score_logprobs_async(
        self,
        prompts_and_completions: Sequence[PromptCompletion],
        *,
        temperature: float | None = None,
    ) -> list[list[float]]:
        pairs, non_empty = _normalize_pairs(prompts_and_completions)
        if not non_empty:
            return [[] for _ in pairs]
        eff_temp = self.temperature if temperature is None else (_validate_temp(temperature) or self.temperature)
        prompts = [pairs[idx][0] + pairs[idx][1] for idx in non_empty]
        res = await self.snapshot.sample(
            prompts,
            max_tokens=1,
            num_samples=1,
            temperature=eff_temp,
            prompt_logprobs=True,
            deadline_s=self.deadline_s,
        )
        return self._extract(pairs, non_empty, res.results)


def _completions_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if not url:
        raise ValueError("base_url must be a non-empty URL.")
    if url.endswith("/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/completions"
    return f"{url}/v1/completions"


class OpenAITeacher:
    """Score completions against a remote OpenAI-compatible same-tokenizer server (e.g. vLLM or
    SGLang) via ``POST /v1/completions`` with ``echo=True, max_tokens=0, logprobs=1``."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        headers: Mapping[str, str] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"timeout_s must be a positive finite number, got {timeout_s!r}.")
        self.url = _completions_url(base_url)
        self.model = model.strip()
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.headers = dict(headers or {})
        self._client = client if client is not None else httpx.Client(timeout=self.timeout_s)
        self._owns_client = client is None

    def __enter__(self) -> OpenAITeacher:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP client when owned by this teacher."""
        if self._owns_client:
            self._client.close()

    def score_logprobs(
        self,
        prompts_and_completions: Sequence[PromptCompletion],
        *,
        temperature: float | None = None,
    ) -> list[list[float]]:
        pairs, non_empty = _normalize_pairs(prompts_and_completions)
        if not non_empty:
            return [[] for _ in pairs]
        eff_temp = _validate_temp(temperature)
        if eff_temp is not None and eff_temp != 1.0:
            raise ValueError(
                f"OpenAITeacher does not support scoring echo prompt logprobs at temperature={eff_temp} "
                "(OpenAI /v1/completions returns temperature=1.0 logprobs regardless of temperature); "
                "sample at temperature=1.0 or use TrainerTeacher / SnapshotTeacher."
            )
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": [pairs[idx][0] + pairs[idx][1] for idx in non_empty],
            "max_tokens": 0,
            "echo": True,
            "logprobs": 1,
        }

        hdrs = {"Content-Type": "application/json", **self.headers}
        if self.api_key:
            hdrs.setdefault("Authorization", f"Bearer {self.api_key}")

        try:
            resp = self._client.post(self.url, json=body, headers=hdrs, timeout=self.timeout_s)
        except httpx.HTTPError as exc:
            raise GradError(f"OpenAITeacher request to {self.url} failed: {exc}") from exc

        if resp.status_code >= 400:
            raise GradError(f"OpenAITeacher endpoint {self.url} returned HTTP {resp.status_code}: {resp.text[:400]}")

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ValueError(f"OpenAITeacher endpoint {self.url} returned non-JSON response: {exc}") from exc

        choices = payload.get("choices") if isinstance(payload, Mapping) else None
        if not isinstance(choices, list) or len(choices) != len(non_empty):
            got = len(choices) if isinstance(choices, list) else type(choices).__name__
            raise ValueError(
                f"OpenAITeacher returned {got} choices for {len(non_empty)} sequences."
            )

        ordered = sorted(
            enumerate(choices),
            key=lambda item: item[1].get("index", item[0]) if isinstance(item[1], Mapping) else item[0],
        )
        out: list[list[float]] = [[] for _ in pairs]
        for idx, (_, choice) in zip(non_empty, ordered):
            prompt, completion = pairs[idx]
            lp_obj = choice.get("logprobs") if isinstance(choice, Mapping) else None
            token_lps = lp_obj.get("token_logprobs") if isinstance(lp_obj, Mapping) else None
            if not isinstance(token_lps, list):
                raise ValueError(
                    f"OpenAITeacher response on item {idx} omitted 'logprobs.token_logprobs'; "
                    "ensure the server supports echo=True and logprobs=1 on /v1/completions."
                )
            expected = len(prompt) + len(completion)
            if len(token_lps) != expected:
                raise ValueError(
                    f"OpenAITeacher token_logprobs length mismatch on item {idx}: expected {expected} tokens "
                    f"(prompt={len(prompt)} + completion={len(completion)}), got {len(token_lps)}. "
                    "Verify the teacher server uses the exact same tokenizer as the student."
                )
            sliced: list[float] = []
            offset = len(prompt)
            for j, val in enumerate(token_lps[offset:]):
                pos = offset + j
                if val is None:
                    if pos == 0:
                        sliced.append(0.0)
                        continue
                    raise ValueError(
                        f"OpenAITeacher returned null logprob at completion position {j} (sequence index {pos}) on item {idx}."
                    )
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"OpenAITeacher returned non-finite logprob {val!r} on item {idx} position {j}.")
                sliced.append(fval)
            out[idx] = sliced
        return out

    async def score_logprobs_async(
        self,
        prompts_and_completions: Sequence[PromptCompletion],
        *,
        temperature: float | None = None,
    ) -> list[list[float]]:
        return await asyncio.to_thread(self.score_logprobs, prompts_and_completions, temperature=temperature)


# ----------------------------------------------------------------- advantage computation


def _flatten_trajectories(
    trajectories: Sequence[Trajectory] | Sequence[Sequence[Trajectory]],
) -> tuple[list[list[Trajectory]], bool]:
    """Return ``(groups, was_grouped)``."""
    items = list(trajectories)
    if not items:
        return [], False
    if isinstance(items[0], Trajectory):
        if not all(isinstance(t, Trajectory) for t in items):
            raise TypeError("trajectories must be a flat sequence of Trajectory or a sequence of Trajectory groups.")
        return [[t for t in items if isinstance(t, Trajectory)]], False
    groups: list[list[Trajectory]] = []
    for g in items:
        if isinstance(g, Trajectory) or not isinstance(g, Sequence):
            raise TypeError("trajectories must be a flat sequence of Trajectory or a sequence of Trajectory groups.")
        g_list = list(g)
        if not all(isinstance(t, Trajectory) for t in g_list):
            raise TypeError("Every element inside a trajectory group must be a Trajectory.")
        groups.append(g_list)
    return groups, True


def _first_action_index(seg: TokenSegment) -> int | None:
    for t in range(1, len(seg.weights)):
        if float(seg.weights[t]) != 0.0:
            return t
    return None


def _messages_before_turn(messages: Sequence[Mapping[str, Any]], assistant_turn: int) -> list[dict[str, Any]]:
    """Slice ``messages`` up to (not including) the ``assistant_turn``-th assistant message."""
    seen = 0
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "assistant":
            if seen == assistant_turn:
                break
            seen += 1
        out.append(dict(msg))
    return out


def _arity(fn: Callable[..., Any]) -> int:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 1
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()):
        return 2
    return len(positional)


def _resolve_renderer(teacher: Any, renderer: Any) -> Any:
    if renderer is not None:
        return renderer
    for candidate in (
        getattr(teacher, "trainer", None),
        getattr(getattr(teacher, "snapshot", None), "trainer", None),
    ):
        if callable(getattr(candidate, "render", None)):
            return candidate
    raise ValueError(
        "teacher_messages_fn requires a Trainer with render() to tokenize teacher prompts; "
        "pass renderer=<Trainer> or use TrainerTeacher / SnapshotTeacher."
    )


def _build_render_payload(
    requests: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]],
    *,
    thinking: str | None,
) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    placeholder: dict[str, Any] = {"role": "assistant", "content": "."}
    if thinking != "off":
        placeholder["reasoning_content"] = "."
    for prefix_msgs, tools in requests:
        item: dict[str, Any] = {
            "messages": [*prefix_msgs, dict(placeholder)],
            "train_on": "last",
        }
        if tools:
            item["tools"] = tools
        if thinking is not None:
            item["thinking"] = thinking
        payload.append(item)
    return payload


def _prefix_cache_key(
    renderer: Any,
    prefix_msgs: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    thinking: str | None,
) -> str:
    renderer_key = getattr(renderer, "id", None) or id(renderer)
    return json.dumps(
        {"r": renderer_key, "t": thinking, "m": list(prefix_msgs), "tools": list(tools) if tools else None},
        sort_keys=True,
        default=str,
    )


def _plan_cached_renders(
    renderer: Any,
    requests: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]],
    *,
    thinking: str | None,
    cache: OrderedDict[str, list[int]] | None,
) -> tuple[list[list[int] | None], list[tuple[str, tuple[list[dict[str, Any]], list[dict[str, Any]] | None]]], dict[str, list[int]]]:
    """Deduplicate ``requests`` against ``cache`` and within the current batch."""
    resolved: list[list[int] | None] = [None] * len(requests)
    missing: list[tuple[str, tuple[list[dict[str, Any]], list[dict[str, Any]] | None]]] = []
    missing_positions: dict[str, list[int]] = {}
    for idx, req in enumerate(requests):
        key = _prefix_cache_key(renderer, req[0], req[1], thinking)
        if cache is not None and key in cache:
            cache.move_to_end(key)
            resolved[idx] = list(cache[key])
            continue
        if key not in missing_positions:
            missing_positions[key] = []
            missing.append((key, req))
        missing_positions[key].append(idx)
    return resolved, missing, missing_positions


def _fill_cached_renders(
    resolved: list[list[int] | None],
    missing: list[tuple[str, tuple[list[dict[str, Any]], list[dict[str, Any]] | None]]],
    missing_positions: dict[str, list[int]],
    rendered_prefixes: list[list[int]],
    *,
    cache: OrderedDict[str, list[int]] | None,
    cache_max: int = _DEFAULT_PREFIX_CACHE_MAX,
) -> list[list[int]]:
    for (key, _), pref in zip(missing, rendered_prefixes):
        if cache is not None:
            cache[key] = list(pref)
            cache.move_to_end(key)
            while len(cache) > cache_max:
                cache.popitem(last=False)
        for idx in missing_positions[key]:
            resolved[idx] = list(pref)
    return [p for p in resolved if p is not None]


def _render_teacher_prefixes(
    renderer: Any,
    requests: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]],
    *,
    thinking: str | None,
    cache: OrderedDict[str, list[int]] | None = None,
) -> list[list[int]]:
    """Batch-render teacher message prefixes to exact prompt + generation-header token ids."""
    if not requests:
        return []
    resolved, missing, missing_positions = _plan_cached_renders(renderer, requests, thinking=thinking, cache=cache)
    if missing:
        rendered = renderer.render(_build_render_payload([req for _, req in missing], thinking=thinking)).result()
        new_prefixes = _extract_rendered_prefixes(rendered.data, len(missing))
    else:
        new_prefixes = []
    return _fill_cached_renders(resolved, missing, missing_positions, new_prefixes, cache=cache)


async def _render_teacher_prefixes_async(
    renderer: Any,
    requests: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]],
    *,
    thinking: str | None,
    cache: OrderedDict[str, list[int]] | None = None,
) -> list[list[int]]:
    if not requests:
        return []
    resolved, missing, missing_positions = _plan_cached_renders(renderer, requests, thinking=thinking, cache=cache)
    if missing:
        rendered = await renderer.render(_build_render_payload([req for _, req in missing], thinking=thinking))
        new_prefixes = _extract_rendered_prefixes(rendered.data, len(missing))
    else:
        new_prefixes = []
    return _fill_cached_renders(resolved, missing, missing_positions, new_prefixes, cache=cache)


def _extract_rendered_prefixes(data: Sequence[Any], expected: int) -> list[list[int]]:
    if len(data) != expected:
        raise ValueError(f"renderer.render returned {len(data)} items for {expected} teacher prompts.")
    prefixes: list[list[int]] = []
    for rd in data:
        tokens = [int(t) for t in _values(rd.tokens)]
        weights = [float(w) for w in _values(rd.weights)]
        split_at = len(tokens)
        for i in range(1, len(weights)):
            if weights[i] != 0.0:
                split_at = i
                break
        prefixes.append(tokens[:split_at])
    return prefixes


def _token_signal(mode: DistillMode, teacher_lp: float, student_lp: float, clip_kl: float | None) -> float:
    diff = teacher_lp - student_lp  # log(p_teacher / p_student)
    if mode == "reverse_kl":
        val = diff
    elif mode == "forward_kl":
        clamped = max(-_FORWARD_KL_EXP_CLAMP, min(_FORWARD_KL_EXP_CLAMP, diff))
        val = math.exp(clamped) - 1.0
    else:  # jsd: exact score-function gradient of -D_JS(p || q) = 0.5 * log(m / p) = 0.5 * (softplus(diff) - log(2))
        val = 0.5 * (_softplus(diff) - _LOG2)
    if clip_kl is not None:
        val = max(-clip_kl, min(clip_kl, val))
    return val


def _score_sync(teacher: TeacherScorer, pairs: list[PromptCompletion], temperature: float) -> list[list[float]]:
    sig = inspect.signature(teacher.score_logprobs)
    if "temperature" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return teacher.score_logprobs(pairs, temperature=temperature)  # type: ignore[call-arg]
    return teacher.score_logprobs(pairs)


async def _score_async(teacher: TeacherScorer, pairs: list[PromptCompletion], temperature: float) -> list[list[float]]:
    async_fn = getattr(teacher, "score_logprobs_async", None)
    if callable(async_fn):
        sig = inspect.signature(async_fn)
        if "temperature" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            res: list[list[float]] = await async_fn(pairs, temperature=temperature)
            return res
        res_plain: list[list[float]] = await async_fn(pairs)
        return res_plain
    return await asyncio.to_thread(_score_sync, teacher, pairs, temperature)


@dataclass
class _SegmentSpec:
    traj: Trajectory
    seg_index: int
    seg: TokenSegment
    first_action: int
    external_adv: float
    completion_span: list[int]


def _prepare_segment_specs(
    groups: list[list[Trajectory]],
    was_grouped: bool,
    *,
    reward_weight: float,
    advantage_estimator: Any,
) -> tuple[list[_SegmentSpec], float]:
    temperatures: set[float] = set()
    specs: list[_SegmentSpec] = []
    for group in groups:
        kept = [t for t in group if not t.failed]
        if not kept:
            continue
        for t in kept:
            if not t.segments:
                raise ValueError(
                    f"Trajectory {t.rollout_id or ''} has no tokens: distillation requires rollouts of a "
                    "Trainer or Snapshot with token segments."
                )
            if float(t.sampling.get("top_p", 1.0)) != 1.0:
                raise ValueError(
                    f"Trajectory {t.rollout_id or ''} was sampled with top_p={t.sampling.get('top_p')}: "
                    "distillation needs top_p=1."
                )
            if t.sampling.get("top_k") is not None:
                raise ValueError(
                    f"Trajectory {t.rollout_id or ''} was sampled with top_k={t.sampling.get('top_k')}: "
                    "distillation needs top_k unset."
                )
            temp = float(t.sampling.get("temperature", 1.0))
            if not math.isfinite(temp) or not 0.0 < temp <= 2.0:
                raise ValueError(
                    f"Trajectory {t.rollout_id or ''} was sampled with temperature={temp}: needs 0 < temperature <= 2."
                )
            temperatures.add(temp)

        if reward_weight > 0.0:
            rewards: list[float] = []
            for t in kept:
                r = float(0.0 if t.reward is None else t.reward)
                if not math.isfinite(r):
                    raise ValueError(f"Trajectory {t.rollout_id or ''} has non-finite reward {t.reward!r}.")
                rewards.append(r)
            if was_grouped or advantage_estimator is not None:
                est = advantages.GroupStd() if advantage_estimator is None else advantage_estimator
                ext_advs = [float(a) for a in est(rewards)]
                if len(ext_advs) != len(kept):
                    raise ValueError(f"advantage_estimator returned {len(ext_advs)} values for {len(kept)} trajectories.")
            else:
                ext_advs = rewards
        else:
            ext_advs = [0.0] * len(kept)

        for t, ext_adv in zip(kept, ext_advs):
            for seg_idx, seg in enumerate(t.segments):
                first_act = _first_action_index(seg)
                if first_act is None:
                    continue
                specs.append(
                    _SegmentSpec(
                        traj=t,
                        seg_index=seg_idx,
                        seg=seg,
                        first_action=first_act,
                        external_adv=ext_adv,
                        completion_span=[int(tok) for tok in seg.tokens[first_act:]],
                    )
                )

    if len(temperatures) > 1:
        raise ValueError(f"Trajectories were sampled at different temperatures ({sorted(temperatures)}); distill each temperature separately.")
    temperature = temperatures.pop() if temperatures else 1.0
    return specs, temperature


def _build_teacher_requests(
    specs: list[_SegmentSpec],
    *,
    teacher_tokens_fn: Callable[..., Sequence[int]] | None,
    teacher_messages_fn: Callable[..., Sequence[Mapping[str, Any]]] | None,
) -> tuple[list[list[int]] | None, list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]] | None]:
    if teacher_tokens_fn is not None:
        arity = _arity(teacher_tokens_fn)
        prefixes: list[list[int]] = []
        for s in specs:
            raw = teacher_tokens_fn(s.traj, s.seg_index) if arity >= 2 else teacher_tokens_fn(s.traj)
            prefixes.append([int(tok) for tok in _values(raw)])
        return prefixes, None

    if teacher_messages_fn is not None:
        arity = _arity(teacher_messages_fn)
        render_reqs: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]] = []
        for s in specs:
            first_turn = s.seg.turn_ids[s.first_action] if s.seg.turn_ids else 0
            prefix_msgs = _messages_before_turn(s.traj.messages, max(0, first_turn))
            raw_msgs = teacher_messages_fn(prefix_msgs, s.traj) if arity >= 2 else teacher_messages_fn(s.traj)
            render_reqs.append(([dict(m) for m in raw_msgs], s.traj.tools))
        return None, render_reqs

    return [[int(tok) for tok in s.seg.tokens[: s.first_action]] for s in specs], None


def _assemble_batch(
    groups: list[list[Trajectory]],
    specs: list[_SegmentSpec],
    teacher_lps_list: list[list[float]],
    *,
    temperature: float,
    kl_coef: float,
    mode: DistillMode,
    discount: float,
    reward_weight: float,
    clip_kl: float | None,
    center_baseline: bool = False,
) -> Batch:
    if len(teacher_lps_list) != len(specs):
        raise ValueError(f"Teacher scorer returned {len(teacher_lps_list)} rows for {len(specs)} segments.")

    per_seg_kl_advs: list[list[float]] = []
    total_w = 0.0
    sum_w_rev_kl = 0.0
    sum_w_kl_v2 = 0.0
    sum_w_kl_adv = 0.0

    for idx, (s, teacher_lps) in enumerate(zip(specs, teacher_lps_list)):
        seg = s.seg
        expected_span = len(s.completion_span)
        if len(teacher_lps) != expected_span:
            raise ValueError(
                f"Teacher logprobs length mismatch on segment {idx}: expected {expected_span}, got {len(teacher_lps)}."
            )
        n = len(seg.tokens)
        kl_advs = [0.0] * n
        running = 0.0
        for t in range(n - 1, s.first_action - 1, -1):
            w = float(seg.weights[t])
            if w == 0.0:
                continue
            slp = float(seg.sampling_logprobs[t])
            tlp = float(teacher_lps[t - s.first_action])
            if not (math.isfinite(w) and math.isfinite(slp) and math.isfinite(tlp)):
                raise ValueError(f"Non-finite logprob or weight at segment {idx} token {t}.")
            sig = _token_signal(mode, tlp, slp, clip_kl)
            raw_a = kl_coef * sig
            running = raw_a + discount * running if discount > 0.0 else raw_a
            kl_advs[t] = running

            rev = slp - tlp
            total_w += w
            sum_w_rev_kl += w * rev
            sum_w_kl_v2 += w * 0.5 * rev * rev
            sum_w_kl_adv += w * running
        per_seg_kl_advs.append(kl_advs)

    apply_baseline = center_baseline and mode == "reverse_kl" and total_w > 0.0
    baseline = (sum_w_kl_adv / total_w) if apply_baseline else 0.0

    datums: list[Datum] = []
    sources: list[tuple[str | None, int | None]] = []
    sum_w_adv = 0.0
    for s, kl_advs in zip(specs, per_seg_kl_advs):
        seg = s.seg
        n = len(seg.tokens)
        advs = [0.0] * n
        ext = reward_weight * s.external_adv if reward_weight > 0.0 else 0.0
        for t in range(s.first_action, n):
            w = float(seg.weights[t])
            if w == 0.0:
                continue
            final_a = (kl_advs[t] - baseline) + ext
            advs[t] = final_a
            sum_w_adv += w * final_a
        datums.append(
            Datum(
                tokens=list(seg.tokens),
                weights=list(seg.weights),
                sampling_logprobs=list(seg.sampling_logprobs),
                advantages=advs,
                media=list(seg.media) if seg.media else None,
            )
        )
        sources.append((s.traj.policy.get("trainer_id"), s.traj.policy.get("snapshot_seq")))

    metrics = rollout_metrics(groups)
    metrics.update(
        {
            "datums": float(len(datums)),
            "distill_tokens": total_w,
            "distill_kl_reverse": (sum_w_rev_kl / total_w) if total_w > 0.0 else 0.0,
            "distill_kl_v2": (sum_w_kl_v2 / total_w) if total_w > 0.0 else 0.0,
            "distill_mean_advantage": (sum_w_adv / total_w) if total_w > 0.0 else 0.0,
        }
    )
    if center_baseline and mode == "reverse_kl":
        metrics["distill_baseline"] = baseline
    return Batch(datums, temperature=temperature, sources=sources, metrics=metrics)


def _validate_distill_params(
    *,
    kl_coef: float,
    mode: str,
    discount: float,
    reward_weight: float,
    clip_kl: Any,
    center_baseline: bool,
    teacher_tokens_fn: Any,
    teacher_messages_fn: Any,
) -> tuple[float, DistillMode, float, float, float | None, bool]:
    kl_c = _check_finite_nonneg(kl_coef, "kl_coef")
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_MODES)}, got {mode!r}.")
    disc = _check_finite_nonneg(discount, "discount")
    if disc >= 1.0:
        raise ValueError(f"discount must be in [0, 1), got {discount!r}.")
    rw = _check_finite_nonneg(reward_weight, "reward_weight")
    if clip_kl is _UNSET:
        clip_val: float | None = _DEFAULT_FORWARD_KL_CLIP if mode == "forward_kl" else None
    elif clip_kl is not None:
        if isinstance(clip_kl, bool) or not isinstance(clip_kl, (int, float)) or not math.isfinite(clip_kl) or float(clip_kl) <= 0.0:
            raise ValueError(f"clip_kl must be a positive finite number or None, got {clip_kl!r}.")
        clip_val = float(clip_kl)
    else:
        clip_val = None
    if not isinstance(center_baseline, bool):
        raise ValueError(f"center_baseline must be a bool, got {center_baseline!r}.")
    if teacher_tokens_fn is not None and teacher_messages_fn is not None:
        raise ValueError("Pass at most one of teacher_tokens_fn and teacher_messages_fn.")
    return kl_c, mode, disc, rw, clip_val, center_baseline  # type: ignore[return-value]


def distillation_advantages(
    trajectories: Sequence[Trajectory] | Sequence[Sequence[Trajectory]],
    teacher: TeacherScorer,
    *,
    kl_coef: float = 1.0,
    mode: DistillMode = "reverse_kl",
    discount: float = 0.0,
    reward_weight: float = 0.0,
    advantage_estimator: Any = None,
    clip_kl: float | None = _UNSET,
    center_baseline: bool = False,
    teacher_tokens_fn: Callable[..., Sequence[int]] | None = None,
    teacher_messages_fn: Callable[..., Sequence[Mapping[str, Any]]] | None = None,
    renderer: Any = None,
    thinking: str | None = None,
    _prefix_cache: OrderedDict[str, list[int]] | None = None,
) -> Batch:
    """Compute per-token distillation advantages over student trajectories and return a :class:`grad.Batch`.

    Modes (with ``d_t = teacher_lp_t - student_lp_t``):

    * ``"reverse_kl"`` (default OPD): ``a_t = kl_coef * (teacher_lp_t - student_lp_t)``.
    * ``"forward_kl"``: ``a_t = kl_coef * (exp(clamp(d_t, -20, 20)) - 1)`` (defaults to ``clip_kl=10.0``; pass ``clip_kl=None`` to disable).
    * ``"jsd"``: ``a_t = kl_coef * 0.5 * (log(1 + exp(teacher_lp_t - student_lp_t)) - log(2))``.

    Pass ``center_baseline=True`` with ``mode="reverse_kl"`` to subtract the weighted batch-mean
    KL advantage as a variance-reduction baseline. Pass ``teacher_tokens_fn`` or
    ``teacher_messages_fn`` for Prompt Distillation / SDFT.
    """
    kl_c, valid_mode, disc, rw, clip_val, center = _validate_distill_params(
        kl_coef=kl_coef,
        mode=mode,
        discount=discount,
        reward_weight=reward_weight,
        clip_kl=clip_kl,
        center_baseline=center_baseline,
        teacher_tokens_fn=teacher_tokens_fn,
        teacher_messages_fn=teacher_messages_fn,
    )
    groups, was_grouped = _flatten_trajectories(trajectories)
    specs, temperature = _prepare_segment_specs(
        groups,
        was_grouped,
        reward_weight=rw,
        advantage_estimator=advantage_estimator,
    )
    if not specs:
        return Batch([], temperature=temperature, metrics={"datums": 0.0, "distill_tokens": 0.0})

    prefixes, render_reqs = _build_teacher_requests(
        specs,
        teacher_tokens_fn=teacher_tokens_fn,
        teacher_messages_fn=teacher_messages_fn,
    )
    if render_reqs is not None:
        resolved_renderer = _resolve_renderer(teacher, renderer)
        prefixes = _render_teacher_prefixes(resolved_renderer, render_reqs, thinking=thinking, cache=_prefix_cache)
    assert prefixes is not None

    pairs: list[PromptCompletion] = [(p, s.completion_span) for p, s in zip(prefixes, specs)]
    teacher_lps = _score_sync(teacher, pairs, temperature)
    return _assemble_batch(
        groups,
        specs,
        teacher_lps,
        temperature=temperature,
        kl_coef=kl_c,
        mode=valid_mode,
        discount=disc,
        reward_weight=rw,
        clip_kl=clip_val,
        center_baseline=center,
    )


async def distillation_advantages_async(
    trajectories: Sequence[Trajectory] | Sequence[Sequence[Trajectory]],
    teacher: TeacherScorer,
    *,
    kl_coef: float = 1.0,
    mode: DistillMode = "reverse_kl",
    discount: float = 0.0,
    reward_weight: float = 0.0,
    advantage_estimator: Any = None,
    clip_kl: float | None = _UNSET,
    center_baseline: bool = False,
    teacher_tokens_fn: Callable[..., Sequence[int]] | None = None,
    teacher_messages_fn: Callable[..., Sequence[Mapping[str, Any]]] | None = None,
    renderer: Any = None,
    thinking: str | None = None,
    _prefix_cache: OrderedDict[str, list[int]] | None = None,
) -> Batch:
    """Async counterpart to :func:`distillation_advantages` (awaits trainer/snapshot futures)."""
    kl_c, valid_mode, disc, rw, clip_val, center = _validate_distill_params(
        kl_coef=kl_coef,
        mode=mode,
        discount=discount,
        reward_weight=reward_weight,
        clip_kl=clip_kl,
        center_baseline=center_baseline,
        teacher_tokens_fn=teacher_tokens_fn,
        teacher_messages_fn=teacher_messages_fn,
    )
    groups, was_grouped = _flatten_trajectories(trajectories)
    specs, temperature = _prepare_segment_specs(
        groups,
        was_grouped,
        reward_weight=rw,
        advantage_estimator=advantage_estimator,
    )
    if not specs:
        return Batch([], temperature=temperature, metrics={"datums": 0.0, "distill_tokens": 0.0})

    prefixes, render_reqs = _build_teacher_requests(
        specs,
        teacher_tokens_fn=teacher_tokens_fn,
        teacher_messages_fn=teacher_messages_fn,
    )
    if render_reqs is not None:
        resolved_renderer = _resolve_renderer(teacher, renderer)
        prefixes = await _render_teacher_prefixes_async(resolved_renderer, render_reqs, thinking=thinking, cache=_prefix_cache)
    assert prefixes is not None

    pairs: list[PromptCompletion] = [(p, s.completion_span) for p, s in zip(prefixes, specs)]
    teacher_lps = await _score_async(teacher, pairs, temperature)
    return _assemble_batch(
        groups,
        specs,
        teacher_lps,
        temperature=temperature,
        kl_coef=kl_c,
        mode=valid_mode,
        discount=disc,
        reward_weight=rw,
        clip_kl=clip_val,
        center_baseline=center,
    )


# ------------------------------------------------------------------ high-level distillers


@dataclass
class DistillStepResult:
    """Result of one :meth:`OnPolicyDistiller.step` call."""

    batch: Batch
    forward_backward: ForwardBackwardResult
    optim_step: OptimStepResult
    trajectories: list[Trajectory]
    metrics: dict[str, float] = field(default_factory=dict)


def _prompt_to_messages(item: Any) -> tuple[list[dict[str, Any]], Any]:
    """Normalize a prompt (str, Task, chat messages, or dict with messages/prompt) to ``(messages, raw_prompt)``."""
    if isinstance(item, str):
        return [{"role": "user", "content": item}], item
    if isinstance(item, Task):
        return item.prompt_messages(), (item.prompt if item.prompt is not None else item)
    if isinstance(item, Mapping):
        if isinstance(item.get("messages"), list):
            return [dict(m) for m in item["messages"]], item
        if isinstance(item.get("prompt"), str):
            return [{"role": "user", "content": item["prompt"]}], item["prompt"]
    if isinstance(item, Sequence) and not isinstance(item, (bytes, bytearray)) and item and isinstance(item[0], Mapping):
        return [dict(m) for m in item], item
    raise TypeError(
        f"Unsupported prompt type {type(item).__name__}; pass a str, Task, list of chat messages, or dict with messages/prompt."
    )


def _validate_sample_opts(sample_opts: Mapping[str, Any] | None) -> dict[str, Any]:
    if sample_opts is None:
        return {}
    if not isinstance(sample_opts, Mapping):
        raise TypeError(f"sample must be a mapping of sampling options, got {type(sample_opts).__name__}.")
    unknown = sorted(str(k) for k in sample_opts if k not in _ALLOWED_SAMPLE_KEYS)
    if unknown:
        allowed = ", ".join(sorted(_ALLOWED_SAMPLE_KEYS))
        raise ValueError(
            f"Unsupported sample option(s) for distillation: {', '.join(unknown)}. "
            f"Allowed keys: {allowed} (top_k is disallowed because distillation requires exact untruncated logprobs)."
        )
    out = dict(sample_opts)
    if "max_tokens" in out:
        mt = out["max_tokens"]
        if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
            raise ValueError(f"sample['max_tokens'] must be a positive integer, got {mt!r}.")
    if "num_samples" in out:
        ns = out["num_samples"]
        if isinstance(ns, bool) or not isinstance(ns, int) or ns < 1:
            raise ValueError(f"sample['num_samples'] must be a positive integer, got {ns!r}.")
    if "temperature" in out:
        _validate_temp(out["temperature"], name="sample['temperature']")
    if "top_p" in out:
        tp = out["top_p"]
        if isinstance(tp, bool) or not isinstance(tp, (int, float)) or not math.isfinite(tp) or float(tp) != 1.0:
            raise ValueError(f"sample['top_p'] must be 1.0 for distillation, got {tp!r}.")
    return out


def _is_trajectory_groups(items: Sequence[Any]) -> bool:
    if not items:
        return False
    for item in items:
        if isinstance(item, (str, bytes, bytearray, Mapping, Trajectory)) or not isinstance(item, Sequence):
            return False
        if not item or not all(isinstance(t, Trajectory) for t in item):
            return False
    return True


def _merge_step_metrics(
    batch: Batch,
    fb_res: ForwardBackwardResult,
    opt_res: OptimStepResult,
    *,
    rollout_s: float,
    teacher_s: float,
    train_s: float,
    step_s: float,
) -> dict[str, float]:
    merged: dict[str, float] = dict(batch.metrics)
    raw_fb_metrics = getattr(fb_res, "metrics", None)
    if isinstance(raw_fb_metrics, Mapping):
        for k, v in raw_fb_metrics.items():
            if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
                merged[str(k)] = float(v)
    merged["loss"] = float(fb_res.loss)
    if opt_res.grad_norm is not None:
        merged["grad_norm"] = float(opt_res.grad_norm)
    if opt_res.lr is not None:
        merged["lr"] = float(opt_res.lr)
    merged["rollout_seconds"] = round(rollout_s, 4)
    merged["teacher_seconds"] = round(teacher_s, 4)
    merged["train_seconds"] = round(train_s, 4)
    merged["step_seconds"] = round(step_s, 4)
    return merged


class OnPolicyDistiller:
    """Turnkey on-policy distillation driver over a student :class:`grad.Trainer` and a
    :class:`TeacherScorer`."""

    def __init__(
        self,
        student: Trainer,
        teacher: TeacherScorer,
        *,
        loss: Any = None,
        kl_coef: float = 1.0,
        mode: DistillMode = "reverse_kl",
        discount: float = 0.0,
        reward_weight: float = 0.0,
        advantage_estimator: Any = None,
        clip_kl: float | None = _UNSET,
        center_baseline: bool = False,
        teacher_tokens_fn: Callable[..., Sequence[int]] | None = None,
        teacher_messages_fn: Callable[..., Sequence[Mapping[str, Any]]] | None = None,
        renderer: Any = None,
        thinking: str | None = None,
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.loss = losses.ImportanceSampling() if loss is None else loss
        (
            self.kl_coef,
            self.mode,
            self.discount,
            self.reward_weight,
            self.clip_kl,
            self.center_baseline,
        ) = _validate_distill_params(
            kl_coef=kl_coef,
            mode=mode,
            discount=discount,
            reward_weight=reward_weight,
            clip_kl=clip_kl,
            center_baseline=center_baseline,
            teacher_tokens_fn=teacher_tokens_fn,
            teacher_messages_fn=teacher_messages_fn,
        )
        self.advantage_estimator = advantage_estimator
        self.teacher_tokens_fn = teacher_tokens_fn
        self.teacher_messages_fn = teacher_messages_fn
        self.renderer = renderer if renderer is not None else student
        self.thinking = thinking
        self._prefix_cache: OrderedDict[str, list[int]] = OrderedDict()

    def __repr__(self) -> str:
        student_id = getattr(self.student, "id", None) or repr(self.student)
        return (
            f"{type(self).__name__}(student={student_id!r}, mode={self.mode!r}, "
            f"kl_coef={self.kl_coef:g})"
        )

    def clear_prefix_cache(self) -> None:
        """Clear cached rendered teacher prompt prefixes."""
        self._prefix_cache.clear()

    def _prepare_student_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [dict(m) for m in messages]

    def prepare_datums(
        self,
        trajectories: Sequence[Trajectory] | Sequence[Sequence[Trajectory]],
        *,
        thinking: str | None = None,
    ) -> Batch:
        """Compute teacher-scored per-token distillation advantages for ``trajectories``."""
        return distillation_advantages(
            trajectories,
            self.teacher,
            kl_coef=self.kl_coef,
            mode=self.mode,
            discount=self.discount,
            reward_weight=self.reward_weight,
            advantage_estimator=self.advantage_estimator,
            clip_kl=self.clip_kl,
            center_baseline=self.center_baseline,
            teacher_tokens_fn=self.teacher_tokens_fn,
            teacher_messages_fn=self.teacher_messages_fn,
            renderer=self.renderer,
            thinking=self.thinking if thinking is None else thinking,
            _prefix_cache=self._prefix_cache,
        )

    async def prepare_datums_async(
        self,
        trajectories: Sequence[Trajectory] | Sequence[Sequence[Trajectory]],
        *,
        thinking: str | None = None,
    ) -> Batch:
        """Async counterpart to :meth:`prepare_datums`."""
        return await distillation_advantages_async(
            trajectories,
            self.teacher,
            kl_coef=self.kl_coef,
            mode=self.mode,
            discount=self.discount,
            reward_weight=self.reward_weight,
            advantage_estimator=self.advantage_estimator,
            clip_kl=self.clip_kl,
            center_baseline=self.center_baseline,
            teacher_tokens_fn=self.teacher_tokens_fn,
            teacher_messages_fn=self.teacher_messages_fn,
            renderer=self.renderer,
            thinking=self.thinking if thinking is None else thinking,
            _prefix_cache=self._prefix_cache,
        )

    def _build_rollout_trajectories(
        self,
        chats: list[list[dict[str, Any]]],
        raw_prompts: list[Any],
        sample_res: Any,
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> list[list[Trajectory]]:
        groups: list[list[Trajectory]] = []
        for p_idx, (msgs, raw, sampled_prompt) in enumerate(zip(chats, raw_prompts, sample_res.results)):
            prompt_tokens = [int(t) for t in _values(sampled_prompt.prompt_tokens)]
            prompt_media = list(getattr(sampled_prompt, "media", None) or [])
            group: list[Trajectory] = []
            for s_idx, smp in enumerate(sampled_prompt.samples):
                comp_tokens = [int(t) for t in _values(smp.tokens)]
                comp_lps = [float(x) for x in _values(smp.logprobs)]
                seg = TokenSegment()
                seg.add(prompt_tokens)
                seg.add(comp_tokens, turn=0, logprobs=comp_lps)
                if prompt_media:
                    seg.media = list(prompt_media)
                asst_msg = dict(smp.message) if smp.message else {"role": "assistant", "content": smp.text}
                group.append(
                    Trajectory(
                        messages=[*msgs, asst_msg],
                        segments=[seg],
                        finish_reason=str(smp.finish_reason or "stop"),
                        policy={"trainer_id": self.student.id, "label": f"{self.student.id}@{self.student.step}"},
                        sampling={"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens},
                        turns=1,
                        task_index=p_idx,
                        sample_index=s_idx,
                        metadata={"prompt": raw},
                    )
                )
            groups.append(group)
        return groups

    def _rollout_prompts_grouped(
        self,
        prompts: Sequence[Any],
        sample_opts: Mapping[str, Any],
    ) -> list[list[Trajectory]]:
        chats: list[list[dict[str, Any]]] = []
        raw_prompts: list[Any] = []
        for item in prompts:
            msgs, raw = _prompt_to_messages(item)
            chats.append(self._prepare_student_messages(msgs))
            raw_prompts.append(raw)

        max_tokens = int(sample_opts.get("max_tokens", 512))
        num_samples = int(sample_opts.get("num_samples", 1))
        temperature = float(sample_opts.get("temperature", 1.0))
        top_p = float(sample_opts.get("top_p", 1.0))
        stop = sample_opts.get("stop")
        seed = sample_opts.get("seed")
        sample_thinking = sample_opts.get("thinking", self.thinking)

        sample_prompts: list[Any] = (
            [{"messages": msgs, "thinking": sample_thinking} for msgs in chats]
            if sample_thinking is not None
            else chats
        )
        sample_res = self.student.sample(
            sample_prompts,
            max_tokens=max_tokens,
            num_samples=num_samples,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            seed=seed,
        ).result()
        return self._build_rollout_trajectories(
            chats,
            raw_prompts,
            sample_res,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

    async def _rollout_prompts_grouped_async(
        self,
        prompts: Sequence[Any],
        sample_opts: Mapping[str, Any],
    ) -> list[list[Trajectory]]:
        chats: list[list[dict[str, Any]]] = []
        raw_prompts: list[Any] = []
        for item in prompts:
            msgs, raw = _prompt_to_messages(item)
            chats.append(self._prepare_student_messages(msgs))
            raw_prompts.append(raw)

        max_tokens = int(sample_opts.get("max_tokens", 512))
        num_samples = int(sample_opts.get("num_samples", 1))
        temperature = float(sample_opts.get("temperature", 1.0))
        top_p = float(sample_opts.get("top_p", 1.0))
        stop = sample_opts.get("stop")
        seed = sample_opts.get("seed")
        sample_thinking = sample_opts.get("thinking", self.thinking)

        sample_prompts: list[Any] = (
            [{"messages": msgs, "thinking": sample_thinking} for msgs in chats]
            if sample_thinking is not None
            else chats
        )
        sample_res = await self.student.sample(
            sample_prompts,
            max_tokens=max_tokens,
            num_samples=num_samples,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            seed=seed,
        )
        return self._build_rollout_trajectories(
            chats,
            raw_prompts,
            sample_res,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

    def _rollout_prompts(
        self,
        prompts: Sequence[Any],
        sample_opts: Mapping[str, Any],
    ) -> list[Trajectory]:
        return [t for g in self._rollout_prompts_grouped(prompts, sample_opts) for t in g]

    def step(
        self,
        prompts: Sequence[Any],
        *,
        sample: Mapping[str, Any] | None = None,
        optim: Any = None,
    ) -> DistillStepResult:
        """Roll out the student on ``prompts`` (or accept pre-sampled ``Trajectory`` / grouped
        ``Sequence[Sequence[Trajectory]]``), score with the teacher, and run one update step."""
        t_step = time.monotonic()
        prompt_list = list(prompts)
        if not prompt_list:
            raise ValueError("Pass at least one prompt or trajectory to step().")
        sample_opts = _validate_sample_opts(sample)
        t_roll = time.monotonic()
        if all(isinstance(p, Trajectory) for p in prompt_list):
            flat_trajectories: list[Trajectory] = [p for p in prompt_list if isinstance(p, Trajectory)]
            distill_input: Sequence[Trajectory] | Sequence[Sequence[Trajectory]] = flat_trajectories
        elif _is_trajectory_groups(prompt_list):
            grouped_in: list[list[Trajectory]] = [[t for t in g] for g in prompt_list]
            flat_trajectories = [t for g in grouped_in for t in g]
            distill_input = grouped_in
        else:
            grouped_out = self._rollout_prompts_grouped(prompt_list, sample_opts)
            flat_trajectories = [t for g in grouped_out for t in g]
            num_samples = int(sample_opts.get("num_samples", 1))
            distill_input = grouped_out if num_samples > 1 else flat_trajectories
        rollout_s = time.monotonic() - t_roll

        step_thinking = sample_opts.get("thinking", self.thinking)
        t_teacher = time.monotonic()
        batch = self.prepare_datums(distill_input, thinking=step_thinking)
        teacher_s = time.monotonic() - t_teacher

        t_train = time.monotonic()
        opt_spec = optim_specs.AdamW(lr="auto", objective="rl") if optim is None else optim
        fb_fut = self.student.forward_backward(batch, loss=self.loss)
        opt_fut = self.student.optim_step(opt_spec)
        fb_res = fb_fut.result()
        opt_res = opt_fut.result()
        train_s = time.monotonic() - t_train
        step_s = time.monotonic() - t_step

        merged_metrics = _merge_step_metrics(
            batch,
            fb_res,
            opt_res,
            rollout_s=rollout_s,
            teacher_s=teacher_s,
            train_s=train_s,
            step_s=step_s,
        )
        return DistillStepResult(
            batch=batch,
            forward_backward=fb_res,
            optim_step=opt_res,
            trajectories=flat_trajectories,
            metrics=merged_metrics,
        )

    async def step_async(
        self,
        prompts: Sequence[Any],
        *,
        sample: Mapping[str, Any] | None = None,
        optim: Any = None,
    ) -> DistillStepResult:
        """Async counterpart to :meth:`step` (awaits student sampling, teacher scoring, and training ops)."""
        t_step = time.monotonic()
        prompt_list = list(prompts)
        if not prompt_list:
            raise ValueError("Pass at least one prompt or trajectory to step_async().")
        sample_opts = _validate_sample_opts(sample)
        t_roll = time.monotonic()
        if all(isinstance(p, Trajectory) for p in prompt_list):
            flat_trajectories: list[Trajectory] = [p for p in prompt_list if isinstance(p, Trajectory)]
            distill_input: Sequence[Trajectory] | Sequence[Sequence[Trajectory]] = flat_trajectories
        elif _is_trajectory_groups(prompt_list):
            grouped_in: list[list[Trajectory]] = [[t for t in g] for g in prompt_list]
            flat_trajectories = [t for g in grouped_in for t in g]
            distill_input = grouped_in
        else:
            grouped_out = await self._rollout_prompts_grouped_async(prompt_list, sample_opts)
            flat_trajectories = [t for g in grouped_out for t in g]
            num_samples = int(sample_opts.get("num_samples", 1))
            distill_input = grouped_out if num_samples > 1 else flat_trajectories
        rollout_s = time.monotonic() - t_roll

        step_thinking = sample_opts.get("thinking", self.thinking)
        t_teacher = time.monotonic()
        batch = await self.prepare_datums_async(distill_input, thinking=step_thinking)
        teacher_s = time.monotonic() - t_teacher

        t_train = time.monotonic()
        opt_spec = optim_specs.AdamW(lr="auto", objective="rl") if optim is None else optim
        fb_fut = self.student.forward_backward(batch, loss=self.loss)
        opt_fut = self.student.optim_step(opt_spec)
        fb_res = await fb_fut
        opt_res = await opt_fut
        train_s = time.monotonic() - t_train
        step_s = time.monotonic() - t_step

        merged_metrics = _merge_step_metrics(
            batch,
            fb_res,
            opt_res,
            rollout_s=rollout_s,
            teacher_s=teacher_s,
            train_s=train_s,
            step_s=step_s,
        )
        return DistillStepResult(
            batch=batch,
            forward_backward=fb_res,
            optim_step=opt_res,
            trajectories=flat_trajectories,
            metrics=merged_metrics,
        )


class PromptDistiller(OnPolicyDistiller):
    """Bake a long ``system_prompt`` into the student LoRA via on-policy distillation.

    The student rolls out without ``system_prompt`` (or with ``student_system_prompt``); the
    teacher (default: the student's own ``"base"`` weights) scores the student's completions with
    ``system_prompt`` prepended. Optionally set ``teacher_mix_ratio`` in ``(0, 1]`` to warm-start
    a fraction of prompts with teacher-prompted completions rescored under the student.
    """

    def __init__(
        self,
        student: Trainer,
        *,
        system_prompt: str,
        student_system_prompt: str | None = None,
        teacher: TeacherScorer | None = None,
        teacher_weights: str | Snapshot = _UNSET,
        teacher_mix_ratio: float = 0.0,
        loss: Any = None,
        kl_coef: float = 1.0,
        mode: DistillMode = "reverse_kl",
        discount: float = 0.0,
        reward_weight: float = 0.0,
        clip_kl: float | None = _UNSET,
        center_baseline: bool = False,
        thinking: str | None = None,
    ) -> None:
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string.")
        if teacher is not None and teacher_weights is not _UNSET:
            raise ValueError("Pass either teacher= or teacher_weights=, not both.")
        if (
            isinstance(teacher_mix_ratio, bool)
            or not isinstance(teacher_mix_ratio, (int, float))
            or not math.isfinite(teacher_mix_ratio)
            or not 0.0 <= float(teacher_mix_ratio) <= 1.0
        ):
            raise ValueError(f"teacher_mix_ratio must be in [0, 1], got {teacher_mix_ratio!r}.")
        resolved_weights: str | Snapshot = "base" if teacher_weights is _UNSET else teacher_weights
        self.system_prompt = system_prompt
        self.student_system_prompt = student_system_prompt
        self.teacher_mix_ratio = float(teacher_mix_ratio)
        self._warmstart_weights: str | None = (
            resolved_weights
            if teacher is None and isinstance(resolved_weights, str) and resolved_weights in ("base", "initial", "current")
            else None
        )
        resolved_teacher: TeacherScorer = (
            TrainerTeacher(student, weights=resolved_weights) if teacher is None else teacher
        )

        def _teacher_messages(prefix_msgs: list[dict[str, Any]], _traj: Trajectory) -> list[dict[str, Any]]:
            body = [dict(m) for m in prefix_msgs if m.get("role") != "system"]
            return [{"role": "system", "content": system_prompt}, *body]

        super().__init__(
            student,
            resolved_teacher,
            loss=loss,
            kl_coef=kl_coef,
            mode=mode,
            discount=discount,
            reward_weight=reward_weight,
            clip_kl=clip_kl,
            center_baseline=center_baseline,
            teacher_messages_fn=_teacher_messages,
            renderer=student,
            thinking=thinking,
        )

    def _prepare_student_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        body = [dict(m) for m in messages if m.get("role") != "system"]
        if self.student_system_prompt is not None:
            return [{"role": "system", "content": self.student_system_prompt}, *body]
        return body

    def _prepare_teacher_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        body = [dict(m) for m in messages if m.get("role") != "system"]
        return [{"role": "system", "content": self.system_prompt}, *body]

    def _warmstart_count(self, n_prompts: int) -> int:
        if self.teacher_mix_ratio <= 0.0 or n_prompts <= 0:
            return 0
        if self.teacher_mix_ratio >= 1.0:
            return n_prompts
        return min(n_prompts, max(1, int(round(n_prompts * self.teacher_mix_ratio))))

    def _assemble_warmstart_groups(
        self,
        student_chats: list[list[dict[str, Any]]],
        raw_prompts: list[Any],
        student_prefixes: list[list[int]],
        sample_res: Any,
        student_lps_rows: Sequence[Any],
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> list[list[Trajectory]]:
        groups: list[list[Trajectory]] = []
        lp_idx = 0
        for p_idx, (s_msgs, raw, s_pref, sampled_prompt) in enumerate(
            zip(student_chats, raw_prompts, student_prefixes, sample_res.results)
        ):
            group: list[Trajectory] = []
            for s_idx, smp in enumerate(sampled_prompt.samples):
                comp_tokens = [int(t) for t in _values(smp.tokens)]
                full_lp = [float(x) for x in _values(student_lps_rows[lp_idx])]
                lp_idx += 1
                comp_lps = full_lp[len(s_pref) :]
                seg = TokenSegment()
                seg.add(s_pref)
                seg.add(comp_tokens, turn=0, logprobs=comp_lps)
                asst_msg = dict(smp.message) if smp.message else {"role": "assistant", "content": smp.text}
                group.append(
                    Trajectory(
                        messages=[*s_msgs, asst_msg],
                        segments=[seg],
                        finish_reason=str(smp.finish_reason or "stop"),
                        policy={"trainer_id": self.student.id, "label": f"{self.student.id}@{self.student.step}"},
                        sampling={"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens},
                        turns=1,
                        task_index=p_idx,
                        sample_index=s_idx,
                        metadata={"prompt": raw, "warm_start": True},
                    )
                )
            groups.append(group)
        return groups

    def _rollout_prompts_grouped(
        self,
        prompts: Sequence[Any],
        sample_opts: Mapping[str, Any],
    ) -> list[list[Trajectory]]:
        n_warm = self._warmstart_count(len(prompts))
        if n_warm == 0:
            return super()._rollout_prompts_grouped(prompts, sample_opts)
        warm_items = list(prompts[:n_warm])
        student_items = list(prompts[n_warm:])

        max_tokens = int(sample_opts.get("max_tokens", 512))
        num_samples = int(sample_opts.get("num_samples", 1))
        temperature = float(sample_opts.get("temperature", 1.0))
        top_p = float(sample_opts.get("top_p", 1.0))
        stop = sample_opts.get("stop")
        seed = sample_opts.get("seed")
        sample_thinking = sample_opts.get("thinking", self.thinking)

        student_chats: list[list[dict[str, Any]]] = []
        teacher_chats: list[list[dict[str, Any]]] = []
        raw_prompts: list[Any] = []
        for item in warm_items:
            msgs, raw = _prompt_to_messages(item)
            student_chats.append(self._prepare_student_messages(msgs))
            teacher_chats.append(self._prepare_teacher_messages(msgs))
            raw_prompts.append(raw)

        t_prompts: list[Any] = (
            [{"messages": msgs, "thinking": sample_thinking} for msgs in teacher_chats]
            if sample_thinking is not None
            else teacher_chats
        )
        t_sample_res = self.student.sample(
            t_prompts,
            max_tokens=max_tokens,
            num_samples=num_samples,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            seed=seed,
            weights=self._warmstart_weights,
        ).result()

        student_prefixes = _render_teacher_prefixes(
            self.renderer,
            [(msgs, None) for msgs in student_chats],
            thinking=sample_thinking,
            cache=self._prefix_cache,
        )
        fwd_datums: list[Datum] = []
        for s_pref, sampled_prompt in zip(student_prefixes, t_sample_res.results):
            for smp in sampled_prompt.samples:
                comp = [int(t) for t in _values(smp.tokens)]
                weights = [0.0] * len(s_pref) + [1.0] * len(comp)
                if weights:
                    weights[0] = 0.0
                fwd_datums.append(Datum(tokens=s_pref + comp, weights=weights))
        fwd_res = self.student.forward(fwd_datums, weights="current", temperature=temperature).result()
        warm_groups = self._assemble_warmstart_groups(
            student_chats,
            raw_prompts,
            student_prefixes,
            t_sample_res,
            fwd_res.logprobs,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        if not student_items:
            return warm_groups
        student_groups = super()._rollout_prompts_grouped(student_items, sample_opts)
        for offset, grp in enumerate(student_groups):
            for traj in grp:
                traj.task_index = n_warm + offset
        return warm_groups + student_groups

    async def _rollout_prompts_grouped_async(
        self,
        prompts: Sequence[Any],
        sample_opts: Mapping[str, Any],
    ) -> list[list[Trajectory]]:
        n_warm = self._warmstart_count(len(prompts))
        if n_warm == 0:
            return await super()._rollout_prompts_grouped_async(prompts, sample_opts)
        warm_items = list(prompts[:n_warm])
        student_items = list(prompts[n_warm:])

        max_tokens = int(sample_opts.get("max_tokens", 512))
        num_samples = int(sample_opts.get("num_samples", 1))
        temperature = float(sample_opts.get("temperature", 1.0))
        top_p = float(sample_opts.get("top_p", 1.0))
        stop = sample_opts.get("stop")
        seed = sample_opts.get("seed")
        sample_thinking = sample_opts.get("thinking", self.thinking)

        student_chats: list[list[dict[str, Any]]] = []
        teacher_chats: list[list[dict[str, Any]]] = []
        raw_prompts: list[Any] = []
        for item in warm_items:
            msgs, raw = _prompt_to_messages(item)
            student_chats.append(self._prepare_student_messages(msgs))
            teacher_chats.append(self._prepare_teacher_messages(msgs))
            raw_prompts.append(raw)

        t_prompts: list[Any] = (
            [{"messages": msgs, "thinking": sample_thinking} for msgs in teacher_chats]
            if sample_thinking is not None
            else teacher_chats
        )
        t_sample_res = await self.student.sample(
            t_prompts,
            max_tokens=max_tokens,
            num_samples=num_samples,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            seed=seed,
            weights=self._warmstart_weights,
        )

        student_prefixes = await _render_teacher_prefixes_async(
            self.renderer,
            [(msgs, None) for msgs in student_chats],
            thinking=sample_thinking,
            cache=self._prefix_cache,
        )
        fwd_datums: list[Datum] = []
        for s_pref, sampled_prompt in zip(student_prefixes, t_sample_res.results):
            for smp in sampled_prompt.samples:
                comp = [int(t) for t in _values(smp.tokens)]
                weights = [0.0] * len(s_pref) + [1.0] * len(comp)
                if weights:
                    weights[0] = 0.0
                fwd_datums.append(Datum(tokens=s_pref + comp, weights=weights))
        fwd_res = await self.student.forward(fwd_datums, weights="current", temperature=temperature)
        warm_groups = self._assemble_warmstart_groups(
            student_chats,
            raw_prompts,
            student_prefixes,
            t_sample_res,
            fwd_res.logprobs,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        if not student_items:
            return warm_groups
        student_groups = await super()._rollout_prompts_grouped_async(student_items, sample_opts)
        for offset, grp in enumerate(student_groups):
            for traj in grp:
                traj.task_index = n_warm + offset
        return warm_groups + student_groups


class SelfDistiller(OnPolicyDistiller):
    """Self-Distillation Fine-Tuning (SDFT): student rolls out on bare prompts while a teacher
    (default: the student's ``"initial"`` weights or a periodic snapshot) scores those completions
    conditioned on ``hint_fn(prompt)`` (demonstrations, solutions, or rubrics)."""

    def __init__(
        self,
        student: Trainer,
        *,
        hint_fn: Callable[[Any], str | Sequence[Mapping[str, Any]]],
        teacher: TeacherScorer | None = None,
        teacher_weights: str | Snapshot = _UNSET,
        hint_placement: Literal["system", "user_prefix"] = "system",
        loss: Any = None,
        kl_coef: float = 1.0,
        mode: DistillMode = "reverse_kl",
        discount: float = 0.0,
        reward_weight: float = 0.0,
        clip_kl: float | None = _UNSET,
        center_baseline: bool = False,
        thinking: str | None = None,
    ) -> None:
        if not callable(hint_fn):
            raise TypeError(f"hint_fn must be callable, got {type(hint_fn).__name__}.")
        if hint_placement not in ("system", "user_prefix"):
            raise ValueError(f"hint_placement must be 'system' or 'user_prefix', got {hint_placement!r}.")
        if teacher is not None and teacher_weights is not _UNSET:
            raise ValueError("Pass either teacher= or teacher_weights=, not both.")
        resolved_weights: str | Snapshot = "initial" if teacher_weights is _UNSET else teacher_weights
        self.hint_fn = hint_fn
        self.hint_placement = hint_placement
        resolved_teacher: TeacherScorer = (
            TrainerTeacher(student, weights=resolved_weights) if teacher is None else teacher
        )

        def _teacher_messages(prefix_msgs: list[dict[str, Any]], traj: Trajectory) -> list[dict[str, Any]]:
            prompt_key: Any = traj.metadata.get("prompt")
            if prompt_key is None:
                first_user = next((m.get("content") for m in prefix_msgs if m.get("role") == "user"), "")
                prompt_key = first_user
            hint = hint_fn(prompt_key)
            if isinstance(hint, str):
                msgs = [dict(m) for m in prefix_msgs]
                if not hint:
                    return msgs
                if hint_placement == "system":
                    if msgs and msgs[0].get("role") == "system":
                        msgs[0] = {"role": "system", "content": f"{msgs[0].get('content', '')}\n\n{hint}".strip()}
                    else:
                        msgs.insert(0, {"role": "system", "content": hint})
                    return msgs
                for i, m in enumerate(msgs):
                    if m.get("role") == "user":
                        msgs[i] = {**m, "content": f"{hint}\n\n{m.get('content', '')}".strip()}
                        return msgs
                return [{"role": "user", "content": hint}, *msgs]
            if isinstance(hint, Sequence):
                return [dict(m) for m in hint if isinstance(m, Mapping)]
            raise TypeError(f"hint_fn must return a str or sequence of message dicts, got {type(hint).__name__}.")

        super().__init__(
            student,
            resolved_teacher,
            loss=loss,
            kl_coef=kl_coef,
            mode=mode,
            discount=discount,
            reward_weight=reward_weight,
            clip_kl=clip_kl,
            center_baseline=center_baseline,
            teacher_messages_fn=_teacher_messages,
            renderer=student,
            thinking=thinking,
        )
