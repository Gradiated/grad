"""Losses for ``LoraEngine.forward_backward``: small strategy objects over per-token log-probs.

Every loss is a weighted sum, ``loss = scale * sum_i w_i * term_i`` over the tokens it reads,
and additive over datums, so micro-batching (a datum never spans two micro-batches) and
splitting one batch across several calls (pass the total's ``scale``) give the same gradient.

A loss turns the datums into per-token float inputs (``prepare``: a ``mask`` of the tokens it
reads plus the arrays ``terms`` needs, each laid out like the tokens) and sums its terms over
one micro-batch (``terms``). The engine runs the model only on masked positions and backprops
``scale * terms``, so adding a loss (phase 2: importance sampling, PPO) never touches the
engine or grad-server's queue.

``logprobs[i]`` is the log-probability of ``tokens[i]`` given ``tokens[:i]``; token 0 has none,
so index 0 of every per-token array must be 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from .errors import RecipeDataError


@dataclass(frozen=True)
class Datum:
    """One sequence and its per-token fields, each of length T. ``weights`` are what
    cross_entropy trains; ``coefficients`` are a linear loss's d(loss)/d(logprob)."""

    tokens: np.ndarray  # int [T]
    weights: np.ndarray | None = None  # float32 [T]
    coefficients: np.ndarray | None = None  # float32 [T]


@dataclass
class Prepared:
    """A loss's inputs for one call: per-datum arrays (``mask`` included), the scale, and
    ``weight_sum`` (the sum of the per-token weights the loss reports)."""

    arrays: dict[str, list[np.ndarray]]
    scale: float
    weight_sum: float


class Loss(Protocol):
    name: str

    def prepare(self, datums: Sequence[Datum]) -> Prepared: ...

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        """``sum_i w_i * term_i`` over one micro-batch's masked tokens (unscaled; torch in and out)."""
        ...


def _field(datums: Sequence[Datum], name: str, loss: str) -> list[np.ndarray]:
    out = []
    for i, d in enumerate(datums):
        value = getattr(d, name)
        if value is None:
            raise RecipeDataError(f"data[{i}] has no {name}: the {loss} loss reads them.")
        array = np.asarray(value, dtype=np.float32)
        if len(array) != len(d.tokens):
            raise RecipeDataError(f"data[{i}] has {len(array)} {name} for {len(d.tokens)} tokens.")
        if len(array) and array[0] != 0:
            raise RecipeDataError(f"data[{i}].{name}[0] must be 0: nothing predicts the first token.")
        if not np.isfinite(array).all():
            raise RecipeDataError(f"data[{i}].{name} has a value that is not finite.")
        out.append(array)
    return out


def _mask(arrays: Sequence[np.ndarray]) -> list[np.ndarray]:
    return [(a != 0).astype(np.float32) for a in arrays]


class Linear:
    """``scale * sum(coefficients * logprobs)``: the surrogate a client-side custom loss reduces
    to (its gradient with respect to the log-probs of the datum's tokens), and a loss in its
    own right (REINFORCE with ``coefficients = -advantage``). It is exact only for losses of
    those log-probs (not of entropy, top-k or other vocabulary-wide outputs)."""

    name = "linear"

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        c = _field(datums, "coefficients", self.name)
        return Prepared({"mask": _mask(c), "c": c}, self.scale, float(sum(float(x.sum()) for x in c)))

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        return (values["c"] * logprobs).sum()


class CrossEntropy(Linear):
    """``scale * sum(weights * -logprobs)``; ``scale`` defaults to ``1 / sum(weights)`` over the
    call, the mean over trained tokens with 0/1 weights (SFTRecipe's ``per_token``). It is
    ``Linear`` with ``coefficients = -weights``; to split a batch across calls, pass
    ``scale = 1 / sum(weights of the whole batch)``."""

    name = "cross_entropy"

    def __init__(self, scale: float | None = None) -> None:
        super().__init__(1.0)
        self.explicit_scale = scale

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        w = _field(datums, "weights", self.name)
        total = float(sum(float(x.sum()) for x in w))
        scale = self.explicit_scale if self.explicit_scale is not None else (1.0 / total if total else 1.0)
        return Prepared({"mask": _mask(w), "c": [-x for x in w]}, scale, total)


def from_wire(loss: dict[str, Any]) -> Loss:
    """The engine loss for a ``forward_backward`` request's ``loss`` (grad-server validated it)."""
    kind = loss.get("type")
    scale = loss.get("scale")
    if kind == "cross_entropy":
        return CrossEntropy(None if scale is None else float(scale))
    if kind == "linear":
        return Linear(1.0 if scale is None else float(scale))
    raise RecipeDataError(f"Unknown loss type {kind!r}; supported: cross_entropy, linear.")
