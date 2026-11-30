"""Losses for ``LoraEngine.forward_backward``: small strategy objects over per-token log-probs.

Every loss is a weighted sum, ``loss = scale * sum_i w_i * term_i`` over the tokens it reads,
and additive over datums, so micro-batching (a datum never spans two micro-batches) and
splitting one batch across several calls (pass the total's ``scale``) give the same gradient.

A loss turns the datums into per-token float inputs (``prepare``: a ``mask`` of the tokens it
reads and the arrays ``terms`` needs, each laid out like the tokens) and sums its terms over
one micro-batch (``terms``). The engine runs the model only on masked positions and backprops
``scale * terms``, so adding a loss never touches the engine or grad-server's queue. A loss may
also report diagnostics (``stats``: per-token reductions the engine accumulates across
micro-batches), as the RL losses do for the sampler/trainer mismatch.

``logprobs[i]`` is the log-probability of ``tokens[i]`` given ``tokens[:i]``; token 0 has none,
so index 0 of every per-token array must be 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from .errors import RecipeDataError
from .multimodal import MediaItem

# Clamp log-ratio before exp() so extreme off-policy divergence never overflows fp32 to inf/NaN
# (exp(20) ~= 4.85e8 is far beyond any PPO clip bound and stays finite under multiplication and JSON).
MAX_LOG_RATIO = 20.0


@dataclass(frozen=True)
class Datum:
    """One sequence and its per-token fields, each of length T. ``weights`` are what
    cross_entropy trains (and the RL losses' mask and weighting); ``coefficients`` are a linear
    loss's d(loss)/d(logprob); ``sampling_logprobs`` the log-prob each token had when it was
    sampled and ``advantages`` its advantage (the RL losses')."""

    tokens: np.ndarray  # int [T]
    weights: np.ndarray | None = None  # float32 [T]
    coefficients: np.ndarray | None = None  # float32 [T]
    sampling_logprobs: np.ndarray | None = None  # float32 [T]
    advantages: np.ndarray | None = None  # float32 [T]
    media: tuple[MediaItem, ...] = ()


@dataclass
class Prepared:
    """A loss's inputs for one call: the tokens it reads (``mask``, nonzero = read), the
    per-datum arrays ``terms`` gets, the scale, and ``weight_sum`` (the sum of the per-token
    weights the loss reports)."""

    mask: list[np.ndarray]
    arrays: dict[str, list[np.ndarray]]
    scale: float
    weight_sum: float


class Loss(Protocol):
    name: str

    def prepare(self, datums: Sequence[Datum]) -> Prepared: ...

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        """``sum_i w_i * term_i`` over one micro-batch's masked tokens (unscaled; torch in and out)."""
        ...


Stats = dict[str, tuple[str, Any]]
"""A loss's diagnostics over one micro-batch: ``name -> ("mean" | "max", value)``. A mean's value
is its sum over the micro-batch's masked tokens (the engine divides by the call's), a max's is
the micro-batch's max."""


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


def _check_scale(scale: float | None) -> float | None:
    if scale is not None and not math.isfinite(scale):
        raise RecipeDataError(f"loss scale must be finite, not {scale}.")
    return scale


class Linear:
    """``scale * sum(coefficients * logprobs)``: the surrogate a client-side custom loss reduces
    to (its gradient with respect to the log-probs of the datum's tokens), and a loss in its
    own right (REINFORCE with ``coefficients = -advantage``). It is exact only for losses of
    those log-probs (not of entropy, top-k or other vocabulary-wide outputs)."""

    name = "linear"

    def __init__(self, scale: float = 1.0) -> None:
        checked = _check_scale(float(scale))
        assert checked is not None
        self.scale = checked

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        c = _field(datums, "coefficients", self.name)
        return Prepared(c, {"c": c}, self.scale, float(sum(float(x.sum()) for x in c)))

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        return (values["c"] * logprobs).sum()


class CrossEntropy(Linear):
    """``scale * sum(weights * -logprobs)``; ``scale`` defaults to ``1 / sum(weights)`` over the
    call, the mean over trained tokens with 0/1 weights (SFTRecipe's ``per_token``). It is
    ``Linear`` with ``coefficients = -weights``; to split a batch across calls, pass
    ``scale = 1 / sum(weights of the whole batch)``."""

    name = "cross_entropy"

    def __init__(self, scale: float | None = None) -> None:
        self.scale = _check_scale(None if scale is None else float(scale))  # type: ignore[assignment]

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        w = _field(datums, "weights", self.name)
        total = float(sum(float(x.sum()) for x in w))
        scale = self.scale if self.scale is not None else (1.0 / total if total else 1.0)
        return Prepared(w, {"c": [-x for x in w]}, scale, total)


class _PolicyGradient(CrossEntropy):
    """The RL losses: per-token terms of the ratio ``r = exp(logprob - sampling_logprob)`` and the
    advantage, weighted by ``weights`` (0 on prompt and environment tokens, the mask) and scaled
    like cross_entropy (default ``1 / sum(weights)`` of the call). They report how far the
    trainer's log-probs are from the sampler's over the tokens they read (``stats``)."""

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        w = _field(datums, "weights", self.name)
        slp = _field(datums, "sampling_logprobs", self.name)
        adv = _field(datums, "advantages", self.name)
        total = float(sum(float(x.sum()) for x in w))
        scale = self.scale if self.scale is not None else (1.0 / total if total else 1.0)
        return Prepared(w, {"w": w, "slp": slp, "adv": adv}, scale, total)

    def ratio(self, logprobs: Any, values: dict[str, Any]) -> Any:
        import torch

        return torch.exp(torch.clamp(logprobs - values["slp"], -MAX_LOG_RATIO, MAX_LOG_RATIO))

    def _base_stats(self, lp: Any, values: dict[str, Any], r: Any) -> Stats:
        """``kl_sample_train`` (k1: mean of sampling - train log-prob, which can cancel),
        ``kl_sample_train_v2`` (half the mean square), ``sample_train_max_diff``, ``entropy``
        (``-mean(sampling_logprob)`` over trained tokens), and the ratio's mean and max."""
        slp = values["slp"].double()
        d = slp - lp.double()
        r64 = r.double()
        empty = d.numel() == 0
        return {
            "kl_sample_train": ("mean", d.sum()),
            "kl_sample_train_v2": ("mean", 0.5 * (d * d).sum()),
            "sample_train_max_diff": ("max", d.new_zeros(()) if empty else d.abs().max()),
            "entropy": ("mean", (-slp).sum()),
            "ratio_mean": ("mean", r64.sum()),
            "ratio_max": ("max", r64.new_zeros(()) if empty else r64.max()),
        }

    def stats(self, logprobs: Any, values: dict[str, Any]) -> Stats:
        lp = logprobs.detach()
        return self._base_stats(lp, values, self.ratio(lp, values))


class ImportanceSampling(_PolicyGradient):
    """``scale * sum(w * -(r * A))``: the off-policy policy gradient (REINFORCE corrected by the
    sampler's log-probs). At ``r = 1`` its gradient is ``Linear``'s with ``coefficients = -A * w``."""

    name = "importance_sampling"

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        return (values["w"] * -(self.ratio(logprobs, values) * values["adv"])).sum()


class PPO(_PolicyGradient):
    """``scale * sum(w * -min(r * A, clip(r, 1 - clip_low, 1 + clip_high) * A))``: PPO's clipped
    surrogate. A clipped token's gradient is 0; ``clip_fraction`` is their share."""

    name = "ppo"

    def __init__(self, scale: float | None = None, clip_low: float = 0.2, clip_high: float = 0.2) -> None:
        super().__init__(scale)
        if not (0 <= clip_low <= 1 and 0 <= clip_high <= 1):
            raise RecipeDataError("ppo clip_low and clip_high must be between 0 and 1.")
        self.clip_low = clip_low
        self.clip_high = clip_high

    def _is_clipped(self, r: Any, adv: Any) -> Any:
        return ((adv > 0) & (r > 1.0 + self.clip_high)) | ((adv < 0) & (r < 1.0 - self.clip_low))

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        import torch

        r = self.ratio(logprobs, values)
        adv = values["adv"]
        lo, hi = 1.0 - self.clip_low, 1.0 + self.clip_high
        clipped = self._is_clipped(r, adv)
        bound = torch.where(adv > 0, hi * adv, lo * adv)
        surrogate = torch.where(clipped, bound, r * adv)
        return (values["w"] * -surrogate).sum()

    def stats(self, logprobs: Any, values: dict[str, Any]) -> Stats:
        lp = logprobs.detach()
        r = self.ratio(lp, values)
        clipped = self._is_clipped(r, values["adv"]).double()
        return {**self._base_stats(lp, values, r), "clip_fraction": ("mean", clipped.sum())}


class CISPO(_PolicyGradient):
    """``scale * sum(w * -(stop_grad(clip(r, 1 - clip_low, 1 + clip_high)) * A * logprob))``:
    clipped importance-sampling policy optimization. Unlike PPO, clipped tokens still receive a
    clamped policy gradient; ``clip_fraction`` is the share of trained tokens whose ratio fell
    outside ``[1 - clip_low, 1 + clip_high]``."""

    name = "cispo"

    def __init__(self, clip_low: float = 0.2, clip_high: float = 0.2, scale: float | None = None) -> None:
        super().__init__(scale)
        if not (math.isfinite(clip_low) and math.isfinite(clip_high) and 0 <= clip_low <= 1 and 0 <= clip_high <= 1):
            raise RecipeDataError("cispo clip_low and clip_high must be finite numbers between 0 and 1.")
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)

    def _is_clipped(self, r: Any) -> Any:
        return (r < 1.0 - self.clip_low) | (r > 1.0 + self.clip_high)

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        import torch

        r = self.ratio(logprobs, values)
        sg_r = torch.clamp(r, 1.0 - self.clip_low, 1.0 + self.clip_high).detach()
        return (values["w"] * -(sg_r * values["adv"] * logprobs)).sum()

    def stats(self, logprobs: Any, values: dict[str, Any]) -> Stats:
        lp = logprobs.detach()
        r = self.ratio(lp, values)
        clipped = self._is_clipped(r).double()
        return {**self._base_stats(lp, values, r), "clip_fraction": ("mean", clipped.sum())}


class DRO(_PolicyGradient):
    """``scale * sum(w * (-r * A + 0.5 * beta * (logprob - sampling_logprob)^2))``: direct reward
    optimization with quadratic log-prob regularization strictly masked by ``w``."""

    name = "dro"

    def __init__(self, beta: float = 0.05, scale: float | None = None) -> None:
        super().__init__(scale)
        if not (math.isfinite(beta) and 0 < beta <= 10):
            raise RecipeDataError("dro beta must be a finite number in (0, 10].")
        self.beta = float(beta)

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        r = self.ratio(logprobs, values)
        diff = logprobs - values["slp"]
        return (values["w"] * (-(r * values["adv"]) + 0.5 * self.beta * diff * diff)).sum()


class StableReinforce(_PolicyGradient):
    """``scale * sum(w * (-min(r * A, clip(r, 1 - clip_low, 1 + clip_high) * A) + kl_coef * k3))``:
    asymmetric clipped importance-weighted policy gradient (default ``clip_low=0.2``,
    ``clip_high=0.28``, DAPO/Tinker style) with optional non-negative Schulman k3 KL penalty
    ``k3 = exp(clamp(slp - lp)) - clamp(slp - lp) - 1`` strictly masked by ``w``.
    Emits ``clip_fraction`` and ``entropy`` alongside all base RL diagnostics."""

    name = "stable_reinforce"

    def __init__(
        self,
        clip_low: float = 0.2,
        clip_high: float = 0.28,
        kl_coef: float = 0.0,
        scale: float | None = None,
    ) -> None:
        super().__init__(scale)
        if not (math.isfinite(clip_low) and math.isfinite(clip_high) and 0 <= clip_low <= 1 and 0 <= clip_high <= 1):
            raise RecipeDataError("stable_reinforce clip_low and clip_high must be finite numbers between 0 and 1.")
        if not (math.isfinite(kl_coef) and 0 <= kl_coef <= 10):
            raise RecipeDataError("stable_reinforce kl_coef must be a finite number in [0, 10].")
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)
        self.kl_coef = float(kl_coef)

    def _is_clipped(self, r: Any, adv: Any) -> Any:
        return ((adv > 0) & (r > 1.0 + self.clip_high)) | ((adv < 0) & (r < 1.0 - self.clip_low))

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        import torch

        r = self.ratio(logprobs, values)
        adv = values["adv"]
        lo, hi = 1.0 - self.clip_low, 1.0 + self.clip_high
        clipped = self._is_clipped(r, adv)
        bound = torch.where(adv > 0, hi * adv, lo * adv)
        surrogate = torch.where(clipped, bound, r * adv)
        term = -surrogate
        if self.kl_coef > 0.0:
            delta = torch.clamp(values["slp"] - logprobs, -MAX_LOG_RATIO, MAX_LOG_RATIO)
            k3 = torch.exp(delta) - delta - 1.0
            term = term + self.kl_coef * k3
        return (values["w"] * term).sum()

    def stats(self, logprobs: Any, values: dict[str, Any]) -> Stats:
        lp = logprobs.detach()
        r = self.ratio(lp, values)
        clipped = self._is_clipped(r, values["adv"]).double()
        return {**self._base_stats(lp, values, r), "clip_fraction": ("mean", clipped.sum())}


def from_wire(loss: dict[str, Any]) -> Loss:
    """The engine loss for a ``forward_backward`` request's ``loss`` (grad-server validated it)."""
    kind = loss.get("type")
    scale = loss.get("scale")
    explicit = None if scale is None else float(scale)
    if kind == "cross_entropy":
        return CrossEntropy(explicit)
    if kind == "linear":
        return Linear(1.0 if scale is None else float(scale))
    if kind == "importance_sampling":
        return ImportanceSampling(explicit)
    if kind == "ppo":
        return PPO(explicit, float(loss.get("clip_low", 0.2)), float(loss.get("clip_high", 0.2)))
    if kind == "cispo":
        return CISPO(clip_low=float(loss.get("clip_low", 0.2)), clip_high=float(loss.get("clip_high", 0.2)), scale=explicit)
    if kind == "dro":
        return DRO(beta=float(loss.get("beta", 0.05)), scale=explicit)
    if kind == "stable_reinforce":
        return StableReinforce(
            clip_low=float(loss.get("clip_low", 0.2)),
            clip_high=float(loss.get("clip_high", 0.28)),
            kl_coef=float(loss.get("kl_coef", 0.0)),
            scale=explicit,
        )
    raise RecipeDataError(
        f"Unknown loss type {kind!r}; supported: cross_entropy, linear, importance_sampling, ppo, cispo, dro, stable_reinforce."
    )
