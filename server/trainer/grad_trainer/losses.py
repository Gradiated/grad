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
from .fipo import MAX_K3, MAX_LOG_RATIO, FIPOConfig, _promote, compute_fipo_influence
from .multimodal import MediaItem


@dataclass(frozen=True)
class Datum:
    """One sequence and its per-token fields, each of length T. ``weights`` are what
    cross_entropy trains (and the RL/preference/reference losses' mask and weighting);
    ``coefficients`` are a linear loss's d(loss)/d(logprob); ``sampling_logprobs`` the log-prob
    each token had when it was sampled, ``advantages`` its advantage (or KTO's +1/-1
    desirability), and ``ref_logprobs`` the reference model's per-token log-prob."""

    tokens: np.ndarray  # int [T]
    weights: np.ndarray | None = None  # float32 [T]
    coefficients: np.ndarray | None = None  # float32 [T]
    sampling_logprobs: np.ndarray | None = None  # float32 [T]
    advantages: np.ndarray | None = None  # float32 [T]
    ref_logprobs: np.ndarray | None = None  # float32 [T]
    media: tuple[MediaItem, ...] = ()


@dataclass
class Prepared:
    """A loss's inputs for one call: the tokens it reads (``mask``, nonzero = read), the
    per-datum arrays ``terms`` gets, the scale, ``weight_sum`` (the sum of the weights the loss
    reports), ``paired`` (keep even/odd ``(2k, 2k+1)`` datums in the same micro-batch), and
    ``needs_batch_context`` (compute a detached batch-wide statistic such as KTO's ``z_ref``)."""

    mask: list[np.ndarray]
    arrays: dict[str, list[np.ndarray]]
    scale: float
    weight_sum: float
    paired: bool = False
    needs_batch_context: bool = False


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


def _stat(value: Any) -> Any:
    """Accumulate diagnostics on the training device. Metal and some XPUs lack FP64."""
    return value.float() if value.device.type in ("mps", "xpu") else value.double()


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

    needs_entropy = True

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

    def _base_stats(self, lp: Any, values: dict[str, Any], r: Any, *, entropy: Any = None) -> Stats:
        """``kl_sample_train`` (k1: mean of sampling - train log-prob, which can cancel),
        ``kl_sample_train_v2`` (half the mean square), ``sample_train_max_diff``, ``entropy``
        (mean token-level Shannon entropy ``-sum(p * log p)`` of the current policy over trained
        tokens), and the ratio's mean and max."""
        slp = _stat(values["slp"])
        train_lp = _stat(lp)
        d = slp - train_lp
        ratio = _stat(r)
        empty = d.numel() == 0
        ent_sum = _stat(entropy).sum() if entropy is not None else (-train_lp).sum()
        return {
            "kl_sample_train": ("mean", d.sum()),
            "kl_sample_train_v2": ("mean", 0.5 * (d * d).sum()),
            "sample_train_max_diff": ("max", d.new_zeros(()) if empty else d.abs().max()),
            "entropy": ("mean", ent_sum),
            "ratio_mean": ("mean", ratio.sum()),
            "ratio_max": ("max", ratio.new_zeros(()) if empty else ratio.max()),
        }

    def stats(self, logprobs: Any, values: dict[str, Any], *, entropy: Any = None) -> Stats:
        lp = logprobs.detach()
        return self._base_stats(lp, values, self.ratio(lp, values), entropy=entropy)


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

    def _surrogate(self, r: Any, adv: Any) -> Any:
        import torch

        lo, hi = 1.0 - self.clip_low, 1.0 + self.clip_high
        clipped = self._is_clipped(r, adv)
        bound = torch.where(adv > 0, hi * adv, lo * adv)
        return torch.where(clipped, bound, r * adv)

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        surrogate = self._surrogate(self.ratio(logprobs, values), values["adv"])
        return (values["w"] * -surrogate).sum()

    def stats(self, logprobs: Any, values: dict[str, Any], *, entropy: Any = None) -> Stats:
        lp = logprobs.detach()
        r = self.ratio(lp, values)
        clipped = _stat(self._is_clipped(r, values["adv"]))
        return {**self._base_stats(lp, values, r, entropy=entropy), "clip_fraction": ("mean", clipped.sum())}


class GRPOKL(PPO):
    """Clipped GRPO/PPO surrogate plus Schulman k3 KL penalty against ``ref_logprobs``:
    ``scale * sum(w * (-min(r * A, clip(r, 1 - clip_low, 1 + clip_high) * A) + kl_coef * k3))``,
    where ``k3 = exp(clamp(ref_lp - lp)) - clamp(ref_lp - lp) - 1 >= 0``."""

    name = "grpo_kl"

    def __init__(
        self,
        *,
        clip_low: float = 0.2,
        clip_high: float = 0.2,
        kl_coef: float = 0.04,
        scale: float | None = None,
    ) -> None:
        super().__init__(scale=scale, clip_low=clip_low, clip_high=clip_high)
        if not (math.isfinite(kl_coef) and 0 <= kl_coef <= 10):
            raise RecipeDataError("grpo_kl kl_coef must be a finite number in [0, 10].")
        self.kl_coef = float(kl_coef)

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        base = super().prepare(datums)
        ref_lp = _field(datums, "ref_logprobs", self.name)
        return Prepared(base.mask, {**base.arrays, "ref_lp": ref_lp}, base.scale, base.weight_sum)

    @staticmethod
    def _k3(logprobs: Any, ref_lp: Any) -> Any:
        import torch

        delta = torch.clamp(ref_lp - logprobs, -MAX_LOG_RATIO, MAX_LOG_RATIO)
        return torch.exp(delta) - delta - 1.0

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        pg = super().terms(logprobs, values)
        if self.kl_coef == 0.0:
            return pg
        return pg + (values["w"] * (self.kl_coef * self._k3(logprobs, values["ref_lp"]))).sum()

    def stats(self, logprobs: Any, values: dict[str, Any], *, entropy: Any = None) -> Stats:
        base = super().stats(logprobs, values, entropy=entropy)
        k3 = _stat(self._k3(logprobs.detach(), values["ref_lp"]))
        return {**base, "kl_ref": ("mean", k3.sum())}


@dataclass
class _FIPOTokens:
    lp: Any
    slp: Any
    adv: Any
    w: Any
    ratio: Any
    dual: Any
    diagnostics: dict[str, Any]


class FIPO(PPO):
    """PPO with detached, per-datum future-KL influence and optional dual clipping."""

    name = "fipo"
    segment_aware = True
    needs_entropy = True

    def __init__(
        self, scale: float | None = None, clip_low: float = 0.2, clip_high: float = 0.2,
        fipo: FIPOConfig | None = None,
    ) -> None:
        for value in (clip_low, clip_high, 1.0 if scale is None else scale):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RecipeDataError("FIPO scale and PPO clip bounds must be numbers.")
        super().__init__(scale, clip_low, clip_high)
        if fipo is not None and not isinstance(fipo, FIPOConfig):
            raise RecipeDataError("fipo must be a FIPOConfig.")
        self.fipo = fipo or FIPOConfig()

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        base = super().prepare(datums)
        for i, arr in enumerate(base.mask):
            if np.any(arr < 0):
                raise RecipeDataError(f"data[{i}].weights must be non-negative for {self.name}.")
        base.arrays["pos"] = [np.arange(len(d.tokens), dtype=np.float32) for d in datums]
        return base

    def _inputs(self, logprobs: Any, values: dict[str, Any], segment: Any) -> _FIPOTokens:
        import torch

        _, diag = compute_fipo_influence(
            logprobs, values["slp"], values["adv"], self.fipo,
            weights=values["w"], segment=segment, positions=values.get("pos"),
        )
        inactive = ~diag["active"]
        w = _promote(values["w"]).masked_fill(inactive, 0)
        lp = _promote(logprobs).masked_fill(inactive, 0)
        adv = values["adv"].to(lp.dtype).masked_fill(inactive, 0)
        slp = values["slp"].to(lp.dtype).masked_fill(inactive, 0)
        r = self.ratio(lp, {"slp": slp})
        c = self.fipo.dual_clip
        dual = (adv < 0) & (r > c) if c is not None else torch.zeros_like(inactive)
        return _FIPOTokens(lp, slp, adv, w, r, dual, diag)

    def terms(self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: Any = None) -> Any:
        import torch

        tokens = self._inputs(logprobs, values, segment)
        surrogate = self._surrogate(tokens.ratio, tokens.adv)
        if self.fipo.dual_clip is not None:
            surrogate = torch.where(tokens.dual, self.fipo.dual_clip * tokens.adv, surrogate)
        return (tokens.w * tokens.diagnostics["influence_weight"] * -surrogate).sum()

    def stats(
        self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: Any = None, entropy: Any = None,
    ) -> Stats:
        tokens = self._inputs(logprobs.detach(), values, segment)
        diag = tokens.diagnostics
        inactive = ~diag["active"]
        if entropy is not None:
            entropy = entropy.masked_fill(inactive, 0)
        influence = _stat(diag["influence_weight"].masked_fill(inactive, 0))
        r = tokens.ratio.masked_fill(inactive, 0)
        return {
            **self._base_stats(tokens.lp, {"slp": tokens.slp}, r, entropy=entropy),
            "clip_fraction": ("mean", _stat(self._is_clipped(r, tokens.adv)).sum()),
            "fipo_future_kl_mean": ("mean", _stat(diag["future_kl"]).sum()),
            "fipo_influence_weight_mean": ("mean", influence.sum()),
            "fipo_influence_weight_max": ("max", influence.max() if influence.numel() else influence.new_zeros(())),
            "fipo_clip_fraction": ("mean", _stat(diag["clipped"]).sum()),
            "fipo_safety_fraction": ("mean", _stat(diag["safety_triggered"]).sum()),
            "fipo_dual_clip_fraction": ("mean", _stat(tokens.dual).sum()),
        }


class FIPOKL(FIPO):
    """FIPO plus GRPOKL's reference penalty, independent of future influence."""

    name = "fipo_kl"

    def __init__(
        self, *, clip_low: float = 0.2, clip_high: float = 0.2, kl_coef: float = 0.04,
        scale: float | None = None, fipo: FIPOConfig | None = None,
    ) -> None:
        super().__init__(scale, clip_low, clip_high, fipo)
        if isinstance(kl_coef, bool) or not isinstance(kl_coef, (float, int)) or not 0 <= kl_coef <= 10:
            raise RecipeDataError("fipo_kl kl_coef must be a finite number in [0, 10].")
        self.kl_coef = float(kl_coef)

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        base = super().prepare(datums)
        base.arrays["ref_lp"] = _field(datums, "ref_logprobs", self.name)
        return base

    def _reference(self, logprobs: Any, values: dict[str, Any]) -> Any:
        inactive = ~(values["w"] > 0)
        lp = _promote(logprobs).masked_fill(inactive, 0)
        return GRPOKL._k3(lp, values["ref_lp"].to(lp.dtype).masked_fill(inactive, 0))

    def terms(self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: Any = None) -> Any:
        pg = super().terms(logprobs, values, segment=segment, context=context)
        if self.kl_coef == 0:
            return pg
        w = _promote(values["w"]).masked_fill(~(values["w"] > 0), 0)
        return pg + (w * (self.kl_coef * self._reference(logprobs, values))).sum()

    def stats(
        self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: Any = None, entropy: Any = None,
    ) -> Stats:
        base = super().stats(logprobs, values, segment=segment, context=context, entropy=entropy)
        return {**base, "kl_ref": ("mean", _stat(self._reference(logprobs.detach(), values)).sum())}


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

    def stats(self, logprobs: Any, values: dict[str, Any], *, entropy: Any = None) -> Stats:
        lp = logprobs.detach()
        r = self.ratio(lp, values)
        clipped = _stat(self._is_clipped(r))
        return {**self._base_stats(lp, values, r, entropy=entropy), "clip_fraction": ("mean", clipped.sum())}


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
            k3 = torch.clamp(torch.exp(delta) - delta - 1.0, min=0.0, max=MAX_K3)
            term = term + self.kl_coef * k3
        return (values["w"] * term).sum()

    def stats(self, logprobs: Any, values: dict[str, Any], *, entropy: Any = None) -> Stats:
        lp = logprobs.detach()
        r = self.ratio(lp, values)
        clipped = _stat(self._is_clipped(r, values["adv"]))
        return {**self._base_stats(lp, values, r, entropy=entropy), "clip_fraction": ("mean", clipped.sum())}


def _segment_sums(x: Any, segment: Any) -> tuple[Any, Any]:
    """Sum ``x`` grouped by unique sorted ``segment`` ids -> ``(unique_segs, sums)``."""
    import torch

    if x.numel() == 0:
        return x.new_zeros(0, dtype=torch.long), x.new_zeros(0)
    if segment is None:
        return x.new_zeros(1, dtype=torch.long), x.sum().unsqueeze(0)
    segs, inv = torch.unique(segment, sorted=True, return_inverse=True)
    out = x.new_zeros(segs.shape[0]).index_add(0, inv, x)
    return segs, out


def _paired_avg_logprobs(logprobs: Any, w: Any, segment: Any, loss_name: str) -> tuple[Any, Any]:
    """Length-normalized ``avg_lp = sum(w * lp) / sum(w)`` split into ``(chosen, rejected)`` pairs."""
    import torch

    segs, w_lp = _segment_sums(w * logprobs, segment)
    _, w_sum = _segment_sums(w, segment)
    if segs.shape[0] == 0:
        empty = logprobs.new_zeros(0)
        return empty, empty
    if segs.shape[0] % 2 != 0:
        raise RecipeDataError(f"{loss_name} micro-batch has {segs.shape[0]} active datums; expected paired chosen/rejected datums.")
    chosen_segs, rejected_segs = segs[0::2], segs[1::2]
    if not (bool(torch.all(chosen_segs % 2 == 0)) and bool(torch.equal(chosen_segs + 1, rejected_segs))):
        raise RecipeDataError(f"{loss_name} expects paired even/odd [chosen_0, rejected_0, ...] datums.")
    avg_lp = w_lp / w_sum.clamp_min(1e-12)
    return avg_lp[0::2], avg_lp[1::2]


def _check_positive_weights(w: Sequence[np.ndarray], loss_name: str) -> None:
    for i, arr in enumerate(w):
        if len(arr) <= 1 or float(arr[1:].sum()) <= 0.0:
            raise RecipeDataError(f"data[{i}].weights must have positive total weight on trained tokens for {loss_name}.")
        if bool(np.any(arr < 0)):
            raise RecipeDataError(f"data[{i}].weights must be non-negative for {loss_name}.")


def _log_odds(avg_lp: Any) -> Any:
    """Numerically stable ``log(p / (1 - p)) = x - log(1 - exp(x))`` for ``x = avg_lp <= 0``."""
    import torch

    safe = torch.clamp(avg_lp, max=-1e-7)
    return safe - torch.log((-torch.expm1(safe)).clamp_min(1e-7))


class _SequenceLoss(CrossEntropy):
    """Base for sequence-level and paired losses that reduce tokens per datum via ``segment``."""

    segment_aware = True


class SimPO(_SequenceLoss):
    """Simple Preference Optimization over paired ``[chosen_0, rejected_0, ...]`` datums.

    Uses length-normalized average log-probs ``avg_lp = sum(w * lp) / sum(w)`` with per-pair loss
    ``-log_sigmoid(beta * (avg_lp_chosen - avg_lp_rejected) - gamma)``. ``scale`` defaults to
    ``1 / num_pairs`` of the call.
    """

    name = "simpo"

    def __init__(self, beta: float = 2.0, gamma: float = 0.5, scale: float | None = None) -> None:
        super().__init__(scale)
        if not (math.isfinite(beta) and 0 < beta <= 100):
            raise RecipeDataError("simpo beta must be a finite number in (0, 100].")
        if not (math.isfinite(gamma) and 0 <= gamma <= 100):
            raise RecipeDataError("simpo gamma must be a finite number in [0, 100].")
        self.beta = float(beta)
        self.gamma = float(gamma)

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        if len(datums) < 2 or len(datums) % 2 != 0:
            raise RecipeDataError(f"simpo expects an even, non-empty list of paired [chosen_0, rejected_0, ...] datums; got {len(datums)}.")
        w = _field(datums, "weights", self.name)
        _check_positive_weights(w, self.name)
        n_pairs = len(datums) // 2
        scale = self.scale if self.scale is not None else 1.0 / n_pairs
        return Prepared(w, {"w": w}, scale, float(n_pairs), paired=True)

    def terms(self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: dict[str, Any] | None = None) -> Any:
        import torch.nn.functional as F

        avg_c, avg_r = _paired_avg_logprobs(logprobs, values["w"], segment, self.name)
        if avg_c.numel() == 0:
            return logprobs.sum() * 0.0
        margin = self.beta * (avg_c - avg_r) - self.gamma
        return (-F.logsigmoid(margin)).sum()

    def stats(self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: dict[str, Any] | None = None) -> Stats:
        lp = logprobs.detach()
        avg_c, avg_r = _paired_avg_logprobs(lp, values["w"], segment, self.name)
        n = int(avg_c.shape[0])
        if n == 0:
            return {}
        rc = self.beta * _stat(avg_c)
        rr = self.beta * _stat(avg_r)
        return {
            "chosen_reward_mean": ("count_mean", (float(rc.sum()), n)),
            "rejected_reward_mean": ("count_mean", (float(rr.sum()), n)),
            "margin_mean": ("count_mean", (float((rc - rr).sum()), n)),
            "preference_accuracy": ("count_mean", (float(_stat(avg_c > avg_r).sum()), n)),
        }


class ORPO(_SequenceLoss):
    """Odds-Ratio Preference Optimization over paired ``[chosen_0, rejected_0, ...]`` datums.

    Combines length-normalized SFT NLL on chosen ``-avg_lp_chosen`` with
    ``beta * -log_sigmoid(log_odds(avg_lp_chosen) - log_odds(avg_lp_rejected))``. ``scale``
    defaults to ``1 / num_pairs`` of the call.
    """

    name = "orpo"

    def __init__(self, beta: float = 0.1, scale: float | None = None) -> None:
        super().__init__(scale)
        if not (math.isfinite(beta) and 0 < beta <= 100):
            raise RecipeDataError("orpo beta must be a finite number in (0, 100].")
        self.beta = float(beta)

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        if len(datums) < 2 or len(datums) % 2 != 0:
            raise RecipeDataError(f"orpo expects an even, non-empty list of paired [chosen_0, rejected_0, ...] datums; got {len(datums)}.")
        w = _field(datums, "weights", self.name)
        _check_positive_weights(w, self.name)
        n_pairs = len(datums) // 2
        scale = self.scale if self.scale is not None else 1.0 / n_pairs
        return Prepared(w, {"w": w}, scale, float(n_pairs), paired=True)

    def terms(self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: dict[str, Any] | None = None) -> Any:
        import torch.nn.functional as F

        avg_c, avg_r = _paired_avg_logprobs(logprobs, values["w"], segment, self.name)
        if avg_c.numel() == 0:
            return logprobs.sum() * 0.0
        sft = -avg_c
        log_or = _log_odds(avg_c) - _log_odds(avg_r)
        or_loss = -F.logsigmoid(log_or)
        return (sft + self.beta * or_loss).sum()

    def stats(self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: dict[str, Any] | None = None) -> Stats:
        import torch.nn.functional as F

        lp = logprobs.detach()
        avg_c, avg_r = _paired_avg_logprobs(lp, values["w"], segment, self.name)
        n = int(avg_c.shape[0])
        if n == 0:
            return {}
        sft = -_stat(avg_c)
        log_or = _stat(_log_odds(avg_c) - _log_odds(avg_r))
        or_loss = -F.logsigmoid(log_or)
        return {
            "sft_loss_mean": ("count_mean", (float(sft.sum()), n)),
            "or_loss_mean": ("count_mean", (float(or_loss.sum()), n)),
            "margin_mean": ("count_mean", (float(log_or.sum()), n)),
            "preference_accuracy": ("count_mean", (float(_stat(avg_c > avg_r).sum()), n)),
        }


class KTO(_SequenceLoss):
    """Kahneman-Tversky Optimization on unpaired single datums carrying ``weights``,
    ``ref_logprobs``, and binary desirability in ``advantages`` (``+1`` desirable / ``-1``
    undesirable).

    Computes the detached batch-wide KL baseline ``z_ref = max(0, mean_j sum_t w * (lp - ref_lp))``
    and minimizes ``desirable_weight * (1 - sigmoid(beta * (r_i - z_ref)))`` on desirable datums
    and ``undesirable_weight * (1 - sigmoid(beta * (z_ref - r_i)))`` on undesirable datums.
    ``scale`` defaults to ``1 / num_active_datums``.
    """

    name = "kto"

    def __init__(
        self,
        beta: float = 0.1,
        desirable_weight: float = 1.0,
        undesirable_weight: float = 1.0,
        scale: float | None = None,
    ) -> None:
        super().__init__(scale)
        if not (math.isfinite(beta) and 0 < beta <= 10):
            raise RecipeDataError("kto beta must be a finite number in (0, 10].")
        if not (math.isfinite(desirable_weight) and 0 < desirable_weight <= 100):
            raise RecipeDataError("kto desirable_weight must be a finite number in (0, 100].")
        if not (math.isfinite(undesirable_weight) and 0 < undesirable_weight <= 100):
            raise RecipeDataError("kto undesirable_weight must be a finite number in (0, 100].")
        self.beta = float(beta)
        self.desirable_weight = float(desirable_weight)
        self.undesirable_weight = float(undesirable_weight)

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        w = _field(datums, "weights", self.name)
        ref_lp = _field(datums, "ref_logprobs", self.name)
        adv = _field(datums, "advantages", self.name)
        active = 0
        for i, (wi, ai) in enumerate(zip(w, adv)):
            mask = wi[1:] != 0
            if not np.any(mask):
                continue
            active += 1
            vals = ai[1:][mask]
            if not (bool(np.all(vals == 1.0)) or bool(np.all(vals == -1.0))):
                raise RecipeDataError(
                    f"data[{i}].advantages on masked tokens must be all +1 (desirable) or all -1 (undesirable) for kto."
                )
        scale = self.scale if self.scale is not None else (1.0 / active if active else 1.0)
        return Prepared(
            w,
            {"w": w, "ref_lp": ref_lp, "adv": adv},
            scale,
            float(active),
            needs_batch_context=True,
        )

    def init_context(self) -> dict[str, float]:
        return {"log_ratio_sum": 0.0, "count": 0.0}

    def accumulate_context(self, state: dict[str, float], logprobs: Any, values: dict[str, Any], segment: Any) -> None:
        lp = logprobs.detach()
        _, seq_lr = _segment_sums(values["w"] * (lp - values["ref_lp"]), segment)
        state["log_ratio_sum"] += float(_stat(seq_lr).sum())
        state["count"] += float(seq_lr.shape[0])

    def finalize_context(self, state: dict[str, float]) -> dict[str, float]:
        count = state["count"]
        z_ref = max(0.0, state["log_ratio_sum"] / count) if count > 0 else 0.0
        return {"z_ref": z_ref}

    def terms(self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: dict[str, Any] | None = None) -> Any:
        import torch

        _, seq_lr = _segment_sums(values["w"] * (logprobs - values["ref_lp"]), segment)
        if seq_lr.numel() == 0:
            return logprobs.sum() * 0.0
        _, adv_sum = _segment_sums(values["adv"], segment)
        is_desirable = adv_sum > 0
        sign = torch.where(is_desirable, 1.0, -1.0)
        lam = torch.where(is_desirable, self.desirable_weight, self.undesirable_weight)
        z_ref = float(context["z_ref"]) if context is not None and "z_ref" in context else float(torch.clamp(seq_lr.detach().mean(), min=0.0))
        kl_margin = self.beta * sign * (seq_lr - z_ref)
        return (lam * torch.sigmoid(-kl_margin)).sum()

    def stats(self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: dict[str, Any] | None = None) -> Stats:
        import torch

        lp = logprobs.detach()
        _, seq_lr = _segment_sums(values["w"] * (lp - values["ref_lp"]), segment)
        if seq_lr.numel() == 0:
            return {}
        _, adv_sum = _segment_sums(values["adv"], segment)
        is_desirable = adv_sum > 0
        z_ref = float(context["z_ref"]) if context is not None and "z_ref" in context else float(torch.clamp(_stat(seq_lr).mean(), min=0.0))
        diff = (_stat(lp) - _stat(values["ref_lp"])).abs()
        out: Stats = {
            "kl_ref": ("scalar", z_ref),
            "ref_diff_max": ("max", diff.max()),
        }
        n_des = int(is_desirable.sum())
        if n_des > 0:
            out["chosen_reward_mean"] = ("count_mean", (float((self.beta * _stat(seq_lr[is_desirable])).sum()), n_des))
        n_undes = int((~is_desirable).sum())
        if n_undes > 0:
            out["rejected_reward_mean"] = ("count_mean", (float((self.beta * _stat(seq_lr[~is_desirable])).sum()), n_undes))
        return out


class NPO(_SequenceLoss):
    """Negative Preference Optimization for unlearning on forget datums carrying ``weights`` and
    ``ref_logprobs``: ``-(2 / beta) * log_sigmoid(-beta * sum(w * (lp - ref_lp)))``. ``scale``
    defaults to ``1 / num_active_datums``."""

    name = "npo"

    def __init__(self, beta: float = 0.1, scale: float | None = None) -> None:
        super().__init__(scale)
        if not (math.isfinite(beta) and 0 < beta <= 10):
            raise RecipeDataError("npo beta must be a finite number in (0, 10].")
        self.beta = float(beta)

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        w = _field(datums, "weights", self.name)
        ref_lp = _field(datums, "ref_logprobs", self.name)
        active = sum(1 for arr in w if np.any(arr[1:] != 0))
        scale = self.scale if self.scale is not None else (1.0 / active if active else 1.0)
        return Prepared(w, {"w": w, "ref_lp": ref_lp}, scale, float(active))

    def terms(self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: dict[str, Any] | None = None) -> Any:
        import torch.nn.functional as F

        _, seq_lr = _segment_sums(values["w"] * (logprobs - values["ref_lp"]), segment)
        if seq_lr.numel() == 0:
            return logprobs.sum() * 0.0
        return (-(2.0 / self.beta) * F.logsigmoid(-self.beta * seq_lr)).sum()

    def stats(self, logprobs: Any, values: dict[str, Any], *, segment: Any = None, context: dict[str, Any] | None = None) -> Stats:
        lp = _stat(logprobs.detach())
        ref = _stat(values["ref_lp"])
        d = lp - ref
        empty = d.numel() == 0
        return {
            "kl_ref": ("mean", d.sum()),
            "ref_diff_max": ("max", d.new_zeros(()) if empty else d.abs().max()),
        }


class KLAnchor(CrossEntropy):
    """KL-anchored SFT/retain loss ``scale * sum(w * (-lp + beta * kl(lp, ref_lp)))`` on datums
    carrying ``weights`` and ``ref_logprobs``. Supports ``mode="k3"`` (Schulman non-negative
    ``exp(ref - lp) - (ref - lp) - 1``) or ``mode="mse"`` (``(lp - ref)^2``). ``scale`` defaults
    to ``1 / sum(weights)``."""

    name = "kl_anchor"

    def __init__(self, beta: float = 0.1, mode: str = "k3", scale: float | None = None) -> None:
        super().__init__(scale)
        if not (math.isfinite(beta) and 0 <= beta <= 100):
            raise RecipeDataError("kl_anchor beta must be a finite number in [0, 100].")
        if mode not in ("k3", "mse"):
            raise RecipeDataError(f"kl_anchor mode must be 'k3' or 'mse', not {mode!r}.")
        self.beta = float(beta)
        self.mode = mode

    def prepare(self, datums: Sequence[Datum]) -> Prepared:
        w = _field(datums, "weights", self.name)
        ref_lp = _field(datums, "ref_logprobs", self.name)
        total = float(sum(float(x.sum()) for x in w))
        scale = self.scale if self.scale is not None else (1.0 / total if total else 1.0)
        return Prepared(w, {"w": w, "ref_lp": ref_lp}, scale, total)

    def _kl(self, logprobs: Any, ref_lp: Any) -> Any:
        import torch

        if self.mode == "mse":
            diff = logprobs - ref_lp
            return diff * diff
        delta = torch.clamp(ref_lp - logprobs, -MAX_LOG_RATIO, MAX_LOG_RATIO)
        return torch.exp(delta) - delta - 1.0

    def terms(self, logprobs: Any, values: dict[str, Any]) -> Any:
        kl = self._kl(logprobs, values["ref_lp"])
        return (values["w"] * (-logprobs + self.beta * kl)).sum()

    def stats(self, logprobs: Any, values: dict[str, Any], *, entropy: Any = None) -> Stats:
        lp = logprobs.detach()
        ref = values["ref_lp"]
        kl = _stat(self._kl(lp, ref))
        d = (_stat(lp) - _stat(ref)).abs()
        empty = d.numel() == 0
        return {
            "sft_loss_mean": ("mean", (-_stat(lp)).sum()),
            "kl_ref": ("mean", kl.sum()),
            "ref_diff_max": ("max", d.new_zeros(()) if empty else d.max()),
        }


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
    if kind == "simpo":
        return SimPO(beta=float(loss.get("beta", 2.0)), gamma=float(loss.get("gamma", 0.5)), scale=explicit)
    if kind == "orpo":
        return ORPO(beta=float(loss.get("beta", 0.1)), scale=explicit)
    if kind == "kto":
        return KTO(
            beta=float(loss.get("beta", 0.1)),
            desirable_weight=float(loss.get("desirable_weight", 1.0)),
            undesirable_weight=float(loss.get("undesirable_weight", 1.0)),
            scale=explicit,
        )
    if kind == "npo":
        return NPO(beta=float(loss.get("beta", 0.1)), scale=explicit)
    if kind == "kl_anchor":
        return KLAnchor(beta=float(loss.get("beta", 0.1)), mode=str(loss.get("mode", "k3")), scale=explicit)
    raise RecipeDataError(
        f"Unknown loss type {kind!r}; supported: cross_entropy, linear, importance_sampling, ppo, cispo, dro, "
        "stable_reinforce, simpo, orpo, kto, npo, kl_anchor."
    )
