"""Typed training specs: ``adapters``, ``losses``, ``optim``, ``splits``, ``pooling``,
``advantages`` and ``loggers``.

Each helper returns a small frozen dataclass with ``to_dict()``. Plain dicts are
accepted wherever a spec is. Recipes translate specs into the fields the server's
``RecipeSpec`` contract accepts and reject settings it cannot carry yet, so a run
never silently trains with something other than what you asked for.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from ._errors import NotAvailableInV0Error

if TYPE_CHECKING:
    from .trainers import Snapshot, Trainer

__all__ = [
    "AdapterSpec",
    "AdamWSpec",
    "KL",
    "LossSpec",
    "SplitSpec",
    "Unavailable",
    "adapters",
    "advantages",
    "heads",
    "loggers",
    "losses",
    "mergers",
    "optim",
    "pooling",
    "splits",
]


@dataclass(frozen=True)
class _Spec:
    kind: str

    def to_dict(self) -> dict[str, Any]:
        """Wire form: ``kind`` plus every field that is set."""
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items() if v is not None}


# ------------------------------------------------------------------------------ adapters


@dataclass(frozen=True)
class AdapterSpec(_Spec):
    """An adapter configuration (``adapters.LoRA``, ``adapters.PrefixKV``, ``adapters.FrozenHead``)."""

    rank: int | None = None
    alpha: int | None = None
    merge_on_export: bool | None = None
    train_multimodal_projector: bool | None = None
    num_tokens: int | None = None


class adapters:
    """Parameter-efficient adapters. LLMs always train an adapter (there is no full fine-tune)."""

    @staticmethod
    def LoRA(
        rank: int = 32,
        *,
        alpha: int = 32,
        merge_on_export: bool = False,
        train_multimodal_projector: bool = False,
    ) -> AdapterSpec:
        """LoRA adapter. ``alpha`` stays at 32 so changing ``rank`` keeps the right ``lr``.

        ``merge_on_export=True`` exports standalone merged safetensors instead of a PEFT adapter.
        ``train_multimodal_projector=True`` also attaches LoRA adapters to multimodal-to-language
        projector/merger linear layers while keeping vision/audio encoder backbones frozen.
        """
        if not 1 <= rank <= 256:
            raise ValueError(f"LoRA rank must be between 1 and 256, got {rank}.")
        if not 1 <= alpha <= 512:
            raise ValueError(f"LoRA alpha must be between 1 and 512, got {alpha}.")
        return AdapterSpec(
            kind="lora",
            rank=rank,
            alpha=alpha,
            merge_on_export=merge_on_export,
            train_multimodal_projector=True if train_multimodal_projector else None,
        )

    @staticmethod
    def PrefixKV(num_tokens: int = 256) -> AdapterSpec:
        """Prefix key/value cache adapter (what a Cartridge trains)."""
        if not 16 <= num_tokens <= 4096:
            raise ValueError(f"PrefixKV num_tokens must be between 16 and 4096, got {num_tokens}.")
        return AdapterSpec(kind="prefix_kv", num_tokens=num_tokens)

    @staticmethod
    def FrozenHead() -> AdapterSpec:
        """Train only a task head on a frozen backbone."""
        return AdapterSpec(kind="frozen_head")

    @staticmethod
    def Full() -> AdapterSpec:
        """Not offered: LLM recipes train LoRA or PrefixKV adapters only."""
        raise NotAvailableInV0Error(
            "adapters.Full()",
            "LLM recipes train LoRA or PrefixKV adapters so they can be served on shared base weights.",
            alternative="Use adapters.LoRA(rank=64 or 128) for large datasets.",
        )


# -------------------------------------------------------------------------------- losses


@dataclass(frozen=True)
class LossSpec(_Spec):
    """A loss configuration from :class:`losses`."""

    reduction: str | None = None
    beta: float | None = None
    gamma: float | None = None
    desirable_weight: float | None = None
    undesirable_weight: float | None = None
    mode: str | None = None
    temp: float | None = None
    top_k: int | None = None
    clip_low: float | None = None
    clip_high: float | None = None
    kl_coef: float | None = None
    mask_ratio: tuple[float, float] | None = None
    head: str | None = None
    scale: float | None = None


def _scale(scale: float | None) -> float | None:
    if scale is not None and (isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or not scale > 0):
        raise ValueError(f"scale must be a finite positive number, got {scale!r}.")
    return None if scale is None else float(scale)


def _infonce_temp(temp: float) -> float:
    if isinstance(temp, bool) or not math.isfinite(temp) or temp < 1e-6:
        raise ValueError(f"InfoNCE temp must be finite and at least 0.000001, got {temp!r}.")
    return temp


class losses:
    """Losses. Each recipe documents which ones it accepts; defaults are chosen for you."""

    @staticmethod
    def CrossEntropy(reduction: Literal["per_example", "per_token"] | None = None, *, scale: float | None = None) -> LossSpec:
        """Token cross-entropy.

        Recipes: ``reduction`` defaults to ``"per_example"``. Trainers: the loss is
        ``scale * sum(weights * -logprob)`` and ``scale`` defaults to ``1 / sum(weights)`` of
        the call (the mean over trained tokens); to split one batch across several calls,
        pass ``scale=1 / sum(weights)`` of the whole batch to each. ``reduction`` is a recipe
        setting and ``scale`` a trainer one.
        """
        return LossSpec(kind="cross_entropy", reduction=reduction, scale=_scale(scale))

    @staticmethod
    def Linear(scale: float | None = None) -> LossSpec:
        """Trainers only: ``scale * sum(coefficients * logprob)`` over token datums' ``coefficients``
        (``scale`` 1 by default). Its gradient per token is the coefficient: an exact gradient for
        any loss of the tokens' log-probs (a :class:`losses.CustomLoss` sends it for you)."""
        return LossSpec(kind="linear", scale=_scale(scale))

    @staticmethod
    def ImportanceSampling(scale: float | None = None) -> LossSpec:
        """Trainers only (RL): ``scale * sum(w * -ratio * advantage)`` with ``ratio =
        exp(logprob - sampling_logprob)``. Reads token datums' ``weights`` (the mask),
        ``sampling_logprobs`` and ``advantages`` (``grad.with_advantages`` builds them);
        ``scale`` defaults to ``1 / sum(weights)`` of the call."""
        return LossSpec(kind="importance_sampling", scale=_scale(scale))

    @staticmethod
    def PPO(clip_low: float = 0.2, clip_high: float = 0.2, *, scale: float | None = None) -> LossSpec:
        """Trainers only (RL): the clipped surrogate ``scale * sum(w * -min(ratio * A,
        clip(ratio, 1 - clip_low, 1 + clip_high) * A))``, over the same datum fields as
        :meth:`ImportanceSampling`. With one optimizer step per batch the ratio stays near 1 and
        the clip never fires: take several minibatch steps per batch to use it."""
        for name, value in (("clip_low", clip_low), ("clip_high", clip_high)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"PPO {name} must be in [0, 1], got {value!r}.")
        return LossSpec(kind="ppo", clip_low=float(clip_low), clip_high=float(clip_high), scale=_scale(scale))

    @staticmethod
    def DPO(beta: float = 0.1) -> LossSpec:
        """Direct Preference Optimization. Higher ``beta`` stays closer to the starting model."""
        if beta <= 0:
            raise ValueError(f"DPO beta must be positive, got {beta}.")
        return LossSpec(kind="dpo", beta=beta)

    @staticmethod
    def InfoNCE(temp: float = 0.05) -> LossSpec:
        """Contrastive InfoNCE for embeddings. Lower ``temp`` sharpens rankings. The minimum is ``1e-6``."""
        return LossSpec(kind="infonce", temp=_infonce_temp(temp))

    @staticmethod
    def TopKKLDistill(top_k: int = 32) -> LossSpec:
        """KL to the teacher's top-k next-token distribution (distillation, cartridges)."""
        if top_k < 1:
            raise ValueError(f"top_k must be positive, got {top_k}.")
        return LossSpec(kind="top_k_kl_distill", top_k=top_k)

    @staticmethod
    def GRPO(clip_low: float = 0.2, clip_high: float = 0.28, mask_ratio: tuple[float, float] | None = None) -> LossSpec:
        """Group-relative policy optimization (GRPORecipe, Wave 2)."""
        return LossSpec(kind="grpo", clip_low=clip_low, clip_high=clip_high, mask_ratio=mask_ratio)

    @staticmethod
    def CISPO(clip_low: float = 0.2, clip_high: float = 0.2, *, scale: float | None = None) -> LossSpec:
        """Trainers only (RL): clipped importance-sampling policy optimization
        ``scale * sum(w * -(stop_grad(clip(ratio, 1 - clip_low, 1 + clip_high)) * A * logprob))``.
        Prefer :meth:`PPO` for async/stale rollouts."""
        for name, value in (("clip_low", clip_low), ("clip_high", clip_high)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"CISPO {name} must be in [0, 1], got {value!r}.")
        return LossSpec(kind="cispo", clip_low=float(clip_low), clip_high=float(clip_high), scale=_scale(scale))

    @staticmethod
    def DRO(beta: float = 0.05, *, scale: float | None = None) -> LossSpec:
        """Trainers only (RL): direct reward optimization
        ``scale * sum(w * (-ratio * A + 0.5 * beta * (logprob - sampling_logprob)^2))``,
        strictly masked by ``w``."""
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not 0 < beta <= 10:
            raise ValueError(f"DRO beta must be in (0, 10], got {beta!r}.")
        return LossSpec(kind="dro", beta=float(beta), scale=_scale(scale))

    @staticmethod
    def StableReinforce(
        clip_low: float = 0.2,
        clip_high: float = 0.28,
        kl_coef: float = 0.0,
        *,
        scale: float | None = None,
    ) -> LossSpec:
        """Trainers only (RL): asymmetric clipped REINFORCE with optional bounded Schulman k3 KL penalty.

        ``clip_low`` / ``clip_high`` default to ``0.2`` / ``0.28`` (Clip-Higher) and ``kl_coef``
        defaults to ``0.0`` (range ``[0, 10]``). ``kl_coef`` penalizes KL divergence to
        ``sampling_logprobs`` (the behavior policy that generated the batch, clamped to keep
        off-policy outliers bounded); it is distinct from :class:`grad.KL` (e.g.
        ``grad.KL(trainer, coef=..., weights="base")``), which shapes advantages against a
        reference model's log-probs.
        """
        for name, value in (("clip_low", clip_low), ("clip_high", clip_high)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"StableReinforce {name} must be in [0, 1], got {value!r}.")
        if isinstance(kl_coef, bool) or not isinstance(kl_coef, (int, float)) or not math.isfinite(kl_coef) or not 0 <= kl_coef <= 10:
            raise ValueError(f"StableReinforce kl_coef must be in [0, 10], got {kl_coef!r}.")
        return LossSpec(
            kind="stable_reinforce",
            clip_low=float(clip_low),
            clip_high=float(clip_high),
            kl_coef=float(kl_coef),
            scale=_scale(scale),
        )

    @staticmethod
    def SimPO(beta: float = 2.0, gamma: float = 0.5, *, scale: float | None = None) -> LossSpec:
        """Trainers only: Simple Preference Optimization over paired ``[chosen_0, rejected_0, ...]``
        datums using length-normalized average log-probs ``-log_sigmoid(beta * (avg_lp_c - avg_lp_r) - gamma)``."""
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not 0 < beta <= 100:
            raise ValueError(f"SimPO beta must be in (0, 100], got {beta!r}.")
        if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or not 0 <= gamma <= 100:
            raise ValueError(f"SimPO gamma must be in [0, 100], got {gamma!r}.")
        return LossSpec(kind="simpo", beta=float(beta), gamma=float(gamma), scale=_scale(scale))

    @staticmethod
    def ORPO(beta: float = 0.1, *, scale: float | None = None) -> LossSpec:
        """Trainers only: Odds-Ratio Preference Optimization over paired ``[chosen_0, rejected_0, ...]``
        datums combining length-normalized SFT NLL on chosen with ``beta * -log_sigmoid(log_odds_c - log_odds_r)``."""
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not 0 < beta <= 100:
            raise ValueError(f"ORPO beta must be in (0, 100], got {beta!r}.")
        return LossSpec(kind="orpo", beta=float(beta), scale=_scale(scale))

    @staticmethod
    def KTO(
        beta: float = 0.1,
        desirable_weight: float = 1.0,
        undesirable_weight: float = 1.0,
        *,
        scale: float | None = None,
    ) -> LossSpec:
        """Trainers only: Kahneman-Tversky Optimization on unpaired single datums carrying
        ``weights``, ``ref_logprobs``, and binary desirability in ``advantages`` (``+1`` / ``-1``)."""
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not 0 < beta <= 10:
            raise ValueError(f"KTO beta must be in (0, 10], got {beta!r}.")
        for name, value in (("desirable_weight", desirable_weight), ("undesirable_weight", undesirable_weight)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 100:
                raise ValueError(f"KTO {name} must be in (0, 100], got {value!r}.")
        return LossSpec(
            kind="kto",
            beta=float(beta),
            desirable_weight=float(desirable_weight),
            undesirable_weight=float(undesirable_weight),
            scale=_scale(scale),
        )

    @staticmethod
    def NPO(beta: float = 0.1, *, scale: float | None = None) -> LossSpec:
        """Trainers only: Negative Preference Optimization for unlearning on forget datums carrying
        ``weights`` and ``ref_logprobs``: ``-(2 / beta) * log_sigmoid(-beta * sum(w * (lp - ref_lp)))``."""
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not 0 < beta <= 10:
            raise ValueError(f"NPO beta must be in (0, 10], got {beta!r}.")
        return LossSpec(kind="npo", beta=float(beta), scale=_scale(scale))

    @staticmethod
    def KLAnchor(
        beta: float = 0.1,
        mode: Literal["k3", "mse"] = "k3",
        *,
        scale: float | None = None,
    ) -> LossSpec:
        """Trainers only: KL-anchored SFT/retain loss ``cross_entropy + beta * kl(lp, ref_lp)`` on
        datums carrying ``weights`` and ``ref_logprobs`` (``mode="k3"`` or ``mode="mse"``)."""
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or not 0 <= beta <= 100:
            raise ValueError(f"KLAnchor beta must be in [0, 100], got {beta!r}.")
        if mode not in ("k3", "mse"):
            raise ValueError(f"KLAnchor mode must be 'k3' or 'mse', got {mode!r}.")
        return LossSpec(kind="kl_anchor", beta=float(beta), mode=mode, scale=_scale(scale))

    @staticmethod
    def BCEWithLogits(head: str | None = None) -> LossSpec:
        """Binary cross-entropy on a head's logits (decision models' ``noul`` questions)."""
        return LossSpec(kind="bce_with_logits", head=head)

    @staticmethod
    def OrdinalBCE() -> LossSpec:
        """Ordinal BCE (decision models' ``score`` questions)."""
        return LossSpec(kind="ordinal_bce")

    class CustomLoss:
        """A loss you write in PyTorch, for ``trainer.forward_backward(data, loss=MyLoss())``
        (needs ``pip install 'grad-sdk[torch]'``).

        Implement ``compute(data, out)`` and return a scalar torch tensor. ``data`` is the list
        you passed; ``out.logprobs[i]`` is datum ``i``'s per-token log-probs (a float32 tensor of
        length T with ``requires_grad``; ``[0]`` is 0), ``out.weights[i]`` (or ``out.mask(i)``)
        its weights and ``out.tokens[i]`` its token ids. Set ``include_ref_logprobs = True`` (or
        pass ``include_ref_logprobs=True``) to also populate ``out.ref_logprobs`` from
        ``trainer.forward(rendered, weights="initial")`` as detached float32 tensors. The SDK
        renders chats, runs a ``forward`` on the current weights, calls ``compute`` locally with
        autograd and sends ``forward_backward`` with a linear loss whose coefficients are
        d(loss)/d(logprob): exactly your loss's gradient. Only losses of the datum tokens'
        log-probs (not entropy or other vocabulary-wide outputs). Recipes don't take custom losses.
        """

        outputs: tuple[str, ...] = ("logprobs",)
        include_ref_logprobs: bool = False
        kind = "custom"

        def __init__(self, *, include_ref_logprobs: bool | None = None) -> None:
            if include_ref_logprobs is not None:
                self.include_ref_logprobs = bool(include_ref_logprobs)

        def compute(self, data: Any, out: Any) -> Any:
            """Return the scalar loss tensor for ``data`` given its log-probs in ``out``."""
            raise NotImplementedError(f"{type(self).__name__}.compute(data, out) must return a scalar torch tensor.")


# --------------------------------------------------------------------------------- optim


@dataclass(frozen=True)
class AdamWSpec(_Spec):
    """AdamW settings (``betas=(0.9, 0.95)``, ``weight_decay=0.0``, ``grad_clip=1.0`` by default)."""

    lr: float | str = "auto"
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eps: float = 1e-8
    objective: Literal["sft", "rl", "dpo", "distill"] | None = None

    @property
    def is_default(self) -> bool:
        """True when everything but ``lr`` is at the platform default."""
        return (
            self.betas == (0.9, 0.95)
            and self.weight_decay == 0.0
            and self.grad_clip == 1.0
            and self.eps == 1e-8
            and self.objective is None
        )


_OPTIM_OBJECTIVES = frozenset({"sft", "rl", "dpo", "distill"})


class optim:
    """Optimizers."""

    @staticmethod
    def AdamW(
        lr: float | Literal["auto"] = "auto",
        *,
        objective: Literal["sft", "rl", "dpo", "distill"] | None = None,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.0,
        grad_clip: float = 1.0,
        eps: float = 1e-8,
        param_groups: Any = None,
        weight_anchor: Any = None,
    ) -> AdamWSpec:
        """AdamW with ``betas=(0.9, 0.95)``, ``weight_decay=0.0``, ``grad_clip=1.0`` and ``eps=1e-8`` by default.

        ``grad_clip`` clips the global gradient norm. On trainers, ``lr="auto"`` resolves from
        the base model's calibrated learning rate for ``objective``, failing with ``422 uncalibrated_model``
        if uncalibrated. Omit the objective for encoders to use the embedding rate. Language models
        default to ``"sft"`` and also accept ``"rl"``, ``"dpo"`` or ``"distill"``.
        """
        if param_groups is not None or weight_anchor is not None:
            raise NotAvailableInV0Error(
                "optim.AdamW(param_groups=/weight_anchor=)",
                "per-parameter groups and weight anchors belong to the interactive Trainer API (Wave 2).",
            )
        if lr != "auto" and (isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0):
            raise ValueError(f'lr must be "auto" or a positive number, got {lr!r}.')
        if objective is not None and objective not in _OPTIM_OBJECTIVES:
            raise ValueError(f'objective must be one of "sft", "rl", "dpo", "distill", got {objective!r}.')
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps!r}.")
        b1, b2 = betas
        return AdamWSpec(
            kind="adamw",
            lr=lr,
            betas=(b1, b2),
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            eps=eps,
            objective=objective,
        )

    @staticmethod
    def ParamGroup(target: Any = None, lr: float | None = None) -> Any:
        """Not available in v0 (interactive Trainer API)."""
        raise NotAvailableInV0Error("optim.ParamGroup", "it belongs to the interactive Trainer API (Wave 2).")

    @staticmethod
    def WeightAnchor(artifact: Any = None, strength: float | None = None) -> Any:
        """Not available in v0 (interactive Trainer API)."""
        raise NotAvailableInV0Error("optim.WeightAnchor", "it belongs to the interactive Trainer API (Wave 2).")


# -------------------------------------------------------------------------------- splits


@dataclass(frozen=True)
class SplitSpec(_Spec):
    """How records are split into train and held-out eval sets."""

    eval_fraction: float | None = None
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Wire form (``strategy`` plus the fields that are set)."""
        out: dict[str, Any] = {"strategy": self.kind}
        if self.eval_fraction is not None:
            out["eval_fraction"] = self.eval_fraction
        if self.seed is not None:
            out["seed"] = self.seed
        return out


def _split(kind: str, eval_fraction: float | None, seed: int | None) -> SplitSpec:
    if eval_fraction is not None and not 0.0 <= eval_fraction <= 0.5:
        raise ValueError(f"eval_fraction must be between 0 and 0.5, got {eval_fraction}.")
    return SplitSpec(kind=kind, eval_fraction=eval_fraction, seed=seed)


class splits:
    """Train/eval splits that never leak a session (or preference group) across sides.

    The default is ``BySession(0.10)``, or ``0.15`` for routers and decision models.
    """

    @staticmethod
    def BySession(eval_fraction: float | None = None, *, seed: int | None = None) -> SplitSpec:
        """Hold out whole sessions (records sharing ``session_id``)."""
        return _split("by_session", eval_fraction, seed)

    @staticmethod
    def ByGroup(eval_fraction: float | None = None, *, seed: int | None = None) -> SplitSpec:
        """Hold out whole groups (records sharing ``group_id``, e.g. preference pairs)."""
        return _split("by_group", eval_fraction, seed)

    @staticmethod
    def Random(eval_fraction: float | None = None, *, seed: int | None = None) -> SplitSpec:
        """Hold out random records."""
        return _split("random", eval_fraction, seed)


# ------------------------------------------------------------------ pooling / advantages


@dataclass(frozen=True)
class PoolingSpec(_Spec):
    """How an embedding model pools token vectors."""


class pooling:
    """Embedding pooling: the v0 server trains with ``Mean()`` (default) or ``CLS()``."""

    @staticmethod
    def Mean() -> PoolingSpec:
        """Average token vectors (the default)."""
        return PoolingSpec(kind="mean")

    @staticmethod
    def CLS() -> PoolingSpec:
        """Use the first ([CLS]) token vector."""
        return PoolingSpec(kind="cls")

    @staticmethod
    def LastToken() -> PoolingSpec:
        """Use the last token vector."""
        return PoolingSpec(kind="last_token")


@dataclass(frozen=True)
class AdvantageSpec(_Spec):
    """How a group's rewards become advantages: call it on the rewards (``grad.with_advantages``
    does), or pass it to ``GRPORecipe``."""

    min_std: float | None = None

    def __call__(self, rewards: list[float]) -> list[float]:
        """The advantages of one group's rewards (population statistics)."""
        n = len(rewards)
        if n == 0:
            return []
        if any(isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) for r in rewards):
            raise ValueError(f"rewards must be finite numbers, got {rewards!r}.")
        mean = sum(rewards) / n
        if self.kind == "group_mean":
            return [r - mean for r in rewards]
        if self.kind == "rloo":
            if n < 2:
                raise ValueError("RLOO needs at least 2 rollouts in a group.")
            return [(r - mean) * n / (n - 1) for r in rewards]
        if self.kind == "group_std":
            std = (sum((r - mean) ** 2 for r in rewards) / n) ** 0.5
            return [(r - mean) / max(std, 1e-6 if self.min_std is None else self.min_std) for r in rewards]
        raise ValueError(f"Unknown advantage estimator {self.kind!r}.")


_FORWARD_WEIGHTS_RE = re.compile(r"^(current|base|initial|snapshot:[1-9][0-9]{0,9})$")


@dataclass(frozen=True)
class KL:
    """KL-to-reference advantage shaping for :func:`grad.with_advantages`.

    Scores the batch once on ``trainer`` under ``weights`` (``"base"``, ``"initial"``,
    ``"snapshot:<seq>"`` or a :class:`grad.Snapshot`) at the batch's sampling temperature,
    then adds ``coef * (avg_diff - diff_t)`` (where ``diff_t = sampling_logprob_t - ref_logprob_t``
    and ``avg_diff`` is the weighted mean across action tokens in the batch) to every action
    token's advantage. With ``discount > 0``, applies the reverse discounted sum over action
    positions within each datum.
    """

    trainer: Trainer
    coef: float
    weights: str | Snapshot = "base"
    discount: float = 0.0

    def __post_init__(self) -> None:
        if not callable(getattr(self.trainer, "forward", None)):
            raise TypeError(f"KL trainer must be a Trainer with a forward() method, got {type(self.trainer).__name__}.")
        if isinstance(self.coef, bool) or not isinstance(self.coef, (int, float)) or not math.isfinite(self.coef) or self.coef < 0.0:
            raise ValueError(f"KL coef must be a finite non-negative number, got {self.coef!r}.")
        object.__setattr__(self, "coef", float(self.coef))
        if (
            isinstance(self.discount, bool)
            or not isinstance(self.discount, (int, float))
            or not math.isfinite(self.discount)
            or not 0.0 <= self.discount < 1.0
        ):
            raise ValueError(f"KL discount must be a finite number in [0, 1), got {self.discount!r}.")
        object.__setattr__(self, "discount", float(self.discount))
        weights: Any = self.weights
        if not isinstance(weights, str):
            from .trainers import Snapshot

            if isinstance(weights, Snapshot):
                same_trainer = weights.trainer is self.trainer or (
                    getattr(weights.trainer, "id", None) is not None
                    and getattr(weights.trainer, "id", None) == getattr(self.trainer, "id", None)
                )
                if not same_trainer:
                    raise ValueError(
                        f"KL weights snapshot belongs to trainer {getattr(weights.trainer, 'id', weights.trainer)!r}, "
                        f"not {getattr(self.trainer, 'id', self.trainer)!r}."
                    )
                weights = f"snapshot:{weights.seq}"
            else:
                raise TypeError(
                    f"KL weights must be a string ('base', 'initial', 'snapshot:<seq>') or Snapshot, got {type(weights).__name__}."
                )
        if not _FORWARD_WEIGHTS_RE.match(weights):
            raise ValueError(f"KL weights must be 'base', 'initial', 'current', or 'snapshot:<seq>', got {weights!r}.")
        object.__setattr__(self, "weights", weights)


_KL = KL


class advantages:
    """Advantage estimators: ``grad.with_advantages(groups, advantages.GroupStd())``.

    Each maps one group's rewards ``r`` to advantages:

    * ``GroupStd(min_std=1e-6)``: ``(r - mean) / max(std, min_std)`` (GRPO). A larger
      ``min_std`` (say 0.1) stops near-equal continuous rewards from becoming unit advantages.
    * ``GroupMean()``: ``r - mean`` (Dr. GRPO; the safer choice for continuous rewards).
    * ``RLOO()``: ``r_i - mean of the others`` (needs 2 or more rollouts a group).
    * ``KL(trainer, coef, weights="base", discount=0.0)``: KL-to-reference advantage shaping.
    """

    KL = _KL

    @staticmethod
    def GroupStd(min_std: float = 1e-6) -> AdvantageSpec:
        """Normalise by the group mean and standard deviation (the default)."""
        if isinstance(min_std, bool) or not isinstance(min_std, (int, float)) or not math.isfinite(min_std) or not min_std > 0:
            raise ValueError(f"min_std must be a finite positive number, got {min_std!r}.")
        return AdvantageSpec(kind="group_std", min_std=float(min_std))

    @staticmethod
    def GroupMean() -> AdvantageSpec:
        """Subtract the group mean."""
        return AdvantageSpec(kind="group_mean")

    @staticmethod
    def RLOO() -> AdvantageSpec:
        """Leave-one-out baseline."""
        return AdvantageSpec(kind="rloo")


@dataclass(frozen=True)
class LoggerSpec:
    """An experiment tracker for recipe ``loggers=`` (the trainer streams the run's metrics to it)."""

    kind: str
    options: dict[str, Any] = field(default_factory=dict)

    def to_wire(self) -> dict[str, Any]:
        return {"kind": self.kind, **{k: v for k, v in self.options.items() if v is not None}}


def _integration_name(integration: Any) -> str | None:
    """An integration given by name or as an :class:`grad.Integration`."""
    if integration is None:
        return None
    name = getattr(integration, "name", integration)
    if not isinstance(name, str) or not name:
        raise TypeError("integration= takes an integration name (or a grad.Integration).")
    return name


class loggers:
    """Experiment trackers. The host and key come from an integration (default: the workspace's
    only one of that provider); a tracker that fails is reported in the worker log and dropped,
    and never fails the run."""

    @staticmethod
    def WandB(
        project: str,
        *,
        integration: Any = None,
        entity: str | None = None,
        run_name: str | None = None,
    ) -> LoggerSpec:
        """Weights & Biases, through a ``wandb`` integration (its API key and host)."""
        return LoggerSpec(
            kind="wandb",
            options={"project": project, "integration": _integration_name(integration), "entity": entity, "run_name": run_name},
        )

    @staticmethod
    def MLflow(
        *,
        experiment: str | None = None,
        integration: Any = None,
        run_name: str | None = None,
    ) -> LoggerSpec:
        """MLflow, through an ``mlflow`` integration (its tracking URI and optional token)."""
        return LoggerSpec(
            kind="mlflow",
            options={"experiment": experiment, "integration": _integration_name(integration), "run_name": run_name},
        )


class Unavailable:
    """A documented namespace that v0 does not ship; any use raises :class:`NotAvailableInV0Error`."""

    def __init__(self, name: str, reason: str, alternative: str | None = None) -> None:
        self._name = name
        self._reason = reason
        self._alternative = alternative

    def __getattr__(self, attr: str) -> Any:
        if attr.startswith("__"):
            raise AttributeError(attr)
        raise NotAvailableInV0Error(f"{self._name}.{attr}", self._reason, alternative=self._alternative)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise NotAvailableInV0Error(self._name, self._reason, alternative=self._alternative)

    def __repr__(self) -> str:
        return f"<{self._name}: not available in grad v0>"


mergers = Unavailable("mergers", "artifact merging is deferred past v0.")
heads = Unavailable("heads", "custom heads belong to the interactive Trainer API (Wave 2).")
