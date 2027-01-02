"""Future-KL Influenced Policy Optimization (arXiv:2603.19835, equations 3–8)."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from itertools import pairwise
from typing import Any

from .errors import RecipeConfigError, RecipeDataError

# Shared with the trainer's policy losses. Keep exp(log ratio) finite in fp32
# and cap outliers in the bounded Schulman estimator.
MAX_LOG_RATIO = 20.0
MAX_K3 = 10.0


def _number(name: str, value: Any, *, positive: bool = False, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not abs(value) <= sys.float_info.max:
        raise RecipeConfigError(f"FIPO {name} must be a finite number.")
    if value < 0 or (positive and value == 0):
        raise RecipeConfigError(f"FIPO {name} must be {'positive' if positive else 'non-negative'}.")
    if maximum is not None and value > maximum:
        raise RecipeConfigError(f"FIPO {name} must be at most {maximum}.")
    return float(value)


@dataclass(frozen=True)
class FIPOConfig:
    """Influence bounds apply to the multiplier itself, independently of PPO's ratio clips."""

    decay_rate: float = 32.0
    gamma: float | None = None
    future_kl_coef: float = 1.0
    kl_estimator: str = "k1"
    clip_low: float | None = 1.0
    clip_high: float | None = 1.2
    safety_threshold: float | None = 2.0
    safety_min_weight: float = 0.8
    dual_clip: float | None = 3.0
    dual_clip_participation_mask: bool = True
    max_future_kl: float = 20.0
    chunk_size: int = 128

    def __post_init__(self) -> None:
        def check(name: str, *, positive: bool = False, maximum: float | None = None, optional: bool = False) -> None:
            raw = getattr(self, name)
            if raw is None and optional:
                return
            object.__setattr__(self, name, _number(name, raw, positive=positive, maximum=maximum))

        check("decay_rate", positive=True)
        check("gamma", maximum=1.0, optional=True)
        check("future_kl_coef")
        check("clip_low", optional=True)
        check("clip_high", positive=True, optional=True)
        check("safety_threshold", positive=True, optional=True)
        check("safety_min_weight", maximum=1.0)
        check("dual_clip", optional=True)
        check("max_future_kl", positive=True)
        if self.clip_low is not None and self.clip_high is not None and self.clip_low > self.clip_high:
            raise RecipeConfigError("FIPO clip_low must not exceed clip_high.")
        if self.dual_clip is not None and self.dual_clip <= 1:
            raise RecipeConfigError("FIPO dual_clip must exceed 1.")
        if self.kl_estimator not in ("k1", "k2", "k3"):
            raise RecipeConfigError("FIPO kl_estimator must be 'k1', 'k2' or 'k3'.")
        if not isinstance(self.dual_clip_participation_mask, bool):
            raise RecipeConfigError("FIPO dual_clip_participation_mask must be a boolean.")
        if isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, int) or self.chunk_size < 1:
            raise RecipeConfigError("FIPO chunk_size must be a positive integer.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FIPOConfig:
        if not isinstance(data, Mapping):
            raise RecipeConfigError("FIPO settings must be a mapping.")
        unknown = set(data) - {field.name for field in fields(cls)}
        if unknown:
            raise RecipeConfigError(f"Unknown FIPO settings: {', '.join(sorted(map(str, unknown)))}.")
        return cls(**data)


def _promote(x: Any) -> Any:
    import torch

    return x if x.dtype == torch.float64 else x.float()


def compute_token_kl(logprobs: Any, sampling_logprobs: Any, estimator: str = "k1") -> Any:
    """Signed train-minus-sampler log ratio, or bounded k2 and Schulman k3 estimates."""
    lr = _promote(logprobs) - _promote(sampling_logprobs)
    if estimator == "k1":
        return lr
    lr = lr.clamp(-MAX_LOG_RATIO, MAX_LOG_RATIO)
    if estimator == "k2":
        return 0.5 * lr.square()
    if estimator == "k3":
        return ((-lr).exp() + lr - 1.0).clamp(0.0, MAX_K3)
    raise RecipeConfigError(f"Unknown FIPO kl_estimator {estimator!r}.")


def _scan(x: Any, config: FIPOConfig, pos: Any = None, ids: Any = None) -> Any:
    """Reverse scan of rows or one packed row. The last column discounts the next block's first sum."""
    import torch

    gamma = config.gamma
    if x.numel() == 0 or gamma == 0.0:
        return x
    if gamma == 1.0 and ids is None:
        return x.flip(1).cumsum(1).flip(1)

    length = x.shape[1]
    width = min(length, config.chunk_size)

    def kernel(p: Any) -> Any:
        distance = (p[None, :] - p[:, None]).clamp_min(0).to(x.dtype)
        if gamma is None:
            discount = torch.exp2(-distance / max(config.decay_rate, torch.finfo(x.dtype).tiny))
        else:
            discount = torch.exp(distance * math.log(gamma))
        return discount.triu()

    if pos is not None and x.device.type == "cpu" and (pos.diff() == 1).all():
        pos = None
    toeplitz = kernel(torch.arange(width + 1, device=x.device)) if pos is None else None
    blocks = []
    for start in reversed(range(0, length, width)):
        end = min(start + width, length)
        n = end - start
        block = slice(start, end + 1)
        k = toeplitz[:n, :n + 1] if pos is None else kernel(pos[block])[:n]
        if ids is not None:
            s = ids[block]
            k = k[:, :s.numel()].masked_fill(s[:n, None] != s[None, :], 0)
        sums = x[:, start:end] @ k[:, :n].T
        if blocks:
            sums = sums + blocks[-1][:, :1] * k[:, n]
        blocks.append(sums)
    return torch.cat(blocks[::-1], dim=1)


def compute_discounted_future_kl(
    log_ratio: Any, response_mask: Any = None, *, decay_rate: float = 32.0, gamma: float | None = None,
    participation_mask: Any = None, chunk_size: int = 128,
) -> Any:
    """Discounted inclusive suffixes of [batch, length]. Masked slots still consume distance."""
    import torch

    if log_ratio.ndim != 2:
        raise RecipeDataError("Expected 2D log_ratio [batch, length].")
    config = FIPOConfig(decay_rate=decay_rate, gamma=gamma, chunk_size=chunk_size)
    with torch.autocast(device_type=log_ratio.device.type, enabled=False):
        x = _promote(log_ratio)
        if response_mask is not None:
            x = x.masked_fill(~(response_mask > 0), 0)
        if participation_mask is not None:
            x = x.masked_fill(~participation_mask.bool(), 0)
        sums = _scan(x, config)
        return sums if response_mask is None else sums.masked_fill(~(response_mask > 0), 0)


def compute_discounted_future_kl_segmented(
    values: Any, segment: Any = None, *, positions: Any = None, participation_mask: Any = None,
    decay_rate: float = 32.0, gamma: float | None = None, chunk_size: int = 128,
) -> Any:
    """Group interleaved datums stably, preserving original (possibly gapped) token distances."""
    import torch

    if values.ndim != 1 or any(t is not None and t.shape != values.shape for t in (segment, positions, participation_mask)):
        raise RecipeDataError("Expected matching 1D packed values, segment, positions and participation_mask.")
    config = FIPOConfig(decay_rate=decay_rate, gamma=gamma, chunk_size=chunk_size)
    with torch.autocast(device_type=values.device.type, enabled=False):
        x = _promote(values)
        if participation_mask is not None:
            x = x.masked_fill(~participation_mask.bool(), 0)
        if segment is not None:
            order = segment.argsort(stable=True)
            segment, x = segment[order], x[order]
            if positions is not None:
                positions = positions[order]

        if positions is not None:
            increasing = positions[1:] > positions[:-1]
            if segment is not None:
                increasing = increasing | (segment[1:] != segment[:-1])
            valid = torch.isfinite(positions).all() & increasing.all()
            message = "FIPO positions must be strictly increasing within each segment."
            # A device-side assertion would invalidate the worker's CUDA context.
            if not bool(valid.item()):
                raise RecipeDataError(message)

        if segment is None:
            return _scan(x[None], config, positions)[0]

        # CPU boundaries allow independent matmuls and exact cumsums. Keep accelerator
        # shapes static instead: mask the block and its carry without reading IDs on host.
        if x.device.type == "cpu" and x.numel() and (positions is not None or gamma == 1.0):
            cuts = (segment[1:] != segment[:-1]).nonzero().flatten() + 1
            bounds = [0, *cuts.tolist(), x.numel()]
            parts = []
            for a, b in pairwise(bounds):
                p = None if positions is None else positions[a:b]
                parts.append(_scan(x[None, a:b], config, p)[0])
            sums = torch.cat(parts)
        else:
            sums = _scan(x[None], config, positions, segment)[0]
        return torch.empty_like(x).scatter_(0, order, sums)


def compute_fipo_influence(
    logprobs: Any, sampling_logprobs: Any, advantages: Any, config: FIPOConfig, *,
    weights: Any = None, segment: Any = None, positions: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Detached influence and device-local diagnostics for dense or packed log-probs."""
    import torch

    if logprobs.ndim not in (1, 2):
        raise RecipeDataError("FIPO expects 1D packed or 2D dense logprobs.")
    for name, tensor in (("sampling_logprobs", sampling_logprobs), ("advantages", advantages)):
        if tensor.shape != logprobs.shape:
            raise RecipeDataError(f"FIPO {name} must match the shape of logprobs.")
    if weights is not None and weights.shape != logprobs.shape:
        raise RecipeDataError("FIPO weights must match the shape of logprobs.")
    if logprobs.ndim == 2 and (segment is not None or positions is not None):
        raise RecipeDataError("FIPO segment and positions are only valid for 1D packed logprobs.")

    with torch.no_grad(), torch.autocast(device_type=logprobs.device.type, enabled=False):
        lp = _promote(logprobs)
        slp = sampling_logprobs.to(lp.dtype)
        ratio = (lp - slp).clamp(-MAX_LOG_RATIO, MAX_LOG_RATIO).exp()
        active = torch.ones_like(lp, dtype=torch.bool) if weights is None else weights > 0
        participating = active
        if config.dual_clip_participation_mask and config.dual_clip is not None:
            participating = active & (ratio <= config.dual_clip)
        signal = compute_token_kl(lp, slp, config.kl_estimator)
        options = {
            "decay_rate": config.decay_rate, "gamma": config.gamma,
            "chunk_size": config.chunk_size, "participation_mask": participating,
        }
        if lp.ndim == 1:
            future = compute_discounted_future_kl_segmented(signal, segment, positions=positions, **options)
            future = future.masked_fill(~active, 0)
        else:
            future = compute_discounted_future_kl(signal, active, **options)

        compute_max = torch.finfo(lp.dtype).max
        target_max = min(compute_max, torch.finfo(logprobs.dtype).max)
        upper = min(config.max_future_kl, 0.5 * math.log(target_max))
        scaled = future * min(config.future_kl_coef, compute_max)
        raw = scaled.clamp(-min(config.max_future_kl, compute_max), upper).exp()
        weight = raw
        if config.future_kl_coef and (config.clip_low is not None or config.clip_high is not None):
            low = min(config.clip_low or 0.0, target_max)
            high = min(config.clip_high or target_max, target_max)
            weight = raw.clamp(low, high)
        clipped = active & (weight != raw)
        safety = torch.zeros_like(active)
        if config.safety_threshold is not None:
            safety = active & (advantages < 0) & (ratio > config.safety_threshold)
            weight = torch.where(safety, weight.clamp(config.safety_min_weight, 1.0), weight)
        weight = weight.masked_fill(~active, 1.0)
        return weight.to(logprobs.dtype), {
            "future_kl": future, "influence_weight": weight, "clipped": clipped,
            "safety_triggered": safety, "participating": participating, "active": active,
        }
