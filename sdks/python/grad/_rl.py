"""RL on a trainer, client side: rollout groups -> advantages -> datums.

    groups = env.rollout_groups(trainer, batch, group_size=8)
    data = grad.with_advantages(groups, advantages.GroupStd())
    trainer.forward_backward(data, loss=losses.PPO())   # data.temperature is the sampling one
    trainer.optim_step(optim.AdamW(lr=4e-5))
"""

from __future__ import annotations

import builtins
import math
from collections.abc import Iterable, Sequence
from typing import Any

from ._rollouts import rollout_metrics
from .records import Trajectory
from .specs import KL, advantages
from .trainers import Datum, _values

__all__ = ["Batch", "KL", "mean_reward", "recompute_logprobs", "with_advantages"]


class Batch(builtins.list[Datum]):
    """The datums of rollout groups, ready for ``forward_backward``. ``temperature`` is the
    sampling temperature (``forward_backward`` uses it), ``sources[i]`` is datum ``i``'s
    ``(trainer_id, snapshot_seq)`` and ``metrics`` the rollouts' rates (``rollout_metrics``)
    plus ``groups``, ``groups_used``, ``groups_skipped``, ``datums`` and (when ``kl=`` is used)
    ``kl_policy_ref`` and ``kl_policy_ref_v2``."""

    def __init__(self, datums: Iterable[Datum] = (), *, temperature: float = 1.0, sources: Sequence[tuple[str | None, int | None]] = (), metrics: dict[str, float] | None = None) -> None:
        super().__init__(datums)
        self.temperature = temperature
        self.sources = list(sources)
        self.metrics = dict(metrics or {})


def _skip_threshold(skip_zero_var: float | bool | None) -> float | None:
    if skip_zero_var is True:
        return 1e-6
    if skip_zero_var is False or skip_zero_var is None:
        return None
    if not isinstance(skip_zero_var, (int, float)) or not math.isfinite(skip_zero_var) or skip_zero_var < 0:
        raise ValueError(f"skip_zero_var must be a non-negative finite number, bool, or None, got {skip_zero_var!r}.")
    return float(skip_zero_var)


def _apply_kl(datums: list[Datum], temperature: float, kl: KL) -> tuple[list[Datum], dict[str, float]]:
    weights_list = [_values(d.weights) for d in datums]
    if not any(t > 0 and float(w) != 0.0 for ws in weights_list for t, w in enumerate(ws)):
        return datums, {"kl_policy_ref": 0.0, "kl_policy_ref_v2": 0.0}

    out = kl.trainer.forward(list(datums), weights=kl.weights, temperature=temperature).result()
    ref_lps = [_values(lp) for lp in out.logprobs]
    if len(ref_lps) != len(datums):
        raise ValueError(f"KL reference forward returned {len(ref_lps)} logprob rows for {len(datums)} datums.")

    slp_list = [_values(d.sampling_logprobs) for d in datums]
    adv_list = [_values(d.advantages) for d in datums]

    total_w = 0.0
    sum_w_diff = 0.0
    sum_w_diff_sq = 0.0
    for i, (ws, slps, rlps, advs) in enumerate(zip(weights_list, slp_list, ref_lps, adv_list)):
        n = len(ws)
        if len(rlps) != n or len(slps) != n or len(advs) != n:
            raise ValueError(
                f"KL reference logprobs length mismatch on datum {i}: "
                f"weights={n}, sampling_logprobs={len(slps)}, ref_logprobs={len(rlps)}, advantages={len(advs)}."
            )
        for t in range(1, n):
            w = float(ws[t])
            if w == 0.0:
                continue
            slp = float(slps[t])
            rlp = float(rlps[t])
            diff = slp - rlp
            if not (math.isfinite(w) and math.isfinite(slp) and math.isfinite(rlp) and math.isfinite(diff)):
                raise ValueError(f"Non-finite logprob or weight at datum {i} token {t} during KL advantage shaping.")
            total_w += w
            sum_w_diff += w * diff
            sum_w_diff_sq += w * diff * diff

    if not math.isfinite(total_w) or total_w == 0.0:
        return datums, {"kl_policy_ref": 0.0, "kl_policy_ref_v2": 0.0}

    avg_diff = sum_w_diff / total_w
    kl_v2 = 0.5 * (sum_w_diff_sq / total_w)

    shaped: list[Datum] = []
    for d, ws, slps, rlps, advs in zip(datums, weights_list, slp_list, ref_lps, adv_list):
        n = len(ws)
        new_adv = [0.0] * n
        running = 0.0
        for t in range(n - 1, 0, -1):
            if float(ws[t]) != 0.0:
                diff = float(slps[t]) - float(rlps[t])
                pen = kl.coef * (avg_diff - diff)
                running = pen + kl.discount * running if kl.discount > 0.0 else pen
                new_adv[t] = float(advs[t]) + running
        shaped.append(
            Datum(
                tokens=list(_values(d.tokens)),
                weights=list(ws),
                sampling_logprobs=list(slps),
                advantages=new_adv,
                media=list(d.media) if d.media else None,
            )
        )
    return shaped, {"kl_policy_ref": avg_diff, "kl_policy_ref_v2": kl_v2}


def with_advantages(
    groups: Sequence[Sequence[Trajectory]],
    estimator: Any = None,
    *,
    skip_zero_var: float | bool | None = 1e-6,
    kl: KL | None = None,
) -> Batch:
    """Turn rollout groups into a :class:`Batch`: each trajectory's advantage (``estimator`` of
    its group's rewards, default ``advantages.GroupStd()``) on every sampled token of each of its
    segments.

    * Failed rollouts (``error``, ``timeout``) are dropped: an infrastructure fault is not the
      policy's. A group left with fewer than 2 is skipped.
    * A group whose rewards' standard deviation is below ``skip_zero_var`` is skipped (it has no
      signal); ``None`` or ``False`` keeps it (its advantages are 0, which costs no compute but is
      billed), and ``True`` uses the default ``1e-6`` threshold.
    * It refuses rollouts sampled with ``top_p != 1`` (the logprobs are not the policy's),
      rollouts at different temperatures, and rollouts without tokens (``policies.OpenAI``).
    * Pass ``kl=grad.KL(trainer, coef=..., weights="base", discount=0.0)`` to shape per-token
      advantages with a zero-centered KL penalty to reference weights via a single ``forward``
      call on ``trainer`` at the batch temperature, recording ``kl_policy_ref`` and
      ``kl_policy_ref_v2`` in ``batch.metrics``.
    """
    if kl is not None and not isinstance(kl, KL):
        raise TypeError(f"kl must be a grad.KL instance or None, got {type(kl).__name__}.")
    estimator = advantages.GroupStd() if estimator is None else estimator
    threshold = _skip_threshold(skip_zero_var)
    temperatures = set()
    datums: list[Datum] = []
    sources: list[tuple[str | None, int | None]] = []
    used = skipped = 0
    for group in groups:
        kept = [t for t in group if not t.failed]
        for t in kept:
            if not t.segments:
                raise ValueError(
                    f"Rollout {t.rollout_id} has no tokens (policy {t.policy.get('label')}): train on rollouts of a trainer or a snapshot, "
                    "not of a message-level policy such as policies.OpenAI."
                )
            if float(t.sampling.get("top_p", 1.0)) != 1.0:
                raise ValueError(f"Rollout {t.rollout_id} was sampled with top_p={t.sampling.get('top_p')}: RL needs top_p=1 (the nucleus changes the distribution).")
            if t.sampling.get("top_k") is not None:
                raise ValueError(f"Rollout {t.rollout_id} was sampled with top_k={t.sampling.get('top_k')}: RL needs top_k unset (truncation changes the distribution).")
            temp = float(t.sampling.get("temperature", 1.0))
            if not math.isfinite(temp) or not 0.0 < temp <= 2.0:
                raise ValueError(
                    f"Rollout {t.rollout_id} was sampled with temperature={temp}: RL needs 0 < temperature <= 2 "
                    "(greedy decoding is deterministic and cannot be trained with importance sampling)."
                )
            temperatures.add(temp)
        rewards: list[float] = []
        for t in kept:
            r = float(0.0 if t.reward is None else t.reward)
            if not math.isfinite(r):
                raise ValueError(f"Rollout {t.rollout_id} has non-finite reward {t.reward!r}.")
            rewards.append(r)
        if len(kept) < 2 or (threshold is not None and _std(rewards) < threshold):
            skipped += 1
            continue
        advs = list(estimator(rewards))
        if len(advs) != len(kept):
            raise ValueError(f"Advantage estimator returned {len(advs)} values for a group of {len(kept)} rollouts.")
        for t, a in zip(kept, advs):
            if isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a):
                raise ValueError(f"Advantage estimator returned non-finite advantage {a!r} for rollout {t.rollout_id}.")
        used += 1
        for t, a in zip(kept, advs):
            for d in Datum.from_trajectory(t, float(a)):
                datums.append(d)
                sources.append((t.policy.get("trainer_id"), t.policy.get("snapshot_seq")))
    if len(temperatures) > 1:
        raise ValueError(f"The rollouts were sampled at different temperatures ({sorted(temperatures)}); train each temperature's batch separately.")
    temperature = temperatures.pop() if temperatures else 1.0
    metrics = rollout_metrics(groups)
    metrics.update({"groups": float(len(groups)), "groups_used": float(used), "groups_skipped": float(skipped), "datums": float(len(datums))})
    if kl is not None and kl.coef > 0.0 and datums:
        datums, kl_metrics = _apply_kl(datums, temperature, kl)
        metrics.update(kl_metrics)
    return Batch(datums, temperature=temperature, sources=sources, metrics=metrics)


def _std(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return float((sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5)


def mean_reward(groups: Sequence[Sequence[Trajectory]]) -> float:
    """The mean reward of the rollouts that did not fail."""
    rewards = [t.reward for g in groups for t in g if not t.failed and t.reward is not None]
    return sum(rewards) / len(rewards) if rewards else 0.0


def recompute_logprobs(trainer: Any, batch: Batch, weights: Any = "current") -> Batch:
    """A copy of ``batch`` whose ``sampling_logprobs`` are the trainer's own ``forward`` at the
    batch temperature (``weights``: ``"current"`` before the first update, or a live snapshot),
    so PPO's ratios start at exactly 1 with the trainer's kernel as the denominator. Tokens with
    weight 0 keep log-prob 0."""
    if not batch:
        return Batch([], temperature=batch.temperature, sources=batch.sources, metrics=batch.metrics)
    out = trainer.forward(list(batch), weights, temperature=batch.temperature).result()
    fresh = []
    for d, lp in zip(batch, out.logprobs):
        values = _values(lp)
        w = _values(d.weights)
        fresh.append(
            Datum(
                tokens=d.tokens,
                weights=d.weights,
                sampling_logprobs=[v if wi else 0.0 for v, wi in zip(values, w)],
                advantages=d.advantages,
                media=list(d.media) if d.media else None,
            )
        )
    return Batch(fresh, temperature=batch.temperature, sources=batch.sources, metrics=batch.metrics)
