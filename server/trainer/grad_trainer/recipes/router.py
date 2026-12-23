"""Model router: predict each candidate model's quality on a prompt, then route to the cheapest
candidate that is predicted to succeed.

Training data are recorded per-model scores in ``[0, 1]`` (booleans count as 1 / 0; another
scale, such as 1-5 ratings, is rescaled with ``score_range=(min, max)``), in either shape:

- one record per (prompt, model) response: ``metadata.model`` names the model and
  ``scores[rubric]`` (or the record's only score) is its quality; records for the same prompt
  are joined by ``group_id`` or, without one, by the exact prompt;
- one record per prompt with ``scores`` keyed by candidate model id.

Records without scores are an error: the trainer never invents labels. Replaying prompts
against other models or judging them needs the inference service, which the trainer
doesn't have.

The router is one fixed configuration: frozen ``Qwen/Qwen3.5-2B`` (text decoder only, at a
pinned commit) cut after layer ``ROUTER_LAYER``, read at the prompt's last token (the raw residual
stream after that layer, no final norm), and an MLP head giving a success logit per candidate:
``LayerNorm -> Linear(hidden_size, 256) -> GELU -> Dropout(0.15) -> Linear(256, C)``, trained with
masked BCE on the observed scores. Head kinds live in ``ROUTER_HEADS`` (``ROUTER_HEAD`` is the
one trained): each builds its module, fits it on the cached states and is recorded in
``router_config.json`` as ``head``, so another kind needs no new bundle format. A spec naming
another base model or adapter kind fails before anything loads (``test/*`` dev models stay
allowed for local trials, cut at half their depth). Only the first ``ROUTER_LAYER`` layers load
and run; on a GPU, the Gated DeltaNet layers use flash-linear-attention's kernels (``fla-core``),
and a run without them says so in its warnings. Head-only bundles serve on one shared, truncated
stock backbone.

Because the backbone is frozen, each prompt is encoded once (``prepare``, metered as training
tokens; prompts longer than ``max_seq_len``, default ``ROUTER_MAX_SEQ_LEN``, keep their last
tokens). Training is then one loop step, the head's fit on the cached states: AdamW with weight
decay for each learning rate of ``MLP_LR_GRID``, early-stopped on the selection fold's masked BCE,
keeping the best epoch's weights of the best rate. Nothing trains after that: later epochs and
the loop never replace the kept weights. The held-out split is divided into two folds by group:
the *selection* fold early-stops and picks the head's learning rate, fits a temperature per
candidate and picks the routing threshold (or lambda); the *report* fold, never used for any
choice, gives ``pareto_summary`` (quality drop with a 95% bootstrap CI, offload rate, cost
savings, ECE).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from ..backends import torch_common as tc
from ..backends.torch_common import chunk_by_tokens
from ..config import TrainSpec
from ..errors import RecipeConfigError, RecipeDataError
from ..artifact_formats import FORMAT_VERSIONS
from ..metrics import binary_nll, bootstrap_ci, expected_calibration_error, fit_temperature, sigmoid
from ..splits import two_folds
from ..telemetry import setup_step
from ..trainer import EvalResult
from ..telemetry import note_progress
from .base import RecipeRunner
from .classifier import PooledLMTask
from .data import prepare_router_records, prompt_key, prompt_messages, record_id

log = logging.getLogger(__name__)

NEVER = math.inf
#: The one configuration the router recipe trains (see the module docstring). Gradiated Cloud's
#: router runtime pins the same backbone, commit and layer.
ROUTER_BASE_MODEL = "qwen/qwen3.5-2b"
ROUTER_ADAPTER_KIND = "frozen_head"
#: The backbone commit Gradiated Cloud's router runtime serves the heads on (the same BF16 weights
#: the trainer reads; ``serving_revision`` in the bundle, as decision_bundle v3 records its own).
ROUTER_SERVING_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
#: Conversations whose rendering fingerprints the run's prompt format (``render_sha256``): a
#: server renders the same ones with the bundle's template and refuses a bundle whose hash
#: isn't its own. SHA-256 of their rendered texts (generation header included), each followed
#: by U+001E.
RENDER_PROBE: tuple[tuple[dict[str, str], ...], ...] = (
    ({"role": "user", "content": "Hello"},),
    ({"role": "system", "content": "You are terse."}, {"role": "user", "content": "Summarize: the naïve café cat sat. ✓"}),
    (
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "Write SQL for monthly revenue by plan."},
    ),
)
#: Decoder layers the backbone runs: the head reads the residual stream after this layer.
ROUTER_LAYER = 12
#: Prompt tokens kept (the last ones) when a run doesn't set max_seq_len.
ROUTER_MAX_SEQ_LEN = 8192
#: Encoding batches during prepare: padded tokens and rows per forward pass.
ENCODE_BATCH_TOKENS = 65536
ENCODE_BATCH_ROWS = 64
#: The MLP head's training (MLPHead): AdamW learning rates tried, weight decay, minibatch,
#: epoch cap and early-stopping patience on the selection fold; without one, a fixed schedule.
MLP_LR_GRID = (3e-4, 1e-3)
MLP_DEFAULT_LR = 1e-3
MLP_WEIGHT_DECAY = 0.01
MLP_BATCH = 256
MLP_MAX_EPOCHS = 100
MLP_PATIENCE = 8
MLP_FIXED_EPOCHS = 20
MLP_LAYER_NORM_EPS = 1e-5
#: Held-out run examples (report_examples): count and size bounds of the run report contract.
EXAMPLE_LIMIT = 500
EXAMPLE_MAX_MESSAGES = 24
EXAMPLE_MAX_CHARS = 4000
EXAMPLE_MAX_BYTES = 32 * 1024
EXAMPLES_MAX_BYTES = 4 * 1024 * 1024
MIN_CANDIDATE_CALIBRATION_SAMPLES = 20
SMALL_FOLD_WARNING_THRESHOLD = 30
TRUNCATION_WARNING_THRESHOLD = 0.05
PARETO_CURVE_MAX_POINTS = 25


def _rubric(params: dict[str, Any]) -> str | None:
    rubric = params.get("rubric")
    if rubric is None or isinstance(rubric, str):
        return rubric
    raise RecipeConfigError(
        "RouterRecipe rubric must name a score already on your records. Judges, rubrics and "
        "replaying prompts against other models need the inference service; score the dataset "
        "first (dataset.score(judge)) and pass the score name."
    )


ROUTER_BACKBONE = f"frozen {ROUTER_BASE_MODEL} cut after layer {ROUTER_LAYER}, with a trained head (adapter '{ROUTER_ADAPTER_KIND}')"


def check_router_spec(spec: TrainSpec) -> None:
    """Fail before loading anything when a spec asks for a backbone the router doesn't train."""
    model = spec.model.strip().lower()
    if model != ROUTER_BASE_MODEL and not model.startswith("test/"):
        raise RecipeConfigError(
            f"The router recipe trains {ROUTER_BACKBONE} and no other base model; got model '{spec.model}'. Omit model."
        )
    kind = spec.adapter.get("kind", ROUTER_ADAPTER_KIND)
    if kind != ROUTER_ADAPTER_KIND:
        raise RecipeConfigError(
            f"The router recipe trains {ROUTER_BACKBONE}; adapter kind '{kind}' is not supported. Omit adapter."
        )


def router_layer(model_id: str, total_layers: int) -> int:
    """Layers the router runs: ``ROUTER_LAYER`` on its backbone; half the depth of a test model."""
    if model_id.strip().lower().startswith("test/"):
        return max(1, total_layers // 2)
    return ROUTER_LAYER


def encode_batches(lengths: Sequence[int]) -> list[list[int]]:
    """Indices in length order, batched to at most ENCODE_BATCH_TOKENS padded tokens and
    ENCODE_BATCH_ROWS rows, so prompts of similar length share a forward pass."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    for chunk in chunk_by_tokens(order, lengths, ENCODE_BATCH_TOKENS):
        batches.extend(chunk[i : i + ENCODE_BATCH_ROWS] for i in range(0, len(chunk), ENCODE_BATCH_ROWS))
    return batches


def masked_bce(logits: torch.Tensor, target: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Masked multi-label BCE: an independent sigmoid per candidate (``[batch, C]``), averaged over
    the scored (prompt, candidate) pairs only, so a missing score is never a failure and gets no
    gradient. The head's training, its early stopping and the eval losses all use it."""
    per = F.binary_cross_entropy_with_logits(logits, target, reduction="none") * observed
    return per.sum() / observed.sum().clamp(min=1)


class RouterHead:
    """A head kind: the module that maps a pooled state to one logit per candidate, and its fit
    on the cached states. Its tensors go in ``router_head.safetensors`` under the module's
    parameter names; ``router_config.json`` records ``config()`` as ``head``."""

    kind = ""

    def build(self, hidden_size: int, outputs: int) -> torch.nn.Module:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(
        self,
        module: torch.nn.Module,
        train: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        select: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        seed: int,
    ) -> tuple[dict[str, float], dict[str, Any]]:  # pragma: no cover - abstract
        """Fit ``module`` in place on (states, targets, observed); returns the loop's stats (floats)
        and the run report's ``training`` section (``eval_report.router.training``)."""
        raise NotImplementedError

    def config(self) -> dict[str, Any]:
        return {"kind": self.kind}


class MLPModule(torch.nn.Module):
    """LayerNorm -> Linear(hidden_size, hidden) -> GELU (erf) -> Dropout -> Linear(hidden, outputs).

    Parameters ``norm.*``, ``fc1.*``, ``fc2.*`` are the head file's tensors (decision_bundle v3's
    naming, without the question prefix); the LayerNorm stands in for standardizing the raw
    residual stream. Dropout is train-only."""

    def __init__(self, hidden_size: int, hidden: int, outputs: int, dropout: float) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(hidden_size, eps=MLP_LAYER_NORM_EPS)
        self.fc1 = torch.nn.Linear(hidden_size, hidden)
        self.act = torch.nn.GELU()
        self.drop = torch.nn.Dropout(dropout)
        self.fc2 = torch.nn.Linear(hidden, outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))


class MLPHead(RouterHead):
    """The router's head: AdamW with weight decay over a small LR grid, minibatches of cached
    states, early stopping on the selection fold's masked BCE. The best epoch's weights are
    kept; later epochs never replace them. Without a selection fold it trains MLP_FIXED_EPOCHS
    at MLP_DEFAULT_LR."""

    kind = "mlp"
    hidden = 256
    dropout = 0.15

    def build(self, hidden_size: int, outputs: int) -> torch.nn.Module:
        return MLPModule(hidden_size, self.hidden, outputs, self.dropout)

    def config(self) -> dict[str, Any]:
        return {"kind": self.kind, "hidden": self.hidden, "activation": "gelu_erf", "layer_norm_eps": MLP_LAYER_NORM_EPS}

    def fit(self, module, train, select, seed):  # type: ignore[no-untyped-def]
        x, y, mask = train
        initial = {k: v.detach().clone() for k, v in module.state_dict().items()}
        best: tuple[float, dict[str, torch.Tensor], float, int, int] | None = None
        grid = MLP_LR_GRID if select is not None else (MLP_DEFAULT_LR,)
        max_epochs = MLP_MAX_EPOCHS if select is not None else MLP_FIXED_EPOCHS
        curves: list[dict[str, Any]] = []
        for lr in grid:
            module.load_state_dict(initial)
            torch.manual_seed(seed)
            order = torch.Generator().manual_seed(seed)
            opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=MLP_WEIGHT_DECAY)
            run_best: tuple[float, dict[str, torch.Tensor], int] | None = None
            epochs = 0
            curve: list[dict[str, Any]] = []
            curves.append({"lr": lr, "epochs": curve})
            for epoch in range(1, max_epochs + 1):
                epochs = epoch
                module.train()
                with torch.enable_grad():
                    for idx in torch.randperm(len(x), generator=order).split(MLP_BATCH):
                        idx = idx.to(x.device)
                        opt.zero_grad()
                        masked_bce(module(x[idx]), y[idx], mask[idx]).backward()
                        opt.step()
                module.eval()
                with torch.no_grad():
                    train_loss = float(masked_bce(module(x), y, mask))
                    score = float(masked_bce(module(select[0]), select[1], select[2])) if select is not None else None
                curve.append({"epoch": epoch, "train_loss": train_loss, "selection_loss": score})
                if score is None:
                    continue
                if run_best is None or score < run_best[0]:
                    run_best = (score, {k: v.detach().clone() for k, v in module.state_dict().items()}, epoch)
                elif epoch - run_best[2] >= MLP_PATIENCE:
                    break
            if run_best is None:  # no selection fold: the last epoch
                run_best = (math.nan, {k: v.detach().clone() for k, v in module.state_dict().items()}, epochs)
            if best is None or run_best[0] < best[0]:
                best = (run_best[0], run_best[1], lr, run_best[2], epochs)
        assert best is not None
        score, weights, lr, best_epoch, epochs = best
        module.load_state_dict(weights)
        module.eval()
        stats = {"head_lr": lr, "head_best_epoch": float(best_epoch), "head_epochs_run": float(epochs)}
        if select is not None:
            stats["head_selection_bce"] = score
        training = {
            "lr_grid": list(grid),
            "lr": lr,
            "best_epoch": best_epoch,
            "epochs_run": epochs,
            "max_epochs": max_epochs,
            "patience": MLP_PATIENCE if select is not None else None,
            "early_stopped": select is not None and epochs < max_epochs,
            "curves": curves,
        }
        return stats, training


ROUTER_HEADS: dict[str, RouterHead] = {"mlp": MLPHead()}
#: The head the recipe trains; another kind is one entry in ROUTER_HEADS.
ROUTER_HEAD = "mlp"


class ModelNames:
    """Candidate model names keep their case (provider IDs can be case-sensitive), while spellings
    that differ only in case are one model: the canonical spelling is the one in ``models`` when
    given, else the first one seen. ``core/src/records.rs`` matches names the same way."""

    def __init__(self, given: list[str] | None = None) -> None:
        self.by_key = {m.strip().lower(): m.strip() for m in given or []}

    def __call__(self, name: Any) -> str:
        text = str(name).strip()
        return self.by_key.setdefault(text.lower(), text)


def score_range(params: dict[str, Any]) -> tuple[float, float] | None:
    """``score_range`` as (min, max) with min < max, or None for scores already in [0, 1]."""
    raw = params.get("score_range")
    if raw is None:
        return None
    ok = isinstance(raw, (list, tuple)) and len(raw) == 2
    ok = ok and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in raw)
    if not ok or not raw[0] < raw[1]:
        raise RecipeConfigError(f"RouterRecipe score_range must be [min, max] with min < max, got {raw!r}.")
    return float(raw[0]), float(raw[1])


def rescale_score(value: Any, scale: tuple[float, float] | None) -> float | None:
    """A recorded score on [0, 1] (booleans as 1 / 0, rescaled from ``scale``), or None when it isn't one.

    With ``scale`` a boolean is not a rating on it: None (the API stores booleans as 1 and 0, which
    a scale like 1-5 would misread)."""
    if isinstance(value, bool):
        return None if scale is not None else float(value)
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    low, high = scale or (0.0, 1.0)
    if not low <= value <= high:
        return None
    return (float(value) - low) / (high - low)


def collect_groups(
    records: list[dict[str, Any]],
    candidates: list[str] | None,
    rubric: str | None,
    names: ModelNames | None = None,
    skipped: dict[str, int] | None = None,
    scale: tuple[float, float] | None = None,
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Join observations into prompt groups: {key, record_id, prompt, scores{model: q}, costs{model: usd}}.

    Scores are rescaled from ``scale`` (``score_range``) to [0, 1]. ``skipped`` (when given) counts
    the records left out by reason: ``no_prompt``, ``unscored`` (no usable score) and
    ``not_a_candidate`` (scores for other models only)."""
    groups: dict[str, dict[str, Any]] = {}
    unscored = 0
    skipped = {} if skipped is None else skipped
    names = names or ModelNames(candidates)
    wanted = {m.strip().lower() for m in candidates} if candidates else None
    for index, rec in enumerate(records):
        prompt = prompt_messages(rec)
        if not prompt:
            unscored += 1
            skipped["no_prompt"] = skipped.get("no_prompt", 0) + 1
            continue
        scores = rec.get("scores") or {}
        metadata = rec.get("metadata") or {}
        model = metadata.get("model")
        observed: dict[str, float] = {}
        if model:
            if rubric is not None:
                value = scores.get(rubric)
            elif len(scores) == 1:
                value = next(iter(scores.values()))
            elif scores:
                raise RecipeConfigError(
                    f"Record '{record_id(rec, index)}' has several scores {sorted(scores)}; pass rubric=<score name>."
                )
            else:
                value = None
            if value is not None:
                observed[names(model)] = value
        else:
            observed = {names(k): v for k, v in scores.items()}
        reason = "unscored" if not observed else "not_a_candidate"
        if wanted is not None:
            observed = {m: v for m, v in observed.items() if m.lower() in wanted}
        if not observed:
            unscored += 1
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        group = groups.setdefault(
            prompt_key(rec),
            {"key": prompt_key(rec), "record_id": rec.get("id"), "session_ids": set(), "prompt": prompt, "obs": {}, "cost": {}},
        )
        raw_sid = rec.get("session_id")
        if isinstance(raw_sid, str) and raw_sid:
            group["session_ids"].add(raw_sid)
        for m, v in observed.items():
            score = rescale_score(v, scale)
            if score is None:
                low, high = scale or (0, 1)
                hint = (
                    " (score_range; booleans are not ratings on it)"
                    if scale
                    else "; pass score_range=(min, max) for another scale, such as (1, 5)"
                )
                raise RecipeDataError(
                    f"Record '{record_id(rec, index)}': router scores must be numbers in [{low:g}, {high:g}]{hint}, "
                    f"got {v!r} for {m}."
                )
            group["obs"].setdefault(m, []).append(score)
        cost = (rec.get("metrics") or {}).get("cost_usd")
        if model and isinstance(cost, (int, float)):
            group["cost"].setdefault(names(model), []).append(float(cost))

    out = []
    for group in groups.values():
        sids = group["session_ids"]
        out.append(
            {
                "key": group["key"],
                "record_id": None if group["record_id"] is None else str(group["record_id"]),
                "session_id": next(iter(sids)) if len(sids) == 1 else None,
                "prompt": group["prompt"],
                "scores": {m: sum(v) / len(v) for m, v in group["obs"].items()},
                "costs": {m: sum(v) / len(v) for m, v in group["cost"].items()},
            }
        )
    seen = sorted({m for g in out for m in g["scores"]})
    return out, (list(candidates) if candidates else seen), unscored


def route(probs: dict[str, float], order: list[str], fallback: str, threshold: float) -> str:
    for model in order:
        if probs[model] >= threshold:
            return model
    return fallback


def route_utility(
    probs: dict[str, float],
    order: list[str],
    fallback: str,
    costs: dict[str, float],
    lam: float | None,
) -> str:
    """Select argmax_m (probs[m] - lam * costs[m]) over order + [fallback]; None = never offload."""
    if lam is None:
        return fallback
    pool = [*order, fallback]
    order_idx = {m: i for i, m in enumerate(order)}
    return max(
        pool,
        key=lambda m: (
            probs[m] - lam * costs[m],
            -costs[m],
            1 if m == fallback else 0,
            -order_idx.get(m, len(order)),
        ),
    )


def _evaluate_choices(
    rows: list[tuple[dict[str, float], dict[str, float]]],
    choices: list[str],
    pool: list[str],
    fallback: str,
    costs: dict[str, float] | None,
) -> dict[str, Any]:
    deltas: list[float] = []
    routed_q: list[float] = []
    fallback_q: list[float] = []
    offloaded = 0
    routed_cost = 0.0
    counts = {m: 0 for m in pool}
    for (_, scores), chosen in zip(rows, choices):
        routed_q.append(scores[chosen])
        fallback_q.append(scores[fallback])
        deltas.append(scores[fallback] - scores[chosen])
        offloaded += int(chosen != fallback)
        counts[chosen] = counts.get(chosen, 0) + 1
        if costs is not None:
            routed_cost += costs[chosen]
    n = len(rows)
    mean_cost = (routed_cost / n) if costs is not None else None
    savings = None
    if costs is not None and mean_cost is not None and costs[fallback] > 0:
        savings = 1.0 - mean_cost / costs[fallback]
    return {
        "routed_quality": sum(routed_q) / n,
        "fallback_quality": sum(fallback_q) / n,
        "quality_drop": sum(deltas) / n,
        "offload_rate": offloaded / n,
        "cost_savings_pct": savings,
        "mean_cost_usd": mean_cost,
        "routed_shares": {m: counts[m] / n for m in pool},
        "deltas": deltas,
    }


def evaluate_policy(
    rows: list[tuple[dict[str, float], dict[str, float]]],
    order: list[str],
    fallback: str,
    threshold: float,
    costs: dict[str, float] | None,
) -> dict[str, Any]:
    """Routing metrics on complete rows of (calibrated probs, observed scores) under threshold routing."""
    choices = [route(probs, order, fallback, threshold) for probs, _ in rows]
    return _evaluate_choices(rows, choices, [*order, fallback], fallback, costs)


def evaluate_utility_policy(
    rows: list[tuple[dict[str, float], dict[str, float]]],
    order: list[str],
    fallback: str,
    costs: dict[str, float],
    lam: float | None,
) -> dict[str, Any]:
    """Routing metrics on complete rows of (calibrated probs, observed scores) under utility routing."""
    choices = [route_utility(probs, order, fallback, costs, lam) for probs, _ in rows]
    return _evaluate_choices(rows, choices, [*order, fallback], fallback, costs)


def choose_threshold(
    rows: list[tuple[dict[str, float], dict[str, float]]],
    order: list[str],
    fallback: str,
    max_quality_drop: float,
    costs: dict[str, float] | None,
) -> float:
    """Most savings (or offload, without prices) with quality drop <= target; ties -> higher."""
    if not rows:
        return NEVER
    candidates = sorted({p[m] for p, _ in rows for m in order} | {NEVER}, reverse=True)
    best, best_value = NEVER, 0.0
    for threshold in candidates:
        result = evaluate_policy(rows, order, fallback, threshold, costs)
        if result["quality_drop"] > max_quality_drop + 1e-12:
            continue
        value = result["cost_savings_pct"] if costs else result["offload_rate"]
        if value is not None and value > best_value + 1e-12:
            best, best_value = threshold, value
    return best


def _prompt_upper_envelope(
    probs: dict[str, float],
    pool: list[str],
    costs: dict[str, float],
    fallback: str,
    order_idx: dict[str, int],
) -> list[tuple[str, float]]:
    """Upper envelope of f_m(lambda) = probs[m] - lambda * costs[m] for lambda >= 0."""
    best_at_cost: dict[float, str] = {}
    for m in pool:
        c = costs[m]
        prev = best_at_cost.get(c)
        if prev is None or (
            probs[m],
            1 if m == fallback else 0,
            -order_idx.get(m, len(pool)),
        ) > (
            probs[prev],
            1 if prev == fallback else 0,
            -order_idx.get(prev, len(pool)),
        ):
            best_at_cost[c] = m
    ordered = [best_at_cost[c] for c in sorted(best_at_cost, reverse=True)]
    stack: list[tuple[str, float]] = []
    for m in ordered:
        while stack:
            prev_m, prev_start = stack[-1]
            x = (probs[prev_m] - probs[m]) / (costs[prev_m] - costs[m])
            if x <= 0.0 or x <= prev_start:
                stack.pop()
            else:
                break
        start = 0.0 if not stack else (probs[stack[-1][0]] - probs[m]) / (costs[stack[-1][0]] - costs[m])
        stack.append((m, start))
    return stack


def utility_sweep(
    rows: list[tuple[dict[str, float], dict[str, float]]],
    order: list[str],
    fallback: str,
    costs: dict[str, float],
    *,
    candidates: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate never-offload plus every distinct routing partition across exact utility breakpoints."""
    if not rows:
        return []
    pool = [*order, fallback]
    share_keys = list(candidates) if candidates is not None else pool
    order_idx = {m: i for i, m in enumerate(order)}
    n = len(rows)
    fallback_cost = costs[fallback]
    fallback_q_sum = sum(scores[fallback] for _, scores in rows)
    fallback_q = fallback_q_sum / n

    points: list[dict[str, Any]] = [
        {
            "policy": "utility",
            "lambda": None,
            "threshold": None,
            "routed_quality": fallback_q,
            "fallback_quality": fallback_q,
            "quality_drop": 0.0,
            "offload_rate": 0.0,
            "cost_savings_pct": 0.0 if fallback_cost > 0 else None,
            "mean_cost_usd": fallback_cost,
            "routed_shares": {m: (1.0 if m == fallback else 0.0) for m in share_keys},
        }
    ]

    current: list[str] = []
    events: list[tuple[float, int, str]] = []
    for idx, (probs, _) in enumerate(rows):
        env = _prompt_upper_envelope(probs, pool, costs, fallback, order_idx)
        current.append(env[0][0])
        for model, bp in env[1:]:
            if math.isfinite(bp) and bp > 0.0:
                events.append((bp, idx, model))
    events.sort(key=lambda e: e[0])

    unique_bps = sorted({e[0] for e in events})
    lambdas: list[float] = [0.0]
    for i in range(len(unique_bps) - 1):
        mid = 0.5 * (unique_bps[i] + unique_bps[i + 1])
        if unique_bps[i] < mid < unique_bps[i + 1]:
            lambdas.append(mid)
    if unique_bps:
        lambdas.append(unique_bps[-1] * 1.01 + 1e-9)

    routed_q_sum = sum(rows[i][1][current[i]] for i in range(n))
    cost_sum = sum(costs[current[i]] for i in range(n))
    offloaded = sum(1 for m in current if m != fallback)
    counts = {m: 0 for m in share_keys}
    for m in current:
        counts[m] = counts.get(m, 0) + 1

    ev_idx = 0
    for lam in lambdas:
        while ev_idx < len(events) and events[ev_idx][0] < lam:
            _, row_i, new_m = events[ev_idx]
            old_m = current[row_i]
            if old_m != new_m:
                scores = rows[row_i][1]
                routed_q_sum += scores[new_m] - scores[old_m]
                cost_sum += costs[new_m] - costs[old_m]
                offloaded += int(new_m != fallback) - int(old_m != fallback)
                counts[old_m] -= 1
                counts[new_m] = counts.get(new_m, 0) + 1
                current[row_i] = new_m
            ev_idx += 1
        if offloaded == 0:
            mean_q, mean_c, drop = fallback_q, fallback_cost, 0.0
        else:
            mean_q = routed_q_sum / n
            mean_c = cost_sum / n
            drop = (fallback_q_sum - routed_q_sum) / n
        savings = (1.0 - mean_c / fallback_cost) if fallback_cost > 0 else None
        points.append(
            {
                "policy": "utility",
                "lambda": lam,
                "threshold": None,
                "routed_quality": mean_q,
                "fallback_quality": fallback_q,
                "quality_drop": drop,
                "offload_rate": offloaded / n,
                "cost_savings_pct": savings,
                "mean_cost_usd": mean_c,
                "routed_shares": {m: counts[m] / n for m in share_keys},
            }
        )
    return points


def choose_lambda(
    rows: list[tuple[dict[str, float], dict[str, float]]],
    order: list[str],
    fallback: str,
    max_quality_drop: float,
    costs: dict[str, float],
) -> float | None:
    """Pick lambda maximizing cost_savings_pct subject to quality_drop <= max_quality_drop."""
    if not rows or costs[fallback] <= 0:
        return None
    best_lam: float | None = None
    best_savings = 0.0
    best_drop = 0.0
    for pt in utility_sweep(rows, order, fallback, costs):
        lam = pt["lambda"]
        if lam is None:
            continue
        drop = pt["quality_drop"]
        savings = pt["cost_savings_pct"]
        if drop > max_quality_drop + 1e-12 or savings is None or savings <= 1e-12:
            continue
        if best_lam is None or savings > best_savings + 1e-12:
            best_lam, best_savings, best_drop = lam, savings, drop
        elif abs(savings - best_savings) <= 1e-12:
            if drop < best_drop - 1e-12 or (abs(drop - best_drop) <= 1e-12 and lam < best_lam):
                best_lam, best_savings, best_drop = lam, savings, drop
    return best_lam


def threshold_sweep(
    rows: list[tuple[dict[str, float], dict[str, float]]],
    order: list[str],
    fallback: str,
    costs: dict[str, float] | None,
    *,
    candidates: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate never-offload plus every distinct threshold on rows."""
    if not rows:
        return []
    share_keys = list(candidates) if candidates is not None else [*order, fallback]
    thresholds = sorted({p[m] for p, _ in rows for m in order} | {NEVER}, reverse=True)
    points: list[dict[str, Any]] = []
    for th in thresholds:
        res = evaluate_policy(rows, order, fallback, th, costs)
        points.append(
            {
                "policy": "threshold",
                "lambda": None,
                "threshold": None if th == NEVER else th,
                "routed_quality": res["routed_quality"],
                "fallback_quality": res["fallback_quality"],
                "quality_drop": res["quality_drop"],
                "offload_rate": res["offload_rate"],
                "cost_savings_pct": res["cost_savings_pct"],
                "mean_cost_usd": res["mean_cost_usd"],
                "routed_shares": {m: res["routed_shares"].get(m, 0.0) for m in share_keys},
            }
        )
    return points


def pareto_frontier(
    points: list[dict[str, Any]],
    *,
    use_cost: bool,
    max_points: int | None = PARETO_CURVE_MAX_POINTS,
) -> list[dict[str, Any]]:
    """Deduplicated non-dominated frontier ordered by quality_drop ascending, optionally capped."""
    if not points:
        return []

    def value_of(pt: dict[str, Any]) -> float:
        if use_cost and pt["cost_savings_pct"] is not None:
            return float(pt["cost_savings_pct"])
        return float(pt["offload_rate"])

    ordered = sorted(
        points,
        key=lambda pt: (
            round(float(pt["quality_drop"]), 12),
            -round(value_of(pt), 12),
            0 if (pt["lambda"] is None and pt["threshold"] is None) else 1,
            float(pt["lambda"]) if pt["lambda"] is not None else -1.0,
            -(float(pt["threshold"]) if pt["threshold"] is not None else math.inf),
        ),
    )
    frontier: list[dict[str, Any]] = []
    best_val = -math.inf
    for pt in ordered:
        val = value_of(pt)
        if not frontier or val > best_val + 1e-12:
            if frontier and abs(float(pt["quality_drop"]) - float(frontier[-1]["quality_drop"])) <= 1e-12:
                frontier[-1] = pt
            else:
                frontier.append(pt)
            best_val = val

    if max_points is not None and len(frontier) > max_points:
        idxs = sorted({round(i * (len(frontier) - 1) / (max_points - 1)) for i in range(max_points)})
        frontier = [frontier[i] for i in idxs]
    return frontier


def oracle_pick(scores: dict[str, float], order: list[str], fallback: str, costs: dict[str, float] | None) -> str:
    """The cheapest candidate scoring at least the fallback's (else the best scorer, cheapest on ties);
    without prices, the first such candidate in ``order`` before the fallback. ``scores`` covers every candidate."""
    pool = [*order, fallback]
    order_idx = {m: i for i, m in enumerate(order)}
    fb_score = scores[fallback]
    if costs is not None:
        return min(
            pool,
            key=lambda m: (
                0 if scores[m] >= fb_score - 1e-12 else 1,
                costs[m] if scores[m] >= fb_score - 1e-12 else -scores[m],
                -scores[m] if scores[m] >= fb_score - 1e-12 else costs[m],
                0 if m == fallback else 1,
                order_idx.get(m, len(order)),
            ),
        )
    return min(
        pool,
        key=lambda m: (
            0 if scores[m] >= fb_score - 1e-12 else 1,
            (1 if m == fallback else 0) if scores[m] >= fb_score - 1e-12 else -scores[m],
            order_idx.get(m, len(order)),
            -scores[m],
        ),
    )


def evaluate_oracle(
    rows: list[tuple[dict[str, float], dict[str, float]]],
    order: list[str],
    fallback: str,
    costs: dict[str, float] | None,
) -> dict[str, Any]:
    """Per prompt, pick cheapest candidate with score >= scores[fallback] (else highest score, cheapest tie-break)."""
    routed_q = 0.0
    deltas = 0.0
    offloaded = 0
    routed_cost = 0.0
    for _, scores in rows:
        fb_score = scores[fallback]
        chosen = oracle_pick(scores, order, fallback, costs)
        if costs is not None:
            routed_cost += costs[chosen]
        routed_q += scores[chosen]
        deltas += fb_score - scores[chosen]
        offloaded += int(chosen != fallback)
    n = len(rows)
    mean_cost = (routed_cost / n) if costs is not None else None
    savings = (
        1.0 - mean_cost / costs[fallback]
        if costs is not None and mean_cost is not None and costs[fallback] > 0
        else None
    )
    return {
        "quality": routed_q / n,
        "mean_cost_usd": mean_cost,
        "quality_drop": deltas / n,
        "offload_rate": offloaded / n,
        "cost_savings_pct": savings,
    }


def fit_candidate_temperatures(
    candidates: list[str],
    logits_list: Sequence[Sequence[float]],
    scores_list: Sequence[dict[str, float]],
    *,
    min_samples: int = MIN_CANDIDATE_CALIBRATION_SAMPLES,
) -> tuple[float, dict[str, float]]:
    """Fit global and per-candidate temperatures (falling back to global when sparse or constant).

    The objective is ``masked_bce``'s: BCE over the scored (prompt, candidate) pairs only."""
    all_zs: list[float] = []
    all_ys: list[float] = []
    per_cand: dict[str, tuple[list[float], list[float]]] = {m: ([], []) for m in candidates}
    for logits, scores in zip(logits_list, scores_list):
        for m, z in zip(candidates, logits):
            if m in scores:
                y = scores[m]
                all_zs.append(z)
                all_ys.append(y)
                per_cand[m][0].append(z)
                per_cand[m][1].append(y)
    global_t = fit_temperature(lambda t: binary_nll(all_zs, all_ys, t)) if all_zs else 1.0
    temperatures: dict[str, float] = {}
    for m in candidates:
        zs, ys = per_cand[m]
        if len(zs) >= min_samples and max(ys) - min(ys) > 1e-12:
            temperatures[m] = fit_temperature(lambda t, zs=zs, ys=ys: binary_nll(zs, ys, t))
        else:
            temperatures[m] = global_t
    return global_t, temperatures


def calibration_bins(pairs: Sequence[tuple[float, float]], bins: int = 10) -> list[dict[str, Any]]:
    """Equal-width bins on predicted P(success): count, mean predicted and mean observed score."""
    out: list[dict[str, Any]] = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        inside = [(p, y) for p, y in pairs if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        out.append(
            {
                "lo": lo,
                "hi": hi,
                "count": len(inside),
                "mean_predicted": sum(p for p, _ in inside) / len(inside) if inside else None,
                "mean_observed": sum(y for _, y in inside) / len(inside) if inside else None,
            }
        )
    return out


def _bounded_messages(messages: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """A prompt for a run example: at most EXAMPLE_MAX_MESSAGES messages (the system message and the
    last ones) of at most EXAMPLE_MAX_CHARS each (the last user turn keeps its end, others their start)."""
    truncated = False
    kept = list(messages)
    if len(kept) > EXAMPLE_MAX_MESSAGES:
        system = [m for m in kept[:1] if m.get("role") == "system"]
        kept = system + kept[-(EXAMPLE_MAX_MESSAGES - len(system)) :]
        truncated = True
    last_user = max((i for i, m in enumerate(kept) if m.get("role") == "user"), default=-1)
    out = []
    for i, message in enumerate(kept):
        content = message.get("content")
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)
        if len(text) > EXAMPLE_MAX_CHARS:
            text = text[-EXAMPLE_MAX_CHARS:] if i == last_user else text[:EXAMPLE_MAX_CHARS]
            truncated = True
        out.append({"role": str(message.get("role", "user")), "content": text})
    return out, truncated


def _percentile(sorted_vals: Sequence[int], q: float) -> float | None:
    if not sorted_vals:
        return None
    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    return float(sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def quality_resolution_warning(
    fold: str,
    rows: Sequence[tuple[dict[str, float], dict[str, float]]],
    candidates: Sequence[str],
    max_quality_drop: float,
) -> str | None:
    """Binary quality-drop increments use complete prompt groups, not response records."""
    scores = [s for _, s in rows if all(m in s for m in candidates)]
    if not scores or max_quality_drop <= 0:
        return None
    resolution = 1 / len(scores)
    if max_quality_drop + 1e-12 >= resolution or any(s[m] not in (0.0, 1.0) for s in scores for m in candidates):
        return None
    return (
        f"{fold} fold has {len(scores)} fully scored prompts with binary scores: one net extra failure "
        f"changes quality by 1/{len(scores)} (about {100 * resolution:.3g} percentage points), above "
        f"max_quality_drop={max_quality_drop:g} ({100 * max_quality_drop:g} percentage points). "
        "Add more fully scored prompts for finer measurement."
    )


def compute_truncation_stats(raw_lengths: Sequence[int], max_seq_len: int) -> dict[str, Any]:
    total = len(raw_lengths)
    truncated = sum(1 for length in raw_lengths if length > max_seq_len)
    ordered = sorted(raw_lengths)
    return {
        "max_seq_len": int(max_seq_len),
        "truncation_side": "left",
        "total_prompts": total,
        "truncated_prompts": truncated,
        "truncated_pct": (truncated / total) if total else 0.0,
        "token_length_p50": _percentile(ordered, 50.0),
        "token_length_p95": _percentile(ordered, 95.0),
        "token_length_max": ordered[-1] if ordered else None,
    }


class RouterTask(PooledLMTask):
    kind = "router"
    artifact_format = "router_bundle"
    metric_name = "eval_loss"
    metric_mode = "min"
    head_file = "router_head.safetensors"
    default_adapter_kind = ROUTER_ADAPTER_KIND
    text_only = True
    #: Training is the head fit alone (``train_step``): no optimizer steps follow it.
    fixed_steps = 1

    def __init__(self, spec: TrainSpec, train: list[dict[str, Any]], held_out: list[dict[str, Any]], workdir: Path) -> None:
        params = spec.params
        rubric = _rubric(params)
        given = [str(m).strip() for m in params.get("models") or []] or None
        self.names = ModelNames(given)
        scale = score_range(params)
        self.skipped: dict[str, int] = {}
        self.records_read = len(train) + len(held_out)
        train_groups, candidates, unscored_train = collect_groups(train, given, rubric, self.names, self.skipped, scale)
        eval_groups, _, unscored_eval = collect_groups(held_out, candidates, rubric, self.names, self.skipped, scale)
        if not train_groups:
            raise RecipeDataError(
                "RouterRecipe needs recorded per-model scores (scores keyed by model id, or "
                "metadata.model + a score per response); none of the training records have any."
            )
        if len(candidates) < 2:
            raise RecipeDataError(
                f"RouterRecipe needs scores for at least two candidate models; found {candidates}. "
                "Replaying prompts against other models is not available in the trainer."
            )
        super().__init__(spec, workdir)
        requested = params.get("max_seq_len") or spec.max_seq_len or ROUTER_MAX_SEQ_LEN
        self.max_len = tc.text_max_len(self.base.config, int(requested))
        self.candidates = candidates
        self.unscored = unscored_train + unscored_eval
        if self.unscored:
            self.warnings.append(f"{self.unscored} records had no usable scores and were skipped.")
        self.max_quality_drop = float(params.get("max_quality_drop", 0.02))
        self.costs = self._costs(params.get("pricing"), train_groups + eval_groups)
        self.fallback = self._fallback(params.get("fallback"), train_groups)
        others = [m for m in candidates if m != self.fallback]
        self.order = sorted(others, key=lambda m: self.costs[m]) if self.costs else others

        self._raw_token_lengths: list[int] = []
        self.train = [self._encode(g, held_out=False) for g in train_groups]
        keys = [
            str(g["session_id"]) if (spec.split.strategy == "by_session" and g.get("session_id")) else g["key"]
            for g in eval_groups
        ]
        select, report = two_folds([self._encode(g, held_out=True) for g in eval_groups], keys, spec.split.seed)
        self.select_fold, self.report_fold = select, report
        torch.manual_seed(spec.seed)
        self.lora = None
        self.model = self.base
        self.head = ROUTER_HEADS[ROUTER_HEAD]
        self.heads = self.head.build(self.hidden_size, len(candidates)).to(self.device).eval()
        self.init_optimizer(torch.nn.ModuleDict({"heads": self.heads}))
        # A frozen backbone's states never change: encode each prompt once (prepare) and fit
        # the head on the cache (train_step), unless a checkpoint restored it.
        self.restored = False
        self.head_fit: dict[str, float] | None = None
        self.head_training: dict[str, Any] | None = None
        self.calibration: dict[str, Any] = {
            "policy": "utility" if self.costs is not None else "threshold",
            "lambda": None,
            "threshold": None,
            "temperature": 1.0,
            "temperatures": {m: 1.0 for m in self.candidates},
            "calibrated": False,
        }

    def _costs(self, pricing: Any, groups: list[dict[str, Any]]) -> dict[str, float] | None:
        costs: dict[str, float] = {}
        if isinstance(pricing, dict):
            costs = {self.names(k): float(v) for k, v in pricing.items()}
        for model in self.candidates:
            if model not in costs:
                seen = [g["costs"][model] for g in groups if model in g["costs"]]
                if seen:
                    costs[model] = sum(seen) / len(seen)
        if all(m in costs for m in self.candidates):
            return {m: costs[m] for m in self.candidates}
        self.warnings.append(
            "No price for every candidate (pass pricing= or log metrics.cost_usd): cost_savings_pct is null "
            "and the threshold maximizes offload rate."
        )
        return None

    def _fallback(self, requested: Any, groups: list[dict[str, Any]]) -> str:
        if requested:
            name = self.names(requested)
            if name not in self.candidates:
                raise RecipeConfigError(f"fallback '{name}' is not one of the candidates {self.candidates}.")
            return name

        def mean_quality(m: str) -> float:
            seen = [g["scores"][m] for g in groups if m in g["scores"]]
            return sum(seen) / len(seen) if seen else -1.0

        return max(self.candidates, key=lambda m: (mean_quality(m), m))

    def _encode(self, group: dict[str, Any], *, held_out: bool) -> dict[str, Any]:
        # Assistant history is input, not a supervised target. Only the generation
        # header follows the configured thinking mode via chat_template_kwargs.
        rendered = self.render(group["prompt"], group["key"], train_on="last", thinking="auto", **self.chat_template_kwargs())
        raw_ids = self.tokenize(rendered, None).input_ids
        raw_len = int(len(raw_ids))
        self._raw_token_lengths.append(raw_len)
        ids = raw_ids[-self.max_len :].copy() if raw_len > self.max_len else raw_ids
        target = torch.tensor([group["scores"].get(m, 0.0) for m in self.candidates])
        observed = torch.tensor([m in group["scores"] for m in self.candidates])
        item = {"ids": ids, "tokens": len(ids), "target": target, "observed": observed, "scores": group["scores"]}
        if held_out:
            # For run examples (report_examples, held-out folds only): the prompt as the dataset gave it.
            item.update(prompt=group["prompt"], record_id=group.get("record_id"), session_id=group.get("session_id"))
        return item

    def load_base(self, resolved: Any) -> Any:
        """The text decoder's first ``layer`` layers (see ``tc.load_text_prefix``)."""
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(str(resolved.path), trust_remote_code=False)
        self.layer = router_layer(resolved.model_id, int(config.get_text_config().num_hidden_layers))
        if tc.linear_attention_kernels_missing(config, self.device):
            message = (
                "flash-linear-attention (fla-core) is not installed: the backbone's Gated DeltaNet layers run "
                "transformers' PyTorch reference path, which is correct but several times slower. The GPU "
                "trainer image includes it (requirements-gpu.txt)."
            )
            log.warning(message)
            self.warnings.append(message)
        with setup_step("model_load"):
            return tc.load_text_prefix(resolved, self.device, self.layer)

    def num_train_items(self) -> int:
        return len(self.train)

    def item_tokens(self, index: int) -> int:
        return 0

    def planned_prep_tokens(self) -> int:
        return sum(it["tokens"] for it in self.train)

    def pooled(self, sequences: list[Any], *, grad: bool = False, media: Any = None) -> torch.Tensor:
        """Last-token states after layer ``layer`` of right-padded prompts, float32."""
        ids, mask = tc.padded_batch(sequences, self.pad_id, self.device)
        with torch.no_grad():
            hidden = self.base(input_ids=ids, attention_mask=mask).last_hidden_state
        return tc.last_token_pool(hidden, mask).float()

    def prepare(self) -> int:
        """Encode every prompt's state once, in length-sorted batches; the token ids are then dropped.

        Only training prompts are metered, like held-out evals elsewhere.
        """
        items = [*self.train, *self.select_fold, *self.report_fold]
        for batch in encode_batches([it["tokens"] for it in items]):
            states = self.pooled([items[i]["ids"] for i in batch]).cpu()
            for i, state in zip(batch, states):
                items[i]["state"] = state
                items[i].pop("ids", None)
            note_progress()
        return self.planned_prep_tokens()

    def _stack(self, items: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return tuple(  # type: ignore[return-value]
            torch.stack([it[k] for it in items]).to(self.device).float() for k in ("state", "target", "observed")
        )

    def train_step(self, indices: list[int], lr: float) -> dict[str, float]:
        """The head fit (see the module docstring); a head restored from a checkpoint is kept."""
        if not self.restored and self.train:
            select = self._stack(self.select_fold) if self.select_fold else None
            started = time.perf_counter()
            self.head_fit, self.head_training = self.head.fit(self.heads, self._stack(self.train), select, self.spec.seed)
            self.head_fit["head_fit_seconds"] = time.perf_counter() - started
            if select is None:
                self.warnings.append(
                    f"No selection fold: the head trained a fixed {MLP_FIXED_EPOCHS} epochs at lr {MLP_DEFAULT_LR:g}, "
                    "without early stopping."
                )
        self.heads.eval()
        stats = {"loss": self._fold_loss(self.train) if self.train else 0.0, "grad_norm": 0.0}
        stats.update(self.head_fit or {})
        return stats

    def load_weights(self, directory: Path) -> None:
        super().load_weights(directory)
        self.restored = True

    def _checkpoint_report(self) -> dict[str, str]:
        return {"router_training": json.dumps({"head_fit": self.head_fit, "training": self.head_training})}

    def snapshot(self) -> dict[str, Any]:
        return {**super().snapshot(), "report": self._checkpoint_report()}

    def write_snapshot(self, snapshot: dict[str, Any], directory: Path, weights_dir: Path, state_dir: Path) -> None:
        self.export(directory, params=snapshot["params"])
        tc.save_named(snapshot["params"], weights_dir)
        tc.save_state_dict(snapshot["optimizer"], snapshot["rng"], state_dir, snapshot["report"])

    def save_state(self, directory: Path) -> None:
        assert self.optimizer is not None
        tc.save_optimizer_state(self.optimizer, directory, self._checkpoint_report())

    def load_state(self, directory: Path) -> None:
        assert self.optimizer is not None
        extra = tc.load_optimizer_state(self.optimizer, directory)
        report = json.loads(extra.get("router_training", "{}"))
        self.head_fit = report.get("head_fit")
        self.head_training = report.get("training")

    def _features(self, items: list[dict[str, Any]], *, grad: bool) -> torch.Tensor:
        if all("state" in it for it in items):
            return torch.stack([it["state"] for it in items]).to(self.device)
        return self.pooled([it["ids"] for it in items])

    def _logits(self, items: list[dict[str, Any]]) -> list[list[float]]:
        out: list[list[float]] = []
        with torch.no_grad():
            for start in range(0, len(items), 1024):
                part = items[start : start + 1024]
                out.extend(self.heads(self._features(part, grad=False)).cpu().tolist())
        return out

    def _fold_loss(self, items: list[dict[str, Any]]) -> float:
        """``masked_bce`` over the fold (the selection and held-out eval losses)."""
        if not items:
            return 0.0
        target = torch.stack([it["target"] for it in items]).to(self.device).float()
        observed = torch.stack([it["observed"] for it in items]).to(self.device).float()
        logits = torch.tensor(self._logits(items), device=self.device)
        return float(masked_bce(logits, target, observed))

    def evaluate(self) -> EvalResult | None:
        if not self.select_fold:
            return None
        return EvalResult(score=self._fold_loss(self.select_fold), metrics={})

    def _calibrated_rows(
        self,
        items: list[dict[str, Any]],
        temperatures: dict[str, float],
        *,
        logits_list: list[list[float]] | None = None,
    ) -> list[tuple[dict[str, float], dict[str, float]]]:
        raw_logits = logits_list if logits_list is not None else self._logits(items)
        rows = []
        for logits, item in zip(raw_logits, items):
            probs = {m: sigmoid(z / temperatures[m]) for m, z in zip(self.candidates, logits)}
            rows.append((probs, item["scores"]))
        return rows

    def final_report(self) -> dict[str, Any]:
        warnings: list[str] = []
        select_logits = self._logits(self.select_fold) if self.select_fold else []
        temperature, temperatures = fit_candidate_temperatures(
            self.candidates,
            select_logits,
            [item["scores"] for item in self.select_fold],
        )
        complete = lambda rows: [r for r in rows if all(m in r[1] for m in self.candidates)]  # noqa: E731
        select_rows = complete(self._calibrated_rows(self.select_fold, temperatures, logits_list=select_logits))

        policy = "utility" if self.costs is not None else "threshold"
        lam: float | None = None
        threshold = NEVER
        if policy == "utility" and self.costs is not None:
            lam = choose_lambda(select_rows, self.order, self.fallback, self.max_quality_drop, self.costs)
        else:
            threshold = choose_threshold(select_rows, self.order, self.fallback, self.max_quality_drop, self.costs)

        if not select_rows:
            warnings.append("No held-out prompts with scores for every candidate: the router never offloads.")
        elif len(select_rows) < SMALL_FOLD_WARNING_THRESHOLD:
            warnings.append(
                f"Small selection fold ({len(select_rows)} complete prompts < {SMALL_FOLD_WARNING_THRESHOLD}): "
                "temperature and routing calibration may have high variance."
            )
        if warning := quality_resolution_warning("Selection", select_rows, self.candidates, self.max_quality_drop):
            warnings.append(warning)

        self.calibration = {
            "policy": policy,
            "lambda": lam if policy == "utility" else None,
            "threshold": None if (policy == "utility" or threshold == NEVER) else threshold,
            "temperature": temperature,
            "temperatures": temperatures,
            "calibrated": bool(self.select_fold),
        }

        report_rows_all = self._calibrated_rows(self.report_fold, temperatures) if self.report_fold else []
        report_rows = complete(report_rows_all)
        summary: dict[str, Any] = {
            "policy": policy,
            "lambda": self.calibration["lambda"],
            "target_max_drop": self.max_quality_drop,
            "routed_quality": None,
            "quality_drop": None,
            "quality_drop_ci95": None,
            "offload_rate": None,
            "cost_savings_pct": None,
            "ece": None,
            "threshold": self.calibration["threshold"],
            "temperature": temperature,
        }
        fallback_quality = None
        baselines: dict[str, Any] | None = None
        curve: list[dict[str, Any]] = []
        routed_counts: dict[str, int] = {m: 0 for m in self.candidates}
        routed_score_sums: dict[str, float] = {m: 0.0 for m in self.candidates}

        if report_rows:
            if policy == "utility" and self.costs is not None:
                result = evaluate_utility_policy(report_rows, self.order, self.fallback, self.costs, lam)
                raw_sweep = utility_sweep(
                    report_rows, self.order, self.fallback, self.costs, candidates=self.candidates
                )
            else:
                result = evaluate_policy(report_rows, self.order, self.fallback, threshold, self.costs)
                raw_sweep = threshold_sweep(
                    report_rows, self.order, self.fallback, self.costs, candidates=self.candidates
                )

            for probs, scores in report_rows:
                chosen = (
                    route_utility(probs, self.order, self.fallback, self.costs, lam)
                    if policy == "utility" and self.costs is not None
                    else route(probs, self.order, self.fallback, threshold)
                )
                routed_counts[chosen] += 1
                routed_score_sums[chosen] += scores[chosen]

            ci = bootstrap_ci(result["deltas"], seed=self.spec.seed)
            fallback_quality = result["fallback_quality"]
            summary.update(
                {
                    "routed_quality": result["routed_quality"],
                    "quality_drop": result["quality_drop"],
                    "quality_drop_ci95": list(ci) if ci else None,
                    "offload_rate": result["offload_rate"],
                    "cost_savings_pct": result["cost_savings_pct"],
                }
            )
            baselines = {
                "fallback": {
                    "quality": fallback_quality,
                    "mean_cost_usd": self.costs[self.fallback] if self.costs is not None else None,
                },
                "router": {
                    "quality": result["routed_quality"],
                    "mean_cost_usd": result["mean_cost_usd"],
                    "quality_drop": result["quality_drop"],
                    "offload_rate": result["offload_rate"],
                    "cost_savings_pct": result["cost_savings_pct"],
                },
                "oracle": evaluate_oracle(report_rows, self.order, self.fallback, self.costs),
            }
            frontier = pareto_frontier(raw_sweep, use_cost=self.costs is not None, max_points=PARETO_CURVE_MAX_POINTS)
            curve = [
                {
                    "policy": pt["policy"],
                    "lambda": pt["lambda"],
                    "threshold": pt["threshold"],
                    "routed_quality": pt["routed_quality"],
                    "quality_drop": pt["quality_drop"],
                    "offload_rate": pt["offload_rate"],
                    "cost_savings_pct": pt["cost_savings_pct"],
                    "routed_shares": pt["routed_shares"],
                }
                for pt in frontier
            ]
            if len(report_rows) < SMALL_FOLD_WARNING_THRESHOLD:
                warnings.append(
                    f"Small report fold ({len(report_rows)} complete prompts < {SMALL_FOLD_WARNING_THRESHOLD}): "
                    "held-out quality_drop and its 95% bootstrap CI have high variance and may look degenerate."
                )
            if warning := quality_resolution_warning("Report", report_rows, self.candidates, self.max_quality_drop):
                warnings.append(warning)
            if summary["quality_drop"] > self.max_quality_drop + 1e-9:
                choice_label = "lambda" if policy == "utility" else "threshold"
                warnings.append(
                    f"On the {len(report_rows)} held-out report prompts the router loses {summary['quality_drop']:.3g} quality, "
                    f"more than max_quality_drop={self.max_quality_drop:g}: the {choice_label} was chosen on {len(select_rows)} other "
                    "prompts and doesn't hold yet. Train on more scored prompts before relying on it."
                )
        else:
            warnings.append("The report fold has no prompts scored for every candidate: pareto_summary is null.")

        candidate_breakdown: dict[str, dict[str, Any]] = {}
        for m in self.candidates:
            obs_m = [(p[m], s[m]) for p, s in report_rows_all if m in s]
            rc = routed_counts[m]
            candidate_breakdown[m] = {
                "routed_share": (rc / len(report_rows)) if report_rows else None,
                "routed_count": rc,
                "mean_quality": (sum(s[m] for _, s in report_rows) / len(report_rows)) if report_rows else None,
                "routed_quality": (routed_score_sums[m] / rc) if rc > 0 else None,
                "mean_cost_usd": self.costs[m] if self.costs is not None else None,
                "mean_predicted_prob": (sum(p for p, _ in obs_m) / len(obs_m)) if obs_m else None,
                "temperature": temperatures[m],
                "ece": expected_calibration_error([p for p, _ in obs_m], [y for _, y in obs_m]),
            }

        observed = [(p[m], s[m]) for p, s in report_rows_all for m in self.candidates if m in s]
        summary["ece"] = expected_calibration_error([o[0] for o in observed], [o[1] for o in observed])

        trunc_stats = compute_truncation_stats(self._raw_token_lengths, self.max_len)
        if trunc_stats["truncated_pct"] > TRUNCATION_WARNING_THRESHOLD:
            warnings.append(
                f"{trunc_stats['truncated_prompts']}/{trunc_stats['total_prompts']} prompts "
                f"({trunc_stats['truncated_pct']:.1%}) exceeded max_seq_len={self.max_len} and were "
                "left-truncated; consider increasing max_seq_len."
            )

        selection_eval_loss = self._fold_loss(self.select_fold) if self.select_fold else None
        heldout_eval_loss = self._fold_loss(self.report_fold) if self.report_fold else None
        routes_any = (lam is not None) if policy == "utility" else (threshold != NEVER)
        return {
            "eval_examples": len(report_rows),
            "selection_examples": len(self.select_fold),
            "candidates": self.candidates,
            "fallback_model": self.fallback,
            "fallback_quality": fallback_quality,
            "routes_any_traffic": routes_any,
            "eval_loss": heldout_eval_loss,
            "selection_eval_loss": selection_eval_loss,
            "heldout_eval_loss": heldout_eval_loss,
            "pareto_summary": summary,
            "candidate_breakdown": candidate_breakdown,
            "baselines": baselines,
            "pareto_curve": curve,
            "truncation_stats": trunc_stats,
            "head_fit": self.head_fit,
            "router": self._router_section(report_rows_all, len(report_rows)),
            "warnings": warnings,
        }

    def _router_section(self, report_rows: list[tuple[dict[str, float], dict[str, float]]], complete: int) -> dict[str, Any]:
        """``eval_report.router`` (run report contract v1): backbone, head, data, training, calibration."""
        folds = (self.train, self.select_fold, self.report_fold)
        masked = sum(len(self.candidates) - len(it["scores"]) for items in folds for it in items)
        return {
            "version": 1,
            "backbone": {
                "model": self.resolved.model_id,
                "revision": self.resolved.revision,
                "layer": self.layer,
                "frozen": True,
                "max_seq_len": self.max_len,
            },
            "head": self.head.config(),
            "data": {
                "records": self.records_read,
                "prompts": {"train": len(self.train), "selection": len(self.select_fold), "report": len(self.report_fold)},
                "skipped": {reason: self.skipped.get(reason, 0) for reason in ("no_prompt", "unscored", "not_a_candidate")},
                "masked_pairs": masked,
                "complete_report_prompts": complete,
            },
            "training": self.head_training,
            "calibration": {
                "all": calibration_bins([(p[m], s[m]) for p, s in report_rows for m in self.candidates if m in s]),
                "candidates": {
                    m: calibration_bins([(p[m], s[m]) for p, s in report_rows if m in s]) for m in self.candidates
                },
            },
        }

    def report_examples(self) -> list[dict[str, Any]]:
        """Held-out run examples (run report contract v1, at most EXAMPLE_LIMIT, size-bounded): the
        report fold, then the selection fold, each in an order fixed by the split seed."""
        temperatures = self.calibration["temperatures"]
        threshold = self.calibration.get("threshold")
        lam = self.calibration.get("lambda")
        utility = self.calibration.get("policy") == "utility" and self.costs is not None
        examples: list[dict[str, Any]] = []
        total = 0
        for fold, items in (("report", self.report_fold), ("selection", self.select_fold)):
            order = list(range(len(items)))
            random.Random(self.spec.split.seed).shuffle(order)
            order = order[: max(0, EXAMPLE_LIMIT - len(examples))]
            chosen = [items[i] for i in order]
            for item, (probs, scores) in zip(chosen, self._calibrated_rows(chosen, temperatures)):
                pick = (
                    route_utility(probs, self.order, self.fallback, self.costs, lam)
                    if utility and self.costs is not None
                    else route(probs, self.order, self.fallback, NEVER if threshold is None else threshold)
                )
                complete = all(m in scores for m in self.candidates)
                messages, truncated = _bounded_messages(item["prompt"])
                example = {
                    "id": f"e{len(examples)}",
                    "record_id": item.get("record_id"),
                    "session_id": item.get("session_id"),
                    "fold": fold,
                    "messages": messages,
                    "truncated": truncated,
                    "router": {
                        "scores": dict(scores),
                        "probabilities": probs,
                        "pick": pick,
                        "oracle": oracle_pick(scores, self.order, self.fallback, self.costs) if complete else None,
                        "quality_kept": (scores[pick] >= scores[self.fallback]) if pick in scores and self.fallback in scores else None,
                        "cheaper": (self.costs[pick] < self.costs[self.fallback]) if self.costs is not None else None,
                    },
                    "decision": None,
                }
                size = len(json.dumps(example, ensure_ascii=False).encode())
                while size > EXAMPLE_MAX_BYTES and len(example["messages"]) > 1:
                    example["messages"] = example["messages"][1:]
                    example["truncated"] = True
                    size = len(json.dumps(example, ensure_ascii=False).encode())
                if size > EXAMPLE_MAX_BYTES or total + size > EXAMPLES_MAX_BYTES:
                    continue
                total += size
                examples.append(example)
        return examples

    def fingerprint(self) -> str:
        """The router's contract fingerprint (docs/ARTIFACT_FORMATS.md): SHA-256 of the canonical JSON
        ``{"candidates": sorted, "fallback": ...}``, as the SDKs compute it to check a deployed router."""
        canonical = json.dumps(
            {"candidates": sorted(self.candidates), "fallback": self.fallback},
            sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    def router_config(self) -> dict[str, Any]:
        policy = self.calibration.get("policy", "threshold")
        if policy == "utility":
            rule = (
                "route to argmax_m (sigmoid(logit_m / temperatures[m]) - lambda * pricing[m]) over "
                "route_order + [fallback_model] (tie-break: cheaper cost, fallback_model, route_order); "
                "lambda null = never offload"
            )
        else:
            rule = (
                "route to the first model in route_order whose calibrated success probability "
                "sigmoid(logit_m / temperatures[m]) >= threshold, else fallback_model; threshold null = never offload"
            )
        return {
            "format": self.artifact_format,
            "format_version": FORMAT_VERSIONS[self.artifact_format],
            "candidates": self.candidates,
            "route_order": self.order,
            "fallback_model": self.fallback,
            "pricing": self.costs,
            "fingerprint": self.fingerprint(),
            "max_quality_drop": self.max_quality_drop,
            "rule": rule,
            **self.calibration,
            **self.backbone_manifest(),
            "head_file": self.head_file,
        }

    def render_sha256(self) -> str:
        """SHA-256 of ``RENDER_PROBE`` rendered as this run renders prompts (see ``_encode``)."""
        digest = hashlib.sha256()
        for index, messages in enumerate(RENDER_PROBE):
            rendered = self.render(list(messages), f"probe-{index}", train_on="last", thinking="auto", **self.chat_template_kwargs())
            digest.update(rendered.text.encode() + b"\x1e")
        return digest.hexdigest()

    def backbone_manifest(self) -> dict[str, Any]:
        serving = ROUTER_SERVING_REVISION if self.spec.model.strip().lower() == ROUTER_BASE_MODEL else None
        return {
            **super().backbone_manifest(),
            "layer": self.layer,
            "head": self.head.config(),
            "serving_revision": serving,
            "render_sha256": self.render_sha256(),
        }

    def export(self, directory: Path, params: dict[str, Any] | None = None) -> None:
        self.export_backbone(directory, params)
        (directory / "router_config.json").write_text(json.dumps(self.router_config(), indent=2, sort_keys=True))

    def manifest(self) -> dict[str, Any]:
        return {
            **self.backbone_manifest(),
            "candidates": self.candidates,
            "fallback_model": self.fallback,
            "fingerprint": self.fingerprint(),
        }


class RouterRunner(RecipeRunner):
    kind = "router"

    def split_strategy(self, spec: TrainSpec) -> str:
        return spec.split.strategy

    def prepare_records(self, spec: TrainSpec, records: Sequence[dict[str, Any]]) -> Sequence[dict[str, Any]]:
        check_router_spec(spec)
        return prepare_router_records(records, spec.split.strategy)

    def build_task(self, spec, train, held_out, workdir, base):  # type: ignore[no-untyped-def]
        return RouterTask(spec, train, held_out, workdir)
