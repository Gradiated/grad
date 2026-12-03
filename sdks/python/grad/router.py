"""Zero-dependency router policy evaluation, inference routing, and Pareto calibration."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeAlias

PolicyKind: TypeAlias = Literal["utility", "threshold"]
RouterRow: TypeAlias = tuple[Mapping[str, float], Mapping[str, float]] | Mapping[str, Any]

_NEVER = math.inf
_UNSET: Any = object()


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _validate_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number.")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a positive finite number.")
    return out


def _validate_non_negative_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number.")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number.")
    return out


def _normalize_costs(costs: Mapping[str, float]) -> dict[str, float]:
    return {str(k): _validate_non_negative_finite(v, f"pricing[{k!r}]") for k, v in costs.items()}


def _unpack_rows(rows: Sequence[RouterRow]) -> list[tuple[dict[str, float], dict[str, float]]]:
    out: list[tuple[dict[str, float], dict[str, float]]] = []
    for row in rows:
        if isinstance(row, Mapping):
            probs_raw = row.get("probs")
            scores_raw = row.get("scores")
            if not isinstance(probs_raw, Mapping) or not isinstance(scores_raw, Mapping):
                raise ValueError("Mapping row must contain 'probs' and 'scores' mappings.")
            out.append(
                (
                    {str(k): float(v) for k, v in probs_raw.items()},
                    {str(k): float(v) for k, v in scores_raw.items()},
                )
            )
        else:
            probs_raw, scores_raw = row
            out.append(
                (
                    {str(k): float(v) for k, v in probs_raw.items()},
                    {str(k): float(v) for k, v in scores_raw.items()},
                )
            )
    return out


def _validate_prob(value: Any, model: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Probability for {model!r} must be a finite number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Probability for {model!r} must be a finite number, got {value!r}.")
    return fval


def _route_threshold(
    probs: Mapping[str, float],
    order: Sequence[str],
    fallback: str,
    threshold: float,
) -> str:
    if isinstance(threshold, bool) or math.isnan(float(threshold)) or float(threshold) == -math.inf:
        raise ValueError(f"threshold must be a finite number (or +inf for never offload), got {threshold!r}.")
    for model in order:
        if _validate_prob(probs[model], model) >= threshold:
            return model
    return fallback


def _route_utility(
    probs: Mapping[str, float],
    order: Sequence[str],
    fallback: str,
    costs: Mapping[str, float],
    lam: float | None,
) -> str:
    if lam is None:
        return fallback
    pool = [*order, fallback]
    validated = {m: _validate_prob(probs[m], m) for m in pool}
    order_idx = {m: i for i, m in enumerate(order)}
    return max(
        pool,
        key=lambda m: (
            validated[m] - lam * costs[m],
            -costs[m],
            1 if m == fallback else 0,
            -order_idx.get(m, len(order)),
        ),
    )


def _prompt_upper_envelope(
    probs: Mapping[str, float],
    pool: Sequence[str],
    costs: Mapping[str, float],
    fallback: str,
    order_idx: Mapping[str, int],
) -> list[tuple[str, float]]:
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


def _utility_sweep_points(
    rows: list[tuple[dict[str, float], dict[str, float]]],
    order: Sequence[str],
    fallback: str,
    costs: Mapping[str, float],
    candidates: Sequence[str],
) -> list[dict[str, Any]]:
    pool = [*order, fallback]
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
            "quality": fallback_q,
            "routed_quality": fallback_q,
            "fallback_quality": fallback_q,
            "quality_drop": 0.0,
            "offload_rate": 0.0,
            "cost_savings_pct": 0.0 if fallback_cost > 0.0 else None,
            "routed_shares": {m: (1.0 if m == fallback else 0.0) for m in candidates},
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
    counts = {m: 0 for m in candidates}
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
        savings = (1.0 - mean_c / fallback_cost) if fallback_cost > 0.0 else None
        points.append(
            {
                "policy": "utility",
                "lambda": lam,
                "threshold": None,
                "quality": mean_q,
                "routed_quality": mean_q,
                "fallback_quality": fallback_q,
                "quality_drop": drop,
                "offload_rate": offloaded / n,
                "cost_savings_pct": savings,
                "routed_shares": {m: counts[m] / n for m in candidates},
            }
        )
    return points


def _pareto_frontier(
    points: list[dict[str, Any]],
    *,
    use_cost: bool,
    max_points: int | None = None,
) -> list[dict[str, Any]]:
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
        if max_points <= 1:
            return frontier[:max_points]
        idxs = sorted({round(i * (len(frontier) - 1) / (max_points - 1)) for i in range(max_points)})
        frontier = [frontier[i] for i in idxs]
    return frontier


class RouterPolicy:
    """Zero-dependency routing policy loaded from a router bundle's ``router_config.json``."""

    def __init__(
        self,
        *,
        candidates: Sequence[str],
        route_order: Sequence[str],
        fallback_model: str,
        policy: PolicyKind = "threshold",
        lambda_: float | None = None,
        threshold: float | None = None,
        temperature: float = 1.0,
        temperatures: Mapping[str, float] | None = None,
        pricing: Mapping[str, float] | None = None,
        max_quality_drop: float | None = None,
        calibrated: bool = False,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        cands = tuple(str(m) for m in candidates)
        if not cands:
            raise ValueError("candidates must be non-empty.")
        fb = str(fallback_model)
        if fb not in cands:
            raise ValueError(f"fallback_model {fb!r} must be in candidates {list(cands)!r}.")
        if policy not in ("utility", "threshold"):
            raise ValueError(f"Unsupported router policy {policy!r}; expected 'utility' or 'threshold'.")
        temp = _validate_positive_finite(temperature, "temperature")
        per_temp: dict[str, float] = {m: temp for m in cands}
        if temperatures is not None:
            for m, t in temperatures.items():
                per_temp[str(m)] = _validate_positive_finite(t, f"temperatures[{m!r}]")
        lam_val = _validate_non_negative_finite(lambda_, "lambda") if lambda_ is not None else None
        th_val: float | None = None
        if threshold is not None:
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
                raise ValueError("threshold must be a finite number or None.")
            th_val = float(threshold)
        costs_val = _normalize_costs(pricing) if pricing is not None else None

        self.candidates: tuple[str, ...] = cands
        self.route_order: tuple[str, ...] = tuple(str(m) for m in route_order)
        self.fallback_model: str = fb
        self.policy: PolicyKind = policy
        self.lambda_: float | None = lam_val
        self.threshold: float | None = th_val
        self.temperature: float = temp
        self.temperatures: dict[str, float] = per_temp
        self.pricing: dict[str, float] | None = costs_val
        self.max_quality_drop: float | None = float(max_quality_drop) if max_quality_drop is not None else None
        self.calibrated: bool = bool(calibrated)
        self.config: dict[str, Any] = dict(config) if config is not None else {}

    @classmethod
    def from_config(cls, config_or_path: Mapping[str, Any] | str | Path) -> RouterPolicy:
        """Load a ``RouterPolicy`` from a config dict, ``router_config.json`` path, or unpacked bundle directory."""
        if isinstance(config_or_path, (str, Path)):
            path = Path(config_or_path)
            if path.is_dir():
                path = path / "router_config.json"
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, Mapping):
                raise ValueError(f"{path} must contain a JSON object.")
            cfg: Mapping[str, Any] = raw
        elif isinstance(config_or_path, Mapping):
            cfg = config_or_path
        else:
            raise TypeError("config_or_path must be a mapping, str, or Path.")

        candidates_raw = cfg.get("candidates")
        if not isinstance(candidates_raw, Sequence) or isinstance(candidates_raw, (str, bytes)) or not candidates_raw:
            raise ValueError("router_config must include a non-empty 'candidates' list.")
        candidates = [str(m) for m in candidates_raw]
        fallback_raw = cfg.get("fallback_model")
        if not isinstance(fallback_raw, str) or not fallback_raw:
            raise ValueError("router_config must include 'fallback_model'.")
        order_raw = cfg.get("route_order")
        if order_raw is None:
            route_order = [m for m in candidates if m != fallback_raw]
        elif isinstance(order_raw, Sequence) and not isinstance(order_raw, (str, bytes)):
            route_order = [str(m) for m in order_raw]
        else:
            raise ValueError("'route_order' must be a list of candidate names.")

        policy_raw = cfg.get("policy", "threshold")
        if policy_raw not in ("utility", "threshold"):
            raise ValueError(f"Unsupported router policy {policy_raw!r}; expected 'utility' or 'threshold'.")
        policy: PolicyKind = "utility" if policy_raw == "utility" else "threshold"

        pricing_raw = cfg.get("pricing")
        pricing: Mapping[str, float] | None = None
        if pricing_raw is not None:
            if not isinstance(pricing_raw, Mapping):
                raise ValueError("'pricing' must be a mapping or null.")
            pricing = pricing_raw

        temps_raw = cfg.get("temperatures")
        temperatures: Mapping[str, float] | None = None
        if temps_raw is not None:
            if not isinstance(temps_raw, Mapping):
                raise ValueError("'temperatures' must be a mapping.")
            temperatures = temps_raw

        return cls(
            candidates=candidates,
            route_order=route_order,
            fallback_model=fallback_raw,
            policy=policy,
            lambda_=cfg.get("lambda"),
            threshold=cfg.get("threshold"),
            temperature=cfg.get("temperature", 1.0),
            temperatures=temperatures,
            pricing=pricing,
            max_quality_drop=cfg.get("max_quality_drop"),
            calibrated=bool(cfg.get("calibrated", False)),
            config=cfg,
        )

    def _effective_costs(self, costs: Mapping[str, float] | None) -> dict[str, float] | None:
        if costs is not None:
            return _normalize_costs(costs)
        return self.pricing

    def _require_complete_costs(self, costs: Mapping[str, float] | None) -> dict[str, float]:
        eff = self._effective_costs(costs)
        if eff is None:
            raise ValueError("Utility routing requires per-candidate pricing/costs.")
        missing = [m for m in (*self.route_order, self.fallback_model) if m not in eff]
        if missing:
            raise ValueError(f"Missing costs for candidates: {missing}.")
        return eff

    def probabilities(self, logits: Sequence[float] | Mapping[str, float]) -> dict[str, float]:
        """Convert raw head logits into calibrated per-candidate probabilities."""
        if isinstance(logits, Mapping):
            missing = [m for m in self.candidates if m not in logits]
            if missing:
                raise KeyError(f"Missing logits for candidates: {missing}.")
            return {
                m: _sigmoid(float(logits[m]) / self.temperatures.get(m, self.temperature))
                for m in self.candidates
            }
        if len(logits) != len(self.candidates):
            raise ValueError(f"Expected {len(self.candidates)} logits, got {len(logits)}.")
        return {
            m: _sigmoid(float(z) / self.temperatures.get(m, self.temperature))
            for m, z in zip(self.candidates, logits)
        }

    def route(
        self,
        probs: Mapping[str, float],
        *,
        lambda_: float | None = _UNSET,
        threshold: float | None = _UNSET,
        costs: Mapping[str, float] | None = None,
    ) -> str:
        """Choose the target model for one prompt given calibrated probabilities.

        Passing ``lambda_=None`` or ``threshold=None`` explicitly selects never-offload
        (always return ``fallback_model``), matching :meth:`choose_lambda`. Omit both
        to use the policy's configured operating point.
        """
        has_lam = lambda_ is not _UNSET
        has_th = threshold is not _UNSET
        if has_lam and has_th:
            raise ValueError("Pass at most one of lambda_ or threshold.")

        if has_th:
            if threshold is None:
                return self.fallback_model
            return _route_threshold(probs, self.route_order, self.fallback_model, float(threshold))

        if has_lam:
            if lambda_ is None:
                return self.fallback_model
            lam = _validate_non_negative_finite(lambda_, "lambda_")
            eff_costs = self._require_complete_costs(costs)
            return _route_utility(probs, self.route_order, self.fallback_model, eff_costs, lam)

        return self._route_configured(probs, self.route_order, self.fallback_model, costs)

    def _route_configured(
        self,
        probs: Mapping[str, float],
        order: Sequence[str],
        fallback: str,
        costs: Mapping[str, float] | None = None,
    ) -> str:
        if self.policy == "utility":
            if self.lambda_ is None:
                return fallback
            policy_costs = self._effective_costs(costs)
            if policy_costs is None:
                return fallback
            missing = [m for m in (*order, fallback) if m not in policy_costs]
            if missing:
                raise ValueError(f"Missing costs for candidates: {missing}.")
            return _route_utility(probs, order, fallback, policy_costs, self.lambda_)

        if self.threshold is None:
            return fallback
        return _route_threshold(probs, order, fallback, self.threshold)

    def decide(
        self,
        logits: Sequence[float] | Mapping[str, float],
        *,
        allowed: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Apply the configured policy to raw head logits, optionally over a subset of candidates.

        Returns ``{"choice", "confidence", "probabilities"}``: ``probabilities`` holds each allowed
        candidate's calibrated success probability (independent, not a distribution) in the order
        given, and ``confidence`` is the chosen candidate's. This is what Gradiated Cloud's router
        runtime answers a SystemOne ``choice`` question with.

        With ``allowed`` a strict subset, the policy runs over ``route_order`` restricted to it. The
        fallback stays ``fallback_model`` when allowed; otherwise it is the allowed candidate with
        the highest probability (ties: lower price, then candidate order). The trained ``lambda``
        or ``threshold`` applies unchanged.
        """
        probs = self.probabilities(logits)
        names = list(self.candidates) if allowed is None else [str(m) for m in allowed]
        if not names:
            raise ValueError("allowed must name at least one candidate.")
        if len(set(names)) != len(names):
            raise ValueError("allowed must not repeat a candidate.")
        unknown = [m for m in names if m not in probs]
        if unknown:
            raise ValueError(f"Unknown candidates {unknown}; this router was trained on {list(self.candidates)}.")

        offered = set(names)
        if offered == set(self.candidates):
            choice = self.route(probs)
        elif len(names) == 1:
            choice = names[0]
        else:
            if self.fallback_model in offered:
                fallback = self.fallback_model
            else:
                price = self.pricing or {}
                index = {m: i for i, m in enumerate(self.candidates)}
                fallback = max(names, key=lambda m: (probs[m], -price.get(m, 0.0), -index[m]))
            order = [m for m in self.route_order if m in offered and m != fallback]
            choice = self._route_configured(probs, order, fallback)
        return {
            "choice": choice,
            "confidence": probs[choice],
            "probabilities": {m: probs[m] for m in names},
        }

    def evaluate(
        self,
        rows: Sequence[RouterRow],
        *,
        lambda_: float | None = _UNSET,
        threshold: float | None = _UNSET,
        costs: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Evaluate routing metrics across rows of ``(probs, scores)`` or ``{'probs': ..., 'scores': ...}``."""
        unpacked = _unpack_rows(rows)
        if not unpacked:
            return {
                "quality": None,
                "routed_quality": None,
                "fallback_quality": None,
                "quality_drop": None,
                "offload_rate": None,
                "cost_savings_pct": None,
                "routed_shares": {m: 0.0 for m in self.candidates},
            }

        eff_costs = self._effective_costs(costs)
        pool = (*self.route_order, self.fallback_model)
        has_all_costs = eff_costs is not None and all(m in eff_costs for m in pool)

        routed_q = 0.0
        fallback_q = 0.0
        deltas = 0.0
        offloaded = 0
        routed_cost = 0.0
        counts = {m: 0 for m in self.candidates}
        for probs, scores in unpacked:
            chosen = self.route(probs, lambda_=lambda_, threshold=threshold, costs=eff_costs)
            routed_q += scores[chosen]
            fallback_q += scores[self.fallback_model]
            deltas += scores[self.fallback_model] - scores[chosen]
            offloaded += int(chosen != self.fallback_model)
            counts[chosen] = counts.get(chosen, 0) + 1
            if has_all_costs and eff_costs is not None:
                routed_cost += eff_costs[chosen]

        n = len(unpacked)
        mean_q = routed_q / n
        mean_fb = fallback_q / n
        savings: float | None = None
        if has_all_costs and eff_costs is not None and eff_costs[self.fallback_model] > 0.0:
            savings = 1.0 - (routed_cost / n) / eff_costs[self.fallback_model]

        return {
            "quality": mean_q,
            "routed_quality": mean_q,
            "fallback_quality": mean_fb,
            "quality_drop": deltas / n,
            "offload_rate": offloaded / n,
            "cost_savings_pct": savings,
            "routed_shares": {m: counts[m] / n for m in self.candidates},
        }

    def sweep(
        self,
        rows: Sequence[RouterRow],
        *,
        costs: Mapping[str, float] | None = None,
        max_quality_drop: float | None = None,
        max_points: int | None = None,
    ) -> list[dict[str, Any]]:
        """Compute the deduplicated Pareto frontier across exact breakpoints (utility) or thresholds."""
        unpacked = _unpack_rows(rows)
        if not unpacked:
            return []

        eff_costs = self._effective_costs(costs)
        if self.policy == "utility":
            complete_costs = self._require_complete_costs(eff_costs)
            raw_points = _utility_sweep_points(
                unpacked, self.route_order, self.fallback_model, complete_costs, self.candidates
            )
            use_cost = True
        else:
            thresholds = sorted({p[m] for p, _ in unpacked for m in self.route_order} | {_NEVER}, reverse=True)
            raw_points = []
            for th in thresholds:
                res = self.evaluate(unpacked, threshold=th, costs=eff_costs)
                raw_points.append(
                    {
                        "policy": "threshold",
                        "lambda": None,
                        "threshold": None if th == _NEVER else th,
                        **res,
                    }
                )
            use_cost = eff_costs is not None

        frontier = _pareto_frontier(raw_points, use_cost=use_cost, max_points=max_points)
        if max_quality_drop is not None:
            frontier = [pt for pt in frontier if float(pt["quality_drop"]) <= max_quality_drop + 1e-12]
        return frontier

    def choose_lambda(
        self,
        rows: Sequence[RouterRow],
        *,
        max_quality_drop: float,
        costs: Mapping[str, float] | None = None,
    ) -> float | None:
        """Select the exact utility lambda maximizing cost savings within ``max_quality_drop``."""
        unpacked = _unpack_rows(rows)
        complete_costs = self._require_complete_costs(costs)
        if not unpacked or complete_costs[self.fallback_model] <= 0.0:
            return None

        best_lam: float | None = None
        best_savings = 0.0
        best_drop = 0.0
        for pt in _utility_sweep_points(
            unpacked, self.route_order, self.fallback_model, complete_costs, self.candidates
        ):
            lam = pt["lambda"]
            if lam is None:
                continue
            drop = float(pt["quality_drop"])
            savings = pt["cost_savings_pct"]
            if drop > max_quality_drop + 1e-12 or savings is None or float(savings) <= 1e-12:
                continue
            sav = float(savings)
            if best_lam is None or sav > best_savings + 1e-12:
                best_lam, best_savings, best_drop = float(lam), sav, drop
            elif abs(sav - best_savings) <= 1e-12:
                if drop < best_drop - 1e-12 or (abs(drop - best_drop) <= 1e-12 and float(lam) < best_lam):
                    best_lam, best_savings, best_drop = float(lam), sav, drop
        return best_lam
