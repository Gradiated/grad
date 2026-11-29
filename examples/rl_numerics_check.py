"""Sampler-vs-trainer KL and token entropy diagnostic check.

Before launching a long RL run, verify that the sampler's reported ``sampling_logprobs`` match
``trainer.forward(..., temperature=...)`` within tight numerical tolerance and inspect top-K
token entropy via ``top_logprobs``.

Usage:
    python examples/rl_numerics_check.py --dry-run
    GRADIATED_API_KEY=... python examples/rl_numerics_check.py --model qwen/qwen3-8b
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import grad
from grad import Batch, Datum, Grad
from grad.trainers import _values


def compute_top_k_entropy(top_logprobs: list[list[dict[str, Any]]]) -> float:
    """Lower-bound mean per-token Shannon entropy (nats) from returned ``top_logprobs``."""
    if not top_logprobs:
        return 0.0
    entropies: list[float] = []
    for entries in top_logprobs:
        h = 0.0
        for item in entries:
            lp = float(item["logprob"])
            p = math.exp(lp)
            if p > 0.0:
                h -= p * lp
        entropies.append(h)
    return sum(entropies) / len(entropies)


def check_sampler_trainer_alignment(
    trainer: Any,
    prompts: list[list[dict[str, Any]]],
    *,
    temperature: float = 1.0,
    max_tokens: int = 32,
    top_logprobs: int = 5,
    max_allowed_diff: float = 0.05,
) -> dict[str, float]:
    """Sample from ``trainer``, recompute logprobs via ``forward``, and compute KL/diff/entropy."""
    sample_res = trainer.sample(
        prompts,
        max_tokens=max_tokens,
        num_samples=1,
        temperature=temperature,
        top_p=1.0,
        top_logprobs=top_logprobs,
    ).result()

    datums: list[Datum] = []
    entropies: list[float] = []
    for sp in sample_res.results:
        prompt_toks = [int(t) for t in _values(sp.prompt_tokens)]
        for smp in sp.samples:
            comp_toks = [int(t) for t in _values(smp.tokens)]
            comp_lps = [float(x) for x in _values(smp.logprobs)]
            datums.append(
                Datum(
                    tokens=prompt_toks + comp_toks,
                    weights=[0.0] * len(prompt_toks) + [1.0] * len(comp_toks),
                    sampling_logprobs=[0.0] * len(prompt_toks) + comp_lps,
                    advantages=[0.0] * (len(prompt_toks) + len(comp_toks)),
                )
            )
            if smp.top_logprobs:
                entropies.append(compute_top_k_entropy(smp.top_logprobs))

    batch = Batch(datums, temperature=temperature)
    recomputed = grad.recompute_logprobs(trainer, batch, weights="current")

    diffs: list[float] = []
    for orig, fresh in zip(batch, recomputed):
        w = _values(orig.weights)
        s_lp = _values(orig.sampling_logprobs)
        t_lp = _values(fresh.sampling_logprobs)
        for wi, slp, tlp in zip(w, s_lp, t_lp):
            if float(wi) != 0.0:
                diffs.append(float(slp) - float(tlp))

    n = len(diffs)
    kl_mean = sum(diffs) / n if n else 0.0
    kl_v2 = 0.5 * sum(d * d for d in diffs) / n if n else 0.0
    max_abs = max((abs(d) for d in diffs), default=0.0)
    mean_entropy = sum(entropies) / len(entropies) if entropies else 0.0
    passed = 1.0 if max_abs <= max_allowed_diff else 0.0

    return {
        "tokens_checked": float(n),
        "kl_sample_train": kl_mean,
        "kl_sample_train_v2": kl_v2,
        "sample_train_max_diff": max_abs,
        "top_k_entropy_nats": mean_entropy,
        "passed": passed,
    }


def run_dry_run() -> dict[str, float]:
    """Run the numerics check offline with a deterministic fake Trainer."""
    from grad.trainers import ForwardResult, Sample, SampledPrompt, SampleResult

    class _Resolved:
        def __init__(self, value: Any) -> None:
            self._v = value

        def result(self) -> Any:
            return self._v

    class _FakeTrainer:
        def sample(self, prompts: Any, **_kw: Any) -> _Resolved:
            top_lp = [
                [{"token_id": 10, "logprob": -0.35}, {"token_id": 11, "logprob": -1.5}],
                [{"token_id": 12, "logprob": -0.25}, {"token_id": 13, "logprob": -1.8}],
            ]
            return _Resolved(
                SampleResult(
                    results=[
                        SampledPrompt(
                            prompt_tokens=[1, 2, 3],
                            samples=[
                                Sample(
                                    tokens=[10, 12],
                                    logprobs=[-0.35, -0.25],
                                    top_logprobs=top_lp,
                                    text="ok",
                                    finish_reason="stop",
                                )
                            ],
                        )
                        for _ in prompts
                    ]
                )
            )

        def forward(self, data: Any, weights: str = "current", temperature: float = 1.0) -> _Resolved:
            # Tiny 1e-4 simulated bf16 kernel drift
            return _Resolved(ForwardResult(logprobs=[[0.0, 0.0, 0.0, -0.3501, -0.2499] for _ in data]))

    report = check_sampler_trainer_alignment(
        _FakeTrainer(),
        [[{"role": "user", "content": "Say hello."}]],
        temperature=1.0,
    )
    print(f"[dry-run] RL numerics check OK: {report}")
    return report


def run_live(args: argparse.Namespace) -> None:
    client = Grad()
    prompts = [
        [{"role": "user", "content": "Count from 1 to 5."}],
        [{"role": "user", "content": "Name three prime numbers."}],
    ]
    with client.trainers.create(model=args.model, name="rl-numerics-check", max_cost_usd=args.max_cost_usd) as trainer:
        report = check_sampler_trainer_alignment(
            trainer,
            prompts,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_allowed_diff=args.max_diff,
        )
        print(report)
        if report["passed"] < 1.0:
            raise SystemExit(f"Sampler-vs-trainer max diff {report['sample_train_max_diff']:.5f} exceeded {args.max_diff}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sampler-vs-trainer KL and entropy diagnostic check.")
    parser.add_argument("--dry-run", action="store_true", help="Run an offline smoke test.")
    parser.add_argument("--model", default="qwen/qwen3-8b")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--max-diff", type=float, default=0.05)
    parser.add_argument("--max-cost-usd", type=float, default=5.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        run_dry_run()
    else:
        run_live(args)


if __name__ == "__main__":
    main()
