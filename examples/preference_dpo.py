"""Direct Preference Optimization (DPO) on the interactive Trainer API.

Computes exact per-token DPO gradients using ``trainer.forward(..., weights="initial")`` and
``losses.Linear()`` — zero PyTorch required on the client machine (and works identically with
``losses.CustomLoss`` when ``grad-sdk[torch]`` is installed).

DPO objective for one pair ``(y_w, y_l)``:
    ``margin = beta * ((logp_pi(y_w) - logp_ref(y_w)) - (logp_pi(y_l) - logp_ref(y_l)))``
    ``L = -log(sigmoid(margin))``
    ``dL / d(logp_pi(y_w_t)) = -beta * (1 - sigmoid(margin))``  (for trained tokens in ``y_w``)
    ``dL / d(logp_pi(y_l_t)) = +beta * (1 - sigmoid(margin))``  (for trained tokens in ``y_l``)

Usage:
    python examples/preference_dpo.py --dry-run
    GRADIATED_API_KEY=... python examples/preference_dpo.py --model qwen/qwen3-8b --beta 0.1
"""

from __future__ import annotations

import argparse
import math
from typing import Any

from grad import Datum, Grad, PreferencePair, losses, optim
from grad.trainers import _values

SAMPLE_PAIRS: list[PreferencePair] = [
    PreferencePair(
        prompt="How do I check listening TCP ports on Linux?",
        chosen="Run `ss -tulpn` to list listening TCP/UDP sockets and owning processes.",
        rejected="You should reboot your router and reinstall the kernel.",
    ),
    PreferencePair(
        prompt="Why does Python have a `with` statement?",
        chosen="Context managers guarantee deterministic resource cleanup (files, locks, sockets) even when exceptions occur.",
        rejected="It is an obsolete alias for `if`.",
    ),
]


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _pair_to_chats(pair: PreferencePair) -> tuple[dict[str, Any], dict[str, Any]]:
    prompt_msgs = [{"role": "user", "content": pair.prompt}] if isinstance(pair.prompt, str) else list(pair.prompt)
    chosen_msgs = [{"role": "assistant", "content": pair.chosen}] if isinstance(pair.chosen, str) else list(pair.chosen)
    rejected_msgs = [{"role": "assistant", "content": pair.rejected}] if isinstance(pair.rejected, str) else list(pair.rejected)
    return (
        {"messages": [*prompt_msgs, *chosen_msgs], "train_on": "last"},
        {"messages": [*prompt_msgs, *rejected_msgs], "train_on": "last"},
    )


def dpo_step(
    trainer: Any,
    pairs: list[PreferencePair],
    *,
    beta: float = 0.1,
    ref_weights: str = "initial",
    optimizer: Any = None,
) -> dict[str, float]:
    """Run one exact DPO update step on ``trainer`` via ``forward`` + ``losses.Linear()``."""
    chats: list[dict[str, Any]] = []
    for pair in pairs:
        chosen_chat, rejected_chat = _pair_to_chats(pair)
        chats.extend([chosen_chat, rejected_chat])

    rendered = trainer.render(chats).result().data
    base_datums = [
        Datum(tokens=list(_values(r.tokens)), weights=list(_values(r.weights)), media=list(r.media) if r.media else None)
        for r in rendered
    ]

    ref_lps = trainer.forward(base_datums, weights=ref_weights).result().logprobs
    pol_lps = trainer.forward(base_datums, weights="current").result().logprobs

    linear_datums: list[Datum] = []
    losses_out: list[float] = []
    margins: list[float] = []
    n_pairs = len(pairs)

    for k in range(n_pairs):
        w_idx, l_idx = 2 * k, 2 * k + 1
        w_toks, w_mask = _values(base_datums[w_idx].tokens), _values(base_datums[w_idx].weights)
        l_toks, l_mask = _values(base_datums[l_idx].tokens), _values(base_datums[l_idx].weights)
        w_pol, w_ref = _values(pol_lps[w_idx]), _values(ref_lps[w_idx])
        l_pol, l_ref = _values(pol_lps[l_idx]), _values(ref_lps[l_idx])

        delta_w = sum((float(p) - float(r)) * float(m) for p, r, m in zip(w_pol, w_ref, w_mask))
        delta_l = sum((float(p) - float(r)) * float(m) for p, r, m in zip(l_pol, l_ref, l_mask))
        margin = beta * (delta_w - delta_l)
        prob = _sigmoid(margin)
        dpo_loss = -math.log(max(prob, 1e-12))
        grad_scale = (beta * (1.0 - prob)) / n_pairs

        # losses.Linear computes sum(coefficients * logprob), so d(loss)/d(logprob_t) = coefficients[t].
        w_coeffs = [-grad_scale * float(m) for m in w_mask]
        l_coeffs = [+grad_scale * float(m) for m in l_mask]
        w_coeffs[0] = 0.0
        l_coeffs[0] = 0.0

        linear_datums.append(Datum(tokens=w_toks, coefficients=w_coeffs, media=base_datums[w_idx].media))
        linear_datums.append(Datum(tokens=l_toks, coefficients=l_coeffs, media=base_datums[l_idx].media))
        losses_out.append(dpo_loss)
        margins.append(margin)

    fb = trainer.forward_backward(linear_datums, loss=losses.Linear())
    opt = trainer.optim_step(optim.AdamW(lr="auto", objective="dpo") if optimizer is None else optimizer)
    fb.result()
    opt_res = opt.result()
    return {
        "step": float(opt_res.step),
        "dpo_loss": sum(losses_out) / n_pairs,
        "mean_margin": sum(margins) / n_pairs,
        "accuracy": sum(1.0 for m in margins if m > 0) / n_pairs,
    }


def run_dry_run(beta: float = 0.1) -> dict[str, float]:
    """Verify DPO gradient construction offline using a fake Trainer."""
    from grad.trainers import ForwardBackwardResult, ForwardResult, OptimStepResult, RenderedDatum, RenderResult

    class _Resolved:
        def __init__(self, value: Any) -> None:
            self._v = value

        def result(self) -> Any:
            return self._v

    class _FakeTrainer:
        step = 0

        def render(self, data: Any) -> _Resolved:
            out = [RenderedDatum(tokens=[1, 2, 10, 11, 12], weights=[0.0, 0.0, 1.0, 1.0, 1.0]) for _ in data]
            return _Resolved(RenderResult(data=out))

        def forward(self, data: Any, weights: str = "current") -> _Resolved:
            rows = []
            for idx, d in enumerate(data):
                is_chosen = idx % 2 == 0
                lp = -0.3 if (weights == "current" and is_chosen) else -0.6
                rows.append([0.0] + [lp] * (len(d.tokens) - 1))
            return _Resolved(ForwardResult(logprobs=rows))

        def forward_backward(self, data: Any, loss: Any = None) -> _Resolved:
            return _Resolved(ForwardBackwardResult(loss=0.0, weight_sum=float(len(data))))

        def optim_step(self, _opt: Any) -> _Resolved:
            self.step += 1
            return _Resolved(OptimStepResult(step=self.step, grad_norm=0.25, lr=1e-5))

    metrics = dpo_step(_FakeTrainer(), SAMPLE_PAIRS, beta=beta, optimizer=optim.AdamW(lr=1e-5))
    print(f"[dry-run] DPO trainer step OK: {metrics}")
    return metrics


def run_live(args: argparse.Namespace) -> None:
    client = Grad()
    with client.trainers.create(model=args.model, name="preference-dpo", max_cost_usd=args.max_cost_usd) as trainer:
        for _ in range(args.steps):
            metrics = dpo_step(trainer, SAMPLE_PAIRS, beta=args.beta)
            print(
                f"step={int(metrics['step'])} dpo_loss={metrics['dpo_loss']:.4f} "
                f"margin={metrics['mean_margin']:.4f} acc={metrics['accuracy']:.2f}"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DPO preference training on the grad Trainer API.")
    parser.add_argument("--dry-run", action="store_true", help="Run an offline smoke test.")
    parser.add_argument("--model", default="qwen/qwen3-8b")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--max-cost-usd", type=float, default=10.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        run_dry_run(beta=args.beta)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
