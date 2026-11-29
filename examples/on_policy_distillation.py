"""On-Policy Distillation (OPD), Prompt Distillation, and Self-Distillation (SDFT).

Demonstrates all three workflows:
1. ``OnPolicyDistiller`` with ``TrainerTeacher`` / ``SnapshotTeacher`` / ``OpenAITeacher``
2. ``PromptDistiller`` baking a long system prompt into the student LoRA
3. ``SelfDistiller`` (SDFT) conditioning the teacher on per-prompt hints/rubrics

Usage:
    python examples/on_policy_distillation.py --dry-run
    GRADIATED_API_KEY=... python examples/on_policy_distillation.py --workflow prompt --model qwen/qwen3-8b
"""

from __future__ import annotations

import argparse
from typing import Any

from grad import (
    Grad,
    OnPolicyDistiller,
    PromptDistiller,
    SelfDistiller,
    TrainerTeacher,
    losses,
    optim,
)

PROMPTS: list[str] = [
    "Explain why TCP uses a three-way handshake in two crisp sentences.",
    "Summarize the trade-off between B-trees and LSM-trees for write-heavy workloads.",
]

LONG_SYSTEM_PROMPT = (
    "You are a concise principal systems engineer. Always answer in exactly two numbered bullet "
    "points, cite concrete algorithmic complexity where relevant, and omit preamble."
)

HINTS: dict[str, str] = {
    PROMPTS[0]: "Hint: mention SYN/SYN-ACK/ACK sequence number synchronization and half-open connection prevention.",
    PROMPTS[1]: "Hint: mention random vs sequential disk I/O, compaction write amplification, and point-read bloom filters.",
}


def run_dry_run() -> dict[str, float]:
    """Run all three distillation workflows offline against a mock Trainer."""
    from grad.trainers import (
        ForwardBackwardResult,
        ForwardResult,
        OptimStepResult,
        RenderedDatum,
        RenderResult,
        Sample,
        SampledPrompt,
        SampleResult,
    )

    class _Resolved:
        def __init__(self, value: Any) -> None:
            self._v = value

        def result(self) -> Any:
            return self._v

    class _FakeTrainer:
        id = "trn_dry_distill"
        step = 0

        def sample(self, prompts: Any, **_kw: Any) -> _Resolved:
            results = []
            for i, _p in enumerate(prompts):
                results.append(
                    SampledPrompt(
                        prompt_tokens=[1, 2, 3 + i],
                        samples=[
                            Sample(
                                tokens=[10, 11, 12],
                                logprobs=[-0.6, -0.5, -0.4],
                                text="Concise technical answer.",
                                finish_reason="stop",
                            )
                        ],
                    )
                )
            return _Resolved(SampleResult(results=results))

        def render(self, data: Any) -> _Resolved:
            out = []
            for d in data:
                # Longer teacher prompt prefix (5 tokens) + 1 trained placeholder token.
                extra = len(d["messages"])
                out.append(RenderedDatum(tokens=[100 + j for j in range(4 + extra)] + [999], weights=[0.0] * (4 + extra) + [1.0]))
            return _Resolved(RenderResult(data=out))

        def forward(self, data: Any, weights: str = "base", **_kw: Any) -> _Resolved:
            lps = [[0.0] + [-0.2] * (len(d.tokens) - 1) for d in data]
            return _Resolved(ForwardResult(logprobs=lps))

        def forward_backward(self, data: Any, loss: Any = None, **_kw: Any) -> _Resolved:
            return _Resolved(ForwardBackwardResult(loss=0.12, weight_sum=float(sum(sum(d.weights) for d in data))))

        def optim_step(self, _opt: Any) -> _Resolved:
            self.step += 1
            return _Resolved(OptimStepResult(step=self.step, grad_norm=0.42, lr=5e-5))

    trainer: Any = _FakeTrainer()

    opd = OnPolicyDistiller(trainer, TrainerTeacher(trainer, weights="base"), mode="reverse_kl")
    opd_res = opd.step(PROMPTS, sample={"max_tokens": 64}, optim=optim.AdamW(lr=5e-5))

    prompt_distill = PromptDistiller(trainer, system_prompt=LONG_SYSTEM_PROMPT, mode="jsd")
    pd_res = prompt_distill.step(PROMPTS, sample={"max_tokens": 64}, optim=optim.AdamW(lr=5e-5))

    sdft = SelfDistiller(trainer, hint_fn=lambda p: HINTS.get(str(p), ""), teacher_weights="initial", mode="reverse_kl")
    sdft_res = sdft.step(PROMPTS, sample={"max_tokens": 64}, optim=optim.AdamW(lr=5e-5))

    summary = {
        "opd_datums": float(len(opd_res.batch)),
        "prompt_distill_datums": float(len(pd_res.batch)),
        "sdft_datums": float(len(sdft_res.batch)),
        "final_step": float(trainer.step),
    }
    print(f"[dry-run] OPD + PromptDistiller + SDFT OK: {summary}")
    return summary


def run_live(args: argparse.Namespace) -> None:
    client = Grad()
    with client.trainers.create(model=args.model, name=f"distill-{args.workflow}", max_cost_usd=args.max_cost_usd) as trainer:
        if args.workflow == "opd":
            distiller: OnPolicyDistiller = OnPolicyDistiller(
                trainer,
                TrainerTeacher(trainer, weights="base"),
                loss=losses.ImportanceSampling(),
                mode=args.mode,
            )
        elif args.workflow == "prompt":
            distiller = PromptDistiller(
                trainer,
                system_prompt=LONG_SYSTEM_PROMPT,
                teacher_weights="base",
                mode=args.mode,
            )
        else:
            distiller = SelfDistiller(
                trainer,
                hint_fn=lambda p: HINTS.get(str(p), ""),
                teacher_weights="initial",
                mode=args.mode,
            )
        res = distiller.step(PROMPTS, sample={"max_tokens": 256, "temperature": 1.0}, optim=optim.AdamW(lr="auto", objective="rl"))
        print(f"workflow={args.workflow} step={res.optim_step.step} kl={res.metrics['distill_kl_reverse']:.4f} loss={res.metrics['loss']:.4f}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-Policy Distillation, Prompt Distillation, and SDFT on grad.")
    parser.add_argument("--dry-run", action="store_true", help="Run all three workflows offline.")
    parser.add_argument("--workflow", choices=["opd", "prompt", "sdft"], default="prompt")
    parser.add_argument("--mode", choices=["reverse_kl", "forward_kl", "jsd"], default="reverse_kl")
    parser.add_argument("--model", default="qwen/qwen3-8b")
    parser.add_argument("--max-cost-usd", type=float, default=10.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        run_dry_run()
    else:
        run_live(args)


if __name__ == "__main__":
    main()
