"""GSM8K / MATH-500 style multi-step RL loop with StableReinforce/PPO, GroupStd advantages, and GroupScorer.

Usage:
    python examples/rl_math.py --dry-run
    GRADIATED_API_KEY=... python examples/rl_math.py --model qwen/qwen3-8b --steps 10
"""

from __future__ import annotations

import argparse
import re
from typing import Any

import grad
from grad import Environment, Grad, GroupScorer, KL, Rubric, Scorer, Task, Trajectory, advantages, losses, optim

_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

SAMPLE_TASKS: list[Task] = [
    Task(id="math-1", prompt="Compute 17 * 24. End with \\boxed{answer}.", expected_output="408"),
    Task(id="math-2", prompt="A store sells 3 packs of 12 pencils for $9 total. What is the price per pencil in cents? End with \\boxed{answer}.", expected_output="25"),
    Task(id="math-3", prompt="What is the sum of the first 10 positive integers? End with \\boxed{answer}.", expected_output="55"),
    Task(id="math-4", prompt="Solve for x: 5x - 7 = 38. End with \\boxed{answer}.", expected_output="9"),
]


def extract_answer(text: str) -> str:
    """Extract the final ``\\boxed{...}`` value, falling back to the last number."""
    boxed = _BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()
    nums = _NUMBER_RE.findall(text)
    return nums[-1].strip() if nums else ""


def exact_match(traj: Trajectory) -> float:
    """1.0 when the extracted answer matches ``expected_output``."""
    return 1.0 if extract_answer(traj.text) == str(traj.expected_output).strip() else 0.0


def format_bonus(traj: Trajectory) -> float:
    """1.0 when the model formats its final answer inside ``\\boxed{...}``."""
    return 1.0 if _BOXED_RE.search(traj.text) else 0.0


def diversity_bonus(trajectories: list[Trajectory]) -> list[float]:
    """GroupScorer: gently reward concise reasoning among correct solutions in the group."""
    lengths = [len(t.text) for t in trajectories if exact_match(t) == 1.0]
    median_len = sorted(lengths)[len(lengths) // 2] if lengths else 0
    scores: list[float] = []
    for t in trajectories:
        if exact_match(t) < 1.0:
            scores.append(0.0)
        else:
            scores.append(1.0 if median_len == 0 or len(t.text) <= median_len else 0.5)
    return scores


def build_environment(tasks: list[Task] = SAMPLE_TASKS) -> Environment[None]:
    """Build the single-turn math RL environment."""
    rubric = Rubric(
        [
            Scorer("exact_match", fn=exact_match, weight=0.8),
            Scorer("format", fn=format_bonus, weight=0.1),
            GroupScorer(diversity_bonus, name="concise_correct", weight=0.1),
        ]
    )
    return Environment(
        rubric=rubric,
        tasks=tasks,
        max_turns=1,
        system_prompt="Solve the math problem step by step and put the final numeric answer in \\boxed{...}.",
        version="math-v1",
    )


def run_dry_run() -> dict[str, float]:
    """Run one offline RL step using a deterministic fake policy to verify the full pipeline."""
    from grad.policies import TurnRequest, TurnResult

    class _FakeMathPolicy:
        label = "dry-run@0"

        def info(self) -> dict[str, Any]:
            return {"label": self.label, "trainer_id": "trn_dry", "snapshot_seq": 1, "step": 0}

        def turn(self, req: TurnRequest) -> TurnResult:
            # Alternate correct vs wrong completions across samples so groups have non-zero variance.
            good = ((req.seed or 0) // 1000) % 2 == 0
            prompt_text = req.messages[-1]["content"]
            ans = next((t.expected_output for t in SAMPLE_TASKS if t.prompt == prompt_text), "0")
            reply = f"Step by step: \\boxed{{{ans}}}" if good else "Guessing \\boxed{0}"
            prompt_tokens = [10, 11, 12, 13]
            tokens = [20, 21, 22, 99] if good else [30, 31, 99]
            return TurnResult(
                message={"role": "assistant", "content": reply},
                text=reply,
                prompt_tokens=prompt_tokens,
                tokens=tokens,
                logprobs=[-0.2] * len(tokens),
            )

    env = build_environment()
    groups = env.rollout_groups(_FakeMathPolicy(), group_size=4, max_tokens=128, seed=42)
    batch = grad.with_advantages(groups, advantages.GroupStd())
    summary = {
        "mean_reward": grad.mean_reward(groups),
        "datums": float(len(batch)),
        "groups_used": batch.metrics["groups_used"],
    }
    print(f"[dry-run] math RL step OK: {summary}")
    return summary


def _build_loss(name: str) -> Any:
    if name == "ppo":
        return losses.PPO(clip_low=0.2, clip_high=0.2)
    return losses.StableReinforce(clip_low=0.2, clip_high=0.28)


def run_live(args: argparse.Namespace) -> None:
    """Run the multi-step RL loop against a live grad trainer."""
    client = Grad()
    env = build_environment()
    loss_spec = _build_loss(args.loss)
    with client.trainers.create(model=args.model, name="rl-math", max_cost_usd=args.max_cost_usd) as trainer:
        for step in range(1, args.steps + 1):
            groups = env.rollout_groups(
                trainer,
                group_size=args.group_size,
                max_tokens=args.max_tokens,
                temperature=1.0,
                seed=step * 100,
            )
            kl = KL(trainer, coef=args.kl_coef, weights="base") if args.kl_coef > 0 else None
            batch = grad.with_advantages(groups, advantages.GroupStd(), kl=kl)
            if not batch:
                print(f"step={step} skipped (all groups had zero reward variance)")
                continue
            fb = trainer.forward_backward(batch, loss=loss_spec)
            opt = trainer.optim_step(optim.AdamW(lr="auto", objective="rl"))
            fb_res, opt_res = fb.result(), opt.result()
            print(
                f"step={opt_res.step} reward={grad.mean_reward(groups):.3f} "
                f"loss={fb_res.loss:.4f} grad_norm={opt_res.grad_norm} datums={len(batch)}"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GSM8K / MATH-500 RL loop on grad.")
    parser.add_argument("--dry-run", action="store_true", help="Run an offline smoke test with a fake policy.")
    parser.add_argument("--model", default="qwen/qwen3-8b", help="Base model id for live training.")
    parser.add_argument("--loss", choices=["stable_reinforce", "ppo"], default="stable_reinforce", help="RL loss function.")
    parser.add_argument("--steps", type=int, default=10, help="Number of RL optimizer steps.")
    parser.add_argument("--group-size", type=int, default=8, help="Rollouts per task.")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per turn.")
    parser.add_argument("--kl-coef", type=float, default=0.02, help="Reference KL coefficient (0 to disable).")
    parser.add_argument("--max-cost-usd", type=float, default=10.0, help="Hard budget cap for the trainer.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        run_dry_run()
    else:
        run_live(args)


if __name__ == "__main__":
    main()
