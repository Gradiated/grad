"""Small-model paper adaptations on Grad interactive trainers. See papers.md."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean

import grad
from grad import (
    Environment,
    Grad,
    OnPolicyDistiller,
    Rubric,
    Scorer,
    Task,
    TrainerTeacher,
    advantages,
    losses,
    optim,
)
from grad.validators import math_equivalence_matches

ARMS = {
    "dr-grpo": ("grpo", "fixed"),
    "dapo": ("symmetric", "clip-higher"),
    "gkd": ("reverse_kl", "jsd"),
}
TEACHER = "qwen/qwen3.5-4b"


def environment(path):
    raw = path.read_bytes()
    tasks = []
    for line in raw.splitlines():
        row = json.loads(line)
        if not all(
            isinstance(row[k], str) and row[k].strip()
            for k in ("prompt", "expected_output")
        ):
            raise ValueError("Provide a prompt and a final answer as nonempty strings")
        tasks.append(
            Task(
                id=str(len(tasks)),
                prompt=row["prompt"],
                expected_output=row["expected_output"],
            )
        )
    if not tasks:
        raise ValueError("Empty dataset")

    def grade(t):
        return float(math_equivalence_matches(t.text, t.expected_output))

    return Environment(
        tasks=tasks,
        rubric=Rubric([Scorer("math", fn=grade)]),
        max_turns=1,
        system_prompt=r"Solve the problem. Put the final answer in \boxed{...}.",
        version="paper-math-v1",
    ), hashlib.sha256(raw).hexdigest()


def centered(rewards):
    mean = fmean(rewards)
    return [r - mean for r in rewards]


def objective(groups, arm, cap, student=None, teacher=None):
    if arm in ARMS["gkd"]:
        distiller = OnPolicyDistiller(student, TrainerTeacher(teacher), mode=arm)
        return distiller.prepare_datums(groups), distiller.loss, 1
    estimator = centered if arm == "fixed" else advantages.GroupStd()
    batch = grad.with_advantages(groups, estimator, skip_zero_var=False)
    if not batch or any(sum(d.weights) <= 0 for d in batch):
        raise ValueError("Missing completion tokens")
    if arm == "grpo":
        for d in batch:
            length = sum(d.weights)
            d.weights = [w / length for w in d.weights]
        return batch, losses.PPO(scale=1 / len(batch)), 1
    if arm == "fixed":
        return batch, losses.PPO(scale=1 / (len(batch) * cap)), 1
    return batch, losses.PPO(clip_high=0.28 if arm == "clip-higher" else 0.2), 2


def run(args):
    env, digest = environment(args.data)
    arm = ARMS[args.paper][int(args.treatment)]
    source = args.model or (
        "qwen/qwen3.5-0.8b" if args.paper == "gkd" else "qwen/qwen3.5-2b"
    )
    print(
        json.dumps(
            dict(vars(args), data=digest, arm=arm, source=args.checkpoint or source)
        )
    )
    client = Grad()
    with ExitStack() as stack:
        options = {
            "max_cost_usd": args.cap,
            "mode": "sample" if args.evaluate else "train",
        }
        trainers = client.trainers
        trainer = stack.enter_context(
            trainers.resume(args.checkpoint, **options)
            if args.checkpoint
            else trainers.create(model=source, **options)
        )
        teacher = None
        if args.paper == "gkd" and not args.evaluate:
            teacher = stack.enter_context(
                trainers.create(model=TEACHER, max_cost_usd=args.cap, mode="sample")
            )
        updates = 0
        for step in range(1 if args.evaluate else args.steps):
            start = (step * 8) % len(env.tasks)
            tasks = (
                env.tasks
                if args.evaluate
                else (env.tasks[start:] + env.tasks[:start])[:8]
            )
            groups = env.rollout_groups(
                trainer,
                tasks=tasks,
                group_size=1 if args.evaluate else 4,
                max_tokens=args.tokens,
                temperature=0.0 if args.evaluate else 1.0,
                seed=args.seed + 100000 * step,
            )
            rows = [t for group in groups for t in group]
            if not rows or any(t.failed or t.reward is None for t in rows):
                raise RuntimeError("Incomplete rollouts")
            wrong = [
                sum(sum(s.weights) for s in t.segments) for t in rows if not t.reward
            ]
            print(
                json.dumps(
                    {
                        "step": step,
                        "accuracy": grad.mean_reward(groups),
                        "samples": len(rows),
                        "wrong": len(wrong),
                        "wrong_tokens": fmean(wrong) if wrong else None,
                        "truncated": sum(t.finish_reason == "length" for t in rows),
                    }
                )
            )
            if args.evaluate:
                return
            if teacher is None and all(
                len({t.reward for t in group}) == 1 for group in groups
            ):
                continue
            batch, loss, repeats = objective(groups, arm, args.tokens, trainer, teacher)
            for _ in range(repeats):
                fb = trainer.forward_backward(batch, loss=loss).result()
                opt = trainer.optim_step(optim.AdamW(lr=5e-5)).result()
                updates += 1
                print(json.dumps({"update": opt.step, "loss": fb.loss}))
        if not updates:
            raise RuntimeError("No learning signal. No artifact exported.")
        saved = trainer.save_state(
            metadata={"paper": args.paper, "arm": arm, "dataset": digest}
        ).result()
        print(json.dumps({"checkpoint": saved.checkpoint.id}))
        print(json.dumps({"artifact": trainer.export().result().id}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", choices=ARMS)
    parser.add_argument("data", type=Path)
    parser.add_argument("--treatment", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument(
        "--cap", type=float, required=True, help="USD per trainer (GKD uses two)"
    )
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--model", help="Catalog model or adapter name@version")
    start.add_argument("--checkpoint", help="Grad trainer state ID")
    args = parser.parse_args()
    if args.tokens < 1 or args.steps < 1:
        parser.error("tokens and steps must be positive")
    run(args)


if __name__ == "__main__":
    main()
