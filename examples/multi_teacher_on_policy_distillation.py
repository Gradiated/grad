"""Consolidate domain specialists into one LoRA student on its own rollouts.

python examples/multi_teacher_on_policy_distillation.py --dry-run
python examples/multi_teacher_on_policy_distillation.py --config experts.json
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from grad import Grad, OnPolicyDistiller, Trainer, TrainerTeacher

EXAMPLE = Path(__file__).with_suffix(".json")


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text())
    domains = config["domains"]
    if not isinstance(domains, dict) or len(domains) < 2:
        raise ValueError("Provide at least two domains.")
    for name, domain in domains.items():
        if not isinstance(domain, dict) or not isinstance(domain.get("teacher"), str) or not domain["teacher"].strip():
            raise ValueError(f"{name} requires a teacher artifact reference.")
        prompts = domain.get("prompts")
        if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
            raise ValueError(f"{name} requires a list of nonempty training prompts.")
    for checks in [config.get("general_eval"), *(d.get("eval") for d in domains.values())]:
        if (
            not isinstance(checks, list)
            or not checks
            or not all(
                isinstance(case, dict)
                and all(isinstance(case.get(k), str) and case[k].strip() for k in ("prompt", "answer"))
                for case in checks
            )
        ):
            raise ValueError("Each evaluation set needs a list of prompt/answer string pairs.")
    return config


def batches(domains: dict, batch_size: int):
    for start in range(0, max(len(d["prompts"]) for d in domains.values()), batch_size):
        for name, domain in domains.items():
            batch = domain["prompts"][start : start + batch_size]
            if batch:
                yield name, batch


def run_dry_run(path: Path = EXAMPLE, batch_size: int = 2) -> dict:
    domains = load_config(path)["domains"]
    return {
        "batches_per_epoch": [(name, len(batch)) for name, batch in batches(domains, batch_size)],
        "sessions": len(domains) + 1,
    }


def exact_match(trainer: Trainer, checks: list[dict], max_tokens: int) -> float:
    correct = 0
    for case in checks:
        chat = [{"role": "user", "content": case["prompt"]}]
        result = trainer.sample([chat], max_tokens=max_tokens, temperature=0, thinking="off").result()
        sample = result.results[0].samples[0]
        answer = sample.message.get("content") if sample.message else None
        if not isinstance(answer, str):
            answer = sample.text
        correct += answer.strip() == case["answer"].strip()
    return correct / len(checks)


def consolidate(
    client: Grad, config: dict, *, output: str, epochs: int, batch_size: int, max_tokens: int, session_budget: float
) -> str:
    domains = config["domains"]
    artifacts = {name: client.artifacts.get(d["teacher"]) for name, d in domains.items()}
    base = next(iter(artifacts.values())).base_model
    if not base or any(a.base_model != base or a.format != "peft_lora" for a in artifacts.values()):
        raise ValueError("All experts must be PEFT LoRA artifacts trained from the same base model.")

    with ExitStack() as stack:
        student = stack.enter_context(client.trainers.create(model=base, name=output, max_cost_usd=session_budget))
        student.wait_ready()
        drivers = {}
        scores = {}
        for name, artifact in artifacts.items():
            expert = stack.enter_context(
                client.trainers.create(model=artifact, mode="sample", max_cost_usd=session_budget)
            )
            expert.wait_ready()
            drivers[name] = OnPolicyDistiller(student, TrainerTeacher(expert, weights="current"), mode="reverse_kl")
            checks = domains[name]["eval"]
            scores[name] = {
                "expert": exact_match(expert, checks, max_tokens),
                "base": exact_match(student, checks, max_tokens),
            }
        general = {"base": exact_match(student, config["general_eval"], max_tokens)}

        for _ in range(epochs):
            for name, prompts in batches(domains, batch_size):
                result = drivers[name].step(
                    prompts, sample={"max_tokens": max_tokens, "temperature": 1.0, "thinking": "off"}
                )
                print(
                    f"{name}: student step {result.optim_step.step}, sampled reverse KL {result.metrics['distill_kl_reverse']:.4f}"
                )

        ref = student.export(name=output).result().ref
        print(f"Exported {ref}")
        for name, domain in domains.items():
            scores[name]["student"] = exact_match(student, domain["eval"], max_tokens)
        general["student"] = exact_match(student, config["general_eval"], max_tokens)
        print(json.dumps({"domain_exact_match": scores, "general_exact_match": general}, indent=2))
    return ref


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Validate the input and print the batch plan offline.")
    parser.add_argument("--config", type=Path, default=EXAMPLE)
    parser.add_argument("--output", default="consolidated-student")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-cost-per-session-usd", type=float, default=5.0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_tokens) < 1:
        parser.error("--epochs, --batch-size, and --max-tokens must be positive.")
    if not math.isfinite(args.max_cost_per_session_usd) or args.max_cost_per_session_usd <= 0:
        parser.error("--max-cost-per-session-usd must be finite and positive.")
    if args.dry_run:
        print(json.dumps(run_dry_run(args.config, args.batch_size), indent=2))
        return
    config = load_config(args.config)
    with Grad() as client:
        consolidate(
            client,
            config,
            output=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            session_budget=args.max_cost_per_session_usd,
        )


if __name__ == "__main__":
    main()
