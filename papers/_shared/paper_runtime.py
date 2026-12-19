"""Shared mechanics for the editable examples. Keep the experiment in train.py."""

import hashlib
import importlib.util
import json
import os
import random
import shlex
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlparse

import grad
from grad import losses, optim


def load_environment(name):
    folder = Path("environments") / name
    spec = importlib.util.spec_from_file_location(
        "paper_environment", folder / "environment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tasks = module.load_tasks(folder / "tasks.jsonl")
    if not tasks:
        raise ValueError(f"{folder}/tasks.jsonl needs at least one task")
    return module.build(tasks), tasks


def normalized_ppo(batch, *, budget=None):
    """Mean over responses. A fixed budget removes the per-response length divisor."""
    for datum in batch:
        divisor = budget or sum(datum.weights)
        if divisor <= 0:
            raise ValueError("Completion has no trainable tokens")
        datum.weights = [w / divisor for w in datum.weights]
    # Explicit scale prevents the trainer from renormalizing the token weights.
    return losses.PPO(scale=1 / len(batch))


def log(trainer, step, metrics):
    trainer.log_metrics(metrics, step=step)
    display = (
        "reward",
        "loss",
        "correct_tokens",
        "incorrect_tokens",
        "distill_tokens",
        "truncation_rate",
        "error_rate",
    )
    print(
        f"step {step}  "
        + "  ".join(f"{k}={metrics[k]:.4g}" for k in display if k in metrics),
        file=sys.stderr,
    )


def task_batch(tasks, index):
    # Rotate through a partial final batch without losing or duplicating a task.
    start = index * 4 % len(tasks)
    return (tasks[start : start + 4] + tasks[: max(0, start + 4 - len(tasks))])[
        : len(tasks)
    ]


def rl(
    trainer,
    env,
    tasks,
    config,
    objective,
    *,
    dynamic=False,
    updates_per_batch=1,
    revisit=False,
):
    """Reuse the original sampling logprobs across updates, bounded by the step budget."""
    updates = 0
    for step in range(0, config["steps"], updates_per_batch):
        index = step // updates_per_batch
        if revisit:
            # Give a learned critic another rollout on the same prefixes.
            index //= 2
        options = {
            "group_size": config["group_size"],
            "max_tokens": config["max_tokens"],
            "temperature": 1.0,
            # Keep the short example budget available for the visible answer.
            "thinking": "off",
            "seed": config["seed"] + step,
        }
        if dynamic:
            start = (index * 4) % len(tasks)
            groups = env.sample_varied_groups(
                trainer,
                tasks=tasks[start:] + tasks[:start],
                target_groups=min(4, len(tasks)),
                **options,
            )
        else:
            groups = env.rollout_groups(
                trainer, tasks=task_batch(tasks, index), **options
            )
        if not groups:
            print(f"Batch {step + 1}: no varied groups", file=sys.stderr)
            continue
        # Score lengths before objectives can shape the binary reward or reweight tokens.
        length_metrics = {}
        for correct, label in [
            (True, "correct_tokens"),
            (False, "incorrect_tokens"),
        ]:
            lengths = [
                sum(sum(s.weights) for s in t.segments)
                for g in groups
                for t in g
                if not t.failed and (t.reward == 1) == correct
            ]
            if lengths:
                length_metrics[label] = sum(lengths) / len(lengths)
        batch, loss = objective(groups)
        if not batch:
            capped = sum(t.finish_reason == "length" for group in groups for t in group)
            print(
                f"Batch {step + 1}: no mixed rewards ({capped} answers hit max_tokens)",
                file=sys.stderr,
            )
            continue
        for _ in range(min(updates_per_batch, config["steps"] - step)):
            fb = trainer.forward_backward(batch, loss=loss).result()
            result = trainer.optim_step(optim.AdamW(lr="auto", objective="rl")).result()
            updates += 1
            metrics = {"reward": grad.mean_reward(groups), "loss": fb.loss}
            metrics.update(length_metrics)
            log(trainer, result.step, metrics)
    if not updates:
        raise ValueError(
            "No trainable groups. Check the reward, try harder or easier questions, or raise max_tokens if answers were truncated."
        )


def distill(trainer, tasks, config, distiller):
    for step in range(config["steps"]):
        result = distiller.step(
            [t.prompt for t in task_batch(tasks, step)],
            sample={
                "num_samples": config["group_size"],
                "thinking": "off",
                "max_tokens": config["max_tokens"],
                "seed": config["seed"] + step,
            },
            optim=optim.AdamW(lr="auto", objective="rl"),
        )
        log(trainer, result.optim_step.step, result.metrics)


class LocalTeacher:
    """Score sampled tokens on CPU so a single local trainer slot suffices."""

    def __init__(self, source):
        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(source, dtype="auto").eval()

    def score_logprobs(self, pairs):
        import torch

        scores = []
        with torch.inference_mode():
            for prompt, completion in pairs:
                if not prompt or not completion:
                    raise ValueError("Teacher scoring needs a prompt and a completion")
                tokens = torch.tensor([list(prompt) + list(completion)])
                logits = self.model(input_ids=tokens, use_cache=False).logits[
                    0, len(prompt) - 1 : -1
                ]
                labels = tokens[0, len(prompt) :]
                scores.append(
                    (
                        -torch.nn.functional.cross_entropy(
                            logits.float(), labels, reduction="none"
                        )
                    ).tolist()
                )
        return scores


def run(train, variants):
    """Read the exact plan supplied by grad train. Emit a single, machine-readable result."""
    plan = json.load(sys.stdin)
    config = plan["paper"]
    experiment = plan.get("experiment", "default")
    if not set(config["variants"]) <= set(variants):
        raise ValueError(f"Unknown variant. Choose from {variants}")
    env, tasks = load_environment(config["environment"])
    # uv may have installed dependencies between planning and this process.
    # Check all sources after reading them and before opening a paid session.
    for path, digest in plan["input_sha256"].items():
        with open(path, "rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(
                    f"{path} changed while starting. Review grad train --plan and retry."
                )
    random.Random(config["seed"]).shuffle(tasks)
    local = plan["target"] == "local"
    sessions = len(config["variants"]) + int(bool(config["teacher"]) and not local)
    cap = config["max_cost_usd"] / sessions
    outputs = {}
    folder = Path(".grad/runs") / f"{config['name']}-{time.time_ns()}"
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2))
    with ExitStack() as stack:
        client = stack.enter_context(grad.Grad(profile="local" if local else None))
        loopback = urlparse(client.base_url).hostname in (
            "localhost",
            "127.0.0.1",
            "::1",
        )
        if loopback and not local:
            raise ValueError(
                "Selected a local endpoint. Use grad train --local or choose a cloud profile."
            )
        if local and not loopback:
            raise ValueError(
                "Local training needs a loopback profile. Run grad local up -d first."
            )
        workspace_id = client.whoami().workspace_id
        teacher = None
        if local and config["teacher"]:
            teacher = LocalTeacher(plan["local_teacher"])
        elif config["teacher"]:
            sampler = stack.enter_context(
                client.trainers.open_sampler(config["teacher"], max_cost_usd=cap)
            )
            # The separate sample-only trainer never updates its weights.
            sampler.wait_ready(timeout_s=600)
            teacher = grad.TrainerTeacher(sampler.trainer, weights="current")
        for variant in config["variants"]:
            name = (
                variant if config["name"] == variant else f"{config['name']}-{variant}"
            )
            with client.trainers.create(
                model=config["model"],
                name=name,
                total_steps=config["steps"],
                max_cost_usd=cap,
            ) as trainer:
                print(f"{variant} · {trainer.id}", file=sys.stderr)
                if trainer.console_url:
                    print(trainer.console_url, file=sys.stderr)
                trainer.wait_ready(timeout_s=600)
                print("Trainer ready. Sampling answers…", file=sys.stderr)
                train(trainer, env, tasks, config, variant, teacher)
                artifact = trainer.export(name=name).result().ref
                outputs[variant] = {
                    "trainer": trainer.id,
                    "artifact": artifact,
                    "console_url": trainer.console_url,
                }
                (folder / "results.json").write_text(json.dumps(outputs, indent=2))
                print(f"Exported {artifact}", file=sys.stderr)
    # Promote only complete comparisons. A failed export leaves the last one usable.
    latest = {
        "experiment": experiment,
        "paper": config["name"],
        "workspace_id": workspace_id,
        "base_url": client.base_url,
        "models": [output["artifact"] for output in outputs.values()],
        "path": str(folder),
    }
    for filename in (f"latest-{experiment}.json", "latest.json"):
        marker = folder / "latest.json"
        marker.write_text(json.dumps(latest, indent=2))
        marker.replace(Path(".grad") / filename)

    result = {"runs": outputs, "path": str(folder)}
    if config["benchmarks"]:
        selected = "local" if local else os.environ.get("GRADIATED_PROFILE")
        profile = ["--profile", selected] if selected else []
        dataset = plan["protocols"][0]["dataset"]
        if dataset in (
            "gsm8k",
            "mmlu",
            "mmlu_pro",
            "arc_challenge",
            "arc_easy",
            "hellaswag",
            "winogrande",
            "truthfulqa_mc1",
            "boolq",
            "openbookqa",
            "commonsense_qa",
            "math500",
            "ifeval",
        ):
            result["import_once"] = shlex.join(
                ["grad", *profile, "datasets", "import", "benchmark", dataset]
            )
        result["eval_plan"] = shlex.join(
            [
                "grad",
                *profile,
                "eval",
                "--latest",
                *(["--experiment", experiment] if config.get("experiments") else []),
                "--limit",
                "8",
                "--plan",
            ]
        )
    print(json.dumps(result))
