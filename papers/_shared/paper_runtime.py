"""Shared mechanics for the editable examples. Keep the experiment in train.py."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import random
import re
import shlex
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict, is_dataclass
from pathlib import Path
from urllib.parse import urlparse

import grad
from training import Sampling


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


def parameters(train, config, runs=None):
    """Bind all calls before opening a trainer. Catch misspellings before spending."""
    if runs is None:
        if Path("experiments.py").is_file():
            import experiments

            variants = getattr(experiments, "variants", {config["name"]: {}})
        else:
            variants = {config["name"]: {}}
        missing = [name for name in config["variants"] if name not in variants]
        if missing:
            raise ValueError(
                f"Define {', '.join(missing)} in experiments.py's variants"
            )
        runs = {name: variants[name] for name in config["variants"]}
    if not runs or list(runs) != config["variants"]:
        raise ValueError("Define each selected run in experiments.py")
    signature = inspect.signature(train)
    calls = {}
    for name, options in runs.items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            raise ValueError(f"Invalid run name: {name}")
        kwargs = dict(options)
        if kwargs.keys() & {"steps", "env", "teacher"}:
            raise ValueError(
                "Choose steps, environment and teacher for the whole experiment"
            )
        if "steps" in signature.parameters:
            kwargs["steps"] = config["steps"]
        if "sampling" in signature.parameters:
            kwargs.setdefault(
                "sampling",
                Sampling(config["group_size"], config["max_tokens"], config["seed"]),
            )
        for key in ("env", "teacher"):
            if key in signature.parameters:
                kwargs[key] = None
        signature.bind(None, None, **kwargs)
        calls[name] = kwargs
    return calls


def invoke(train, trainer, tasks, kwargs, env, teacher):
    bound = kwargs.copy()
    if "env" in bound:
        bound["env"] = env
    if "teacher" in bound:
        bound["teacher"] = teacher
    return train(trainer, list(tasks), **bound)


def run(train, *, runs=None):
    """Entrypoint for the supervised CLI driver and for python train.py."""
    if os.environ.pop("GRAD_PAPER_DRIVER", None) == "1":
        return execute(train, json.load(sys.stdin), runs)
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-cost-usd", type=float)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", dest="preview", action="store_true")
    action.add_argument("--check", action="store_true")
    return compare(train, runs=runs, **vars(parser.parse_args()))


def compare(
    train,
    *,
    runs=None,
    experiment=None,
    model=None,
    max_steps=None,
    max_cost_usd=None,
    local=False,
    check=False,
    preview=False,
):
    """Launch Python variants with a single total cap and the same planner as the CLI."""
    if experiment and runs is not None:
        raise ValueError("Choose either Python runs or a named experiment")
    cmd = ["grad", "train", "--plan", "--json"]
    for flag, value in (
        ("--experiment", experiment),
        ("--model", model),
        ("--max-steps", max_steps),
        ("--max-cost-usd", max_cost_usd),
    ):
        if value is not None:
            cmd.extend([flag, str(value)])
    if local:
        cmd.append("--local")
    result = subprocess.run(cmd, stdout=subprocess.PIPE, check=True)
    plan = json.loads(result.stdout)["data"]
    if runs is not None:
        plan["paper"]["variants"] = list(runs)
        plan["experiment"] = "python"
    return execute(train, plan, runs, check=check, preview=preview)


def execute(train, plan, runs=None, *, check=False, preview=False):
    config = plan["paper"]
    experiment = plan.get("experiment", "default")
    calls = parameters(train, config, runs)
    plan["parameters"] = {
        label: {
            k: asdict(v) if is_dataclass(v) else v
            for k, v in kwargs.items()
            if k not in ("teacher", "env")
        }
        for label, kwargs in calls.items()
    }
    if preview:
        print(json.dumps(plan, indent=2))
        return plan
    if check:
        from check import check as verify

        result = verify(config, train, runs)
        print(json.dumps(result))
        return result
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
                invoke(train, trainer, tasks, calls[variant], env, teacher)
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
        "experiment": experiment if runs is None else "default",
        "paper": config["name"],
        "workspace_id": workspace_id,
        "base_url": client.base_url,
        "models": [output["artifact"] for output in outputs.values()],
        "path": str(folder),
    }
    filenames = ["latest.json"]
    if runs is None:
        filenames.append(f"latest-{experiment}.json")
    for filename in filenames:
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
                *(
                    ["--experiment", experiment]
                    if runs is None and config.get("experiments")
                    else []
                ),
                "--limit",
                "8",
                "--plan",
            ]
        )
    print(json.dumps(result))
    return result
