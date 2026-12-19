"""Run a benchmark through the Trainer sampler and Grad's existing environment evals."""

import json
import re
import sys
from contextlib import ExitStack

import grad
from grad import validators


# Same answer syntax and precedence as grad_trainer.validators.choice_matches.
_CHOICE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:[Aa]nswer|ANSWER)(?:\s+is)?\**+\s*+[:：]?\**+\s*+(?:\(([A-Pa-p])\)|\**([A-HJ-P]|I(?!\s+[a-z]|['’]))\b)"
    ),
    re.compile(r"^\s*\(?([A-Pa-p])[).:\s]*$"),
    re.compile(r"^\s*\(?([A-P])[).:]"),
)


def choice(trajectory):
    expected = (trajectory.expected_output or "").strip().upper()
    for pattern in _CHOICE_PATTERNS:
        match = pattern.search(trajectory.text)
        if match:
            return (match.group(1) or match.group(2)).upper() == expected
    return False


def last_number(text):
    # Match the trainer's final_number validator, including thousands separators.
    numbers = re.findall(
        r"(?<!\d)-?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)",
        str(text).rsplit("####", 1)[-1],
    )
    return float(numbers[-1].replace(",", "")) if numbers else None


def final_number(trajectory):
    answer = last_number(trajectory.text)
    expected = last_number(trajectory.expected_output)
    return answer is not None and expected is not None and abs(answer - expected) < 1e-6


def environment(dataset):
    checks = {
        "math_equivalence": validators.MathEquivalence(),
        "choice": choice,
        "ifeval": validators.IFEval(),
        "final_number": final_number,
    }
    items = dataset.metadata.get("rubric", [])
    if len(items) != 1 or items[0].get("validator") not in checks:
        raise ValueError(
            "Sampler benchmarks require a math_equivalence, final_number, choice or ifeval dataset. Check the benchmark import."
        )
    item = items[0]
    return grad.Environment(
        max_turns=1,
        rubric=grad.Rubric([grad.Scorer(item["name"], fn=checks[item["validator"]])]),
        version="benchmark-direct-v1",
    )


def resolve_model(client, ref):
    if "@" not in ref and not ref.startswith("art_"):
        return ref
    artifact = client.artifacts.get(ref)
    if not (artifact.base_model or "").strip():
        raise ValueError(
            f"Cannot evaluate {ref}: the artifact has no base model. "
            "Choose a catalog model or an artifact with a recorded base model."
        )
    return artifact


def evaluate(config):
    request = config["request"]
    refs = request.pop("models")
    with ExitStack() as stack:
        client = stack.enter_context(
            grad.Grad(base_url=config["base_url"], api_key=config["api_key"])
        )
        env = environment(client.datasets.get(request["dataset"]))
        # Reuse a single sampler for adapters on the same base, including on one GPU.
        models = [resolve_model(client, ref) for ref in refs]
        bases = {m if isinstance(m, str) else m.base_model for m in models}
        samplers = {}
        for base in sorted(bases):
            sampler = stack.enter_context(
                client.trainers.open_sampler(
                    base, max_cost_usd=config["budget"] / len(bases)
                )
            )
            print(f"Sampler {sampler.id} · {base}", file=sys.stderr)
            sampler.wait_ready(timeout_s=min(600, config["timeout"]))
            samplers[base] = sampler
        policies = [
            samplers[m].policy("base", label=ref)
            if isinstance(m, str)
            else samplers[m.base_model].policy(m, label=ref)
            for ref, m in zip(refs, models)
        ]
        ev = client.evals.create(env=env, models=policies, thinking="off", **request)
        print(f"Eval {ev.id} · {ev.console_url}", file=sys.stderr)

        def progress(done, total):
            if done == total or done % max(1, total // 10) == 0:
                print(f"Scored {done}/{total} responses", file=sys.stderr)

        ev.wait(timeout=config["timeout"], on_progress=progress)
        return {
            "id": ev.id,
            "cost_usd": sum(s.usage().get("cost_usd", 0) for s in samplers.values()),
        }


if __name__ == "__main__":
    print(json.dumps(evaluate(json.load(sys.stdin))))
