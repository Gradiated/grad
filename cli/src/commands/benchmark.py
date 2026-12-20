"""Run a benchmark through the Trainer sampler and Grad's existing environment evals."""

import hashlib
import json
import re
import subprocess
import sys
import uuid
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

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


def verify_import(client, dataset, version, source):
    # Versions accumulate rows. The public history has no reset marker, so
    # only a first import proves that no earlier training rows contributed.
    history = client.datasets.versions(dataset)
    entry = next((v for v in history if v.version == version), None)
    if version != 1 or not entry or entry.state != "ready" or entry.kind != "import" or not entry.job_id:
        raise ValueError(
            "A pinned benchmark requires a clean benchmark import at version 1. "
            "Use --dataset-version 1 for an existing clean import or import into a fresh dataset."
        )
    job = client.imports.get(entry.job_id)
    origin = job.source
    if (
        job.dataset != dataset or job.dataset_version != version or job.status != "completed"
        or origin.get("kind") != "hf" or not origin.get("benchmark")
        or origin.get("limit") is not None or job.dropped_count or not job.imported_count
        or any(origin.get(k) != source.get(k) for k in ("repo", "config", "split", "revision"))
    ):
        raise ValueError(
            "Dataset version does not match the pinned source. Import the full benchmark "
            "into an empty dataset and apply --limit during evaluation."
        )


def environment(client, dataset, version, source=None):
    checks = {
        "math_equivalence": validators.MathEquivalence(),
        "choice": choice,
        "ifeval": validators.IFEval(),
        "final_number": final_number,
    }
    env_version = "benchmark-direct-v1"
    if source:
        verify_import(client, dataset, version, source)
        item = {"name": source["score"], "validator": source["validator"]}
        env_version += "-" + hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()[:16]
    else:
        items = client.datasets.get(dataset).metadata.get("rubric", [])
        if len(items) != 1 or items[0].get("validator") not in checks:
            raise ValueError(
                "Sampler benchmarks require a math_equivalence, final_number, choice or ifeval dataset. Check the benchmark import."
            )
        item = items[0]
    return grad.Environment(
        max_turns=1,
        rubric=grad.Rubric([grad.Scorer(item["name"], fn=checks[item["validator"]])]),
        version=env_version,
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


def _load_selected_task(selected):
    path = Path(selected["path"])
    manifest = path / "task.toml"
    mismatch = f"Harbor task {path} differs from the plan. Run grad eval --plan again."

    def check_manifest():
        try:
            content = manifest.read_bytes()
        except OSError as exc:
            raise ValueError(f"{mismatch} ({exc})") from exc
        if hashlib.sha256(content).hexdigest() != selected["manifest_sha256"]:
            raise ValueError(mismatch)

    check_manifest()
    try:
        loaded = grad.load_harbor(path)
    finally:
        # A concurrent edit can also cause the SDK's TOML parser to fail.
        check_manifest()
    if len(loaded) != 1 or loaded[0].path != path:
        raise ValueError(mismatch)
    # A non-string metadata.name has different reprs in Python and TOML.
    # Keep the CLI's ID for the environment and uploaded records alike.
    return replace(loaded[0], name=selected["name"])


def harbor_environment(client, spec, request, stack):
    """Keep local paths, private metadata, verifiers and solutions off the wire."""
    tasks = [_load_selected_task(selected) for selected in spec["selection"]]
    # Local DockerProvider uses the SDK matcher for verifier uploads and
    # standalone Dockerfile hashing. Compose handles its own build contexts.
    from grad.sandboxes.base import DockerIgnore

    for task in tasks:
        roots = [task.tests_dir]
        if task.spec.dockerfile and not task.spec.compose_file:
            roots.append(Path(task.spec.dockerfile).resolve().parent)
        for directory in roots:
            try:
                DockerIgnore.from_file(directory / ".dockerignore")
            except re.error as exc:
                raise ValueError(
                    f"Cannot parse {directory}/.dockerignore. Check the pattern and SDK compatibility."
                ) from exc
    env = grad.HarborEnvironment(
        tasks, tools=spec["tools"], max_turns=spec["max_turns"], version="harbor-" + spec["tasks_sha256"]
    )
    stack.callback(env.provider.close)
    records = [
        {"id": task.name, "messages": [{"role": "user", "content": task.instruction}]}
        for task in tasks
    ]
    # A push appends. Use a fresh name per evaluation, stable across explicit retries.
    key = request.get("idempotency_key") or uuid.uuid4().hex
    digest = hashlib.sha256(
        json.dumps([key, spec["tasks_sha256"], records]).encode()
    ).hexdigest()[:24]
    ds = client.datasets.push(
        f"harbor-{digest}", records, idempotency_key=f"tasks-{digest}"
    )
    request.setdefault("name", request["dataset"])
    request.update(dataset=ds.name, dataset_version=ds.version, max_concurrency=1)
    return env


def check_harbor_inputs(spec, limit):
    """Re-use the CLI's selection, Compose resolution and archive exclusions."""
    command = [spec["planner"], "__harbor-inputs", spec["root"], str(limit or "all")]
    mismatch = "Harbor inputs changed or cannot be verified. Run grad eval --plan again."
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=300
        )
        current = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError(mismatch) from exc
    if any(current[key] != spec[key] for key in ("selection", "tasks_sha256")):
        raise ValueError(mismatch)


def evaluate(config):
    request = config["request"]
    refs = request.pop("models")
    with ExitStack() as stack:
        client = stack.enter_context(
            grad.Grad(base_url=config["base_url"], api_key=config.get("api_key"))
        )
        if config.get("sdk_session") and client.config.login_session != config["sdk_session"]:
            sys.exit("Grad login changed. Retry the evaluation.")
        models = [resolve_model(client, ref) for ref in refs]
        if config.get("harbor"):
            env = harbor_environment(client, config["harbor"], request, stack)
        else:
            source = request.pop("benchmark_source", None)
            env = environment(client, request["dataset"], request["dataset_version"], source)
        # Reuse a single sampler for adapters on the same base, including on one GPU.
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
        if config.get("harbor"):
            # Sampler startup can take minutes. Verify the selected files again
            # before any local builds or verifiers consume them.
            check_harbor_inputs(config["harbor"], request.get("limit"))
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
