"""Local execution of the same plan and recipe as a queued run."""

from __future__ import annotations

import contextlib
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4

from .placement import Device, resolve_device


def _omit_missing(value):
    """Arrow fills absent optional fields with null, including nested message fields."""
    if isinstance(value, dict):
        return {key: _omit_missing(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_omit_missing(item) for item in value]
    return value


def plan(request: dict, tmp: Path, dry_run: bool, device: Device) -> dict:
    dataset = request["dataset"]
    if dataset.startswith("hf://"):
        from datasets import load_dataset

        repo, _, revision = dataset[5:].partition("@")
        rows = load_dataset(repo, revision=revision or None, split="train")
        dataset = str(tmp / "dataset.jsonl")
        with open(dataset, "w", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(_omit_missing(row), allow_nan=False), file=stream)
    api = Path(__file__).resolve().parents[2] / "api"
    payload = {
        "request": request,
        "input": str(Path(dataset).resolve(strict=True)),
        "snapshot": None if dry_run else str(tmp / "records.json"),
    }
    result = subprocess.run(
        ["node", "--import", "tsx", "scripts/direct-plan.ts"],
        cwd=api,
        input=json.dumps(payload),
        text=True,
        stdout=subprocess.PIPE,
    )
    if result.returncode:
        raise SystemExit(result.returncode)
    resolved = json.loads(result.stdout)
    resolved["execution"] = "direct"
    resolved["device"] = asdict(device)
    minimum = resolved.get("min_gpu_memory_gb")
    if minimum and device.memory_gib is not None and device.memory_gib < minimum:
        resolved["warnings"].append(
            f"{device.id} has {device.memory_gib} GiB, below the estimated {minimum} GiB required."
        )
    resolved["warnings"].insert(0, "Cost and duration estimates are for Cloud. This local run incurs no Grad charges.")
    return resolved


def train(args: dict, device: Device) -> dict:
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        resolved = plan(args["request"], tmp, args["plan"], device)
        if args["plan"]:
            return resolved
        records = json.loads((tmp / "records.json").read_text())

    from .bundles import bundle_run
    from .recipes import get_recipe_runner
    from .runner_types import Budget, RunCallbacks

    print(f"Training on {device.id} · {device.name}", file=sys.stderr)
    config = resolved["resolved_config"]
    runner = get_recipe_runner(config["recipe_kind"])
    run_id = "run_" + uuid4().hex
    directory = Path(".grad/runs") / run_id
    directory.mkdir(mode=0o700, parents=True)
    (directory / "plan.json").write_text(json.dumps(resolved, indent=2))
    bundle = directory / "artifact.grad.tar.gz"

    with tempfile.TemporaryDirectory(dir=directory) as work, (directory / "metrics.jsonl").open("w") as metrics:

        def log(metric):
            line = json.dumps(metric)
            print(line, file=metrics, flush=True)
            print(line, file=sys.stderr, flush=True)
            return False

        output = runner.run(
            config, records, budget=Budget(None, 0), callbacks=RunCallbacks(on_step=log), workdir=Path(work)
        )
        if output.status != "completed":
            raise ValueError(f"Training ended with status {output.status}")
        info = bundle_run(output, Path(work) / bundle.name, run_id)
        info.path.rename(bundle)
    result = {"artifact": str(bundle), "sha256": info.sha256, "format": output.artifact_format}
    if fmt := args.get("export"):
        from .exporter import export

        print(f"Saved {bundle}", file=sys.stderr)
        result["export"] = export(bundle, fmt, directory / fmt)
    return result


def main():
    args = json.load(sys.stdin)
    stdout = sys.stdout
    try:
        with contextlib.redirect_stdout(sys.stderr):
            device = resolve_device(os.environ.get("GRAD_TRAINER_DEVICE") or "auto")
            device.activate()
            if args["action"] in ("probe", "worker"):
                from . import worker  # Check the host dependencies before changing Compose.

                if args["action"] == "probe":
                    print(json.dumps({"device": asdict(device)}), file=stdout)
                    return
                os.environ.update(
                    GRAD_SERVER_URL=args["url"], GRAD_WORKER_TOKEN=args.pop("key"), GRAD_WORKER_KINDS="train,trainer",
                    GRAD_LOCAL_STORAGE_PORT=str(args["s3_port"]),
                )
                print(f"Host trainer on {device.id} · {device.name}", file=sys.stderr)
                return worker.main()
            if args["action"] == "train":
                result = train(args, device)
            elif args["action"] == "serve":
                from .exporter import serve

                return serve(Path(args["bundle"]), args["port"])
            else:
                from .exporter import export

                result = {"export": export(Path(args["bundle"]), args["format"], Path(args["output"]), args["quant"])}
                if repo := args.get("push_to"):
                    from huggingface_hub import HfApi

                    api = HfApi()
                    api.create_repo(repo_id=repo, private=True, exist_ok=False)
                    api.upload_folder(repo_id=repo, folder_path=result["export"])
                    result["repo"] = repo
        print(json.dumps(result, indent=2))
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        sys.exit(f"Grad {args['action']} failed: {error}")
