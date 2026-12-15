"""Local execution of the same plan and recipe as a queued run."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4


def plan(request: dict, tmp: Path, dry_run: bool) -> dict:
    dataset = request["dataset"]
    if dataset.startswith("hf://"):
        from datasets import load_dataset

        repo, _, revision = dataset[5:].partition("@")
        rows = load_dataset(repo, revision=revision or None, split="train")
        dataset = str(tmp / "dataset.jsonl")
        rows.to_json(dataset)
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
    resolved["warnings"].insert(0, "Cost and duration estimates are for Cloud. This local run incurs no Grad charges.")
    return resolved


def train(args: dict) -> dict:
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        resolved = plan(args["request"], tmp, args["plan"])
        if args["plan"]:
            return resolved
        records = json.loads((tmp / "records.json").read_text())

    from .bundles import bundle_run
    from .recipes import get_recipe_runner
    from .runner_types import Budget, RunCallbacks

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
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if args["action"] == "worker":
                from . import worker

                os.environ.update(
                    GRAD_SERVER_URL=args["url"], GRAD_WORKER_TOKEN=args.pop("key"), GRAD_WORKER_KINDS="train,trainer"
                )
                return worker.main(local_s3_port=args["s3_port"])
            if args["action"] == "train":
                result = train(args)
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
    except Exception as error:
        sys.exit(f"Grad {args['action']} failed: {error}")
