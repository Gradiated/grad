"""Local execution of the same plan and recipe as a queued run."""

from __future__ import annotations

import contextlib
from dataclasses import asdict
import json
import logging
import math
import os
import signal
from pathlib import Path
import sys
import tempfile
import time
from uuid import uuid4
import warnings

from .errors import GPUOutOfMemoryError
from .gpu import ALLOC_CONF, release_gpu_memory
from .local_plan import Measurements, recommend, record_run
from .local_state import LocalRun, run_lock
from .placement import Device, preview_metal, resolve_device


def _omit_missing(value):
    """Arrow fills absent optional fields with null, including nested message fields."""
    if isinstance(value, dict):
        return {key: _omit_missing(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_omit_missing(item) for item in value]
    return value


def fetch(dataset: str, path: Path) -> None:
    from datasets import load_dataset

    repo, _, revision = dataset.removeprefix("hf://").partition("@")
    rows = load_dataset(repo, revision=revision or None, split="train")
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(_omit_missing(row), allow_nan=False), file=stream)


def plan(resolved: dict, device: Device) -> dict:
    resolved["execution"] = "direct"
    resolved["device"] = asdict(device)
    if resolved.get("resolved_config", {}).get("adapter", {}).get("quantization") == "nf4" and not device.id.startswith("cuda:"):
        raise ValueError("QLoRA requires a CUDA device. Omit --qlora to train with a full-precision base.")
    minimum = resolved.get("min_gpu_memory_gb")
    # The local planner estimates the actual Mac working set, including MLX precision.
    if device.id == "mps" and "local_data" in resolved:
        minimum = None
    if minimum and device.memory_gib is not None and device.memory_gib < minimum:
        resolved["warnings"].append(
            f"{device.id} has {device.memory_gib} GiB, below the estimated {minimum} GiB required."
        )
    resolved["warnings"].insert(0, "Cost and duration estimates are for Cloud. This local run incurs no Grad charges.")
    return resolved


def _check_mlx(config: dict, device: Device) -> None:
    if device.id != "mps":
        raise ValueError("MLX training requires an Apple Silicon Mac with Metal available.")
    if config["recipe_kind"] != "sft" or config["model"] not in {
        "qwen/qwen3.5-0.8b", "qwen/qwen3.5-2b", "qwen/qwen3.5-4b", "qwen/qwen3.5-9b"
    }:
        raise ValueError("MLX training supports local Qwen3.5 text SFT only.")
    from .backends.lora import DEFAULT_LORA_TARGETS, lora_settings

    adapter = config.get("adapter") or {}
    if set(lora_settings(adapter)["target_modules"]) - set(DEFAULT_LORA_TARGETS):
        raise ValueError("MLX SFT supports standard attention and MLP LoRA projections only.")
    if any(adapter.get(k) for k in ("quantization", "merge_on_export", "train_multimodal_projector")):
        raise ValueError("MLX SFT requires an unquantized base and PEFT LoRA export.")


def _step_summary(metric: dict, total: int | None) -> str:
    step = metric["step"]
    fields = [f"step {step}/{total}" if total else f"step {step}"]
    for label, value in (
        ("loss", metric.get("loss")),
        ("eval", (metric.get("eval_metrics") or {}).get("eval_loss")),
        ("lr", metric.get("lr")),
    ):
        if value is not None:
            fields.append(f"{label} {value:.5g}")
    if "tokens" in metric:
        fields.append(f"tokens {metric['tokens']:,}")
    return "  ".join(fields)


def _evaluation(report: dict) -> dict:
    # Rust needs strict JSON even if a diverged run still exported its bundle.
    return {
        key: value
        for key in ("eval_examples", "eval_loss", "eval_token_accuracy", "selected_step")
        if isinstance(value := report.get(key), (int, float)) and math.isfinite(value)
    }


def train(args: dict, device: Device, stdout) -> dict:
    with contextlib.ExitStack() as locks:
        if args["action"] == "train" and args.get("resume"):
            locks.enter_context(run_lock(Path(args["resume"]), resume=True))
        return _train(args, device, stdout, locks)


def _train(args: dict, device: Device, stdout, locks: contextlib.ExitStack) -> dict:
    queued = args["action"] == "execute"
    samples = None
    if queued:
        config = args["config"]
        run_id = args["run_id"]
        directory = Path(args["directory"])
    else:
        resolved = plan(args["resolved"], device)
        if args.get("engine") == "mlx":
            _check_mlx(resolved["resolved_config"], device)
            resolved["engine"] = "mlx"
            if args.get("mlx_bits"):
                resolved["resolved_config"]["mlx_bits"] = int(args["mlx_bits"])
        if "local_data" in resolved:
            samples = Measurements(args, device, resolved["resolved_config"])
            resolved["local_plan"] = recommend(args, device, resolved, samples)
        if resolved.get("resolved_config", {}).get("mlx_bits") == 4:
            advice = "4-bit training can reduce accuracy. Compare held-out results with native MLX (omit --mlx-bits) or tune --lr-scale."
            resolved["warnings"].append(advice)
            if not args["plan"]:
                print(advice, file=sys.stderr)
        if args["plan"]:
            return resolved
        config = resolved["resolved_config"]
        run_id = args.get("run_id")
        if run_id is None:
            run_id = "run_" + uuid4().hex
        elif len(run_id) != 28 or not run_id.startswith("run_") or any(c not in "0123456789abcdef" for c in run_id[4:]):
            raise ValueError("Invalid local execution ID")
        directory = Path(".grad/runs") / run_id
        local = LocalRun.create(
            directory, resolved, Path(args["records_path"]), args.get("resume"),
            snapshot_receipt=Path(args["snapshot_receipt"]) if args.get("snapshot_receipt") else None,
        )
        if args.get("checkpoint_outbox"):
            local.backup = Path(args["checkpoint_outbox"])
        locks.enter_context(run_lock(directory))
        if budget := resolved.get("local_plan", {}).get("micro_batch_tokens"):
            config = {**config, "micro_batch_tokens": budget}
            print(f"Micro-batch: {budget} tokens ({resolved['local_plan']['source']})", file=sys.stderr)
        print(f"Run directory: {directory}", file=sys.stderr)

    from .bundles import bundle_run
    from .recipes import get_recipe_runner
    from .runner_types import Budget, RunCallbacks

    print(f"Training on {device.id} · {device.name}", file=sys.stderr)
    if not queued and resolved.get("engine") == "mlx":
        from .recipes.mlx_sft import MLXSFTRunner

        runner = MLXSFTRunner()
    else:
        runner = get_recipe_runner(config["recipe_kind"])
    from .local_data import JsonRows
    path = Path(args["records_path"])
    records = JsonRows(path) if path.suffix == ".jsonl" else json.loads(path.read_bytes())
    bundle = directory / "artifact.grad.tar.gz"

    resume = None if queued else local.resume
    retried = False
    started = time.monotonic()
    while True:
        retry_tokens: int | None = None
        with (
            tempfile.TemporaryDirectory(dir=directory) as work,
            (directory / "metrics.jsonl").open("a" if retried else "w") as metrics,
        ):

            def log(metric):
                line = json.dumps(metric)
                print(line, file=metrics, flush=True)
                if queued:
                    print(line, file=stdout, flush=True)
                else:
                    print(_step_summary(metric, resolved.get("estimated_steps")), file=sys.stderr, flush=True)
                return False

            try:
                output = runner.run(
                    config, records, budget=Budget(args.get("max_cost_usd"), args.get("price", 0)),
                    callbacks=RunCallbacks(on_step=log, on_checkpoint=None if queued else local.save),
                    workdir=Path(work), resume=resume,
                )
            except GPUOutOfMemoryError as exc:
                if queued or args.get("micro_batch_tokens") or retried or not exc.micro_batch_tokens or exc.micro_batch_tokens < 2048:
                    if retried:
                        raise RuntimeError(f"{exc} (already retried with micro_batch_tokens halved)") from exc
                    raise
                retry_tokens = exc.micro_batch_tokens // 2
            else:
                if queued and output.status == "stopped_budget":
                    raise SystemExit(42)
                if output.status != "completed":
                    raise ValueError(f"Training ended with status {output.status}")
                info = bundle_run(output, Path(work) / bundle.name, run_id)
                # Publish the receipt before the atomic rename so a killed
                # supervisor can authenticate a completed bundle on retry.
                if args.get("device_receipt") and output.artifact_format == "peft_lora":
                    try:
                        Path(args["device_receipt"]).write_text(info.sha256)
                    except OSError as exc:
                        print(f"Could not journal model backup: {exc}", file=sys.stderr)
                info.path.rename(bundle)
                if not queued:
                    local.finish()
                    if samples and not resume and not retried:
                        record_run(samples, resolved, time.monotonic() - started)
                break
        # The failed attempt's model and activations are unreachable once the except block exits.
        release_gpu_memory()
        # The runner hands over every pending checkpoint before it raises, so the newest is complete.
        resume = local.retry_from
        origin = f"step {resume.step}" if resume else "the start"
        print(
            f"Out of GPU memory; retrying from {origin} with micro_batch_tokens={retry_tokens}",
            file=sys.stderr,
            flush=True,
        )
        config = {**config, "micro_batch_tokens": retry_tokens}
        retried = True
    result = {"artifact": str(bundle), "sha256": info.sha256, "format": output.artifact_format}
    if not queued:
        result["steps_completed"] = info.manifest.get("steps_completed")
        if config["recipe_kind"] == "sft":
            result["evaluation"] = _evaluation(output.eval_report)
    if not queued and samples:
        result["local_plan"] = resolved["local_plan"]
        result["actual_micro_batch_tokens"] = config.get("micro_batch_tokens")
    if queued and args.get("report_result"):
        result["manifest"] = info.manifest
        result["eval_report"] = output.eval_report
    if fmt := args.get("export"):
        from .exporter import export

        print(f"Saved {bundle}", file=sys.stderr)
        result["export"] = export(bundle, fmt, directory / fmt)
    return result


def main():
    # Unwind temporary export and serving directories on supervisor shutdown.
    # A worker installs its own lease handoff handlers once it starts polling.
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    # Keep the protocol stream private. Native libraries and subprocesses can
    # write directly to fd 1, bypassing Python's redirect_stdout.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as stdout:
        os.dup2(2, 1)
        _run(stdout)


def _watch_cli(lock_path: str) -> None:
    # Rust holds the only other lock until this process exits. No PID reuse
    # race, polling or dependence on how uv forwards signals and pipes.
    import fcntl

    try:
        with open(lock_path, "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
    finally:
        # Also stop if the launcher removed the lock before we opened it.
        os._exit(1)


def _run(stdout):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", ALLOC_CONF)
    args = json.load(sys.stdin)
    parent_lock = args["records_path"] if args.get("watch_cli") else args.get("parent_lock")
    if parent_lock:
        import threading

        threading.Thread(target=_watch_cli, args=(parent_lock,), daemon=True).start()
    # This process runs one CLI request. Torch imports distributed logging even
    # for single-device training, and PEFT still probes the old property name.
    if sys.platform == "darwin":
        logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").addFilter(
            lambda event: event.getMessage() != "NOTE: Redirects are currently not supported in MacOs."
        )
    warnings.filterwarnings(
        "ignore", message="`is_gradient_checkpointing` is deprecated", category=FutureWarning,
        module=r"transformers\.modeling_utils",
    )
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if args["action"] == "inference":
                from .one_shot import run
                from .model_cache import SetupError

                try:
                    result = run(args)
                except SetupError as exc:
                    result = {"error": exc.code, "message": str(exc)}
                except Exception as exc:
                    result = {
                        "error": "runtime_failed",
                        "message": f"Local inference failed ({type(exc).__name__}). Run grad doctor.",
                    }
                print(json.dumps(result), file=stdout)
                return
            if args["action"] == "fetch":
                fetch(args["dataset"], Path(args["path"]))
                print("{}", file=stdout)
                return
            if args["action"] == "train" and not args.get("plan"):
                print("Dependencies ready · checking training device…", file=sys.stderr)
            selector = os.environ.get("GRAD_TRAINER_DEVICE") or "auto"
            if args["action"] == "train" and args.get("plan") and "--metal-preview" in sys.argv[2:]:
                device = preview_metal(selector)
                if device.id == "mps":
                    engine = "MLX" if args.get("engine") == "mlx" else "PyTorch"
                    args["resolved"]["warnings"].append(
                        f"Memory is estimated from macOS. Training verifies {engine} support before the first step."
                    )
            else:
                device = resolve_device(selector)
            device.activate()
            if args["action"] == "prepare_training":
                if args["engine"] == "mlx":
                    if device.id != "mps":
                        raise ValueError("MLX requires Apple Silicon with Metal available.")
                    import mlx.core as mx
                    from .recipes import mlx_sft  # noqa: F401

                    if not mx.metal.is_available():
                        raise ValueError("MLX could not access Metal.")
                    mx.eval(mx.ones((1,), stream=mx.gpu))
                else:
                    import torch
                    import peft  # noqa: F401
                    import transformers  # noqa: F401

                    torch.ones(1, device=device.id.replace("rocm:", "cuda:", 1)).item()
                print(json.dumps({**asdict(device), "engine": args["engine"]}), file=stdout)
                return
            if args["action"] == "device":
                print(json.dumps(asdict(device)), file=stdout)
                return
            if args["action"] in ("probe", "worker", "local_worker"):
                from . import worker  # Check the host dependencies before changing Compose.

                if args["action"] == "probe":
                    print(json.dumps({"device": asdict(device)}), file=stdout)
                    return
                embedded = args["action"] == "local_worker"
                default_kinds = "train,trainer,import" if embedded else "train,trainer"
                os.environ.update(
                    GRAD_SERVER_URL=args["url"],
                    GRAD_WORKER_TOKEN=args.pop("key"),
                    GRAD_WORKER_KINDS=os.environ.get("GRAD_WORKER_KINDS", "").strip() or default_kinds,
                    GRAD_KERNEL_PREWARM=os.getenv("GRAD_KERNEL_PREWARM", "1") if args.get("registered") else "0",
                )
                if args.get("registered"):
                    import fcntl

                    root = Path(os.environ["GRAD_WORKDIR"])
                    root.mkdir(parents=True, exist_ok=True)
                    with (root / "worker.lock").open("ab") as lock:
                        # Another CLI may briefly hold this lock while checking
                        # for an existing worker. Retry once after its probe.
                        for attempt in range(2):
                            try:
                                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                                break
                            except BlockingIOError:
                                if attempt:
                                    raise ValueError("This worker is already running.") from None
                                time.sleep(0.05)
                        Path(os.environ["GRAD_DRAIN_PATH"]).unlink(missing_ok=True)
                        return worker.main()
                if embedded:
                    return worker.main()
                os.environ["GRAD_LOCAL_STORAGE_PORT"] = str(args["s3_port"])
                if args.get("marker"):
                    os.environ.update(
                        GRAD_LOCAL_WORKER_MARKER=args["marker"],
                        GRAD_LOCAL_WORKER_GENERATION=args["generation"],
                    )
                print(f"Host trainer on {device.id} · {device.name}", file=sys.stderr)
                return worker.main()
            if args["action"] in ("train", "execute"):
                result = train(args, device, stdout)
                if args["action"] == "execute":
                    if args.get("report_result"):
                        print(json.dumps({"result": result}), file=stdout, flush=True)
                    return
            elif args["action"] == "calibrate":
                from .calibrate import calibrate

                os.environ["HF_HUB_OFFLINE"] = "1"
                result = calibrate(args, device)
            elif args["action"] in ("inspect_bundle", "prepare_bundle"):
                from .exporter import prepare_bundle

                result = prepare_bundle(args)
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
        print(json.dumps(result, indent=2), file=stdout)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        sys.exit(f"Grad {args['action']} failed: {error}")
