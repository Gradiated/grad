"""Recipe/import runner doubles for the worker's recipe-runner seam (grad_trainer.runner_types)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from grad_trainer.errors import GPUOutOfMemoryError
from grad_trainer.runner_types import ImportSummary, RunOutput

#: The stable manifest fields of a peft_lora bundle (docs/ARTIFACT_FORMATS.md).
STUB_MANIFEST = {
    "recipe_kind": "sft",
    "base_model": "qwen/qwen3-0.6b",
    "base_model_repo": "Qwen/Qwen3-0.6B",
    "base_model_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
    "deployable": True,
}


def write_lora(directory: Path) -> None:
    """A fake PEFT LoRA adapter whose adapter_config.json matches peft_lora.schema.json."""
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "v_proj"],
        "base_model_name_or_path": STUB_MANIFEST["base_model_repo"],
        "revision": STUB_MANIFEST["base_model_revision"],
        "bias": "none",
    }
    (directory / "adapter_config.json").write_text(json.dumps(config))
    (directory / "adapter_model.safetensors").write_bytes(b"weights")


class StubRunner:
    """Recipe runner double: emits `steps` metrics, checkpoints at `checkpoint_at`,
    writes a real artifact dir; on a stop request it returns `cancelled` like the
    v0 recipes do."""

    def __init__(
        self,
        *,
        steps: int = 3,
        checkpoint_at: int | tuple[int, ...] | str | None = 2,
        oom_runs: int = 0,
        step_sleep: float = 0.0,
        status: str = "completed",
        manifest: dict[str, Any] | None = None,
        examples: list[dict[str, Any]] | None = None,
        late_writer: bool = False,
        send_reason: bool = True,
        checkpoint_metadata: dict[str, Any] | None = None,
        load_sleep: float = 0.0,
    ) -> None:
        self.load_sleep = load_sleep  # seconds in loading_model before the first step
        self.examples = examples or []
        self.steps = steps
        self.checkpoint_at = checkpoint_at  # "on_stop": checkpoint the step a stop lands on
        if isinstance(checkpoint_at, int):
            self.checkpoint_steps: tuple[int, ...] = (checkpoint_at,)
        else:
            self.checkpoint_steps = () if checkpoint_at is None or isinstance(checkpoint_at, str) else tuple(checkpoint_at)
        # Hand each periodic checkpoint over only after the next step's on_step, as the
        # loop's background writer can when it is still busy.
        if late_writer and not self.checkpoint_steps:
            raise ValueError("late_writer delays periodic checkpoints: set checkpoint_at to their steps")
        self.late_writer = late_writer
        # False: the emergency and late checkpoints leave metadata["reason"] out, as a runner
        # other than the training loop may.
        self.send_reason = send_reason
        self.checkpoint_metadata = checkpoint_metadata or {}  # merged into every checkpoint
        self.oom_runs = oom_runs  # the first N calls run out of GPU memory at step 1
        self.step_sleep = step_sleep
        self.status = status
        self.manifest = manifest if manifest is not None else {**STUB_MANIFEST, "kind": "final"}
        self.calls: list[dict[str, Any]] = []
        self.exports = 0  # runs that got past the step loop (the real loop's final eval and export)

    def run(self, config, records, *, budget, callbacks, resume, workdir, base=None):  # type: ignore[no-untyped-def]
        resume_files = (
            sorted(p.name for p in resume.checkpoint_dir.iterdir()) if resume else None
        )
        self.calls.append(
            {
                "config": config,
                "records": list(records),
                "budget": budget,
                "resume": resume,
                "resume_files": resume_files,
                "base": base,
                "base_files": sorted(p.name for p in base.directory.iterdir()) if base else None,
            }
        )
        if len(self.calls) <= self.oom_runs:
            raise GPUOutOfMemoryError("qwen/qwen3-8b", int(config.get("micro_batch_tokens") or 16384), "FakeGPU (80.0 GiB)")
        time.sleep(self.load_sleep)
        start = resume.step + 1 if resume else 1
        tokens = 0
        status = self.status
        if callbacks.on_phase:
            callbacks.on_phase("training", start - 1)
        pending: tuple[Any, ...] | None = None  # a periodic checkpoint not yet handed over
        for step in range(start, start + self.steps):
            time.sleep(self.step_sleep)
            tokens += 100
            stop = callbacks.on_step(
                {"step": step, "loss": 1.0 / step, "tokens": tokens, "cost_usd": 0.0}
            )
            if pending is not None:
                callbacks.on_checkpoint(*pending)
                pending = None
            if stop == "checkpoint" or (stop and self.checkpoint_at == "on_stop"):
                if callbacks.on_phase:
                    callbacks.on_phase("checkpointing", step)
                ckpt = Path(workdir) / f"ckpt-{step}"
                write_lora(ckpt)
                metadata = {"artifact_format": "peft_lora", "manifest": STUB_MANIFEST, **self.checkpoint_metadata}
                if self.send_reason:
                    metadata.setdefault("reason", "emergency" if stop == "checkpoint" else "periodic")
                callbacks.on_checkpoint(step, None, ckpt, metadata)
            if stop:
                status = "cancelled"
                break
            if step in self.checkpoint_steps:
                ckpt = Path(workdir) / f"ckpt-{step}"
                write_lora(ckpt)
                metadata = {"artifact_format": "peft_lora", "manifest": STUB_MANIFEST, **self.checkpoint_metadata}
                if self.late_writer:
                    # Like the real loop, the deferred checkpoint carries its reason. The
                    # immediate path leaves it out to exercise the worker's fallback.
                    if self.send_reason:
                        metadata.setdefault("reason", "periodic")
                    pending = (step, 0.5, ckpt, metadata)
                else:
                    callbacks.on_checkpoint(step, 0.5, ckpt, metadata)
        if pending is not None:
            callbacks.on_checkpoint(*pending)
        self.exports += 1
        out = Path(workdir) / "artifact"
        write_lora(out)
        return RunOutput(
            status=status,
            artifact_dir=out,
            artifact_format="peft_lora",
            manifest=self.manifest,
            # Shaped like RecipeRunner's report: the server validates its core fields.
            eval_report={
                "metric_name": "eval_loss",
                "selected_step": start + self.steps - 1,
                "best_step": None,
                "final_step": start + self.steps - 1,
                "train_records": len(records),
                "eval_records": 0,
                "warnings": [],
                "eval_loss": 0.1,
            },
            tokens_processed=tokens // 2,
            examples=self.examples,
        )


class StubImporter:
    def __init__(self, *, batches: int = 2, batch_size: int = 3) -> None:
        self.batches = batches
        self.batch_size = batch_size
        self.sources: list[dict[str, Any]] = []

    def run(self, source, connector, *, emit_batch, workdir, source_page=None):  # type: ignore[no-untyped-def]
        self.sources.append(
            {
                **source,
                "content": Path(source["path"]).read_bytes()
                if source.get("kind") == "file"
                else None,
                "connector": connector,
            }
        )
        for b in range(self.batches):
            emit_batch(
                [
                    {"messages": [{"role": "user", "content": f"{b}-{i}"}]}
                    for i in range(self.batch_size)
                ]
            )
        return ImportSummary(
            records=self.batches * self.batch_size,
            skipped=1,
            errors=["line 4: invalid JSON (Expecting value)"],
        )
