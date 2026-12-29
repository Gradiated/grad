"""The recipe runner seam: ``runner.run(config, records, *, budget, callbacks, resume, workdir)``."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Sequence

from ..config import TrainSpec, parse_train_spec
from ..errors import GPUOutOfMemoryError, RecipeConfigError
from ..gpu import describe_gpu, is_out_of_memory
from ..local_data import JsonRows
from ..runner_types import BaseArtifact, Budget, ResumeState, RunCallbacks, RunOutput
from ..records import MergedDataset
from ..run_examples import collect_examples
from ..splits import split_indices
from ..trainer import TrainingLoop, TrainingTask, disk_full


def _export_artifact(task: TrainingTask, directory: Path, callbacks: RunCallbacks | None) -> None:
    prepare = getattr(task, "prepare_final_export", None)
    export = prepare() if prepare else task.export
    clear = callbacks.before_checkpoint_write if callbacks else None
    pending = callbacks.has_pending_checkpoint if callbacks else None
    for attempt in range(2):
        shutil.rmtree(directory, ignore_errors=True)
        try:
            directory.mkdir(parents=True)
            export(directory)
            return
        except Exception as exc:
            if attempt or not clear or not pending or not pending() or not disk_full(exc):
                raise
            clear()


class RecipeRunner:
    """Base runner: parse config, split, build the recipe's task, run the shared loop, export."""

    kind = ""
    backend = "torch"
    #: Whether the recipe can start from an earlier artifact's LoRA adapter.
    continues_adapters = False

    def build_task(
        self,
        spec: TrainSpec,
        train: Sequence[dict[str, Any]],
        held_out: Sequence[dict[str, Any]],
        workdir: Path,
        base: BaseArtifact | None,
    ) -> TrainingTask:  # pragma: no cover - abstract
        raise NotImplementedError

    def split_strategy(self, spec: TrainSpec) -> str:
        return spec.split.strategy

    def prepare_records(self, spec: TrainSpec, records: Sequence[dict[str, Any]]) -> Sequence[dict[str, Any]]:
        """Hook to annotate records before the split (e.g. grouping keys)."""
        return records

    def run(
        self,
        config: dict[str, Any],
        records: Sequence[dict[str, Any]],
        *,
        budget: Budget,
        callbacks: RunCallbacks | None = None,
        resume: ResumeState | None = None,
        workdir: Path,
        base: BaseArtifact | None = None,
    ) -> RunOutput:
        """Train and export. Running out of GPU memory raises ``GPUOutOfMemoryError``."""
        self._model = str(config.get("model") or "")
        self._micro_batch_tokens: int | None = None
        try:
            return self._run(config, records, budget, callbacks, resume, Path(workdir), base)
        except Exception as exc:
            if not is_out_of_memory(exc):
                raise
            raise GPUOutOfMemoryError(self._model, self._micro_batch_tokens, describe_gpu()) from exc

    def _run(
        self,
        config: dict[str, Any],
        records: Sequence[dict[str, Any]],
        budget: Budget,
        callbacks: RunCallbacks | None,
        resume: ResumeState | None,
        workdir: Path,
        base: BaseArtifact | None,
    ) -> RunOutput:
        spec = parse_train_spec(self.kind, config)
        self._model = spec.model
        if (base is not None) != (spec.base_artifact_id is not None):
            raise RecipeConfigError(
                "The run config's base_artifact and the starting adapter the worker loaded don't match."
            )
        if base is not None and not self.continues_adapters:
            raise RecipeConfigError(f"Recipe '{self.kind}' can't continue training from an artifact.")
        if base is not None and base.artifact_id != spec.base_artifact_id:
            raise RecipeConfigError(
                f"Worker loaded artifact '{base.artifact_id}', but the run starts from '{spec.base_artifact_id}'."
            )
        workdir.mkdir(parents=True, exist_ok=True)
        prepared = self.prepare_records(spec, records)
        # A MergedDataset splits on its in-memory heads and stays on disk.
        train_idx, eval_idx = split_indices(
            prepared.heads if isinstance(prepared, MergedDataset) else prepared,
            strategy=self.split_strategy(spec),
            eval_fraction=spec.split.eval_fraction,
            seed=spec.split.seed,
        )
        train: Sequence[dict[str, Any]]
        held_out: Sequence[dict[str, Any]]
        if isinstance(prepared, (MergedDataset, JsonRows)):
            train, held_out = prepared.select(train_idx), prepared.select(eval_idx)
        else:
            train, held_out = [prepared[i] for i in train_idx], [prepared[i] for i in eval_idx]
        del prepared
        task = self.build_task(spec, train, held_out, workdir, base)
        train_records, eval_records = len(train), len(held_out)
        del train, held_out
        self._micro_batch_tokens = getattr(task, "micro_batch_tokens", spec.micro_batch_tokens)
        close = getattr(task, "close", None)
        try:
            common = {
                "recipe_kind": self.kind,
                "backend": self.backend,
                "lr": spec.lr,
                "lr_source": spec.lr_source,
                "rule_version": spec.rule_version,
                "seed": spec.seed,
                "select": spec.select,
                "base_artifact": spec.base_artifact_id,
                **task.manifest(),
            }
            loop = TrainingLoop(
                task,
                spec,
                budget=budget,
                callbacks=callbacks,
                resume=resume,
                workdir=workdir,
                checkpoint_metadata={**common, "manifest": common},
            ).run()

            # Report on the selected weights before export: a merged export consumes the adapter.
            # Never as "training" (a run resumed at its last step takes no step first): the
            # worker's hung-step watchdog times that phase.
            if callbacks is not None and callbacks.on_phase is not None:
                callbacks.on_phase("evaluating", loop.step)
            report = task.final_report()
            examples = collect_examples(task)
            artifact_dir = workdir / "artifact"
            _export_artifact(task, artifact_dir, callbacks)

            warnings = list(task.warnings) + loop.warnings + list(report.pop("warnings", []))
            eval_report = {
                **report,
                "metric_name": task.metric_name,
                "metric_mode": task.metric_mode,
                "selected_step": loop.selected_step,
                "best_step": loop.best_step,
                "final_step": loop.step,
                "train_records": train_records,
                "eval_records": eval_records,
                "warnings": warnings,
            }
            manifest = {
                **common,
                **task.manifest(),
                "kind": "final",
                "format": task.artifact_format,
                "status": loop.status,
                "select": loop.select,
                "selected_step": loop.selected_step,
                "steps_completed": loop.step,
                "total_steps": loop.total_steps,
                "tokens_total": loop.tokens_total,
            }
            return RunOutput(
                status=loop.status,
                artifact_dir=artifact_dir,
                artifact_format=task.artifact_format,
                manifest=manifest,
                eval_report=eval_report,
                tokens_processed=loop.tokens_total - loop.tokens_at_start,
                examples=examples,
            )
        finally:
            if close is not None:
                close()
