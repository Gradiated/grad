"""Shared test helpers. Torch tests import ``torch_case`` and skip cleanly without torch."""

from __future__ import annotations

import os
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

from fixtures.tiny_models import BERT_ID, QWEN_ID, QWEN_TEACHER_ID, ensure_tiny_models, torch_available

from grad_trainer.runner_types import BaseArtifact, Budget, ResumeState, RunCallbacks, RunOutput

__all__ = ["BERT_ID", "QWEN_ID", "QWEN_TEACHER_ID", "Recorder", "TempDirCase", "TorchCase", "fake_hf_datasets", "run_recipe"]

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


_IN_REPO = object()


def fake_hf_datasets(
    load_dataset: Any,
    *,
    data_files: Any = _IN_REPO,
    base_path: Any = _IN_REPO,
    name: str = "json",
    resolve_pattern: Any = None,
) -> Any:
    """A stand-in for the ``datasets`` module, as far as Hugging Face imports use it.

    ``load_dataset(repo, config, **kwargs)`` supplies the rows, as ``datasets.load_dataset`` would;
    tests may replace it on the returned module. The builder reports files inside the Hub repo
    unless ``data_files`` or ``base_path`` say otherwise. ``builders`` lists the builders made,
    each with the ``split`` it streamed (``None`` when it never did).
    """
    commit = "0123456789abcdef0123456789abcdef01234567"
    fake = types.SimpleNamespace(load_dataset=load_dataset, builders=[])
    fake.data_files = types.SimpleNamespace(resolve_pattern=resolve_pattern or (lambda pattern, base_path=None, **kwargs: []))

    def load_dataset_builder(repo: str, config: Any = None, **kwargs: Any) -> Any:
        root = f"hf://datasets/{repo}@{commit}"
        builder = types.SimpleNamespace(name=name, base_path=root if base_path is _IN_REPO else base_path, split=None)
        builder.config = types.SimpleNamespace(
            data_files={"train": [f"{root}/train.jsonl"]} if data_files is _IN_REPO else data_files
        )

        def as_streaming_dataset(split: Any = None) -> Any:
            builder.split = split
            return fake.load_dataset(repo, config, split=split, streaming=True, **kwargs)

        builder.as_streaming_dataset = as_streaming_dataset
        fake.builders.append(builder)
        return builder

    fake.load_dataset_builder = load_dataset_builder
    return fake


class TempDirCase(unittest.TestCase):
    def tmpdir(self) -> Path:
        path = Path(tempfile.mkdtemp(prefix="grad-trainer-test-"))
        self.addCleanup(shutil.rmtree, path, True)
        return path


@unittest.skipUnless(torch_available(), "torch, transformers and peft are not installed")
class TorchCase(TempDirCase):
    """Base class for tests that train tiny real models (CPU, 4 threads)."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        import transformers

        transformers.utils.logging.set_verbosity_error()
        transformers.utils.logging.disable_progress_bar()
        ensure_tiny_models()


class Recorder:
    """Collects callback calls; copies checkpoint directories while they are valid."""

    def __init__(self, root: Path, stop_after: int | None = None, stop_with: bool | str = True) -> None:
        self.root = root
        self.stop_after = stop_after
        self.stop_with = stop_with
        self.phases: list[tuple[str, int]] = []
        self.metrics: list[dict[str, Any]] = []
        self.checkpoints: list[tuple[int, float | None, Path, dict[str, Any]]] = []

    def on_step(self, metric: dict[str, Any]) -> bool | str:
        self.metrics.append(metric)
        stop = self.stop_after is not None and metric["step"] >= self.stop_after
        return self.stop_with if stop else False

    def on_phase(self, phase: str, step: int) -> None:
        self.phases.append((phase, step))

    def on_checkpoint(self, step: int, score: float | None, directory: Path, metadata: dict[str, Any]) -> None:
        copy = self.root / f"ckpt-{step}-{len(self.checkpoints)}"
        shutil.copytree(directory, copy)
        self.checkpoints.append((step, score, copy, metadata))

    def callbacks(self) -> RunCallbacks:
        return RunCallbacks(on_step=self.on_step, on_checkpoint=self.on_checkpoint, on_phase=self.on_phase)


def run_recipe(
    kind: str,
    config: dict[str, Any],
    records: list[dict[str, Any]],
    workdir: Path,
    *,
    max_cost_usd: float | None = None,
    price: float = 1.0,
    recorder: Recorder | None = None,
    resume: ResumeState | None = None,
    base: BaseArtifact | None = None,
) -> RunOutput:
    from grad_trainer.recipes import get_recipe_runner

    return get_recipe_runner(kind).run(
        config,
        records,
        budget=Budget(max_cost_usd=max_cost_usd, price_per_million_tokens=price),
        callbacks=recorder.callbacks() if recorder else None,
        resume=resume,
        workdir=workdir,
        base=base,
    )
