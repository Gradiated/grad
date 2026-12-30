"""Plan and run a recipe on this machine using the installed Grad CLI."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, TypeAlias

from ._errors import GradConfigError, GradError
from ._format import format_plan
from ._helpers import run_body
from ._models import APIObject, AttrDict, Plan
from .recipes import Recipe
from .records import PreferencePair, Record, Trajectory, Triplet, coerce_record
from .specs import SplitSpec

__all__ = ["LocalPlan", "LocalRun", "plan", "train"]

DatasetInput: TypeAlias = str | os.PathLike[str] | Iterable[Mapping[str, Any] | Record | PreferencePair | Trajectory | Triplet]
RecipeInput: TypeAlias = Recipe | Mapping[str, Any]
SplitInput: TypeAlias = SplitSpec | Mapping[str, Any] | None
ExportFormat: TypeAlias = Literal["peft_dir", "merged_hf", "gguf", "ollama"]


@dataclass(kw_only=True, repr=False, eq=False)
class LocalPlan(Plan):
    """The resolved recipe and local device. Price is a Cloud estimate."""

    device: AttrDict
    _converters = {**Plan._converters, "device": lambda value, _: AttrDict(value)}

    def __str__(self) -> str:
        device = f"{self.device.id} · {self.device.name}"
        if self.device.get("memory_gib") is not None:
            device += f" · {self.device.memory_gib:g} GiB"
        return format_plan(self, device=device)


@dataclass(kw_only=True, repr=False, eq=False)
class LocalRun(APIObject):
    """A completed run. The bundle and optional export are absolute paths on this machine."""

    artifact: Path
    format: str
    sha256: str
    export: Path | None = None

    _repr_fields = ("artifact", "format")
    _converters = {key: lambda value, _: Path(value).absolute() for key in ("artifact", "export")}


def _dataset(dataset: DatasetInput, root: Path) -> str:
    if isinstance(dataset, (str, os.PathLike)):
        return os.fspath(dataset)
    if isinstance(dataset, (Mapping, bytes)):
        raise TypeError("Pass a path, hf:// dataset, or iterable of records, e.g. [record].")
    path = root / "records.jsonl"
    with path.open("x", encoding="utf-8") as file:
        for record in dataset:
            json.dump(coerce_record(record), file, ensure_ascii=False, allow_nan=False)
            file.write("\n")
    return str(path)


def _invoke(
    dataset: DatasetInput,
    name: str,
    recipe: RecipeInput,
    split: SplitInput,
    device: str | None,
    qlora: bool,
    *,
    preview: bool,
    export: ExportFormat | None = None,
    resume: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    # Reuse managed-run recipe and split serialization. Only direct execution
    # accepts a filesystem path instead of a dataset slug.
    body = run_body(dataset="local", name=name, recipe=recipe, split=split, max_cost_usd=None)
    with TemporaryDirectory(prefix="grad-local-") as directory:
        root = Path(directory)
        body["dataset"] = _dataset(dataset, root)
        # Keep records, URI and recipe contents out of the command line.
        request = root / "request.json"
        request.write_text(json.dumps(body, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        args = ["grad", "train", "--local", "--json", "-f", str(request)]
        if device is not None:
            args.append(f"--device={device}")
        if preview:
            args.append("--plan")
        if qlora:
            args.append("--qlora")
        if export is not None:
            args.append(f"--export={export}")
        if resume is not None:
            args.append(f"--resume={os.fspath(resume)}")
        try:
            # Progress and runtime diagnostics stream to the caller's stderr.
            result = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=False)
        except FileNotFoundError as exc:
            raise GradConfigError("Install the Grad CLI and put 'grad' on PATH to train locally.") from exc

    try:
        envelope = json.loads(result.stdout)
    except ValueError:
        envelope = None
    if isinstance(envelope, dict):
        error = envelope.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            raise GradError(error["message"], code=error.get("code"))
        data = envelope.get("data")
        if result.returncode == 0 and envelope.get("ok") is True and isinstance(data, dict):
            if preview and isinstance(data.get("resolved_config"), dict):
                hardware = data.get("device")
                if isinstance(hardware, dict) and all(isinstance(hardware.get(k), str) for k in ("id", "name")):
                    return data
            if not preview and all(isinstance(data.get(key), str) for key in ("artifact", "format", "sha256")):
                return data
    raise GradError(
        f"Invalid response from 'grad train --local' (exit {result.returncode}). Check the installed Grad CLI version.",
        code="invalid_response",
    )


def plan(
    dataset: DatasetInput,
    *,
    name: str,
    recipe: RecipeInput,
    split: SplitInput = None,
    device: str | None = None,
    qlora: bool = False,
) -> LocalPlan:
    """Preview training on this host. Accepts a file, hf:// URI, or iterable of SDK records or dicts."""
    data = _invoke(dataset, name, recipe, split, device, qlora, preview=True)
    # Older installed CLIs may return both hosted and local estimates.
    data["estimated_duration_s"] = 0
    local = data.get("local_plan")
    if isinstance(local, dict):
        local["estimated_seconds"] = None
    return LocalPlan.from_api(data)


def train(
    dataset: DatasetInput,
    *,
    name: str,
    recipe: RecipeInput,
    split: SplitInput = None,
    device: str | None = None,
    qlora: bool = False,
    export: ExportFormat | None = None,
    resume: str | os.PathLike[str] | None = None,
) -> LocalRun:
    """Train synchronously on one local device.

    Use qlora=True for NF4 SFT on CUDA. To continue from an interrupted
    run, pass its directory as resume= with the same dataset and recipe.
    """
    data = _invoke(dataset, name, recipe, split, device, qlora, preview=False, export=export, resume=resume)
    return LocalRun.from_api(data)
