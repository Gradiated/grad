"""Artifact bundle formats: versions, the files each format must contain, and schema validation.

The formats are specified in ``docs/ARTIFACT_FORMATS.md``. Their JSON Schemas live in
``grad_trainer/artifact_schemas/`` (the repository's ``spec/artifacts/`` points there):
``manifest.schema.json`` for ``manifest.json`` and ``<format>.schema.json`` for the format's
config file. ``bundle_directory`` validates every bundle the trainer writes.
"""

from __future__ import annotations

import functools
import json
import struct
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from . import __version__

SCHEMA_DIR = Path(__file__).resolve().parent / "artifact_schemas"
#: Bumped when a format changes in a way an existing loader can't read. Version 2 adds the
#: required ``provenance`` to final manifests (the files and configs are unchanged), so
#: readers accept 1 and 2 (``READABLE_VERSIONS``) and read a version 1 manifest as a run's.
FORMAT_VERSIONS: dict[str, int] = {
    "peft_lora": 2,
    "merged_safetensors": 2,
    "cartridge": 2,
    "encoder_safetensors": 2,
    "router_bundle": 3,
    "decision_bundle": 3,
    "reward_bundle": 2,
    "reference": 2,
}
#: Version 3: router_bundle (an MLP head on a truncated frozen Qwen3.5-2B) and decision_bundle
#: (per-question residual MLP heads on frozen linden-1).
READABLE_VERSIONS = (1, 2, 3)
#: The file each format's ``<format>.schema.json`` validates (for a cartridge, the safetensors header).
CONFIG_FILES: dict[str, str] = {
    "peft_lora": "adapter_config.json",
    "merged_safetensors": "config.json",
    "cartridge": "cartridge.safetensors",
    "encoder_safetensors": "grad_embedding.json",
    "router_bundle": "router_config.json",
    "decision_bundle": "decision_config.json",
    "reward_bundle": "reward_config.json",
}
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
MAX_SAFETENSORS_HEADER = 1024 * 1024


def stamp(manifest: dict[str, Any]) -> dict[str, Any]:
    """Add ``created_by`` and the writer's ``format_version`` for the manifest's ``format``."""
    out = {**manifest, "created_by": {"name": "grad-trainer", "version": __version__}}
    if manifest.get("format") in FORMAT_VERSIONS:
        out["format_version"] = FORMAT_VERSIONS[manifest["format"]]
    return out


@functools.cache
def _validator(name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def check(name: str, instance: Any, label: str) -> None:
    """Raise ``ValueError`` naming the first violation of ``<name>.schema.json``."""
    error = next(iter(sorted(_validator(name).iter_errors(instance), key=lambda e: list(e.absolute_path))), None)
    if error is not None:
        where = "/".join(str(p) for p in error.absolute_path) or "(root)"
        raise ValueError(f"{label} does not match {name}.schema.json at {where}: {error.message}")


def safetensors_header(path: Path) -> dict[str, Any]:
    """The JSON header of a safetensors file (tensor dtypes, shapes and ``__metadata__``)."""
    with open(path, "rb") as fh:
        (size,) = struct.unpack("<Q", fh.read(8))
        if not 0 < size <= MAX_SAFETENSORS_HEADER:
            raise ValueError(f"{path.name} has an invalid safetensors header length.")
        header = json.loads(fh.read(size))
    if not isinstance(header, dict):
        raise ValueError(f"{path.name} has an invalid safetensors header.")
    return header


def read_config(fmt: str, root: Path) -> dict[str, Any]:
    path = Path(root) / CONFIG_FILES[fmt]
    return safetensors_header(path) if path.suffix == ".safetensors" else json.loads(path.read_text())


def validate_bundle(manifest: dict[str, Any], root: Path) -> None:
    """Check a bundle's manifest and its format's config file (in ``root``) against the schemas."""
    check("manifest", manifest, "manifest.json")
    fmt = manifest["format"]
    if fmt not in CONFIG_FILES:
        return
    config = read_config(fmt, root)
    check(fmt, config, CONFIG_FILES[fmt])
    if fmt in ("router_bundle", "decision_bundle", "reward_bundle"):
        needed = [config["head_file"]] + (list(ADAPTER_FILES) if config["adapter"]["kind"] == "lora" else [])
        if fmt == "decision_bundle" and config["format_version"] >= 3:
            check_decision_heads(config, root / config["head_file"])
        missing = [name for name in needed if name not in manifest["files"]]
        if missing:
            raise ValueError(f"{fmt} bundle is missing {missing}.")


#: decision_bundle v3: each question's tensors, by name suffix -> shape (H hidden size, D head width, K outputs).
DECISION_HEAD_TENSORS = ("alpha", "norm.weight", "norm.bias", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")


#: decision_bundle v3: every head tensor is finite with |x| <= this.
DECISION_HEAD_MAX_ABS = 1e4
#: decision_bundle v3: the most questions one model answers.
DECISION_MAX_QUESTIONS = 64


def decision_head_shapes(hidden_size: int, width: int, outputs: int) -> dict[str, list[int]]:
    return {
        "alpha": [1],
        "norm.weight": [hidden_size],
        "norm.bias": [hidden_size],
        "fc1.weight": [width, hidden_size],
        "fc1.bias": [width],
        "fc2.weight": [outputs, width],
        "fc2.bias": [outputs],
    }


def check_decision_heads(config: dict[str, Any], head_path: Path) -> None:
    """decision_bundle v3: the head file holds exactly each question's F32 tensors at the
    shapes ``decision_config.json`` implies, and the heads match the questions."""
    questions, heads = config["questions"], config["heads"]
    if len(questions) > DECISION_MAX_QUESTIONS:
        raise ValueError(f"decision_config.json has {len(questions)} questions; at most {DECISION_MAX_QUESTIONS}.")
    if set(questions) != set(heads):
        raise ValueError(f"decision_config.json heads {sorted(heads)} don't match questions {sorted(questions)}.")
    expected: dict[str, list[int]] = {}
    for name, question in questions.items():
        outputs = 1 if question["type"] == "noul" else len(question["options"])
        if heads[name]["outputs"] != outputs:
            raise ValueError(f"decision_config.json heads/{name}/outputs is {heads[name]['outputs']}, expected {outputs}.")
        shapes = decision_head_shapes(config["hidden_size"], config["head"]["hidden"], outputs)
        expected.update({f"{name}.{suffix}": shape for suffix, shape in shapes.items()})
    header = {k: v for k, v in safetensors_header(head_path).items() if k != "__metadata__"}
    if set(header) != set(expected):
        missing, extra = sorted(set(expected) - set(header)), sorted(set(header) - set(expected))
        raise ValueError(f"{head_path.name} tensors don't match the questions (missing {missing}, unexpected {extra}).")
    for tensor, info in header.items():
        if info.get("dtype") != "F32" or list(info.get("shape", [])) != expected[tensor]:
            raise ValueError(
                f"{head_path.name}: {tensor} is {info.get('dtype')} {info.get('shape')}, expected F32 {expected[tensor]}."
            )
    from safetensors.numpy import load_file

    for tensor, values in load_file(str(head_path)).items():
        if values.size and not (abs(values) <= DECISION_HEAD_MAX_ABS).all():  # NaN fails the comparison too
            raise ValueError(f"{head_path.name}: {tensor} has values that are not finite or exceed |{DECISION_HEAD_MAX_ABS:g}|.")
