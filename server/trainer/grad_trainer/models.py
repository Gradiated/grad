"""Resolve catalog model ids to local weight directories.

Resolution order for a model id:

1. ``GRAD_MODEL_PATHS``: a JSON object mapping model id -> local directory or HF repo id.
2. With ``GRAD_DEV_MODELS=1``, the tiny test models of ``dev_models`` (built locally).
3. ``GRAD_MODELS_MIRROR``: a directory (or ``s3://bucket/prefix``) holding
   ``<mirror>/<model id>/`` or ``<mirror>/<HF repo id>/``. For air-gapped installs.
4. The built-in map below, downloaded from the Hugging Face Hub.

Offline mode (``HF_HUB_OFFLINE=1`` or ``GRAD_OFFLINE=1``) never touches the network: a model
that is not already local raises ``ModelUnavailableError`` with what to set.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import string
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from . import dev_models
from .errors import ModelUnavailableError


@dataclass(frozen=True)
class CatalogModel:
    repo: str | None
    family: str  # "causal_lm" | "encoder"
    template_revision: str
    modalities: tuple[str, ...] = ("text",)
    #: A Hub commit the download is pinned to (None: the repo's main branch).
    revision: str | None = None


BUILTIN_MODELS: dict[str, CatalogModel] = {
    # Multimodal checkpoints (LoRA on language decoder; frozen vision towers). Each is pinned to the
    # commit Gradiated Cloud serves: publishing refuses an adapter trained on another one. The 2B
    # is also the router recipe's backbone (recipes/router.py).
    "qwen/qwen3.5-0.8b": CatalogModel(
        "Qwen/Qwen3.5-0.8B", "causal_lm", "qwen3.5@1", ("text", "image"), "2fc06364715b967f1860aea9cf38778875588b17"
    ),
    "qwen/qwen3.5-2b": CatalogModel(
        "Qwen/Qwen3.5-2B", "causal_lm", "qwen3.5@1", ("text", "image"), "15852e8c16360a2fea060d615a32b45270f8a8fc"
    ),
    "qwen/qwen3.5-4b": CatalogModel(
        "Qwen/Qwen3.5-4B", "causal_lm", "qwen3.5@1", ("text", "image"), "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    ),
    "qwen/qwen3.5-9b": CatalogModel(
        "Qwen/Qwen3.5-9B", "causal_lm", "qwen3.5@1", ("text", "image"), "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    ),
    "qwen/qwen3.8-27b": CatalogModel(
        "Qwen/Qwen3.8-27B", "causal_lm", "qwen3.8@1", ("text", "image"), "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    ),
    "thinkingmachines/inkling-2-mini": CatalogModel(
        "thinkingmachines/Inkling-2-Mini", "causal_lm", "inkling2@1", revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
    ),
    # Pinned: the decision recipe's frozen backbone (recipes/decision.py), the BF16 commit (the
    # repo's ``bf16`` branch) its features are extracted with. The repo is gated: the trainer needs
    # an HF_TOKEN with access, or GRAD_MODEL_PATHS / GRAD_MODELS_MIRROR on self-hosted installs.
    "gradiated/linden-1": CatalogModel(
        "gradiated/linden-1", "causal_lm", "gemma4@1", ("text",), "eba925a94f6308f486334be5669399bd620f8fce"
    ),
    "baai/bge-small-en-v1.5": CatalogModel("BAAI/bge-small-en-v1.5", "encoder", "bge@1", revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    "baai/bge-base-en-v1.5": CatalogModel("BAAI/bge-base-en-v1.5", "encoder", "bge@1", revision="a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"),
}

# Retired built-in bases kept out of BUILTIN_MODELS (not offered for new runs) so queued,
# resumable, or self-hosted jobs persisted before catalog retirement still resolve their
# Hub repo, chat template, and modalities.
LEGACY_MODELS: dict[str, CatalogModel] = {
    "qwen/qwen3-0.6b": CatalogModel("Qwen/Qwen3-0.6B", "causal_lm", "qwen3@3"),
    "qwen/qwen3-1.7b": CatalogModel("Qwen/Qwen3-1.7B", "causal_lm", "qwen3@3"),
    "qwen/qwen3-4b": CatalogModel("Qwen/Qwen3-4B", "causal_lm", "qwen3@3"),
    "qwen/qwen3-8b": CatalogModel("Qwen/Qwen3-8B", "causal_lm", "qwen3@3"),
    "qwen/qwen3-14b": CatalogModel("Qwen/Qwen3-14B", "causal_lm", "qwen3@3"),
    "qwen/qwen3-32b": CatalogModel("Qwen/Qwen3-32B", "causal_lm", "qwen3@3"),
    "qwen/qwen3.6-35b-a3b": CatalogModel("Qwen/Qwen3.6-35B-A3B", "causal_lm", "qwen3.6@1", ("text", "image")),
    "google/gemma-4-e2b-it": CatalogModel("google/gemma-4-E2B-it", "causal_lm", "gemma4-e@1", ("text", "image", "audio")),
    "google/gemma-4-e4b-it": CatalogModel("google/gemma-4-E4B-it", "causal_lm", "gemma4-e@1", ("text", "image", "audio")),
    "google/gemma-4-12b-it": CatalogModel("google/gemma-4-12B-it", "causal_lm", "gemma4@1", ("text", "image")),
    "google/gemma-4-26b-a4b-it": CatalogModel("google/gemma-4-26B-A4B-it", "causal_lm", "gemma4@1", ("text", "image")),
    "google/gemma-4-31b-it": CatalogModel("google/gemma-4-31B-it", "causal_lm", "gemma4@1", ("text", "image")),
    "baai/bge-large-en-v1.5": CatalogModel("BAAI/bge-large-en-v1.5", "encoder", "bge@1"),
    "baai/bge-m3": CatalogModel("BAAI/bge-m3", "encoder", "bge@1"),
    "nomic-ai/nomic-embed-text-v1.5": CatalogModel("nomic-ai/nomic-embed-text-v1.5", "encoder", "nomic@1"),
    "qwen/qwen3-embedding-0.6b": CatalogModel("Qwen/Qwen3-Embedding-0.6B", "encoder", "qwen3-embedding@1"),
}


def _lookup_catalog(model_id: str) -> CatalogModel | None:
    return BUILTIN_MODELS.get(model_id) or LEGACY_MODELS.get(model_id)


_ENCODER_TYPES = {"bert", "roberta", "xlm-roberta", "distilbert", "electra", "deberta-v2", "modernbert"}


@dataclass(frozen=True)
class ResolvedModel:
    model_id: str
    path: Path
    repo: str  # what PEFT's base_model_name_or_path / vLLM should load
    revision: str | None
    family: str
    template_revision: str
    source: str  # "path" | "mirror" | "hub" | "dev"
    modalities: tuple[str, ...] = ("text",)


def is_offline() -> bool:
    return any(
        os.environ.get(var, "").strip().lower() in ("1", "true", "yes")
        for var in ("HF_HUB_OFFLINE", "GRAD_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def _model_paths() -> dict[str, str]:
    raw = os.environ.get("GRAD_MODEL_PATHS", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ModelUnavailableError(f"GRAD_MODEL_PATHS is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ModelUnavailableError("GRAD_MODEL_PATHS must be a JSON object of id -> path.")
    return {str(k).strip().lower(): str(v) for k, v in parsed.items()}


def _family_from_config(path: Path, default: str) -> str:
    try:
        cfg = json.loads((path / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return default
    return "encoder" if str(cfg.get("model_type", "")).lower() in _ENCODER_TYPES else "causal_lm"


def _modalities_from_config(path: Path, default: tuple[str, ...]) -> tuple[str, ...]:
    try:
        cfg = json.loads((path / "config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return default
    mods = ["text"]
    if isinstance(cfg.get("vision_config"), dict):
        mods.append("image")
    if isinstance(cfg.get("audio_config"), dict):
        mods.append("audio")
    return tuple(mods)


def _revision_from_path(path: Path) -> str | None:
    # huggingface_hub snapshots live in .../snapshots/<commit sha>/
    if path.parent.name == "snapshots":
        return path.name
    marker = path / ".grad_revision"
    return marker.read_text().strip() if marker.is_file() else None


def _resolved(model_id: str, path: Path, repo: str, source: str) -> ResolvedModel:
    catalog = _lookup_catalog(model_id)
    family = _family_from_config(path, catalog.family if catalog else "causal_lm")
    template = catalog.template_revision if catalog else ("bge@1" if family == "encoder" else "qwen3@3")
    modalities = catalog.modalities if catalog else _modalities_from_config(path, ("text",))
    return ResolvedModel(
        model_id=model_id,
        path=path,
        repo=repo,
        revision=_revision_from_path(path),
        family=family,
        template_revision=template,
        source=source,
        modalities=modalities,
    )


def _sync_s3_prefix(uri: str, dest: Path) -> bool:
    """Download every object under ``uri`` into ``dest``. Returns False if nothing exists."""
    try:
        import boto3  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelUnavailableError(
            "GRAD_MODELS_MIRROR is an s3:// URI but boto3 is not installed in the trainer image."
        ) from exc
    bucket, _, prefix = uri[len("s3://") :].partition("/")
    prefix = prefix.rstrip("/") + "/"
    client = boto3.client("s3")
    synced: set[str] = set()
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix) :]
            if not rel or rel.endswith("/") or rel.startswith("/") or "\\" in rel or "\x00" in rel or ".." in rel.split("/"):
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.stat().st_size != obj["Size"]:
                client.download_file(bucket, obj["Key"], str(target))
            synced.add(rel)
    # A download killed mid-file leaves its temp file (s3transfer's ``<file>.<8 hex digits>``).
    for path in dest.rglob("*") if synced else ():
        stem, _, suffix = path.name.rpartition(".")
        temp = len(suffix) == 8 and all(c in string.hexdigits for c in suffix)
        if temp and path.is_file() and path.relative_to(dest).with_name(stem).as_posix() in synced:
            path.unlink()
    return bool(synced)


#: Written into an s3:// mirror's local copy once every file is in: a sync cut short (a crash,
#: a kill, a full disk) leaves no marker, so the next run finishes it instead of loading it.
SYNCED_MARKER = ".grad_synced"
#: How long a worker waits for another process sharing the cache to finish syncing a model
#: before it hands its attempt back. A holder that died has released the lock already; this
#: bounds one that is alive but stuck.
SYNC_LOCK_TIMEOUT_S = 3600.0


@contextlib.contextmanager
def _sync_lock(dest: Path) -> Iterator[None]:
    """One sync of ``dest`` at a time across the processes sharing the cache (a node's
    workers on one hostPath): the others wait, then find it synced."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + SYNC_LOCK_TIMEOUT_S
    with open(dest.parent / f".{dest.name}.lock", "a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise ModelUnavailableError(
                        f"Another process sharing the model cache has been syncing {dest} for over "
                        f"{SYNC_LOCK_TIMEOUT_S / 60:.0f} min; this attempt is handed back.",
                        transient=True,
                    ) from None
                time.sleep(min(1.0, left))
        yield


def _synced(dest: Path) -> bool:
    return (dest / SYNCED_MARKER).is_file()


def _mirror_name(name: str) -> bool:
    """A model id or repo usable as a path under the mirror: no empty, '.' or '..' segments,
    so a job's model id can't name a directory outside it."""
    return "\\" not in name and all(part not in ("", ".", "..") for part in name.split("/"))


def _from_mirror(model_id: str, repo: str | None, mirror: str) -> ResolvedModel | None:
    names = [n for n in [model_id] + ([repo] if repo else []) if _mirror_name(n)]
    if mirror.startswith("s3://"):
        cache = Path(os.environ.get("GRAD_MODELS_CACHE", Path.home() / ".cache" / "grad" / "models"))
        for name in names:
            dest = cache / name
            if not _synced(dest):
                with _sync_lock(dest):
                    if not _synced(dest) and _sync_s3_prefix(f"{mirror.rstrip('/')}/{name}", dest):
                        (dest / SYNCED_MARKER).touch()
            if _synced(dest):
                return _resolved(model_id, dest, repo or model_id, "mirror")
        return None
    for name in names:
        candidate = Path(mirror) / name
        if (candidate / "config.json").is_file():
            return _resolved(model_id, candidate, repo or model_id, "mirror")
    return None


def _unavailable(model_id: str, repo: str, how: str, *, transient: bool = False) -> ModelUnavailableError:
    return ModelUnavailableError(
        f"Model '{model_id}' ({repo}) is unavailable: {how}. Set GRAD_MODEL_PATHS="
        f'\'{{"{model_id}": "/path/to/weights"}}\' or GRAD_MODELS_MIRROR to a directory '
        f"containing '{model_id}/' or '{repo}/'.",
        transient=transient,
    )


def _hub_transient(exc: BaseException) -> bool:
    """A Hub failure another attempt may not hit: the network, a timeout, a 5xx or 429. A
    missing or gated repo, revision or file is permanent."""
    from huggingface_hub import errors

    if isinstance(
        exc,
        (errors.RepositoryNotFoundError, errors.GatedRepoError, errors.RevisionNotFoundError, errors.RemoteEntryNotFoundError),
    ):
        return False
    if isinstance(exc, errors.HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return status is None or status == 429 or status >= 500
    return True


def _pinned_revision(model_id: str, repo: str) -> str | None:
    """The catalog's pinned commit, when ``repo`` is the catalog's repo (not a GRAD_MODEL_PATHS override)."""
    catalog = _lookup_catalog(model_id)
    return catalog.revision if catalog and catalog.repo == repo else None


def _from_hub(model_id: str, repo: str, revision: str | None = None) -> ResolvedModel:
    offline = is_offline()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        how = "offline mode is on and" if offline else "the Hub can't be reached:"
        raise _unavailable(model_id, repo, f"{how} huggingface_hub is not installed") from exc
    try:
        path = snapshot_download(
            repo,
            revision=revision or _pinned_revision(model_id, repo),
            local_files_only=offline,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken"],
        )
    except Exception as exc:
        how = (
            "offline mode is on and the weights are not in the local Hugging Face cache"
            if offline
            else f"download from the Hugging Face Hub failed ({type(exc).__name__}: {exc})"
        )
        raise _unavailable(model_id, repo, how, transient=not offline and _hub_transient(exc)) from exc
    return _resolved(model_id, Path(path), repo, "hub")


def resolve_model(model_id: str, *, revision: str | None = None) -> ResolvedModel:
    key = model_id.strip().lower()
    catalog = _lookup_catalog(key)
    repo = catalog.repo if catalog else None

    override = _model_paths().get(key)
    if not override and key in dev_models.DEV_MODELS and dev_models.enabled():
        return _resolved(key, dev_models.ensure(key), key, "dev")
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_dir():
            return _resolved(key, candidate, repo or override, "path")
        if override.startswith(("/", ".", "~")):
            raise ModelUnavailableError(
                f"GRAD_MODEL_PATHS maps '{model_id}' to '{override}', which is not a directory."
            )
        repo = override

    mirror = os.environ.get("GRAD_MODELS_MIRROR", "").strip()
    if mirror:
        found = _from_mirror(key, repo, mirror)
        if found:
            return found

    if repo is None:
        hint = (
            "Its weights are not public." if catalog else "It is not in the trainer's built-in catalog."
        )
        raise ModelUnavailableError(
            f"Model '{model_id}' is unavailable. {hint} Set GRAD_MODEL_PATHS="
            f'\'{{"{model_id}": "/path/to/weights"}}\' or put the weights under GRAD_MODELS_MIRROR.'
        )
    return _from_hub(key, repo, revision)


def _hub_config(model_id: str, repo: str) -> Path:
    """The Hub snapshot directory holding just the base's ``config.json`` (no weights)."""
    offline = is_offline()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise _unavailable(model_id, repo, "huggingface_hub is not installed") from exc
    try:
        return Path(
            hf_hub_download(repo, "config.json", revision=_pinned_revision(model_id, repo), local_files_only=offline)
        ).parent
    except Exception as exc:
        how = (
            "offline mode is on and its config.json is not in the local Hugging Face cache"
            if offline
            else f"fetching its config.json from the Hugging Face Hub failed ({type(exc).__name__}: {exc})"
        )
        raise _unavailable(model_id, repo, how) from exc


def _s3_config(uri: str, dest: Path) -> bool:
    """Download only ``<uri>/config.json`` (and its ``.grad_revision`` marker) into ``dest``.
    Returns False if there is no config.json."""
    try:
        import boto3  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelUnavailableError("GRAD_MODELS_MIRROR is an s3:// URI but boto3 is not installed.") from exc
    bucket, _, prefix = uri[len("s3://") :].partition("/")
    dest.mkdir(parents=True, exist_ok=True)
    client = boto3.client("s3")
    found = False
    for name in ("config.json", ".grad_revision"):
        try:
            client.download_file(bucket, f"{prefix.rstrip('/')}/{name}", str(dest / name))
            found = found or name == "config.json"
        except Exception:
            continue
    return found


def resolve_config(model_id: str) -> tuple[ResolvedModel, dict[str, Any]]:
    """A base model's resolution and its ``config.json``, without downloading its weights.

    Artifact imports check uploaded files against it (hidden size, layers, module shapes).
    The resolution order is :func:`resolve_model`'s; a Hub base fetches ``config.json`` only.
    """
    key = model_id.strip().lower()
    catalog = _lookup_catalog(key)
    repo = catalog.repo if catalog else None
    override = _model_paths().get(key)
    resolved: ResolvedModel | None = None
    if not override and key in dev_models.DEV_MODELS and dev_models.enabled():
        resolved = _resolved(key, dev_models.ensure(key), key, "dev")
    elif override and Path(override).expanduser().is_dir():
        resolved = _resolved(key, Path(override).expanduser(), repo or override, "path")
    else:
        if override and not override.startswith(("/", ".", "~")):
            repo = override
        mirror = os.environ.get("GRAD_MODELS_MIRROR", "").strip()
        if mirror.startswith("s3://"):
            cache = Path(os.environ.get("GRAD_MODELS_CACHE", Path.home() / ".cache" / "grad" / "models"))
            for name in [n for n in [key] + ([repo] if repo else []) if _mirror_name(n)]:
                weights, configs = cache / name, cache / ".configs" / name
                if _synced(weights):
                    resolved = _resolved(key, weights, repo or key, "mirror")
                elif (configs / "config.json").is_file() or _s3_config(f"{mirror.rstrip('/')}/{name}", configs):
                    resolved = _resolved(key, configs, repo or key, "mirror")
                if resolved:
                    break
        elif mirror:
            resolved = _from_mirror(key, repo, mirror)
        if resolved is None:
            if repo is None:
                resolve_model(model_id)  # raises the same error a run would
            resolved = _resolved(key, _hub_config(key, str(repo)), str(repo), "hub")
    try:
        config = json.loads((resolved.path / "config.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelUnavailableError(f"Model '{model_id}' has no readable config.json at {resolved.path}.") from exc
    return resolved, config


def describe_model(resolved: ResolvedModel) -> dict[str, Any]:
    described: dict[str, Any] = {
        "base_model": resolved.model_id,
        "base_model_repo": resolved.repo,
        "base_model_revision": resolved.revision,
    }
    if resolved.source == "dev":
        described["test_only"] = True  # random tiny weights (grad local up)
    return described
