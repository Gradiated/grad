"""Sampling backends for ``LoraEngine``: HF ``generate`` and colocated vLLM."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
import weakref
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, Sequence

import torch

from . import logs
from ._vllm_worker import MAX_FRAME_BYTES as _MAX_FRAME_BYTES
from ._vllm_worker import recv_msg as _recv_msg
from ._vllm_worker import send_msg as _send_msg
from .backends import torch_common as tc
from .errors import RecipeConfigError, RecipeDataError
from .multimodal import (
    MAX_AUDIO_PER_DATUM,
    MAX_IMAGES_PER_DATUM,
    MediaItem,
    build_mm_inputs,
    collapse_mm_placeholders,
    group_mm_rows,
)

if TYPE_CHECKING:
    from .engine import LoraEngine

Abort = Callable[[], bool] | None
StreamCallback = Callable[[list[dict[str, Any]]], None] | None

_MiB = 1024**2
_GiB = 1024**3
_VLLM_LARGE_GPU_BYTES = 60 * _GiB
_VLLM_LARGE_GPU_BATCH_TOKENS = 256 * 1024
_VLLM_OVERHEAD_BYTES = 3 * _GiB
_VLLM_KV_SAFETY_FACTOR = 0.85
_VLLM_MIN_MAX_MODEL_LEN = 1024
_ABORT_POLL_S = 0.02
_SHUTDOWN_WAIT_S = 5.0
_INIT_BACKOFF_S = 30.0
_PROFILE_TTL_S = 300.0
_STREAM_BATCH_TOKENS = 4
_STREAM_FLUSH_INTERVAL_S = 0.04

DEFAULT_VLLM_ALLOW_ARCHS: frozenset[str] = frozenset(
    {
        "Qwen3ForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen2ForCausalLM",
        "LlamaForCausalLM",
    }
)
_FORWARD_WEIGHTS = ("current", "base", "initial")
_SNAPSHOT_PREFIX = "snapshot:"


class _IncrementalDecoder:
    """Decode a growing token sequence into UTF-8-safe incremental text deltas."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._tokens: list[int] = []
        self._emitted = ""

    def push(self, new_tokens: Sequence[int], *, final: bool = False) -> str:
        if new_tokens:
            self._tokens.extend(int(t) for t in new_tokens)
        if not self._tokens:
            return ""
        full = self._tokenizer.decode(self._tokens, skip_special_tokens=True)
        if not final and full.endswith("\ufffd"):
            full = full.rstrip("\ufffd")
        if len(full) <= len(self._emitted):
            return ""
        if full.startswith(self._emitted):
            delta = full[len(self._emitted) :]
            self._emitted = full
            return delta
        common = 0
        limit = min(len(full), len(self._emitted))
        while common < limit and full[common] == self._emitted[common]:
            common += 1
        delta = full[common:]
        self._emitted = full
        return delta


@dataclass(frozen=True)
class SampleItem:
    prompt_tokens: list[int]
    num_samples: int
    max_tokens: int
    temperature: float
    top_p: float
    stop_ids: list[int]
    stop_strings: list[str]
    seed: int | None
    top_k: int | None = None
    top_logprobs: int = 0
    prompt_logprobs: bool = False
    media: tuple[MediaItem, ...] = ()
    stream: bool = False


class Sampler(Protocol):
    def sample_many(
        self,
        items: Sequence[SampleItem],
        *,
        weights: str,
        abort: Abort = None,
        on_chunk: StreamCallback = None,
    ) -> list[list[dict[str, Any]]]: ...

    def on_train_start(self) -> None: ...

    def drop_snapshots(self, keep: set[int]) -> None: ...

    def evict_adapter(self, key: str) -> None: ...

    def close(self) -> None: ...


class _SampledLogprobs:
    """A logits processor that applies ``temperature``, ``top_k`` and ``top_p`` itself
    (transformers' own warpers, so the numbers are theirs) and keeps the log-prob (and optional
    ``top_logprobs``) of each sampled token under that processed distribution: what ``generate``
    samples from (its warpers stay off). Custom processors get the logits before transformers'
    warpers, and the token sampled from step t is the last of ``input_ids`` at step t + 1. It
    holds one step's ``[rows, vocab]``; ``output_logits``/``output_scores`` keep every step's for
    the whole call (Qwen3: 608 KB a generated token, four times its KV cache at 8B), so a
    KV-budget batch ran out of GPU memory. ``temperature`` 0 (greedy) applies nothing: the plain
    log-probs."""

    def __init__(
        self,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        top_logprobs: int = 0,
    ) -> None:
        from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

        self.warpers: list[Any] = []
        if temperature > 0 and temperature != 1.0:
            self.warpers.append(TemperatureLogitsWarper(temperature))
        if temperature > 0 and top_k is not None:
            self.warpers.append(TopKLogitsWarper(int(top_k)))
        if temperature > 0 and top_p < 1.0:
            self.warpers.append(TopPLogitsWarper(top_p))
        self.top_logprobs = int(top_logprobs)
        self.last: torch.Tensor | None = None
        self.last_top: tuple[torch.Tensor, torch.Tensor] | None = None
        self.steps: list[torch.Tensor] = []
        self.top_steps: list[tuple[torch.Tensor, torch.Tensor]] = []

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.last is not None:
            self.steps.append(self.last.gather(-1, input_ids[:, -1:]).squeeze(-1))
            if self.last_top is not None:
                self.top_steps.append(self.last_top)
        for warper in self.warpers:
            scores = warper(input_ids, scores)
        lp = torch.log_softmax(scores.float(), dim=-1)
        self.last = lp
        if self.top_logprobs > 0:
            k = min(self.top_logprobs, int(lp.shape[-1]))
            vals, idxs = torch.topk(lp, k=k, dim=-1, sorted=True)
            self.last_top = (idxs.detach().cpu(), vals.detach().cpu())
        return scores

    def finish(self, new: torch.Tensor) -> torch.Tensor:
        """``[rows, steps]`` log-probs of ``new`` (the generated tokens)."""
        if self.last is not None:
            self.steps.append(self.last.gather(-1, new[:, len(self.steps) : len(self.steps) + 1]).squeeze(-1))
            self.last = None
            if self.last_top is not None:
                self.top_steps.append(self.last_top)
                self.last_top = None
        return torch.stack(self.steps, dim=1) if self.steps else new.new_zeros((new.shape[0], 0), dtype=torch.float32)

    def top_logprobs_for(self, row: int, end: int) -> list[list[dict[str, Any]]]:
        """Top-K ``{token_id, logprob}`` entries for ``row`` across its ``end`` generated tokens."""
        out: list[list[dict[str, Any]]] = []
        for idxs, vals in self.top_steps[:end]:
            entries = [
                {"token_id": int(tid), "logprob": float(v)}
                for tid, v in zip(idxs[row].tolist(), vals[row].tolist())
                if math.isfinite(float(v))
            ]
            out.append(entries)
        return out


class HFSampler:
    """In-process Hugging Face ``generate`` sampler using ``LoraEngine``'s live model."""

    def __init__(self, engine: LoraEngine) -> None:
        self.engine = engine

    def sample_many(
        self,
        items: Sequence[SampleItem],
        *,
        weights: str,
        abort: Abort = None,
        on_chunk: StreamCallback = None,
    ) -> list[list[dict[str, Any]]]:
        from transformers import GenerationConfig, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
        from transformers.generation.stopping_criteria import StopStringCriteria

        from .engine import OpAborted

        e = self.engine
        if hasattr(e, "ensure_torch_model"):
            e.ensure_torch_model()
        if not items:
            with e._weights(weights):
                return []

        groups: dict[tuple[Any, ...], list[int]] = {}
        for idx, item in enumerate(items):
            key = (
                item.max_tokens,
                item.temperature,
                item.top_p,
                item.top_k,
                item.top_logprobs,
                item.prompt_logprobs,
                tuple(item.stop_ids),
                tuple(item.stop_strings),
                item.seed,
                bool(item.stream and on_chunk is not None),
            )
            groups.setdefault(key, []).append(idx)

        results: list[list[dict[str, Any]]] = [[] for _ in items]
        any_unseeded = any(item.seed is None for item in items)
        rng = tc.rng_state() if any_unseeded else None
        try:
            with e._weights(weights):
                prompt_lp_map: dict[int, list[float]] = {}
                plp_indices = [idx for idx, item in enumerate(items) if item.prompt_logprobs]
                if plp_indices:
                    plps = e._prompt_logprobs(
                        [items[idx].prompt_tokens for idx in plp_indices],
                        media=[items[idx].media for idx in plp_indices],
                        abort=abort,
                    )
                    for idx, plp in zip(plp_indices, plps):
                        prompt_lp_map[idx] = plp.tolist()
                for (
                    max_tokens,
                    temperature,
                    top_p,
                    top_k,
                    top_logprobs,
                    _prompt_logprobs,
                    stop_id_tuple,
                    stop_str_tuple,
                    seed,
                    streaming,
                ), indices in groups.items():
                    if max_tokens == 0:
                        if abort is not None and abort():
                            raise OpAborted()
                        for idx in indices:
                            plp_list = prompt_lp_map.get(idx)
                            results[idx] = [
                                {
                                    "tokens": [],
                                    "text": "",
                                    "logprobs": [],
                                    "finish_reason": "length",
                                    **({"top_logprobs": []} if top_logprobs > 0 else {}),
                                    **({"prompt_logprobs": plp_list} if plp_list is not None else {}),
                                }
                                for _ in range(items[idx].num_samples)
                            ]
                            if streaming and on_chunk is not None:
                                base_off = sum(items[k].num_samples for k in range(idx))
                                on_chunk(
                                    [
                                        {
                                            "index": base_off + s_i,
                                            "delta_tokens": [],
                                            "delta_text": "",
                                            "delta_logprobs": [],
                                            "done": True,
                                        }
                                        for s_i in range(items[idx].num_samples)
                                    ]
                                )
                        continue

                    stop_ids = torch.tensor(list(stop_id_tuple), dtype=torch.long, device=e.device)
                    strings = [s for s in stop_str_tuple if s]
                    stop_strings = StopStringCriteria(e.tokenizer, strings) if strings else None

                    flat = [list(items[idx].prompt_tokens) for idx in indices for _ in range(items[idx].num_samples)]
                    flat_media = [items[idx].media for idx in indices for _ in range(items[idx].num_samples)]
                    flat_sample_idx = [
                        sum(items[k].num_samples for k in range(idx)) + s_i
                        for idx in indices
                        for s_i in range(items[idx].num_samples)
                    ]
                    order = sorted(range(len(flat)), key=lambda i: (-len(flat[i]), i))
                    out: list[dict[str, Any]] = [{} for _ in flat]
                    has_media = any(flat_media)
                    if has_media:
                        mm_counts = [
                            (
                                sum(1 for m in med if m.kind == "image"),
                                sum(1 for m in med if m.kind == "audio"),
                            )
                            for med in flat_media
                        ]
                        chunks = [
                            [row[0] for row in grp]
                            for grp in group_mm_rows(
                                [[i] for i in order],
                                [len(p) + max_tokens for p in flat],
                                mm_counts,
                                e.sample_batch_tokens,
                            )
                        ]
                    else:
                        chunks = tc.chunk_by_tokens(order, [len(p) + max_tokens for p in flat], e.sample_batch_tokens)
                    with torch.random.fork_rng(
                        devices=[] if e.device.type == "cpu" else [e.device],
                        device_type=e.device.type,
                        enabled=seed is not None,
                    ):
                        if seed is not None:
                            torch.manual_seed(seed)
                        for chunk in chunks:
                            rows = [flat[i] for i in chunk]
                            chunk_media = [flat_media[i] for i in chunk]
                            width_in = max(len(p) for p in rows)
                            extra_inputs: dict[str, torch.Tensor] | None = None
                            if any(chunk_media):
                                left_ids = torch.full((len(rows), width_in), e.pad_id, dtype=torch.long)
                                for r, prompt_seq in enumerate(rows):
                                    left_ids[r, width_in - len(prompt_seq) :] = torch.tensor(prompt_seq, dtype=torch.long)
                                extra_inputs = build_mm_inputs(
                                    e.processor, e.lm, left_ids, chunk_media, device=e.device
                                )
                            scorer = _SampledLogprobs(temperature, top_p, top_k, top_logprobs)
                            chunk_indices = [flat_sample_idx[i] for i in chunk]

                            class _Stops(StoppingCriteria):
                                """Ends a row at its first stop token or string and records where: transformers
                                sees no EOS, so it neither pads rows nor stops on the checkpoint's own EOS."""

                                def __init__(self, width: int, n_rows: int) -> None:
                                    self.width = width
                                    self.ends: dict[int, int] = {}
                                    self._decoders = (
                                        [_IncrementalDecoder(e.tokenizer) for _ in range(n_rows)]
                                        if streaming
                                        else []
                                    )
                                    self._buf_tokens: list[list[int]] = [[] for _ in range(n_rows)]
                                    self._buf_lps: list[list[float]] = [[] for _ in range(n_rows)]
                                    self._done_sent: list[bool] = [False] * n_rows
                                    self._last_emit = time.monotonic()

                                def flush(self, *, force: bool = False) -> None:
                                    if not streaming or on_chunk is None:
                                        return
                                    now = time.monotonic()
                                    pending_toks = sum(len(b) for b in self._buf_tokens)
                                    any_newly_done = any(
                                        (r in self.ends or force) and not self._done_sent[r]
                                        for r in range(len(self._buf_tokens))
                                    )
                                    if not force and pending_toks < _STREAM_BATCH_TOKENS and not any_newly_done:
                                        if pending_toks == 0 or (now - self._last_emit) < _STREAM_FLUSH_INTERVAL_S:
                                            return
                                    batch: list[dict[str, Any]] = []
                                    for r in range(len(self._buf_tokens)):
                                        if self._done_sent[r]:
                                            continue
                                        is_done = (r in self.ends) or force
                                        bt = self._buf_tokens[r]
                                        bl = self._buf_lps[r]
                                        if not bt and not is_done:
                                            continue
                                        delta_text = self._decoders[r].push(bt, final=is_done)
                                        entry: dict[str, Any] = {
                                            "index": chunk_indices[r],
                                            "delta_tokens": list(bt),
                                            "delta_text": delta_text,
                                            "delta_logprobs": list(bl),
                                        }
                                        if is_done:
                                            entry["done"] = True
                                            self._done_sent[r] = True
                                        batch.append(entry)
                                        bt.clear()
                                        bl.clear()
                                    if batch:
                                        on_chunk(batch)
                                        self._last_emit = now

                                def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
                                    if abort is not None and abort():
                                        raise OpAborted()
                                    prev_ends = set(self.ends)
                                    done = torch.isin(input_ids[:, -1], stop_ids)
                                    if stop_strings is not None:
                                        done = done | stop_strings(input_ids[:, self.width :], scores).to(done.device)
                                    for r in done.nonzero().flatten().tolist():
                                        self.ends.setdefault(r, input_ids.shape[1] - self.width)
                                    if streaming and on_chunk is not None and scorer.last is not None:
                                        last_toks = input_ids[:, -1].tolist()
                                        step_lps = scorer.last.gather(-1, input_ids[:, -1:]).squeeze(-1).tolist()
                                        for r, (tok, lp) in enumerate(zip(last_toks, step_lps)):
                                            if r in prev_ends or self._done_sent[r]:
                                                continue
                                            self._buf_tokens[r].append(int(tok))
                                            self._buf_lps[r].append(float(lp))
                                        self.flush(force=False)
                                    return done

                            stops = _Stops(width_in, len(rows))
                            # generate's own warpers stay off (temperature 1, top_p 1, top_k 0): the scorer
                            # applies them, so what it records is exactly what generate samples from.
                            config = GenerationConfig(
                                max_new_tokens=max_tokens,
                                do_sample=temperature > 0,
                                temperature=1.0,
                                top_p=1.0,
                                top_k=0,
                                pad_token_id=e.pad_id,
                                use_cache=True,
                                return_dict_in_generate=True,
                            )
                            # Rollouts and policy updates use the same adapter precision.
                            with e.precision.adapter_casts(e.model), e.precision.autocast():
                                result, width = tc.generate(
                                    e.model,
                                    rows,
                                    pad_id=e.pad_id,
                                    device=e.device,
                                    config=config,
                                    extra_inputs=extra_inputs,
                                    stopping_criteria=StoppingCriteriaList([stops]),
                                    logits_processor=LogitsProcessorList([scorer]),
                                )
                            stops.flush(force=True)
                            new = result.sequences[:, width:]
                            logprobs = scorer.finish(new)
                            for r, i in enumerate(chunk):
                                end = stops.ends.get(r, logprobs.shape[1])
                                tokens = new[r, :end].tolist()
                                sample_dict: dict[str, Any] = {
                                    "tokens": tokens,
                                    "text": e.tokenizer.decode(tokens, skip_special_tokens=True),
                                    "logprobs": logprobs[r, :end].tolist(),
                                    "finish_reason": "stop" if r in stops.ends else "length",
                                }
                                if top_logprobs > 0:
                                    sample_dict["top_logprobs"] = scorer.top_logprobs_for(r, end)
                                out[i] = sample_dict
                    cursor = 0
                    for idx in indices:
                        count = items[idx].num_samples
                        group = out[cursor : cursor + count]
                        plp_list = prompt_lp_map.get(idx)
                        if plp_list is not None:
                            for s in group:
                                s["prompt_logprobs"] = plp_list
                        results[idx] = group
                        cursor += count
        except BaseException:
            if rng is not None:
                tc.set_rng_state(rng)
            raise
        return results

    def on_train_start(self) -> None:
        return None

    def drop_snapshots(self, keep: set[int]) -> None:
        return None

    def evict_adapter(self, key: str) -> None:
        return None

    def close(self) -> None:
        return None


# -- colocated vLLM sampler & planning ------------------------------------------------------


def _allowed_vllm_archs() -> frozenset[str]:
    raw = os.environ.get("GRAD_VLLM_ALLOW_ARCHS", "").strip()
    if not raw:
        return DEFAULT_VLLM_ALLOW_ARCHS
    return frozenset(part.strip() for part in raw.split(",") if part.strip())


def _model_config(engine: LoraEngine) -> Any:
    if getattr(engine, "lm", None) is not None:
        return engine.lm.config
    return getattr(engine, "model_config", None)


def _model_architectures(engine: LoraEngine) -> list[str]:
    cfg = _model_config(engine)
    archs = list(getattr(cfg, "architectures", None) or [])
    if archs:
        return [str(a) for a in archs]
    if getattr(engine, "lm", None) is not None:
        return [type(engine.lm).__name__]
    return [type(cfg).__name__ if cfg is not None else "unknown"]


def _vllm_max_model_len(
    engine: LoraEngine,
    *,
    total_vram: int = 0,
    gpu_memory_utilization: float = 0.0,
    base_bytes: int | None = None,
    kv_per_tok: int | None = None,
) -> int:
    """Return vLLM ``max_model_len`` from the model/engine context limit, capped to what fits
    in the GPU's vLLM KV-cache budget when VRAM info is available, and respecting an explicit
    ``GRAD_VLLM_MAX_MODEL_LEN`` override if set."""
    cfg = _model_config(engine)
    raw = os.environ.get("GRAD_VLLM_MAX_MODEL_LEN", "").strip()
    if raw:
        try:
            override = int(raw)
        except ValueError as exc:
            raise RecipeConfigError(f"GRAD_VLLM_MAX_MODEL_LEN must be a positive integer, not {raw!r}.") from exc
        if override < 1:
            raise RecipeConfigError(f"GRAD_VLLM_MAX_MODEL_LEN must be >= 1, not {override}.")
        model_pos = tc.text_max_len(cfg, override, cap=override)
        return min(model_pos, override)
    model_pos = tc.text_max_len(cfg, None)
    limit = min(int(engine.max_len), model_pos)
    if total_vram > 0 and gpu_memory_utilization > 0.0:
        est_base = _estimate_base_bytes(engine) if base_bytes is None else base_bytes
        est_kv = _estimate_kv_bytes_per_token(cfg) if kv_per_tok is None else kv_per_tok
        vllm_budget = int(total_vram * gpu_memory_utilization)
        kv_budget = int((vllm_budget - est_base - _VLLM_OVERHEAD_BYTES) * _VLLM_KV_SAFETY_FACTOR)
        if est_kv > 0:
            fit_tokens = max(_VLLM_MIN_MAX_MODEL_LEN, (max(0, kv_budget) // est_kv) // 256 * 256)
            limit = min(limit, fit_tokens)
    return limit


_SCRUB_ENV_EXACT = frozenset(
    {
        "DATABASE_URL",
        "GRAD_CLOUD_AUTH_DATABASE_URL",
        "GRAD_WORKER_TOKEN_FILE",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
    }
)
_SCRUB_ENV_PREFIXES = ("AWS_", "WANDB_")
_SCRUB_ENV_RE = re.compile(
    r"(?:^|_)(?:SECRET|SECRETS|TOKEN|API_KEY|PASSWORD|PASSWD|PRIVATE_KEY|CREDENTIAL|CREDENTIALS)(?:$|_)"
)


def _scrub_subprocess_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return an environment copy stripped of worker, cloud, DB, and tracker credentials."""
    src = os.environ if base_env is None else base_env
    out: dict[str, str] = {}
    for key, val in src.items():
        upper = key.upper()
        if (
            upper in _SCRUB_ENV_EXACT
            or upper.startswith(_SCRUB_ENV_PREFIXES)
            or _SCRUB_ENV_RE.search(upper) is not None
        ):
            continue
        out[key] = val
    return out


def _write_private_file(path: Path, data: bytes) -> None:
    """Atomically create a ``0o600`` regular file without following symlinks."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as fh:
        os.fchmod(fh.fileno(), 0o600)
        fh.write(data)


def _vllm_importable(python_bin: str) -> bool:
    if python_bin == sys.executable:
        return importlib.util.find_spec("vllm") is not None
    if not os.path.isfile(python_bin) or not os.access(python_bin, os.X_OK):
        return False
    try:
        proc = subprocess.run(
            [python_bin, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('vllm') else 1)"],
            env=_scrub_subprocess_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _cgroup_stat_field(stat_path: Path, key: str) -> int:
    try:
        for line in stat_path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == key:
                return max(0, int(parts[1]))
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_v2_avail(cg_dir: Path) -> int | None:
    try:
        raw_max = (cg_dir / "memory.max").read_text().strip()
        if not raw_max.isdigit():
            return None
        cur = int((cg_dir / "memory.current").read_text().strip())
        # Subtract reclaimable clean page cache (Kubernetes cAdvisor working_set) so reading
        # 16-30 GiB model weights into page cache doesn't falsely reject sleep-swap on 64 GiB pods.
        reclaimable = min(cur, _cgroup_stat_field(cg_dir / "memory.stat", "inactive_file"))
        return max(0, int(raw_max) - (cur - reclaimable))
    except (OSError, ValueError):
        return None


def _self_cgroup_v2_dirs(cgroup_root: Path, proc_cgroup: Path) -> list[Path]:
    """Ancestors from the process's own cgroup v2 path up to ``cgroup_root`` (tightest limit wins)."""
    dirs: list[Path] = [cgroup_root]
    try:
        for line in proc_cgroup.read_text().splitlines():
            if line.startswith("0::"):
                rel = line[3:].strip().lstrip("/")
                if rel:
                    cur = cgroup_root / rel
                    while cur != cgroup_root and cur.parent != cur:
                        dirs.append(cur)
                        cur = cur.parent
                break
    except OSError:
        pass
    return dirs


def _available_host_ram_bytes(
    *,
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    meminfo_path: Path = Path("/proc/meminfo"),
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
) -> int | None:
    """Available host RAM in bytes, respecting cgroup v2/v1 memory limits and reclaimable cache."""
    cgroup_avail: int | None = None
    v2_dirs = (
        _self_cgroup_v2_dirs(cgroup_root, proc_cgroup_path)
        if cgroup_root == Path("/sys/fs/cgroup")
        else [cgroup_root]
    )
    for d in v2_dirs:
        avail = _cgroup_v2_avail(d)
        if avail is not None:
            cgroup_avail = avail if cgroup_avail is None else min(cgroup_avail, avail)

    if cgroup_avail is None:
        try:
            v1_dir = cgroup_root / "memory"
            raw_lim = (v1_dir / "memory.limit_in_bytes").read_text().strip()
            if raw_lim.isdigit() and int(raw_lim) < (1 << 60):
                use = int((v1_dir / "memory.usage_in_bytes").read_text().strip())
                reclaimable = min(use, _cgroup_stat_field(v1_dir / "memory.stat", "total_inactive_file"))
                cgroup_avail = max(0, int(raw_lim) - (use - reclaimable))
        except (OSError, ValueError):
            pass

    meminfo_avail: int | None = None
    try:
        for line in meminfo_path.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                meminfo_avail = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass

    if cgroup_avail is not None and meminfo_avail is not None:
        return min(cgroup_avail, meminfo_avail)
    return cgroup_avail if cgroup_avail is not None else meminfo_avail


def _cuda_memory_bytes(device: torch.device) -> tuple[int, int]:
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    total = int(torch.cuda.get_device_properties(device).total_memory)
    free, _ = torch.cuda.mem_get_info(device)
    return total, int(free)


def _estimate_base_bytes_from_path(model_path: Path, config: Any = None) -> int:
    """Estimate bf16 base-model weight bytes from checkpoint files on disk without loading weights."""
    total = 0
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            meta = json.loads(index_path.read_text()).get("metadata") or {}
            raw = int(meta.get("total_size") or 0)
            if raw > 0:
                total = raw
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    if total <= 0 and model_path.is_dir():
        st_files = list(model_path.glob("*.safetensors"))
        if st_files:
            total = sum(p.stat().st_size for p in st_files if p.is_file())
        else:
            bin_files = list(model_path.glob("*.bin"))
            total = sum(p.stat().st_size for p in bin_files if p.is_file())
    if total > 0 and config is not None:
        dtype_str = str(getattr(config, "dtype", None) or getattr(config, "torch_dtype", None) or "").lower()
        if "float32" in dtype_str or dtype_str == "fp32":
            total //= 2
    return total


def _estimate_base_bytes(engine: LoraEngine) -> int:
    if getattr(engine, "lm", None) is not None:
        params_fn = getattr(engine.lm, "parameters", None)
        if callable(params_fn):
            frozen = sum(p.numel() * 2 for p in params_fn() if not p.requires_grad)
            return frozen if frozen > 0 else sum(p.numel() * 2 for p in params_fn())
    resolved = getattr(engine, "resolved", None)
    if resolved is not None and getattr(resolved, "path", None) is not None:
        return _estimate_base_bytes_from_path(Path(resolved.path), _model_config(engine))
    return 0


def _positive_int(obj: Any, name: str) -> int | None:
    try:
        raw = obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)
    except Exception:
        return None
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def _estimate_kv_bytes_per_token(config: Any) -> int:
    text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
    global_attn = _positive_int(text_cfg, "num_attention_heads")
    global_kv = _positive_int(text_cfg, "num_key_value_heads")
    global_hidden = _positive_int(text_cfg, "hidden_size")
    global_head_dim = _positive_int(text_cfg, "head_dim")
    per_layer = getattr(text_cfg, "per_layer_config", None)
    if per_layer:
        total = 0
        for layer_cfg in per_layer:
            attn_heads = _positive_int(layer_cfg, "num_attention_heads") or global_attn or 16
            kv_heads = _positive_int(layer_cfg, "num_key_value_heads") or global_kv or attn_heads
            head_dim = _positive_int(layer_cfg, "head_dim") or global_head_dim
            if head_dim is None:
                hidden = _positive_int(layer_cfg, "hidden_size") or global_hidden or 2048
                head_dim = max(1, hidden // max(1, attn_heads))
            total += 2 * kv_heads * head_dim * 2
        if total > 0:
            return total
    layers = _positive_int(text_cfg, "num_hidden_layers") or 32
    layer_types = getattr(text_cfg, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and layer_types:
        kv_layers = sum(1 for lt in layer_types if lt != "linear_attention")
        if kv_layers > 0:
            layers = kv_layers
    attn_heads = global_attn or 16
    kv_heads = global_kv or attn_heads
    head_dim = global_head_dim
    if head_dim is None:
        hidden = global_hidden or 2048
        head_dim = max(1, hidden // max(1, attn_heads))
    return 2 * layers * kv_heads * head_dim * 2


def _select_memory_mode(
    *,
    total_vram: int,
    free_vram: int,
    base_bytes: int,
    kv_per_tok: int,
    avail_host_ram: int | None,
    sample_only: bool = False,
    model_resident: bool = True,
) -> tuple[str | None, float, str]:
    """Return ``(memory_mode, gpu_memory_utilization, reason)`` per §3.1 auto-policy."""
    min_kv_bytes = max(4 * _GiB, min(8 * _GiB, 32768 * kv_per_tok))
    min_vllm_bytes = base_bytes + 3 * _GiB + min_kv_bytes
    if sample_only and not model_resident:
        train_delta_est = 0
        train_peak_est = 0
        headroom = 2 * _GiB
        coresident_cap = 0.90
        sleep_cap = 0.90
    elif sample_only:
        train_delta_est = 0
        train_peak_est = base_bytes
        headroom = 2 * _GiB
        coresident_cap = 0.75
        sleep_cap = 0.75
    else:
        train_delta_est = min(15 * _GiB, max(3 * _GiB, int(0.6 * base_bytes + 7 * _GiB)))
        train_peak_est = base_bytes + train_delta_est
        headroom = 4 * _GiB
        coresident_cap = 0.45
        sleep_cap = 0.55

    coresident_room = total_vram - train_peak_est - (2 * _GiB if sample_only else 6 * _GiB)
    coresident_free = free_vram - train_delta_est - headroom
    if total_vram > 0 and coresident_room >= min_vllm_bytes and coresident_free >= min_vllm_bytes:
        util = min(coresident_cap, coresident_free / total_vram)
        if util * total_vram >= min_vllm_bytes:
            return "coresident", round(util, 4), ""

    if total_vram > 0 and free_vram - headroom >= min_vllm_bytes:
        need_ram = base_bytes + 8 * _GiB
        if avail_host_ram is not None and avail_host_ram < need_ram:
            return (
                None,
                0.0,
                f"insufficient host/cgroup RAM for vLLM sleep-swap ({avail_host_ram / _GiB:.1f} GiB available < {need_ram / _GiB:.1f} GiB required)",
            )
        util = min(sleep_cap, (free_vram - headroom) / total_vram)
        if util * total_vram >= min_vllm_bytes:
            return "sleep", round(util, 4), ""

    return (
        None,
        0.0,
        f"insufficient GPU VRAM for colocated vLLM (total {total_vram / _GiB:.1f} GiB, free {free_vram / _GiB:.1f} GiB, min vLLM {min_vllm_bytes / _GiB:.1f} GiB)",
    )


@dataclass(frozen=True)
class _ContextProfile:
    """One placement's usable cache and the larger size to retry after pressure clears."""

    last: int | None = None
    target: int | None = None
    retry_after: float = 0.0

    def launch_size(self) -> int | None:
        return self.last if time.monotonic() < self.retry_after else self.target

    def measured(self, actual: int, requested: int) -> _ContextProfile:
        target = max(self.target or 0, actual, requested)
        # Reusing a smaller cache must not restart the cooldown.
        retry_after = self.retry_after
        if actual >= target:
            retry_after = 0.0
        elif actual < requested:
            retry_after = time.monotonic() + _PROFILE_TTL_S
        return _ContextProfile(actual, target, retry_after)


@dataclass(frozen=True)
class _VLLMPlan:
    python_bin: str
    memory_mode: str  # "coresident" | "sleep"
    gpu_memory_utilization: float
    total_vram: int
    base_bytes: int | None = None
    kv_per_tok: int | None = None

    def max_model_len(self, engine: LoraEngine) -> int:
        return _vllm_max_model_len(
            engine,
            total_vram=self.total_vram,
            gpu_memory_utilization=self.gpu_memory_utilization,
            base_bytes=self.base_bytes,
            kv_per_tok=self.kv_per_tok,
        )


def _plan_vllm(engine: LoraEngine) -> tuple[_VLLMPlan | None, str]:
    if engine.device.type != "cuda":
        return None, "device is not CUDA"

    if bool((getattr(engine, "lora", None) or {}).get("train_multimodal_projector", False)):
        return (
            None,
            "train_multimodal_projector=True is enabled (vLLM LoRA hot-swap only targets language decoder modules)",
        )

    archs = _model_architectures(engine)
    allowed = _allowed_vllm_archs()
    if not any(a in allowed for a in archs):
        return None, f"architecture {archs[0]!r} is not in the vLLM LoRA allowlist"

    python_bin = os.environ.get("GRAD_VLLM_PYTHON", "").strip() or sys.executable
    if not _vllm_importable(python_bin):
        return None, f"vllm is not importable by {python_bin}"

    try:
        total_vram, free_vram = _cuda_memory_bytes(engine.device)
    except Exception as exc:
        return None, f"unable to query CUDA memory: {exc}"

    base_bytes = _estimate_base_bytes(engine)
    if base_bytes <= 0 and getattr(engine, "model", None) is None:
        return None, "unable to estimate base model weights from the checkpoint"
    kv_per_tok = _estimate_kv_bytes_per_token(_model_config(engine))
    avail_ram = _available_host_ram_bytes()
    memory_mode, util, reason = _select_memory_mode(
        total_vram=total_vram,
        free_vram=free_vram,
        base_bytes=base_bytes,
        kv_per_tok=kv_per_tok,
        avail_host_ram=avail_ram,
        sample_only=getattr(engine, "sample_only", False),
        model_resident=getattr(engine, "model", None) is not None,
    )
    if memory_mode is None:
        return None, reason

    if os.environ.get("GRAD_VLLM_MAX_MODEL_LEN", "").strip():
        _vllm_max_model_len(engine)

    return _VLLMPlan(
        python_bin=python_bin,
        memory_mode=memory_mode,
        gpu_memory_utilization=util,
        total_vram=total_vram,
        base_bytes=base_bytes,
        kv_per_tok=kv_per_tok,
    ), ""


def _select_lora_root(engine: LoraEngine, *, shm_dir: Path = Path("/dev/shm")) -> Path:
    adapter_bytes = sum(p.numel() * 2 for p in engine.params.values())
    min_free = max(512 * _MiB, 4 * adapter_bytes)
    leaf = f"grad-lora-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    if shm_dir.is_dir() and os.access(shm_dir, os.W_OK):
        try:
            if shutil.disk_usage(shm_dir).free >= min_free:
                return shm_dir / leaf
        except OSError:
            pass
    if engine.work_dir is not None:
        return engine.work_dir / "vllm-lora" / leaf
    return Path(tempfile.gettempdir()) / leaf


class VLLMSampler:
    """Colocated vLLM sampler running in an isolated child subprocess over ``AF_UNIX``."""

    def __init__(
        self,
        engine: LoraEngine,
        *,
        python_bin: str,
        memory_mode: str,
        gpu_memory_utilization: float,
        total_vram: int = 0,
        base_bytes: int | None = None,
        kv_per_tok: int | None = None,
        strict: bool = False,
        worker_script: Path | None = None,
        shm_dir: Path = Path("/dev/shm"),
    ) -> None:
        self.engine = engine
        self._use_plan(_VLLMPlan(python_bin, memory_mode, gpu_memory_utilization, total_vram, base_bytes, kv_per_tok))
        self._solo_plan: _VLLMPlan | None = None
        self._solo_context = _ContextProfile()
        self._shared_context = _ContextProfile()
        self._solo_retry_after = 0.0
        self._solo_probe_limit: int | None = None
        self._early_probe_used = False
        self._warm_retry_after = 0.0
        self._max_model_len: int | None = None
        self._init_error: Exception | None = None
        self._init_error_until: float = 0.0
        self.strict = strict
        self._vllm_only = getattr(engine, "lm", None) is None and getattr(engine, "sample_only", False)
        self._worker_script = worker_script or Path(__file__).with_name("_vllm_worker.py")
        self._shm_dir = shm_dir
        self._hf_sample_batch_tokens = engine.sample_batch_tokens
        if total_vram >= _VLLM_LARGE_GPU_BYTES:
            engine.sample_batch_tokens = max(engine.sample_batch_tokens, _VLLM_LARGE_GPU_BATCH_TOKENS)
        self._vllm_batch_tokens = engine.sample_batch_tokens

        self._proc: subprocess.Popen[Any] | None = None
        self._sock: socket.socket | None = None
        self._asleep = False
        self._fallback: HFSampler | None = None
        self._req_seq = 0
        self._next_lora_id = 0
        self._lora_root: Path | None = None
        self._snapshot_loras: dict[int, tuple[int, Path]] = {}
        self._external_loras: dict[str, tuple[int, Path]] = {}
        self._current_lora: tuple[int, int, Path] | None = None  # (weights_version, lora_id, path)
        self._initial_lora: tuple[int, int, Path] | None = None  # (initial_version, lora_id, path)
        self._static_adapter_lora: tuple[int, Path] | None = None  # (lora_id, initial_adapter_dir) when model is None
        self._finalizer: weakref.finalize | None = None

    def _use_plan(self, plan: _VLLMPlan) -> None:
        self._plan = plan
        self.python_bin = plan.python_bin
        self.memory_mode = plan.memory_mode
        self.gpu_memory_utilization = plan.gpu_memory_utilization
        self.total_vram = plan.total_vram
        self._base_bytes = plan.base_bytes
        self._kv_per_tok = plan.kv_per_tok

    @property
    def _known_max_model_len(self) -> int | None:
        return self._solo_context.last if self._vllm_only else self._shared_context.last

    @property
    def max_model_len(self) -> int:
        if self._max_model_len is not None:
            return self._max_model_len
        if self._known_max_model_len is not None:
            return self._known_max_model_len
        return self._plan.max_model_len(self.engine)

    @property
    def context_cap(self) -> int:
        """Hard limit independent of worker startup or the last measured cache."""
        if os.environ.get("GRAD_VLLM_MAX_MODEL_LEN", "").strip():
            return min(self.engine.max_len, self._plan.max_model_len(self.engine))
        return self.engine.max_len

    @property
    def worker_ready(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._sock is not None

    def ensure_ready(self) -> bool:
        """Start the worker if needed so ``max_model_len`` reflects the profiled vLLM limit."""
        return self._ensure_worker_or_fallback()

    @staticmethod
    def _reap_resources(
        proc: subprocess.Popen[Any] | None,
        sock: socket.socket | None,
        lora_root: Path | None,
    ) -> None:
        if sock is not None:
            try:
                sock.close()
            except OSError:  # pragma: no cover
                pass
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=_SHUTDOWN_WAIT_S)
            except Exception:  # pragma: no cover
                pass
        if lora_root is not None:
            shutil.rmtree(lora_root, ignore_errors=True)

    def _refresh_finalizer(self) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        if self._proc is not None or self._sock is not None or self._lora_root is not None:
            self._finalizer = weakref.finalize(
                self, self._reap_resources, self._proc, self._sock, self._lora_root
            )

    def _next_id(self) -> int:
        self._next_lora_id += 1
        return self._next_lora_id

    def _ensure_lora_root(self) -> Path:
        if self._lora_root is None:
            candidate = _select_lora_root(self.engine, shm_dir=self._shm_dir)
            candidate.parent.mkdir(parents=True, exist_ok=True)
            self._lora_root = Path(
                tempfile.mkdtemp(prefix=f"grad-lora-{os.getpid()}-", dir=candidate.parent)
            )
            os.chmod(self._lora_root, 0o700)
            self._refresh_finalizer()
        return self._lora_root

    def _export_bf16(self, state_dict: dict[str, torch.Tensor], name: str) -> Path:
        dest = self._ensure_lora_root() / name
        shutil.rmtree(dest, ignore_errors=True)
        try:
            bf16 = {n: t.detach().to(device="cpu", dtype=torch.bfloat16) for n, t in state_dict.items()}
            tc.export_peft_adapter(self.engine.model, dest, self.engine.resolved, state_dict=bf16)
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        return dest

    def _external_adapter_has_projector(self, weights: str) -> bool:
        adapters = getattr(self.engine, "_external_adapters", None)
        if not isinstance(adapters, Mapping):
            return False
        ext_dir = adapters.get(weights)
        if not isinstance(ext_dir, (str, os.PathLike)):
            return False
        cfg_path = Path(ext_dir) / "adapter_config.json"
        if not cfg_path.is_file():
            return False
        try:
            cfg = json.loads(cfg_path.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        targets = cfg.get("target_modules")
        if not isinstance(targets, (list, tuple, set)):
            return False
        return tc.adapter_has_projector_targets(self.engine.lm, [str(t) for t in targets])

    def _validate_weights(self, weights: str) -> None:
        from .engine import SnapshotReleased

        if weights in getattr(self.engine, "_external_adapters", {}):
            return
        if weights.startswith(_SNAPSHOT_PREFIX):
            try:
                seq = int(weights[len(_SNAPSHOT_PREFIX) :])
                if seq not in self.engine.snapshots:
                    raise KeyError(seq)
            except (KeyError, ValueError):
                raise SnapshotReleased(
                    f"Snapshot {weights[len(_SNAPSHOT_PREFIX):]!r} is not live on this trainer (released, or never taken)."
                ) from None
            return
        if weights not in _FORWARD_WEIGHTS:
            raise RecipeDataError(
                f"weights must be one of {list(_FORWARD_WEIGHTS)} or snapshot:<seq>, not {weights!r}."
            )

    def _resolve_lora(self, weights: str) -> dict[str, Any] | None:
        self._validate_weights(weights)
        external_adapters = getattr(self.engine, "_external_adapters", {})
        if weights in external_adapters:
            ext_path = external_adapters[weights]
            cached_ext = self._external_loras.get(weights)
            if cached_ext is not None and cached_ext[1] == ext_path:
                lid, path = cached_ext
                return {"id": lid, "name": f"ext-{lid}", "path": str(path)}
            if cached_ext is not None:
                self._best_effort_remove_lora(cached_ext[0])
            lid = self._next_id()
            self._external_loras[weights] = (lid, ext_path)
            return {"id": lid, "name": f"ext-{lid}", "path": str(ext_path)}
        if weights == "base":
            return None
        if getattr(self.engine, "model", None) is None:
            init_dir = getattr(self.engine, "_initial_adapter_dir", None)
            if init_dir is None:
                return None
            if self._static_adapter_lora is not None and self._static_adapter_lora[1] == init_dir:
                lid, path = self._static_adapter_lora
                return {"id": lid, "name": f"initial-{lid}", "path": str(path)}
            lid = self._next_id()
            self._static_adapter_lora = (lid, init_dir)
            return {"id": lid, "name": f"initial-{lid}", "path": str(init_dir)}
        if not self.engine.params:
            return None
        if weights == "initial":
            if getattr(self.engine, "sample_only", False):
                weights = "current"
            elif self.engine.initial is None:
                return None
            else:
                init_ver = getattr(self.engine, "_initial_version", 0)
                if self._initial_lora is not None and self._initial_lora[0] == init_ver:
                    _, lid, path = self._initial_lora
                    return {"id": lid, "name": f"initial-{lid}", "path": str(path)}
                old_init = self._initial_lora
                lid = self._next_id()
                path = self._export_bf16(self.engine.initial, f"initial-{lid}")
                self._initial_lora = (init_ver, lid, path)
                if old_init is not None:
                    _, old_id, old_path = old_init
                    self._best_effort_remove_lora(old_id)
                    shutil.rmtree(old_path, ignore_errors=True)
                return {"id": lid, "name": f"initial-{lid}", "path": str(path)}
        if weights == "current":
            ver = self.engine._weights_version
            if self._current_lora is not None and self._current_lora[0] == ver:
                _, lid, path = self._current_lora
                return {"id": lid, "name": f"current-v{ver}-{lid}", "path": str(path)}
            old = self._current_lora
            lid = self._next_id()
            path = self._export_bf16(self.engine.params, f"current-v{ver}-{lid}")
            self._current_lora = (ver, lid, path)
            if old is not None:
                _, old_id, old_path = old
                self._best_effort_remove_lora(old_id)
                shutil.rmtree(old_path, ignore_errors=True)
            return {"id": lid, "name": f"current-v{ver}-{lid}", "path": str(path)}
        # snapshot:<seq>
        seq = int(weights[len(_SNAPSHOT_PREFIX) :])
        cached = self._snapshot_loras.get(seq)
        if cached is not None:
            lid, path = cached
            return {"id": lid, "name": f"snap-{seq}-{lid}", "path": str(path)}
        lid = self._next_id()
        path = self._export_bf16(self.engine.snapshots[seq], f"snap-{seq}-{lid}")
        self._snapshot_loras[seq] = (lid, path)
        return {"id": lid, "name": f"snap-{seq}-{lid}", "path": str(path)}

    def _worker_env(self) -> dict[str, str]:
        env = _scrub_subprocess_env()
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        env["VLLM_NO_USAGE_STATS"] = "1"
        env["DO_NOT_TRACK"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["GRAD_VLLM_PARENT_PID"] = str(os.getpid())
        if (
            self.engine.device.type == "cuda"
            and self.engine.device.index is not None
            and "CUDA_VISIBLE_DEVICES" not in env
        ):
            env["CUDA_VISIBLE_DEVICES"] = str(self.engine.device.index)
        return env

    def _cleanup_worker(self, *, graceful: bool) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        proc, sock = self._proc, self._sock
        self._proc = None
        self._sock = None
        self._asleep = False
        self._max_model_len = None
        if proc is not None and graceful and sock is not None and proc.poll() is None:
            try:
                _send_msg(sock, {"cmd": "shutdown"})
                sock.settimeout(_SHUTDOWN_WAIT_S)
                _recv_msg(sock)
            except Exception:
                pass
        if sock is not None:
            try:
                sock.close()
            except OSError:  # pragma: no cover
                pass
        if proc is not None:
            if not graceful and proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=_SHUTDOWN_WAIT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=_SHUTDOWN_WAIT_S)
                except subprocess.TimeoutExpired:  # pragma: no cover
                    pass
        if self._lora_root is not None:
            shutil.rmtree(self._lora_root, ignore_errors=True)
            self._lora_root = None
        self._snapshot_loras.clear()
        self._external_loras.clear()
        self._current_lora = None
        self._initial_lora = None
        self._static_adapter_lora = None

    def _rpc(self, msg: dict[str, Any]) -> dict[str, Any]:
        sock = self._sock
        if sock is None:
            raise RuntimeError("vLLM worker is not running.")
        try:
            _send_msg(sock, msg)
            reply = _recv_msg(sock)
        except (EOFError, BrokenPipeError, OSError) as exc:
            rc = self._proc.poll() if self._proc is not None else None
            self._cleanup_worker(graceful=False)
            raise RuntimeError(f"vLLM worker exited unexpectedly (rc={rc}): {exc}") from exc
        if not reply.get("ok"):
            raise RuntimeError(str(reply.get("error") or "vLLM worker RPC failed"))
        return reply

    def _best_effort_remove_lora(self, lora_int_id: int) -> None:
        if self._sock is None or self._proc is None or self._proc.poll() is not None:
            return
        try:
            self._rpc({"cmd": "remove_lora", "lora_int_id": lora_int_id})
        except Exception:
            pass

    def _start_worker(self, *, recovering: bool = False) -> None:
        if self.worker_ready:
            return
        if self._proc is not None:
            self._cleanup_worker(graceful=False)
        profile = self._solo_context if self._vllm_only else self._shared_context
        allow_retry = not bool(os.environ.get("GRAD_VLLM_MAX_MODEL_LEN", "").strip())
        requested = (profile.launch_size() if allow_retry else None) or self._plan.max_model_len(self.engine)
        previous = profile.last
        minimum = 1
        if self._solo_plan is not None and previous is not None and not recovering:
            # An explicit context override can lower the previous shared limit.
            minimum = min(previous, requested)
        if allow_retry and previous is not None and requested > previous:
            # Never settle for less than the working size on a growth attempt.
            # A worker can report a smaller cache either directly or via KV retry.
            try:
                self._launch_worker(requested, allow_retry=True, minimum=previous)
            except Exception as exc:
                logs.log("warn", f"Cannot grow vLLM context ({exc}). Retrying at {previous}.", sampler="vllm")
                # Even if the fallback also fails, retry the working size
                # first when the shorter startup backoff expires.
                deferred = profile.measured(previous, requested)
                if self._vllm_only:
                    self._solo_context = deferred
                else:
                    self._shared_context = deferred
                self._launch_worker(previous, allow_retry=True, minimum=minimum)
        else:
            self._launch_worker(requested, allow_retry=allow_retry, minimum=minimum)
        assert self._max_model_len is not None
        # Only strict solo mode retries an unproven initial estimate. Every
        # placement backs off when a previously working cache shrinks.
        if previous is None and not (self.strict and self._vllm_only):
            requested = self._max_model_len
        measured = profile.measured(self._max_model_len, requested)
        if self._vllm_only:
            self._solo_context = measured
        else:
            self._shared_context = measured

    def _launch_worker(self, max_model_len: int, *, allow_retry: bool, minimum: int = 1) -> None:
        sample_only = bool(getattr(self.engine, "sample_only", False))
        initial_max_len = max_model_len
        if max_model_len < int(self.engine.max_len):
            logs.log(
                "info",
                f"Capping colocated vLLM max_model_len to {max_model_len} (model max_seq_len={self.engine.max_len}) to fit GPU KV cache.",
                sampler="vllm",
                max_model_len=max_model_len,
                engine_max_len=int(self.engine.max_len),
                memory_mode=self.memory_mode,
                gpu_memory_utilization=self.gpu_memory_utilization,
            )
        attempts = 4 if allow_retry else 1
        for attempt in range(attempts):
            parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                child_fd = child_sock.fileno()
                cmd = [self.python_bin, str(self._worker_script), "--ipc-fd", str(child_fd)]
                proc = subprocess.Popen(
                    cmd,
                    pass_fds=(child_fd,),
                    env=self._worker_env(),
                    stdin=subprocess.DEVNULL,
                    stdout=sys.stderr,
                    stderr=None,
                )
            except BaseException:
                parent_sock.close()
                child_sock.close()
                raise
            child_sock.close()
            self._proc = proc
            self._sock = parent_sock
            self._refresh_finalizer()
            try:
                init_msg: dict[str, Any] = {
                    "cmd": "init",
                    "model": str(self.engine.resolved.path),
                    "dtype": "bfloat16",
                    "lora_dtype": "bfloat16",
                    "max_loras": 4 if sample_only else 2,
                    "max_cpu_loras": 8 if sample_only else 4,
                    "max_lora_rank": max(64, int(self.engine.lora["rank"])),
                    "max_model_len": max_model_len,
                    "allow_kv_len_retry": allow_retry and attempt + 1 < attempts,
                    "enable_sleep_mode": self.memory_mode == "sleep",
                    "gpu_memory_utilization": self.gpu_memory_utilization,
                }
                mm_limits: dict[str, int] = {}
                if "image" in self.engine.resolved.modalities:
                    mm_limits["image"] = MAX_IMAGES_PER_DATUM
                if "audio" in self.engine.resolved.modalities:
                    mm_limits["audio"] = MAX_AUDIO_PER_DATUM
                if mm_limits:
                    init_msg["limit_mm_per_prompt"] = mm_limits
                try:
                    _send_msg(parent_sock, init_msg)
                    init_reply = _recv_msg(parent_sock)
                except (EOFError, BrokenPipeError, OSError) as exc:
                    rc = proc.poll()
                    raise RuntimeError(f"vLLM worker exited unexpectedly during init (rc={rc}): {exc}") from exc
                if not init_reply.get("ok"):
                    retry_len = init_reply.get("retry_max_model_len")
                    if (
                        allow_retry
                        and attempt + 1 < attempts
                        and init_reply.get("code") == "kv_capacity"
                        and isinstance(retry_len, int)
                        and minimum <= retry_len < max_model_len
                    ):
                        logs.log(
                            "info",
                            f"Colocated vLLM KV cache could not fit max_model_len={max_model_len}; retrying in a fresh subprocess with max_model_len={retry_len}.",
                            sampler="vllm",
                            requested_max_model_len=max_model_len,
                            retry_max_model_len=retry_len,
                            memory_mode=self.memory_mode,
                        )
                        self._cleanup_worker(graceful=False)
                        max_model_len = retry_len
                        continue
                    raise RuntimeError(str(init_reply.get("error") or "vLLM worker init failed"))
                actual_max_len = int(init_reply.get("max_model_len") or max_model_len)
                if actual_max_len < minimum:
                    raise RecipeConfigError(f"profiled context {actual_max_len} below {minimum}")
                self._max_model_len = actual_max_len
                if actual_max_len < initial_max_len:
                    logs.log(
                        "info",
                        f"Colocated vLLM initialized with profiled max_model_len={actual_max_len} (requested {initial_max_len}).",
                        sampler="vllm",
                        max_model_len=actual_max_len,
                        requested_max_model_len=initial_max_len,
                        memory_mode=self.memory_mode,
                    )
                return
            except BaseException:
                self._cleanup_worker(graceful=False)
                raise

    def _hf_budget(self) -> int:
        # A lazy load replaces the checkpoint-size estimate with the actual parameter count.
        if getattr(self, "_vllm_only", False):
            return self.engine.runtime.backend.sample_budget(self.engine.micro_batch_tokens)
        return self._hf_sample_batch_tokens

    def _switch_to_solo(self, *, warm_failed: bool) -> None:
        assert self._solo_plan is not None
        if self.engine._sampler is not self:
            raise RuntimeError("Cannot restart a replaced vLLM sampler.")
        self._cleanup_worker(graceful=True)
        self._use_plan(self._solo_plan)
        self._solo_plan = None
        self._vllm_only = True
        self._warm_retry_after = time.monotonic() + _PROFILE_TTL_S if warm_failed else 0.0

    def _refresh_solo_capacity(self, required: int) -> None:
        """Grow an active worker only for a request that cannot use its current cache."""
        previous = self._solo_context.last
        upper = self._solo_context.launch_size()
        if previous is None or upper is None or not previous < required <= upper:
            return
        if os.environ.get("GRAD_VLLM_MAX_MODEL_LEN", "").strip():
            return
        if self.engine._sampler is not self:
            raise RuntimeError("Cannot restart a replaced vLLM sampler.")
        self._cleanup_worker(graceful=True)
        self.ensure_ready()

    def ensure_capacity(self, required_tokens: int, preferred_tokens: int = 0) -> None:
        """Try solo vLLM only if it can meet the minimum and improve the usable budget."""
        if self._init_error is not None:
            self.ensure_ready()
        target = max(required_tokens, preferred_tokens)
        if self._vllm_only:
            self._refresh_solo_capacity(required_tokens)
            return
        if self._solo_plan is None:
            return
        early = time.monotonic() < self._solo_retry_after
        if early:
            # At most one request within a newly measured budget can retry
            # early. A second shrink must not force another immediate swap.
            limit = self._solo_probe_limit
            if self._early_probe_used or limit is None or required_tokens > limit or limit <= self.max_model_len:
                return
        if self._known_max_model_len is None and target <= self.max_model_len:
            # The warm estimate fits, but the first KV profile may be smaller.
            self.ensure_ready()
        if self._solo_plan is None or target <= self.max_model_len:
            return
        solo_limit = self._solo_context.launch_size() or self._solo_plan.max_model_len(self.engine)
        if required_tokens > solo_limit or solo_limit <= self.max_model_len:
            return

        self._early_probe_used = early
        self._solo_then_shared(
            max(required_tokens, (self._known_max_model_len or 0) + 1),
            retry_limit=self._solo_probe_limit if early else None,
        )

    def _try_solo(self, minimum: int, *, warm_failed: bool, retry_limit: int | None = None) -> str | None:
        """Commit a solo switch only after startup succeeds. Return a failure reason otherwise."""
        warm_plan, previous_solo = self._plan, self._solo_context
        self._switch_to_solo(warm_failed=warm_failed)
        self._solo_probe_limit = None
        accepted = False
        try:
            self.engine.release_torch_model()
            self.engine.sample_batch_tokens = self._vllm_batch_tokens
            if retry_limit is not None and previous_solo.last is None and minimum <= retry_limit:
                # The first measured size is provisional until this retry succeeds.
                target = self._plan.max_model_len(self.engine)
                self._solo_context = _ContextProfile(retry_limit, target, self._solo_retry_after)
            self._start_worker()
            if self.max_model_len >= minimum:
                # A usable solo worker is not a failed probe. Only its growth
                # is throttled, so scoring may switch back to it immediately.
                self._solo_retry_after = 0.0
                self._early_probe_used = False
                accepted = True
                return None
            # Remember the measurement separately from the launch size so
            # temporary memory pressure cannot permanently cap the session.
            self._solo_probe_limit = self.max_model_len
            return f"profiled context {self.max_model_len} below {minimum}"
        except Exception as exc:
            return str(exc)
        finally:
            if not accepted:
                self._cleanup_worker(graceful=True)
                self._solo_plan = self._plan
                self._use_plan(warm_plan)
                # A rejected probe cannot lower the last usable size, but
                # its growth cooldown still applies to an early retry.
                if previous_solo.last is None:
                    self._solo_context = previous_solo
                elif self._solo_probe_limit is not None and self._solo_probe_limit < previous_solo.last:
                    self._solo_context = replace(self._solo_context, last=previous_solo.last)
                self._vllm_only = False
                self._warm_retry_after = 0.0
                self._solo_retry_after = time.monotonic() + _INIT_BACKOFF_S

    def _solo_then_shared(self, minimum: int = 1, *, retry_limit: int | None = None) -> None:
        reason = self._try_solo(minimum, warm_failed=False, retry_limit=retry_limit)
        if reason is None:
            return
        logs.log("warn", f"Solo vLLM unavailable ({reason}). Restoring shared worker.", sampler="vllm")
        try:
            self._start_shared_worker(recovering=True)
        except Exception as exc:
            raise self._startup_failure(f"Shared vLLM worker recovery failed: {exc}") from exc
        finally:
            # Loading PyTorch may take longer than the backoff itself.
            delay = _PROFILE_TTL_S if self._solo_probe_limit is not None else _INIT_BACKOFF_S
            self._solo_retry_after = time.monotonic() + delay

    def _start_shared_worker(self, *, recovering: bool) -> None:
        if self.engine.model is None:
            self.engine.ensure_torch_model(replan_sampler=False)
        self.engine.sample_batch_tokens = self._vllm_batch_tokens
        if self.engine.device.type == "cuda" and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        self._start_worker(recovering=recovering)

    def _startup_failure(self, message: str) -> RecipeConfigError:
        # Keep the message without retaining a traceback with GPU allocations.
        self._init_error = RecipeConfigError(message)
        self._init_error_until = time.monotonic() + _INIT_BACKOFF_S
        return RecipeConfigError(message)

    def _ensure_worker_or_fallback(self) -> bool:
        """Start the worker lazily; returns False if ``auto`` mode fell back to ``HFSampler``."""
        if self._fallback is not None:
            return False
        if self.worker_ready:
            return True
        recovering = self._init_error is not None
        if self.strict and self._init_error is not None:
            if time.monotonic() < self._init_error_until:
                raise RecipeConfigError(str(self._init_error)) from self._init_error
            self._init_error = None
        if (self._vllm_only or self._solo_plan is not None) and self.engine._sampler is not self:
            raise RuntimeError("Cannot restart a replaced vLLM sampler.")
        if self._solo_plan is not None:
            # After both plans failed, try the cheaper one first. Each plan
            # gets at most one start sequence before the next backoff.
            shared_only = self._solo_probe_limit is None and time.monotonic() < self._solo_retry_after
            if self.engine.model is None and not shared_only:
                self._solo_then_shared()
                return True
            try:
                self._start_shared_worker(recovering=recovering or shared_only)
                return True
            except Exception as exc:
                if shared_only:
                    raise self._startup_failure(f"Shared vLLM worker recovery failed: {exc}") from exc
                reason = str(exc)
            logs.log("warn", f"Shared vLLM unavailable ({reason}). Restarting vLLM alone.", sampler="vllm")
            failure = self._try_solo(1, warm_failed=True)
            if failure is not None:
                raise self._startup_failure(f"vLLM sampler initialization failed: {failure}")
            return True
        if self._vllm_only:
            self.engine.release_torch_model()
            self.engine.sample_batch_tokens = self._vllm_batch_tokens
        try:
            self._start_worker()
            self._init_error = None
            self._init_error_until = 0.0
            return True
        except Exception as exc:
            if self.strict:
                raise self._startup_failure(f"vLLM sampler initialization failed: {exc}") from exc
            logs.log(
                "warn",
                f"vLLM sampler initialization failed; falling back to HFSampler: {exc}",
                sampler="vllm",
                fallback="hf",
                memory_mode=self.memory_mode,
            )
            if hasattr(self.engine, "ensure_torch_model"):
                self.engine.ensure_torch_model(replan_sampler=False)
            self.engine.sample_batch_tokens = self._hf_budget()
            self._fallback = HFSampler(self.engine)
            return False

    def _sample_rpc(
        self,
        payload: dict[str, Any],
        abort: Abort,
        *,
        on_delta: Callable[[list[dict[str, Any]]], None] | None = None,
    ) -> dict[str, Any]:
        from .engine import OpAborted

        sock = self._sock
        if sock is None:
            raise RuntimeError("vLLM worker is not running.")
        req_seq = int(payload["req_seq"])
        try:
            _send_msg(sock, payload)
            abort_sent = False
            abort_deadline: float | None = None
            while True:
                if abort is not None and not abort_sent and abort():
                    _send_msg(sock, {"cmd": "abort", "req_seq": req_seq})
                    abort_sent = True
                    abort_deadline = time.monotonic() + _SHUTDOWN_WAIT_S
                readable, _, _ = select.select([sock], [], [], _ABORT_POLL_S)
                if readable:
                    reply = _recv_msg(sock)
                    if reply.get("type") == "delta":
                        if not abort_sent and on_delta is not None:
                            raw_chunks = reply.get("chunks")
                            if isinstance(raw_chunks, list) and raw_chunks:
                                try:
                                    on_delta(raw_chunks)
                                except BaseException:
                                    self._cleanup_worker(graceful=False)
                                    raise
                        continue
                    if abort_sent or reply.get("aborted"):
                        raise OpAborted()
                    if not reply.get("ok"):
                        err = str(reply.get("error") or "vLLM sample failed")
                        if reply.get("code") == "invalid_datum":
                            raise RecipeDataError(err)
                        raise RuntimeError(err)
                    return reply
                if abort_deadline is not None and time.monotonic() >= abort_deadline:
                    self._cleanup_worker(graceful=False)
                    raise OpAborted()
        except OpAborted:
            raise
        except (EOFError, BrokenPipeError, OSError) as exc:
            rc = self._proc.poll() if self._proc is not None else None
            self._cleanup_worker(graceful=False)
            raise RuntimeError(f"vLLM worker exited unexpectedly during sample (rc={rc}): {exc}") from exc

    def sample_many(
        self,
        items: Sequence[SampleItem],
        *,
        weights: str,
        abort: Abort = None,
        on_chunk: StreamCallback = None,
    ) -> list[list[dict[str, Any]]]:
        from .engine import OpAborted

        if self._fallback is not None:
            if on_chunk is not None:
                return self._fallback.sample_many(items, weights=weights, abort=abort, on_chunk=on_chunk)
            return self._fallback.sample_many(items, weights=weights, abort=abort)

        self._validate_weights(weights)
        if self._external_adapter_has_projector(weights):
            if self.strict:
                raise RecipeConfigError(
                    f"Hot-swap adapter '{weights}' targets multimodal projector layers and cannot run under GRAD_SAMPLER=vllm."
                )
            # Run this call in-process on HFSampler without tearing down the warm vLLM worker
            # when PyTorch weights are already resident; otherwise release vLLM first to free VRAM.
            if self.engine.lm is None:
                self.engine.ensure_torch_model()
            else:
                self.on_train_start()
            saved_batch_tokens = self.engine.sample_batch_tokens
            self.engine.sample_batch_tokens = self._hf_budget()
            try:
                hf = HFSampler(self.engine)
                if on_chunk is not None:
                    return hf.sample_many(items, weights=weights, abort=abort, on_chunk=on_chunk)
                return hf.sample_many(items, weights=weights, abort=abort)
            finally:
                self.engine.sample_batch_tokens = saved_batch_tokens
        if abort is not None and abort():
            raise OpAborted()
        if not items:
            return []

        results: list[list[dict[str, Any]]] = [[] for _ in items]
        active_indices: list[int] = []
        active_items: list[SampleItem] = []
        zero_plp_indices: list[int] = []
        for idx, item in enumerate(items):
            if item.max_tokens == 0:
                if item.prompt_logprobs:
                    zero_plp_indices.append(idx)
                results[idx] = [
                    {
                        "tokens": [],
                        "text": "",
                        "logprobs": [],
                        "finish_reason": "length",
                        **({"top_logprobs": []} if item.top_logprobs > 0 else {}),
                    }
                    for _ in range(item.num_samples)
                ]
                if item.stream and on_chunk is not None:
                    base_off = sum(items[k].num_samples for k in range(idx))
                    on_chunk(
                        [
                            {
                                "index": base_off + s_i,
                                "delta_tokens": [],
                                "delta_text": "",
                                "delta_logprobs": [],
                                "done": True,
                            }
                            for s_i in range(item.num_samples)
                        ]
                    )
            else:
                active_indices.append(idx)
                active_items.append(item)

        if zero_plp_indices:
            with self.engine._weights(weights):
                plps = self.engine._prompt_logprobs(
                    [items[idx].prompt_tokens for idx in zero_plp_indices],
                    media=[items[idx].media for idx in zero_plp_indices],
                    abort=abort,
                )
            for idx, plp in zip(zero_plp_indices, plps):
                plp_list = plp.tolist()
                for s in results[idx]:
                    s["prompt_logprobs"] = plp_list

        if not active_items:
            return results

        def _run_hf_overflow(overflow: list[tuple[int, SampleItem]], limit_used: int | None) -> None:
            if not overflow:
                return
            logs.log(
                "info",
                f"Routing {len(overflow)} sample prompt(s) exceeding vLLM max_model_len ({limit_used}) to HFSampler.",
                sampler="hf",
                vllm_max_model_len=limit_used,
                overflow_count=len(overflow),
            )
            if self._proc is not None:
                if getattr(self.engine, "model", None) is None:
                    self._cleanup_worker(graceful=True)
                elif self.memory_mode == "sleep":
                    if not self._asleep:
                        try:
                            self._rpc({"cmd": "sleep", "level": 1})
                            self._asleep = True
                        except Exception:
                            self._cleanup_worker(graceful=False)
                else:
                    # Keep warm coresident vLLM running when free VRAM fits the HF overflow
                    # KV cache; release it only when the overflow would otherwise OOM.
                    est_kv = (
                        self._kv_per_tok
                        if self._kv_per_tok is not None
                        else _estimate_kv_bytes_per_token(_model_config(self.engine))
                    )
                    max_need_tokens = max(len(it.prompt_tokens) + it.max_tokens for _, it in overflow)
                    need_vram = max_need_tokens * est_kv + 4 * _GiB
                    stop_worker = False
                    if self.engine.device.type == "cuda":
                        try:
                            _, free_vram = _cuda_memory_bytes(self.engine.device)
                            stop_worker = free_vram < need_vram
                        except Exception:
                            stop_worker = True
                    if stop_worker:
                        self._cleanup_worker(graceful=True)
            if self.engine.device.type == "cuda" and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            hf_items = [it for _, it in overflow]
            hf_cb: StreamCallback = None
            if on_chunk is not None:
                local_to_global: dict[int, int] = {}
                local_off = 0
                for orig_idx, it in overflow:
                    global_off = sum(items[k].num_samples for k in range(orig_idx))
                    for s_i in range(it.num_samples):
                        local_to_global[local_off + s_i] = global_off + s_i
                    local_off += it.num_samples

                def _remap_chunks(chunks: list[dict[str, Any]]) -> None:
                    on_chunk([{**c, "index": local_to_global.get(int(c["index"]), int(c["index"]))} for c in chunks])

                hf_cb = _remap_chunks
            if getattr(self.engine, "model", None) is None:
                self.engine.ensure_torch_model()
            saved_batch_tokens = self.engine.sample_batch_tokens
            # In coresident mode the warm vLLM worker stays loaded alongside HF; chunk overflow
            # one prompt at a time (bounded by _hf_sample_batch_tokens) so HF never over-batches.
            self.engine.sample_batch_tokens = (
                1 if (self._proc is not None and self.memory_mode != "sleep") else self._hf_budget()
            )
            try:
                hf_sampler = HFSampler(self.engine)
                hf_groups = (
                    hf_sampler.sample_many(hf_items, weights=weights, abort=abort, on_chunk=hf_cb)
                    if hf_cb is not None
                    else hf_sampler.sample_many(hf_items, weights=weights, abort=abort)
                )
            finally:
                self.engine.sample_batch_tokens = saved_batch_tokens
            for (orig_idx, _), group in zip(overflow, hf_groups):
                results[orig_idx] = group

        # In auto mode, skip starting vLLM altogether if every active prompt already exceeds
        # the known/planned vLLM max_model_len.
        if (
            not getattr(self, "strict", False)
            and getattr(self, "_fallback", None) is None
            and (getattr(self, "_proc", None) is None or self._proc.poll() is not None)
        ):
            planned_limit = getattr(self, "_known_max_model_len", None)
            if planned_limit is None and hasattr(self, "total_vram"):
                planned_limit = self.max_model_len
            if planned_limit is not None and all(
                len(it.prompt_tokens) + it.max_tokens > planned_limit for it in active_items
            ):
                all_overflow = list(zip(active_indices, active_items))
                overflow_rng = tc.rng_state() if any(it.seed is None for it in active_items) else None
                try:
                    _run_hf_overflow(all_overflow, planned_limit)
                except BaseException:
                    if overflow_rng is not None:
                        tc.set_rng_state(overflow_rng)
                    raise
                return results

        if getattr(self, "_solo_plan", None) is not None or (getattr(self, "_vllm_only", False) and self.strict):
            self.ensure_capacity(max(len(item.prompt_tokens) + item.max_tokens for item in active_items))
        if not self._ensure_worker_or_fallback():
            assert self._fallback is not None
            if on_chunk is not None:
                return self._fallback.sample_many(items, weights=weights, abort=abort, on_chunk=on_chunk)
            return self._fallback.sample_many(items, weights=weights, abort=abort)

        vllm_max_len = getattr(self, "_max_model_len", None)
        hf_overflow: list[tuple[int, SampleItem]] = []
        if vllm_max_len is not None:
            kept_indices: list[int] = []
            kept_items: list[SampleItem] = []
            for orig_idx, item in zip(active_indices, active_items):
                need = len(item.prompt_tokens) + item.max_tokens
                if need > vllm_max_len:
                    if self.strict:
                        raise RecipeDataError(
                            f"prompts[{orig_idx}] needs {need} tokens ({len(item.prompt_tokens)} prompt + {item.max_tokens} max_tokens), "
                            f"exceeding the active sampler's context limit ({vllm_max_len}). "
                            "Shorten the prompt or reduce max_tokens."
                        )
                    hf_overflow.append((orig_idx, item))
                else:
                    kept_indices.append(orig_idx)
                    kept_items.append(item)
            active_indices, active_items = kept_indices, kept_items

        if not active_items:
            overflow_rng = tc.rng_state() if any(it.seed is None for _, it in hf_overflow) else None
            try:
                _run_hf_overflow(hf_overflow, vllm_max_len)
            except BaseException:
                if overflow_rng is not None:
                    tc.set_rng_state(overflow_rng)
                raise
            return results

        if self.memory_mode == "sleep" and self._asleep:
            if self.engine.device.type == "cuda" and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            self._rpc({"cmd": "wake_up"})
            self._asleep = False

        lora_spec = self._resolve_lora(weights)
        any_unseeded = any(item.seed is None for item in active_items) or any(
            it.seed is None for _, it in hf_overflow
        )
        any_media = any(item.media for item in active_items)
        rng = tc.rng_state() if any_unseeded else None
        mm_dir: Path | None = None
        try:
            self._req_seq += 1
            staged_files: dict[str, Path] = {}
            if any_media:
                mm_root = self._ensure_lora_root() / "mm"
                mm_root.mkdir(mode=0o700, exist_ok=True)
                os.chmod(mm_root, 0o700)
                mm_dir = Path(tempfile.mkdtemp(prefix=f"req-{self._req_seq}-", dir=mm_root))
                os.chmod(mm_dir, 0o700)
            wire_items: list[dict[str, Any]] = []
            seed_counts: dict[int, int] = {}
            used_seeds: set[int] = set()
            for item in active_items:
                seed = item.seed
                if seed is None:
                    seed = int(torch.randint(0, 2**31, (1,)).item())
                    while seed in used_seeds:
                        seed = (seed + 1_000_003) % (2**31)
                else:
                    # vLLM creates an independent per-request RNG from SamplingParams.seed.
                    # When multiple items share one seed (e.g. Session.sample_batch coalescing
                    # unseeded rollouts under one lane-private seed, or a multi-prompt seeded
                    # sample call), derive a distinct deterministic seed per item so duplicate
                    # prompts draw independent completions (matching HFSampler's single-stream
                    # batch RNG) while keeping repeated seeded calls reproducible.
                    occ = seed_counts.get(seed, 0)
                    seed_counts[seed] = occ + 1
                    if occ > 0 or seed in used_seeds:
                        step = max(occ, 1)
                        cand = (seed + step * 1_000_003) % (2**31)
                        while cand in used_seeds:
                            step += 1
                            cand = (seed + step * 1_000_003) % (2**31)
                        seed = cand
                used_seeds.add(seed)
                prompt_tokens = list(item.prompt_tokens)
                wire_entry: dict[str, Any] = {
                    "prompt_tokens": (
                        collapse_mm_placeholders(
                            prompt_tokens,
                            self.engine.processor,
                            self.engine.lm if self.engine.lm is not None else _model_config(self.engine),
                        )
                        if item.media
                        else prompt_tokens
                    ),
                    "num_samples": item.num_samples,
                    "max_tokens": item.max_tokens,
                    "temperature": item.temperature,
                    "top_p": item.top_p,
                    "top_k": item.top_k,
                    "top_logprobs": item.top_logprobs,
                    "prompt_logprobs": item.prompt_logprobs,
                    "stop_ids": list(item.stop_ids),
                    "stop_strings": list(item.stop_strings),
                    "seed": seed,
                    "stream": bool(item.stream and on_chunk is not None),
                }
                if item.media and item.prompt_logprobs:
                    wire_entry["expanded_prompt_tokens"] = prompt_tokens
                if item.media and mm_dir is not None:
                    refs: list[dict[str, str]] = []
                    for m in item.media:
                        digest = hashlib.sha256(m.raw_bytes).hexdigest()
                        cache_key = f"{m.kind}:{digest}"
                        path = staged_files.get(cache_key)
                        if path is None:
                            ext = "wav" if m.kind == "audio" else "bin"
                            path = mm_dir / f"{digest}.{ext}"
                            _write_private_file(path, m.raw_bytes)
                            staged_files[cache_key] = path
                        refs.append({"kind": m.kind, "path": str(path)})
                    wire_entry["media"] = refs
                wire_items.append(wire_entry)
            on_delta_cb: Callable[[list[dict[str, Any]]], None] | None = None
            if on_chunk is not None and any(it.stream for it in active_items):
                decoders: dict[tuple[int, int], _IncrementalDecoder] = {}
                item_offsets = [sum(items[k].num_samples for k in range(orig_i)) for orig_i in active_indices]

                def _handle_delta(raw_chunks: list[dict[str, Any]]) -> None:
                    formatted: list[dict[str, Any]] = []
                    for c in raw_chunks:
                        a_idx = int(c["item_idx"])
                        s_idx = int(c["index"])
                        toks = [int(t) for t in (c.get("tokens") or [])]
                        lps = [float(lp) for lp in (c.get("logprobs") or [])]
                        is_done = bool(c.get("done", False))
                        dec = decoders.get((a_idx, s_idx))
                        if dec is None:
                            dec = _IncrementalDecoder(self.engine.tokenizer)
                            decoders[(a_idx, s_idx)] = dec
                        delta_text = dec.push(toks, final=is_done)
                        entry: dict[str, Any] = {
                            "index": item_offsets[a_idx] + s_idx,
                            "delta_tokens": toks,
                            "delta_text": delta_text,
                            "delta_logprobs": lps,
                        }
                        if is_done:
                            entry["done"] = True
                        formatted.append(entry)
                    if formatted:
                        on_chunk(formatted)

                on_delta_cb = _handle_delta
            try:
                rpc_payload = {
                    "cmd": "sample",
                    "req_seq": self._req_seq,
                    "items": wire_items,
                    "lora": lora_spec,
                }
                if on_delta_cb is not None:
                    reply = self._sample_rpc(rpc_payload, abort=abort, on_delta=on_delta_cb)
                else:
                    reply = self._sample_rpc(rpc_payload, abort=abort)
            except RuntimeError as exc:
                if any_media and not self.strict:
                    logs.log(
                        "warn",
                        f"vLLM multimodal sample failed; falling back to HFSampler: {exc}",
                        sampler="vllm",
                        fallback="hf",
                    )
                    self._cleanup_worker(graceful=False)
                    self.engine.sample_batch_tokens = self._hf_budget()
                    self.engine.ensure_torch_model(replan_sampler=False)
                    self._fallback = HFSampler(self.engine)
                    if rng is not None:
                        tc.set_rng_state(rng)
                    if on_chunk is not None:
                        return self._fallback.sample_many(items, weights=weights, abort=abort, on_chunk=on_chunk)
                    return self._fallback.sample_many(items, weights=weights, abort=abort)
                raise
            raw_groups = reply["results"]
            raw_prompt_lps = reply.get("prompt_logprobs")
            if len(raw_groups) != len(active_items):
                raise RuntimeError(
                    f"vLLM worker returned {len(raw_groups)} prompt groups for {len(active_items)} items."
                )
            for pos, (orig_idx, item, group) in enumerate(zip(active_indices, active_items, raw_groups)):
                if len(group) != item.num_samples:
                    raise RuntimeError(
                        f"vLLM worker returned {len(group)} samples for prompt {orig_idx} (expected {item.num_samples})."
                    )
                plp_list: list[float] | None = None
                if item.prompt_logprobs:
                    if raw_prompt_lps is None or pos >= len(raw_prompt_lps) or raw_prompt_lps[pos] is None:
                        raise RuntimeError("vLLM worker did not return requested prompt_logprobs.")
                    plp_list = [float(x) for x in raw_prompt_lps[pos]]
                    if len(plp_list) != len(item.prompt_tokens):
                        raise RuntimeError(
                            f"vLLM returned {len(plp_list)} prompt_logprobs for {len(item.prompt_tokens)} prompt tokens."
                        )
                decoded_group: list[dict[str, Any]] = []
                for sample in group:
                    tokens = [int(t) for t in sample["tokens"]]
                    logprobs = [float(lp) for lp in sample["logprobs"]]
                    if len(tokens) != len(logprobs):
                        raise RuntimeError(
                            f"vLLM sample returned {len(logprobs)} logprobs for {len(tokens)} tokens."
                        )
                    sample_dict: dict[str, Any] = {
                        "tokens": tokens,
                        "text": self.engine.tokenizer.decode(tokens, skip_special_tokens=True),
                        "logprobs": logprobs,
                        "finish_reason": "stop" if sample.get("finish_reason") == "stop" else "length",
                    }
                    if item.top_logprobs > 0:
                        raw_top = sample.get("top_logprobs")
                        if raw_top is None or len(raw_top) != len(tokens):
                            raise RuntimeError(
                                f"vLLM sample returned {0 if raw_top is None else len(raw_top)} top_logprobs for {len(tokens)} tokens."
                            )
                        sample_dict["top_logprobs"] = [
                            [{"token_id": int(e["token_id"]), "logprob": float(e["logprob"])} for e in step]
                            for step in raw_top
                        ]
                    if plp_list is not None:
                        sample_dict["prompt_logprobs"] = plp_list
                    decoded_group.append(sample_dict)
                results[orig_idx] = decoded_group
            _run_hf_overflow(hf_overflow, vllm_max_len)
        except BaseException:
            if rng is not None:
                tc.set_rng_state(rng)
            raise
        finally:
            if mm_dir is not None:
                shutil.rmtree(mm_dir, ignore_errors=True)
        return results

    def on_train_start(self) -> None:
        if self._fallback is not None or self._proc is None or self.memory_mode != "sleep" or self._asleep:
            return
        try:
            self._rpc({"cmd": "sleep", "level": 1})
            self._asleep = True
        except Exception:
            self._cleanup_worker(graceful=False)

    def drop_snapshots(self, keep: set[int]) -> None:
        if self._fallback is not None:
            self._fallback.drop_snapshots(keep)
            return
        for seq in [s for s in self._snapshot_loras if s not in keep]:
            lid, path = self._snapshot_loras.pop(seq)
            self._best_effort_remove_lora(lid)
            shutil.rmtree(path, ignore_errors=True)

    def evict_adapter(self, key: str) -> None:
        if self._fallback is not None:
            self._fallback.evict_adapter(key)
            return
        cached = self._external_loras.pop(key, None)
        if cached is not None:
            self._best_effort_remove_lora(cached[0])

    def close(self) -> None:
        self._cleanup_worker(graceful=True)
        if self._fallback is not None:
            self._fallback.close()


def make_sampler(engine: LoraEngine, *, strict_fallback: Sampler | None = None) -> Sampler:
    """Construct the active ``Sampler`` backend for ``engine``."""
    mode = os.environ.get("GRAD_SAMPLER", "auto").strip().lower() or "auto"
    if mode not in ("auto", "vllm", "hf"):
        raise RecipeConfigError(f"GRAD_SAMPLER must be 'auto', 'vllm', or 'hf', not {mode!r}.")
    if mode == "hf":
        return HFSampler(engine)
    solo = None
    if mode == "vllm" and isinstance(strict_fallback, VLLMSampler) and strict_fallback.strict:
        # Scoring can reload PyTorch between failed startup attempts. This
        # sampler already has both plans and the active recovery cooldown.
        if strict_fallback._solo_plan is not None:
            engine.sample_batch_tokens = strict_fallback._vllm_batch_tokens
            return strict_fallback
        if strict_fallback._vllm_only:
            solo = strict_fallback
            if time.monotonic() < solo._warm_retry_after:
                return solo
    plan, reason = _plan_vllm(engine)
    if plan is None:
        if mode == "vllm":
            if solo is not None:
                return solo
            raise RecipeConfigError(f"GRAD_SAMPLER=vllm requested, but vLLM sampler is unavailable: {reason}.")
        if engine.device.type == "cuda":
            logs.log(
                "warn",
                f"vLLM sampler unavailable ({reason}); falling back to HFSampler",
                sampler="hf",
                reason=reason,
            )
        return HFSampler(engine)
    sampler = VLLMSampler(
        engine,
        python_bin=plan.python_bin,
        memory_mode=plan.memory_mode,
        gpu_memory_utilization=plan.gpu_memory_utilization,
        total_vram=plan.total_vram,
        base_bytes=plan.base_bytes,
        kv_per_tok=plan.kv_per_tok,
        strict=(mode == "vllm"),
    )
    if solo is not None:
        sampler._solo_plan = solo._plan
        sampler._solo_context = solo._solo_context
        sampler._shared_context = solo._shared_context
        sampler._worker_script = solo._worker_script
    return sampler
