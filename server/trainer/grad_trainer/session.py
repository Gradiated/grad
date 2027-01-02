"""Interactive worker driver and language model operations.

The driver takes operations in sequence, prefetches requests and persists
results and checkpoints. Only the session knows how to prepare and execute
an operation. Language sessions can also serve a parallel sample queue.

Wire tensors are ``{"dtype": "int32"|"float32", "b64": ...}`` (little-endian).
"""

from __future__ import annotations

import base64
import collections
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import numpy as np

from . import logs
from .bundles import MAX_UPLOAD_BYTES, extract_bundle
from .engine import STATE_DIR, AdamW, LoraEngine, OpAborted, SnapshotReleased
from .errors import BundleTooLarge, RecipeConfigError, RecipeDataError
from .losses import Datum, from_wire
from .multimodal import (
    MAX_MEDIA_BYTES_PER_OP,
    MediaCache,
    MediaItem,
    MediaResolver,
    check_op_media_bytes,
    load_processor,
    make_media_resolver,
    parse_media_list,
    tokenize_multimodal,
)
from .sampler import SampleItem, StreamCallback
from .templates import (
    InvalidContinuation,
    decode_inkling_sample,
    decode_raw,
    end_of_turn_ids,
    inkling_prompt_assistants,
    parse_sample,
    render_chat,
    render_continuation_with_media,
)

_DTYPES = {"int32": "<i4", "float32": "<f4"}
PER_TOKEN_FIELDS = ("weights", "coefficients", "sampling_logprobs", "advantages", "ref_logprobs")
METRICS = ("tokens", "trained_tokens", "token_accuracy")
RL_METRICS = (
    "kl_sample_train",
    "kl_sample_train_v2",
    "sample_train_max_diff",
    "entropy",
    "ratio_mean",
    "ratio_max",
    "clip_fraction",
)
EXTRA_LOSS_METRICS = (
    "preference_accuracy",
    "margin_mean",
    "chosen_reward_mean",
    "rejected_reward_mean",
    "sft_loss_mean",
    "or_loss_mean",
    "kl_ref",
    "ref_diff_max",
)


def decode(t: dict[str, Any]) -> np.ndarray:
    dtype = _DTYPES.get(str(t.get("dtype")))
    if dtype is None:
        raise RecipeDataError(f"Unknown tensor dtype {t.get('dtype')!r}.")
    try:
        raw = base64.b64decode(str(t.get("b64", "")), validate=True)
        return np.frombuffer(raw, dtype=dtype).copy()
    except ValueError as exc:
        raise RecipeDataError(f"Invalid base64 tensor payload: {exc}") from exc


def encode(values: Any, dtype: str) -> dict[str, str]:
    array = np.ascontiguousarray(np.asarray(values, dtype=_DTYPES[dtype]))
    return {"dtype": dtype, "b64": base64.b64encode(array.tobytes()).decode("ascii")}


@dataclass
class Outcome:
    """An op's result (wire JSON) and the tokens it processed (what it bills)."""

    result: dict[str, Any]
    tokens: int
    prompt_tokens: int = 0
    sampled_tokens: int = 0


def _generation_key(request: dict[str, Any]) -> tuple[Any, ...]:
    """What one ``generate`` call shares: normalized sampling parameters (defaults canonicalized
    so omitted and explicit defaults match)."""
    stop = request.get("stop")
    top_k = request.get("top_k")
    return (
        int(request.get("num_samples", 1)),
        int(request["max_tokens"]),
        float(request.get("temperature", 1.0)),
        float(request.get("top_p", 1.0)),
        None if top_k is None else int(top_k),
        int(request.get("top_logprobs", 0) or 0),
        bool(request.get("prompt_logprobs", False)),
        # An explicit empty list disables the native stops for direct sampling.
        None if stop is None else tuple(stop),
        bool(request.get("include_native_stops", False)),
    )


def _sample_stops(engine: LoraEngine, request: dict[str, Any]) -> tuple[list[int], list[str]]:
    ids, strings = engine.resolve_stops(request.get("stop"))
    # resolve_stops(None) already includes all defaults.
    if request.get("include_native_stops") and request.get("stop") is not None:
        ids = sorted(set(ids).union(engine.stop_ids()))
    return ids, strings


class CheckpointExpired(RecipeDataError):
    """A hot-swap checkpoint or artifact expired before the worker could load it."""


def failed_op(op_type: str, exc: Exception, device: Any) -> dict[str, Any]:
    """The op's ``error`` for an exception it raised: every op but ``optim_step`` changes
    nothing when it fails (forward_backward restores the pending gradient, forward the
    weights, sample the RNG; save_state and export only write files), so it fails the op and
    the trainer goes on. Re-raised, failing the trainer: ``optim_step`` (it may be half
    applied), the worker's own lease and transport errors, and a GPU whose context the error
    broke (a device-side assert: every later call would fail too)."""
    from .gpu import is_out_of_memory, release_gpu_memory
    from .worker import LeaseLost, ServerError, ServerUnreachable, _HandBack, _Unanswered

    if isinstance(exc, SnapshotReleased):
        return {"code": "snapshot_released", "message": str(exc)[:2000]}
    if isinstance(exc, CheckpointExpired):
        return {"code": "checkpoint_expired", "message": str(exc)[:2000]}
    if isinstance(exc, InvalidContinuation):
        return {"code": "invalid_continuation", "message": str(exc)[:2000]}
    if isinstance(exc, RecipeDataError):
        return {"code": "invalid_datum", "message": str(exc)[:2000]}
    if op_type == "optim_step" or isinstance(exc, (LeaseLost, ServerError, ServerUnreachable, _HandBack, _Unanswered)):
        raise exc
    oom = is_out_of_memory(exc)
    release_gpu_memory()
    _sync(device)  # raises on a broken context: the trainer fails
    if not oom:
        from .worker import _log_traceback

        _log_traceback(f"trainer {op_type} op failed; the trainer's state is unchanged")
    message = "Out of GPU memory; send a smaller batch." if oom else f"The op failed: {type(exc).__name__}: {exc}"
    return {"code": "op_failed", "message": logs.redact_secrets(message)[:2000]}


def _sync(device: Any) -> None:
    if getattr(device, "type", None) in ("cuda", "xpu", "mps"):
        import torch

        torch.accelerator.synchronize(device)


def _elapsed_ms(started: float, device: Any) -> int:
    _sync(device)
    return max(0, int(round((time.monotonic() - started) * 1000)))


class TokenizerRenderer:
    """GPU-free chat/prompt/continuation renderer using only the tokenizer and template revision.

    Used off the GPU critical path (in the worker's prefetch thread) and callable without
    loading model weights; produces bitwise-identical tokens and weights to ``LoraEngine``.
    """

    def __init__(self, tokenizer: Any, template_revision: str, max_len: int, *, processor: Any = None) -> None:
        self.tokenizer = tokenizer
        self.processor = processor
        self.template_revision = template_revision
        self.max_len = max_len
        self._lock = threading.Lock()

    @classmethod
    def for_model(
        cls,
        model_id: str,
        *,
        max_seq_len: int | None = None,
        template_revision: str | None = None,
    ) -> TokenizerRenderer:
        """Load only the model config and tokenizer (no model weights, no GPU)."""
        from transformers import AutoConfig

        from .backends import torch_common as tc
        from .models import resolve_model

        resolved = resolve_model(model_id)
        if resolved.family != "causal_lm":
            raise RecipeConfigError(f"Model '{model_id}' is a {resolved.family} model; a trainer needs a causal LM.")
        tokenizer = tc.load_tokenizer(resolved)
        processor = load_processor(resolved, tokenizer=tokenizer)
        config = AutoConfig.from_pretrained(str(resolved.path), trust_remote_code=False)
        max_len = tc.text_max_len(config, max_seq_len)
        return cls(tokenizer, template_revision or resolved.template_revision, max_len, processor=processor)

    def render(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        train_on: str = "last",
        thinking: str = "auto",
        preserve_thinking: bool = False,
        reasoning_effort: str | None = None,
        record_id: str = "datum",
        media_resolver: MediaResolver | None = None,
    ) -> tuple[Datum, bool]:
        rendered = render_chat(
            messages,
            record_id=record_id,
            tools=tools,
            train_on=train_on,
            thinking=thinking,
            preserve_thinking=preserve_thinking,
            reasoning_effort=reasoning_effort,
            template_revision=self.template_revision,
            media_resolver=media_resolver,
        )
        with self._lock:
            tok = tokenize_multimodal(rendered, self.processor, self.tokenizer, max_len=self.max_len)
        weights = tok.trained.astype(np.float32)
        weights[:1] = 0.0
        return Datum(tokens=tok.input_ids, weights=weights, media=tok.media), tok.truncated

    def datums(
        self,
        data: list[dict[str, Any]],
        *,
        media_resolver: MediaResolver | None = None,
    ) -> tuple[list[Datum], int]:
        out, truncated = [], 0
        for i, d in enumerate(data):
            if "messages" in d:
                datum, cut = self.render(
                    d["messages"],
                    tools=d.get("tools"),
                    train_on=d.get("train_on", "last"),
                    thinking=d.get("thinking", "auto"),
                    reasoning_effort=d.get("reasoning_effort"),
                    record_id=f"data[{i}]",
                    media_resolver=media_resolver,
                )
                out.append(datum)
                truncated += int(cut)
                continue
            fields = {k: decode(d[k]) for k in PER_TOKEN_FIELDS if d.get(k) is not None}
            media = parse_media_list(
                d.get("media"),
                where=f"data[{i}].media",
                media_resolver=media_resolver,
            )
            out.append(Datum(tokens=decode(d["tokens"]).astype(np.int64), media=media, **fields))
        check_op_media_bytes((d.media for d in out), where="data")
        return out, truncated

    def prompt(
        self,
        p: dict[str, Any],
        *,
        media_resolver: MediaResolver | None = None,
    ) -> tuple[list[int], bool, tuple[MediaItem, ...]]:
        if "tokens" in p:
            media = parse_media_list(
                p.get("media"),
                where="prompt.media",
                media_resolver=media_resolver,
            )
            return decode(p["tokens"]).astype(np.int64).tolist(), False, media
        if "continue" in p:
            c = p["continue"]
            with self._lock:
                return render_continuation_with_media(
                    self.tokenizer,
                    decode(c["tokens"]).astype(np.int64).tolist(),
                    c["messages"],
                    template_revision=self.template_revision,
                    tools=c.get("tools"),
                    thinking=c.get("thinking", "auto"),
                    preserve_thinking=bool(c.get("preserve_thinking", False)),
                    reasoning_effort=c.get("reasoning_effort"),
                    processor=self.processor,
                    media_resolver=media_resolver,
                )
        rendered = render_chat(
            [{**m, "train": False} if isinstance(m, dict) else m for m in p["messages"]],
            tools=p.get("tools"),
            thinking=p.get("thinking", "auto"),
            reasoning_effort=p.get("reasoning_effort"),
            add_generation_prompt=True,
            enable_thinking=p.get("thinking", "auto") != "off",
            template_revision=self.template_revision,
            media_resolver=media_resolver,
        )
        with self._lock:
            tok = tokenize_multimodal(rendered, self.processor, self.tokenizer)
        return tok.input_ids.tolist(), False, tok.media

    def render_op(
        self,
        request: dict[str, Any],
        *,
        media_resolver: MediaResolver | None = None,
    ) -> Outcome:
        out = []
        media_groups: list[tuple[MediaItem, ...]] = []
        for i, d in enumerate(request["data"]):
            datum, cut = self.render(
                d["messages"],
                tools=d.get("tools"),
                train_on=d.get("train_on", "last"),
                thinking=d.get("thinking", "auto"),
                reasoning_effort=d.get("reasoning_effort"),
                record_id=f"data[{i}]",
                media_resolver=media_resolver,
            )
            media_groups.append(datum.media)
            entry: dict[str, Any] = {
                "tokens": encode(datum.tokens, "int32"),
                "weights": encode(datum.weights, "float32"),
                "truncated": cut,
            }
            if datum.media:
                entry["media"] = [m.to_wire() for m in datum.media]
            out.append(entry)
        check_op_media_bytes(media_groups, where="render")
        return Outcome({"data": out}, 0)

    def prepare(
        self,
        op_type: str,
        request: dict[str, Any],
        *,
        media_resolver: MediaResolver | None = None,
    ) -> Any:
        """Pre-render an op's chats/prompts off the GPU critical path."""
        if op_type in ("forward_backward", "forward"):
            return self.datums(request["data"], media_resolver=media_resolver)
        if op_type == "sample":
            return [self.prompt(p, media_resolver=media_resolver) for p in request["prompts"]]
        if op_type == "render":
            return self.render_op(request, media_resolver=media_resolver)
        return None


def _effective_sample_max_len(engine: LoraEngine, required_tokens: int = 0, preferred_tokens: int = 0) -> int:
    """Maximum total tokens (prompt + max_tokens) accepted for sampling on ``engine``."""
    fn = getattr(engine, "sample_max_len", None)
    if callable(fn):
        return int(fn(required_tokens, preferred_tokens))
    sampler = getattr(engine, "_sampler", None)
    if sampler is not None and bool(getattr(sampler, "strict", False)):
        ensure = getattr(sampler, "ensure_ready", None)
        if callable(ensure):
            ensure()
        vllm_max = getattr(sampler, "max_model_len", None)
        if isinstance(vllm_max, int) and vllm_max > 0:
            return min(int(engine.max_len), vllm_max)
    return int(engine.max_len)


@dataclass(eq=False)
class _QueuedSample:
    op: dict[str, Any]
    request: dict[str, Any]
    prompts: list[tuple[list[int], bool, tuple[MediaItem, ...]]]
    key: tuple[Any, ...]
    minimum: int


def _next_sample_batch(pending: list[_QueuedSample], limit: int, trainer_limit: int) -> list[_QueuedSample]:
    """Select compatible ops against the live cache, preserving order among runnable ops."""
    first = next((op for op in pending if op.minimum <= limit), None)
    if first is None:
        # Only requests needing more space remain. Let the smallest one
        # try growth, then reconsider every remaining op at the new size.
        return [min(pending, key=lambda op: op.minimum)]
    batch: list[_QueuedSample] = []
    remaining = MAX_MEDIA_BYTES_PER_OP
    for op in pending:
        if op.key != first.key or op.minimum > limit:
            continue
        # A full continuation requesting prompt logprobs needs a separate
        # PyTorch scoring pass. Keep a loader failure local to that op.
        if op.request.get("prompt_logprobs") and any(
            "continue" in wire and limit <= len(tokens) <= trainer_limit
            for wire, (tokens, _, _) in zip(op.request["prompts"], op.prompts)
        ):
            if op is first:
                return [op]
            continue
        # Individual requests were checked at claim time. The merged call
        # also has to fit the decoded media budget.
        size = sum(len(item.raw_bytes) for _, _, media in op.prompts for item in media)
        if op is first or size <= remaining:
            batch.append(op)
            remaining -= size
    return batch


def _dispatch_limit(sampler: Any, cap: int) -> int:
    measured = getattr(sampler, "max_model_len", None)
    return min(cap, measured) if isinstance(measured, int) and measured > 0 else cap


class Session:
    """One trainer's engine and the ops it runs. ``applied_seq`` is the last op applied (a
    saved state records it, and a resume checks it)."""

    def __init__(self, engine: LoraEngine, *, applied_seq: int = 0) -> None:
        self.engine = engine
        self.applied_seq = applied_seq
        self.renderer = TokenizerRenderer(
            engine.tokenizer, engine.template_revision, engine.max_len, processor=engine.processor
        )

    def datums(
        self,
        data: list[dict[str, Any]],
        *,
        media_resolver: MediaResolver | None = None,
    ) -> tuple[list[Datum], int]:
        """Wire datums as engine datums (chats rendered); and how many were cut to max_seq_len."""
        return self.renderer.datums(data, media_resolver=media_resolver)

    def prompt(
        self,
        p: dict[str, Any],
        *,
        media_resolver: MediaResolver | None = None,
    ) -> tuple[list[int], bool, tuple[MediaItem, ...]]:
        """A wire prompt's tokens, whether a ``continue`` reset, and its ordered media items."""
        return self.renderer.prompt(p, media_resolver=media_resolver)

    def sample(
        self,
        request: dict[str, Any],
        *,
        abort: Callable[[], bool] | None = None,
        weights: str | None = None,
        seed: int | None = None,
        pre_prompts: list[tuple[list[int], bool, tuple[MediaItem, ...]]] | None = None,
        media_resolver: MediaResolver | None = None,
        on_chunk: StreamCallback = None,
    ) -> Outcome:
        """A ``sample`` request's result. ``continue`` and ``messages`` prompts clamp
        ``max_tokens`` to the room left in ``max_seq_len`` (a ``continue`` with no room left
        returns ``context_full`` with no tokens; a ``messages`` prompt already at or over
        ``max_seq_len`` fails with ``invalid_datum``; raw ``tokens`` prompts must fit
        ``len(tokens) + max_tokens <= max_seq_len``). Every sample is parsed with the template
        (``message``, ``parsed``) from its tokens decoded with the special tokens kept.
        ``weights`` and ``seed`` override the request's (the sample lane samples a snapshot with
        a lane-private seed)."""
        resolved_weights = str(request.get("weights") or "current") if weights is None else weights
        results = self._sample(
            request,
            abort=abort,
            weights=resolved_weights,
            seed=request.get("seed") if seed is None else seed,
            pre_prompts=pre_prompts,
            media_resolver=media_resolver,
            on_chunk=on_chunk,
        )
        prompt_tokens = sum(p for _, p, _ in results)
        sampled_tokens = sum(s for _, _, s in results)
        return Outcome(
            {"results": [r for r, _, _ in results]},
            prompt_tokens + sampled_tokens,
            prompt_tokens=prompt_tokens,
            sampled_tokens=sampled_tokens,
        )

    def validate_sample_prompts(
        self, request: dict[str, Any], prompts: list[tuple[list[int], bool, tuple[MediaItem, ...]]],
        *, check_capacity: bool = True, allow_chat_growth: bool = True,
    ) -> int:
        """Validate one op and return the context needed to start generation.

        At claim time check the trainer limit only. Worker placement and cache
        profiling belong to dispatch, after earlier scoring ops have run.
        """
        e = self.engine
        wire = request["prompts"]
        if len(prompts) != len(wire):
            raise RecipeDataError(f"Expected {len(wire)} rendered prompts, got {len(prompts)}.")
        n = int(request.get("num_samples", 1))
        asked = int(request["max_tokens"])
        temperature = float(request.get("temperature", 1.0))
        top_p = float(request.get("top_p", 1.0))
        raw_top_k = request.get("top_k")
        raw_top_lp = request.get("top_logprobs", 0)
        e._validate_sample_params(
            num_samples=n,
            max_tokens=asked,
            temperature=temperature,
            top_p=top_p,
            top_k=raw_top_k,
            top_logprobs=0 if raw_top_lp is None else raw_top_lp,
        )
        check_op_media_bytes((media for _, _, media in prompts), where="sample")
        e.check_tokens([tokens for tokens, _, _ in prompts], "prompts", check_max_len=False)
        # A continuation with no space may finish with context_full. Don't
        # restart a working sampler for it while validating other requests.
        if all("continue" in p for p in wire):
            first = min((len(tokens) + 1 for tokens, _, _ in prompts), default=0)
            return first if asked and first <= e.max_len else 0
        # Zero-token prompt scoring runs solely in PyTorch.
        sample_limit = e.max_len
        required = preferred = 0
        if asked > 0:
            for p, (tokens, _, _) in zip(wire, prompts):
                if "continue" in p:
                    continue
                if "messages" in p:
                    required = max(required, len(tokens) + 1)
                    preferred = max(preferred, min(len(tokens) + asked, e.max_len))
                else:
                    required = max(required, len(tokens) + asked)
            if check_capacity and required <= e.max_len:
                # Honor a single chat request's longest prompt. An optional
                # resize must not invalidate other ops or raw token budgets.
                allow_growth = allow_chat_growth and all("messages" in p for p in wire)
                sample_limit = _effective_sample_max_len(e, required, preferred if allow_growth else 0)
        limit_desc = (
            f"the active sampler's context limit is {sample_limit} (trainer max_seq_len is {e.max_len})"
            if sample_limit < e.max_len
            else f"this trainer's max_seq_len is {sample_limit}"
        )
        for i, (p, (tokens, _, _)) in enumerate(zip(wire, prompts)):
            if "continue" in p:
                continue
            if "messages" in p:
                if len(tokens) >= sample_limit:
                    raise RecipeDataError(
                        f"prompts[{i}] has {len(tokens)} tokens; {limit_desc}, leaving no room to generate."
                    )
                continue
            if len(tokens) + asked > sample_limit:
                raise RecipeDataError(
                    f"prompts[{i}] has {len(tokens)} tokens; with max_tokens {asked} that is over {limit_desc}."
                )

        return required

    def _sample(
        self,
        request: dict[str, Any],
        *,
        abort: Callable[[], bool] | None,
        weights: str,
        seed: int | None,
        seeds: list[int | None] | None = None,
        allow_chat_growth: bool = True,
        pre_prompts: list[tuple[list[int], bool, tuple[MediaItem, ...]]] | None = None,
        media_resolver: MediaResolver | None = None,
        on_chunk: StreamCallback = None,
    ) -> list[tuple[dict[str, Any], int, int]]:
        """Per prompt: its wire result, prompt tokens (``num_samples × len(prompt)``), and
        sampled (completion) tokens."""
        e = self.engine
        wire = request["prompts"]
        prompts = (
            [self.prompt(p, media_resolver=media_resolver) for p in wire]
            if pre_prompts is None
            else pre_prompts
        )
        minimum = self.validate_sample_prompts(request, prompts, allow_chat_growth=allow_chat_growth)
        n = int(request.get("num_samples", 1))
        asked = int(request["max_tokens"])
        temperature = float(request.get("temperature", 1.0))
        top_p = float(request.get("top_p", 1.0))
        raw_top_k = request.get("top_k")
        top_k = None if raw_top_k is None else int(raw_top_k)
        top_logprobs = int(request.get("top_logprobs", 0) or 0)
        prompt_logprobs = bool(request.get("prompt_logprobs", False))
        want_stream = bool(request.get("stream", False)) and on_chunk is not None
        stop_ids, stop_strings = _sample_stops(e, request)
        # Only grow for continuations at dispatch, when no prompt can
        # already generate. A mixed request uses the mandatory prompts' limit.
        sample_limit = e.max_len
        if asked > 0:
            if all("continue" in p for p in wire):
                if minimum:
                    sample_limit = _effective_sample_max_len(e, minimum)
            else:
                sample_limit = _effective_sample_max_len(e)
        budgets = [
            min(asked, sample_limit - len(tokens)) if ("continue" in p or "messages" in p) else asked
            for p, (tokens, _, _) in zip(wire, prompts)
        ]
        budget_rank = {b: idx for idx, b in enumerate(sorted(set(budgets)))}
        groups: list[list[dict[str, Any]]] = [[] for _ in prompts]
        active_indices: list[int] = []
        active_items: list[SampleItem] = []
        full_plp_indices: list[int] = []
        for i, ((tokens, _, media), budget) in enumerate(zip(prompts, budgets)):
            if budget <= 0:
                empty: dict[str, Any] = {"tokens": [], "logprobs": [], "text": "", "finish_reason": "context_full"}
                if top_logprobs > 0:
                    empty["top_logprobs"] = []
                if prompt_logprobs and len(tokens) <= e.max_len:
                    full_plp_indices.append(i)
                groups[i] = [dict(empty) for _ in range(n)]
                if want_stream and on_chunk is not None:
                    on_chunk(
                        [
                            {
                                "index": i * n + s_i,
                                "delta_tokens": [],
                                "delta_text": "",
                                "delta_logprobs": [],
                                "done": True,
                            }
                            for s_i in range(n)
                        ]
                    )
                continue
            base_seed = seeds[i] if seeds is not None else seed
            item_seed = None if base_seed is None else (int(base_seed) + budget_rank[budget]) % (2**31)
            active_indices.append(i)
            active_items.append(
                SampleItem(
                    prompt_tokens=list(tokens),
                    num_samples=n,
                    max_tokens=budget,
                    temperature=temperature,
                    top_p=top_p,
                    stop_ids=list(stop_ids),
                    stop_strings=list(stop_strings),
                    seed=item_seed,
                    top_k=top_k,
                    top_logprobs=top_logprobs,
                    prompt_logprobs=prompt_logprobs,
                    media=media,
                    stream=want_stream,
                )
            )
        if full_plp_indices:
            with e._weights(weights):
                plps = e._prompt_logprobs(
                    [prompts[i][0] for i in full_plp_indices],
                    media=[prompts[i][2] for i in full_plp_indices],
                    abort=abort,
                    temperature=temperature,
                )
            for i, plp in zip(full_plp_indices, plps):
                plp_list = plp.tolist()
                for s in groups[i]:
                    s["prompt_logprobs"] = plp_list
        if active_items:
            active_on_chunk: StreamCallback = on_chunk if want_stream else None
            if active_on_chunk is not None and len(active_items) < len(prompts):
                orig_cb = active_on_chunk

                def _remap_chunk(batch: list[dict[str, Any]]) -> None:
                    remapped: list[dict[str, Any]] = []
                    for c in batch:
                        flat_i = int(c["index"])
                        active_pos, sample_off = divmod(flat_i, n)
                        orig_i = active_indices[active_pos]
                        remapped.append({**c, "index": orig_i * n + sample_off})
                    orig_cb(remapped)

                active_on_chunk = _remap_chunk
            out = e.sample_many(
                active_items,
                weights=weights,
                abort=abort,
                on_chunk=active_on_chunk,
            )
            for i, samples in zip(active_indices, out):
                groups[i] = samples
        results = []
        inkling = e.template_revision == "inkling2@1"
        turn_ids: list[int] = []
        eos_ids: list[int] = []
        if inkling:
            with self.renderer._lock:
                turn_ids = end_of_turn_ids(e.tokenizer, e.template_revision)
                eos_ids = sorted(set(stop_ids).intersection(e.stop_ids()))
        for p, (prompt, reset, _media), samples in zip(wire, prompts, groups):
            tools = (p.get("continue") or p).get("tools")
            with self.renderer._lock:
                decoded = [
                    decode_inkling_sample(
                        e.tokenizer, s["tokens"], turn_ids, eos_ids if s["finish_reason"] == "stop" else []
                    )
                    if inkling else (decode_raw(e.tokenizer, s["tokens"]), False)
                    for s in samples
                ]
            messages = (p.get("continue") or p).get("messages") or []
            if inkling and "tokens" in p:
                with self.renderer._lock:
                    context = decode_raw(e.tokenizer, prompt)
                messages = inkling_prompt_assistants(context)
            parsed = [(parse_sample(raw, e.template_revision, tools, messages), native) for raw, native in decoded]
            result: dict[str, Any] = {
                "prompt_tokens": encode(prompt, "int32"),
                "reset": reset,
                "samples": [
                    {
                        "tokens": encode(s["tokens"], "int32"),
                        "logprobs": encode(s["logprobs"], "float32"),
                        "text": s["text"],
                        "finish_reason": s["finish_reason"],
                        "message": message,
                        "parsed": ok,
                        **({"native_turn_end": native} if request.get("include_native_stops") else {}),
                        **({"top_logprobs": s["top_logprobs"]} if top_logprobs > 0 and "top_logprobs" in s else {}),
                    }
                    for s, ((message, ok), native) in zip(samples, parsed)
                ],
            }
            if prompt_logprobs and samples and "prompt_logprobs" in samples[0]:
                result["prompt_logprobs"] = encode(samples[0]["prompt_logprobs"], "float32")
            results.append((result, n * len(prompt), sum(len(s["tokens"]) for s in samples)))
        return results

    def sample_batch(
        self,
        snapshot_seq: int,
        requests: list[dict[str, Any]],
        *,
        weights: str | None = None,
        abort: Callable[[], bool] | None = None,
        pre_prompts: list[tuple[list[int], bool, tuple[MediaItem, ...]]] | None = None,
        on_chunk: StreamCallback = None,
        allow_chat_growth: bool = True,
    ) -> list[Outcome]:
        """One ``generate`` for sample-lane ops of snapshot ``snapshot_seq`` (or hot-swapped
        ``weights`` on a ``mode="sample"`` trainer) that share a generation config (streaming ops
        still run alone): their prompts are concatenated, sampled in one GPU batch with per-item
        seeds on vLLM (serialized for seeded items only inside the CPU/HF ``HFSampler`` fallback
        where global RNG state is shared), and split back per op. Never touches the training RNG:
        unseeded ops draw a lane-private seed."""
        import secrets

        if not requests:
            return []
        first = requests[0]
        key = _generation_key(first)
        if any(_generation_key(r) != key for r in requests[1:]):
            raise RecipeDataError("A sample batch mixes generation configs.")
        if len(requests) > 1 and any(bool(r.get("stream", False)) for r in requests):
            raise RecipeDataError("A streaming sample op must run alone, not in a multi-op batch.")
        resolved_weights = f"snapshot:{int(snapshot_seq)}" if weights is None else weights

        def _to_outcome(mine: list[tuple[dict[str, Any], int, int]]) -> Outcome:
            prompt_tokens = sum(p for _, p, _ in mine)
            sampled_tokens = sum(s for _, _, s in mine)
            return Outcome(
                {"results": [x for x, _, _ in mine]},
                prompt_tokens + sampled_tokens,
                prompt_tokens=prompt_tokens,
                sampled_tokens=sampled_tokens,
            )

        # Splitting a seeded batch for HF must not turn a single operation
        # into the owner of the cache while its siblings are still waiting.
        allow_chat_growth = allow_chat_growth and len(requests) == 1
        any_seeded = any(r.get("seed") is not None for r in requests)
        uses_shared_rng = getattr(self.engine, "_uses_shared_rng", lambda: False)()
        if len(requests) > 1 and any_seeded and uses_shared_rng:
            # HF fallback shares one global torch RNG: run seeded ops individually so each is
            # bitwise-reproducible, while still coalescing any unseeded ops in one batch.
            slices: list[list[tuple[list[int], bool, tuple[MediaItem, ...]]] | None] = []
            offset = 0
            for r in requests:
                count = len(r["prompts"])
                slices.append(pre_prompts[offset : offset + count] if pre_prompts is not None else None)
                offset += count
            outcomes_by_idx: list[Outcome | None] = [None] * len(requests)
            unseeded_idxs: list[int] = []
            for idx, r in enumerate(requests):
                if r.get("seed") is not None:
                    res = self._sample(
                        r,
                        abort=abort,
                        weights=resolved_weights,
                        seed=int(r["seed"]),
                        allow_chat_growth=allow_chat_growth,
                        pre_prompts=slices[idx],
                        on_chunk=None,
                    )
                    outcomes_by_idx[idx] = _to_outcome(res)
                else:
                    unseeded_idxs.append(idx)
            if unseeded_idxs:
                unseeded_reqs = [requests[i] for i in unseeded_idxs]
                unseeded_pre = (
                    [p for i in unseeded_idxs for p in (slices[i] or [])] if pre_prompts is not None else None
                )
                merged_unseeded = {**unseeded_reqs[0], "prompts": [p for r in unseeded_reqs for p in r["prompts"]]}
                res = self._sample(
                    merged_unseeded,
                    abort=abort,
                    weights=resolved_weights,
                    seed=secrets.randbelow(2**31),
                    allow_chat_growth=allow_chat_growth,
                    pre_prompts=unseeded_pre,
                    on_chunk=None,
                )
                at = 0
                for idx in unseeded_idxs:
                    count = len(requests[idx]["prompts"])
                    outcomes_by_idx[idx] = _to_outcome(res[at : at + count])
                    at += count
            return [o for o in outcomes_by_idx if o is not None]

        batch_seed = secrets.randbelow(2**31)
        per_prompt_seeds: list[int | None] = []
        for r in requests:
            r_seed = int(r["seed"]) if r.get("seed") is not None else batch_seed
            per_prompt_seeds.extend([r_seed] * len(r["prompts"]))
        merged = {**first, "prompts": [p for r in requests for p in r["prompts"]]}
        results = self._sample(
            merged,
            abort=abort,
            weights=resolved_weights,
            seed=None,
            seeds=per_prompt_seeds,
            allow_chat_growth=allow_chat_growth,
            pre_prompts=pre_prompts,
            on_chunk=on_chunk if len(requests) == 1 else None,
        )
        outcomes, at = [], 0
        for r in requests:
            mine = results[at : at + len(r["prompts"])]
            at += len(r["prompts"])
            outcomes.append(_to_outcome(mine))
        return outcomes

    def run(
        self,
        op_type: str,
        request: dict[str, Any],
        *,
        abort: Callable[[], bool] | None = None,
        seq: int | None = None,
        prepared: Any = None,
        media_resolver: MediaResolver | None = None,
        on_chunk: StreamCallback = None,
    ) -> Outcome:
        """Runs one op (``seq``: its place, which a snapshot is named by). A RecipeDataError (a
        bad datum) and OpAborted leave the state unchanged."""
        e = self.engine
        if op_type == "snapshot":
            if seq is None:
                raise RecipeDataError("A snapshot op needs its seq.")
            e.take_snapshot(seq)
            return Outcome({"snapshot": {"seq": int(seq), "step": e.step}}, 0)
        if op_type == "forward_backward":
            datums, truncated = (
                self.datums(request["data"], media_resolver=media_resolver)
                if prepared is None
                else prepared
            )
            m = e.forward_backward(datums, from_wire(request["loss"]), abort=abort, temperature=float(request.get("temperature", 1.0)))
            metrics = {k: m[k] for k in (*METRICS, *RL_METRICS, *EXTRA_LOSS_METRICS) if k in m}
            if truncated:
                metrics["truncated"] = truncated
            return Outcome(
                {"loss": m["loss"], "loss_sum": m["loss_sum"], "weight_sum": m["weight_sum"], "metrics": metrics},
                int(m["tokens"]),
            )
        if op_type == "forward":
            datums, _ = (
                self.datums(request["data"], media_resolver=media_resolver)
                if prepared is None
                else prepared
            )
            logprobs, m = e.forward(
                datums, weights=request.get("weights", "current"), abort=abort, temperature=float(request.get("temperature", 1.0))
            )
            return Outcome(
                {
                    "logprobs": [encode(lp, "float32") for lp in logprobs],
                    "loss": None if m is None else m["loss"],
                    "loss_sum": None if m is None else m["loss_sum"],
                    "weight_sum": None if m is None else m["weight_sum"],
                    "metrics": None if m is None else {k: m[k] for k in METRICS},
                },
                sum(len(d.tokens) for d in datums),
            )
        if op_type == "optim_step":
            lr = float(request["lr"])
            norm = e.optim_step(
                AdamW(
                    lr=lr,
                    beta1=float(request.get("beta1", 0.9)),
                    beta2=float(request.get("beta2", 0.95)),
                    eps=float(request.get("eps", 1e-8)),
                    weight_decay=float(request.get("weight_decay", 0.0)),
                    grad_clip_norm=float(request.get("grad_clip_norm", 1.0)),
                )
            )
            return Outcome({"step": e.step, "grad_norm": norm, "skipped": norm is None, "lr": lr}, 0)
        if op_type == "sample":
            return self.sample(
                request,
                abort=abort,
                pre_prompts=prepared,
                media_resolver=media_resolver,
                on_chunk=on_chunk,
            )
        if op_type == "render":
            return (
                self.renderer.render_op(request, media_resolver=media_resolver)
                if prepared is None
                else prepared
            )
        raise RecipeDataError(f"Op type {op_type!r} is not run by Session.run.")

    def save(self, directory: Path) -> None:
        self.engine.save_state(directory, last_applied_seq=self.applied_seq)

    def inferred_recipe_kind(self) -> str:
        """Infer the export ``recipe_kind`` from the losses trained on this session."""
        used = getattr(self.engine, "loss_types", set())
        if used & {"importance_sampling", "ppo", "fipo", "fipo_kl", "cispo", "dro", "stable_reinforce"}:
            return "rl"
        if used & {"simpo", "orpo", "kto"}:
            return "dpo"
        if used & {"cross_entropy", "kl_anchor"}:
            return "sft"
        return "trainer"

    def bundle_manifest(self, kind: str) -> dict[str, Any]:
        return {
            **self.engine.manifest(),
            "kind": kind,
            "format": "peft_lora",
            "recipe_kind": self.inferred_recipe_kind(),
            "step": self.engine.step,
        }


# -- the worker's driver -------------------------------------------------------------------


class _Fetcher:
    """Takes op ``seq`` from grad-server in the background, so the next op's request (megabytes
    for an RL batch) downloads and decodes while the current one runs."""

    def __init__(self, take: Callable[[int, float], dict[str, Any]], stop: threading.Event) -> None:
        self.take = take
        self.stop = stop
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grad-op-fetch")
        self.pending: tuple[int, Future[dict[str, Any]]] | None = None

    def get(self, after_seq: int, wait_s: float) -> dict[str, Any]:
        """Op ``after_seq + 1``, waiting up to ``wait_s``; nothing as soon as the worker is told
        to stop (an op the long-poll takes meanwhile is requeued when the trainer parks)."""
        if self.pending is None or self.pending[0] != after_seq:
            self.prefetch(after_seq, wait_s)
        assert self.pending is not None
        future = self.pending[1]
        while not self.stop.is_set():
            try:
                answer = future.result(timeout=0.25)
            except FutureTimeout:
                continue
            self.pending = None
            return answer
        self.pending = None
        return {}

    def prefetch(self, after_seq: int, wait_s: float) -> None:
        self.pending = (after_seq, self.pool.submit(self.take, after_seq, wait_s))

    def close(self) -> None:
        self.pending = None
        self.pool.shutdown(wait=False, cancel_futures=True)


class _AdapterCache:
    """Bounded LRU cache of extracted PEFT adapter directories for hot-swap sampling."""

    def __init__(
        self,
        root_dir: Path,
        *,
        max_entries: int = 8,
        on_evict: Callable[[str], None] | None = None,
    ) -> None:
        self._root = Path(root_dir)
        self._max_entries = max(1, int(max_entries))
        self._on_evict = on_evict
        self._entries: collections.OrderedDict[str, Path] = collections.OrderedDict()
        self._lock = threading.Lock()
        self._seq = 0

    def _ensure_root(self) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        os.chmod(self._root, 0o700)
        return self._root

    def get_or_load(
        self,
        key: str,
        url: str,
        download: Callable[[str, Path], None],
    ) -> Path:
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None and existing.is_dir():
                self._entries.move_to_end(key)
                return existing
            self._entries.pop(key, None)
            self._seq += 1
            slot = self._seq
            root = self._ensure_root()

        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        bundle_path = root / f"dl-{slot}-{digest}.grad.tar.gz"
        extract_dir = root / f"adapter-{slot}-{digest}"
        try:
            download(url, bundle_path)
            extract_bundle(bundle_path, extract_dir, max_uncompressed_bytes=MAX_UPLOAD_BYTES)
            if not (extract_dir / "adapter_config.json").is_file():
                raise RecipeDataError(f"Hot-swap adapter '{key}' is missing adapter_config.json.")
            # Hot-swap sampling only reads the PEFT adapter; drop trainer_state/ (optimizer.pt) to save disk.
            shutil.rmtree(extract_dir / STATE_DIR, ignore_errors=True)
            os.chmod(extract_dir, 0o700)
        except BaseException:
            shutil.rmtree(extract_dir, ignore_errors=True)
            raise
        finally:
            bundle_path.unlink(missing_ok=True)

        evicted: list[tuple[str, Path]] = []
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None and old != extract_dir:
                evicted.append((key, old))
            self._entries[key] = extract_dir
            while len(self._entries) > self._max_entries:
                evicted.append(self._entries.popitem(last=False))
        for ev_key, ev_path in evicted:
            if self._on_evict is not None and ev_key != key:
                try:
                    self._on_evict(ev_key)
                except Exception:
                    pass
            shutil.rmtree(ev_path, ignore_errors=True)
        return extract_dir

    def close(self) -> None:
        with self._lock:
            items = list(self._entries.items())
            self._entries.clear()
        for key, _ in items:
            if self._on_evict is not None:
                try:
                    self._on_evict(key)
                except Exception:
                    pass
        shutil.rmtree(self._root, ignore_errors=True)


class _ChunkSender:
    """Non-blocking best-effort poster for streaming sample token chunks."""

    def __init__(
        self,
        pool: ThreadPoolExecutor,
        post_fn: Callable[[str, int, list[dict[str, Any]]], None],
        op_id: str,
    ) -> None:
        self._pool = pool
        self._post_fn = post_fn
        self._op_id = op_id
        self._next_seq = 1
        self._lock = threading.Lock()
        self._futures: list[Future[None]] = []

    def send(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return
        with self._lock:
            start_seq = self._next_seq
            self._next_seq += len(chunks)
            payload = list(chunks)

        def _deliver() -> None:
            try:
                self._post_fn(self._op_id, start_seq, payload)
            except Exception as exc:
                logs.log("warn", f"failed to post stream chunks for op {self._op_id}: {exc}")

        self._futures.append(self._pool.submit(_deliver))

    def flush(self, timeout_s: float = 2.0) -> None:
        deadline = time.monotonic() + timeout_s
        for fut in self._futures:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                fut.result(timeout=remaining)
            except Exception:
                pass
        self._futures.clear()


def _fetch_url_bytes(client: Any, url: str, max_bytes: int) -> bytes:
    """Download up to ``max_bytes`` from a presigned media URL into memory without following redirects."""
    from .worker import ServerError, ServerUnreachable

    for attempt in range(3):
        try:
            with client._open("GET", url) as resp:
                data = resp.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise RecipeDataError(f"Downloaded media exceeds maximum size of {max_bytes} bytes.")
            return bytes(data)
        except (ServerError, ServerUnreachable) as exc:
            retryable = isinstance(exc, ServerUnreachable) or exc.transient
            if not retryable or attempt == 2:
                raise RecipeDataError(f"Failed to download media: {exc}") from exc
            time.sleep(0.25 * (attempt + 1))
    raise AssertionError("unreachable")  # pragma: no cover



class SamplingLane(Protocol):
    def sync_snapshots(self, active: list[int]) -> None: ...
    def claim_samples(self) -> list[dict[str, Any]]: ...
    def run_samples(
        self, sample_ops: list[dict[str, Any]], post: Callable[[str, dict[str, Any]], None],
    ) -> list[str]: ...


class InteractiveSession(Protocol):
    """The driver owns ordering and storage. A session owns all model operations."""

    applied_seq: int

    @property
    def step(self) -> int: ...
    @property
    def sampling(self) -> SamplingLane | None: ...
    def ready(self) -> dict[str, Any]: ...
    def prepare(self, op: dict[str, Any]) -> Callable[[], Outcome]: ...
    def save(self, directory: Path) -> None: ...
    def export(self, directory: Path) -> None: ...
    def bundle_manifest(self, kind: str) -> dict[str, Any]: ...


class _LanguageSession(Session):
    """Language-specific prefetch, media, adapter swaps and streaming."""

    def __init__(
        self, engine: LoraEngine, applied_seq: int, job_dir: Path, worker: Any, state: Any, resources: ExitStack,
        device: Any, sample_only: bool,
    ) -> None:
        from .backends import torch_common as tc

        super().__init__(engine, applied_seq=applied_seq)
        self.worker = worker
        self.job_dir = job_dir
        self.state = state
        self.device = device
        self.sample_only = sample_only
        self.media_cache = MediaCache()
        self.adapter_cache = _AdapterCache(job_dir / "hotswap-adapters", max_entries=8, on_evict=engine.evict_external_adapter)
        resources.callback(self.adapter_cache.close)
        self.chunks = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grad-op-chunks")
        resources.callback(self.chunks.shutdown, wait=False)
        # Tokenizers are mutable. Never share the generation tokenizer with the prefetch thread.
        prefetch_tok = tc.load_tokenizer(engine.resolved)
        self.prefetch_renderer = TokenizerRenderer(
            prefetch_tok,
            engine.template_revision,
            engine.max_len,
            processor=load_processor(engine.resolved, tokenizer=prefetch_tok),
        )

    @property
    def step(self) -> int:
        return self.engine.step

    @property
    def sampling(self) -> _LanguageSession:
        return self

    def ready(self) -> dict[str, Any]:
        return {
            "tokenizer_repo": self.engine.resolved.repo,
            "tokenizer_revision": self.engine.resolved.revision,
            "template_revision": self.engine.template_revision,
            "stop_token_ids": self.engine.stop_ids()[:64],
            "max_seq_len": self.engine.max_len,
        }

    def export(self, directory: Path) -> None:
        self.engine.export_peft(directory)

    def sync_snapshots(self, active: list[int]) -> None:
        if self.sample_only:
            for seq in active:
                if seq not in self.engine.snapshots:
                    self.engine.take_snapshot(seq)
        self.engine.drop_snapshots(active)

    def prepare(self, op: dict[str, Any]) -> Callable[[], Outcome]:
        request = dict(op.get("request") or {})
        op_type, seq, op_id = str(op["type"]), int(op["seq"]), op.get("id")
        resolver = self.resolver_for(op)
        prepared = (
            self.prefetch_renderer.prepare(op_type, request, media_resolver=resolver)
            if resolver is not None
            else self.prefetch_renderer.prepare(op_type, request)
        )
        adapter = {k: op[k] for k in ("adapter_key", "adapter_url") if k in op}

        def execute() -> Outcome:
            sender = None
            if op_type == "sample":
                self.prepare_hotswap(adapter)
                if request.get("stream") and op_id:
                    sender = self.chunk_sender(str(op_id))
            try:
                return self.run(
                    op_type, request, abort=self.state.stop.is_set, seq=seq, prepared=prepared,
                    media_resolver=resolver, on_chunk=sender.send if sender else None,
                )
            finally:
                if sender:
                    sender.flush()

        return execute

    def chunk_sender(self, op_id: str) -> _ChunkSender:
        return _ChunkSender(self.chunks, self._post_chunks, op_id)

    def resolver_for(self, op: Mapping[str, Any]) -> MediaResolver | None:
        raw_urls = op.get("media_urls")
        if not isinstance(raw_urls, Mapping) or not raw_urls:
            return None
        return make_media_resolver(
            raw_urls,
            lambda url, max_b: _fetch_url_bytes(self.worker.client, url, max_b),
            cache=self.media_cache,
        )

    def _post_chunks(self, op_id: str, start_seq: int, chunks: list[dict[str, Any]]) -> None:
        if self.state.stop.is_set():
            return
        self.worker._post(self.state, f"ops/{op_id}/chunks", {"start_seq": start_seq, "chunks": chunks}, attempts=1)

    def prepare_hotswap(self, op: Mapping[str, Any]) -> None:
        adapter_key = op.get("adapter_key")
        if not adapter_key:
            return
        adapter_url = op.get("adapter_url")
        if not adapter_url:
            raise CheckpointExpired(
                f"Hot-swap adapter '{adapter_key}' is no longer available (expired or deleted)."
            )
        ext_dir = self.adapter_cache.get_or_load(str(adapter_key), str(adapter_url), self.worker.client.download)
        self.engine.register_external_adapter(str(adapter_key), ext_dir)


    def claim_samples(self) -> list[dict[str, Any]]:
        worker, state, engine = self.worker, self.state, self.engine

        def _claim_samples() -> dict[str, Any]:
            if state.stop.is_set():
                return {"ops": []}
            return worker._post(
                state,
                "samples/claim",
                # Server reserves chat/continue ops with a UTF-8 byte bound (~4x real tokens),
                # while engine.sample() chunks strictly by exact tokenized prompt + max_tokens.
                {"max_tokens": int(engine.sample_batch_tokens) * 4, "gather_ms": 50},
                attempts=3,
            )

        claimed = worker._until_answered("samples/claim", _claim_samples)
        return list(claimed.get("ops") or [])

    def run_samples(
        self, sample_ops: list[dict[str, Any]], post: Callable[[str, dict[str, Any]], None],
    ) -> list[str]:
        """Run a batch and return unfinished IDs to requeue after an abort."""
        engine, state, device = self.engine, self.state, self.device
        # Download, render, and validate each op's prompts individually so one bad continue,
        # oversized chat, or out-of-vocab prompt fails only that op without poisoning siblings.
        pending: list[_QueuedSample] = []
        for idx, sop in enumerate(sample_ops):
            op_id = str(sop["id"])
            try:
                req = _download_request(self.worker, self.job_dir, sop, f"sample-{op_id}")
                self.prepare_hotswap(sop)
                resolver = self.resolver_for(sop)
                rendered_prompts = [self.prompt(p, media_resolver=resolver) for p in req["prompts"]]
                minimum = self.validate_sample_prompts(req, rendered_prompts, check_capacity=False)
                snap_seq = int(sop.get("snapshot_seq") or 0)
                weights = f"snapshot:{snap_seq}" if snap_seq > 0 else str(req.get("weights") or "current")
                sampler = getattr(engine, "_sampler", None)
                vllm_limit = (
                    getattr(sampler, "max_model_len", None)
                    if sampler is not None and not getattr(sampler, "strict", False)
                    else None
                )
                asked = int(req["max_tokens"])
                needs_hf_overflow = isinstance(vllm_limit, int) and any(
                    len(tokens) + (min(asked, max(0, engine.max_len - len(tokens))) if ("continue" in p or "messages" in p) else asked)
                    > vllm_limit
                    for p, (tokens, _, _) in zip(req["prompts"], rendered_prompts)
                )
                isolate = bool(req.get("stream", False)) or needs_hf_overflow
                key = (snap_seq, weights, _generation_key(req), idx if isolate else None, minimum == 0)
                pending.append(_QueuedSample(sop, req, rendered_prompts, key, minimum))
            except Exception as exc:
                post(
                    op_id,
                    {"status": "failed", "tokens": 0, "compute_ms": 0, "error": failed_op("sample", exc, device)},
                )
                continue

        while pending:
            _sync(device)
            started = time.monotonic()
            chunk_sender: _ChunkSender | None = None
            batch = pending[:1]
            try:
                sampler = getattr(engine, "_sampler", None)
                strict = getattr(sampler, "strict", False)
                cap = getattr(sampler, "context_cap", engine.max_len) if strict else engine.max_len
                limit = _dispatch_limit(sampler, cap) if strict else cap
                # A switch to solo vLLM releases PyTorch. Finish queued
                # prompt scoring while its weights are still resident.
                scores = []
                if self.sample_only and strict and engine.model is not None:
                    scores = [op for op in pending if op.minimum == 0 and op.request.get("prompt_logprobs")]
                batch = _next_sample_batch(scores or pending, limit, engine.max_len)
                need = batch[0].minimum
                if strict and need and (need > limit or not getattr(sampler, "worker_ready", True)):
                    # Profile once at dispatch. A cold start may shrink the
                    # cache, or growth may make more queued ops runnable.
                    if need > limit:
                        limit = _effective_sample_max_len(engine, need)
                    else:
                        sampler.ensure_ready()
                        limit = _dispatch_limit(sampler, cap)
                    batch = _next_sample_batch(pending, limit, engine.max_len)
                valid_ops = [item.op for item in batch]
                valid_reqs = [item.request for item in batch]
                valid_prompts = [prompt for item in batch for prompt in item.prompts]
                snap_seq, weights = batch[0].key[:2]
                if len(valid_ops) == 1 and bool(valid_reqs[0].get("stream", False)):
                    chunk_sender = self.chunk_sender(str(valid_ops[0]["id"]))
                in_batch = set(batch)
                outcomes = self.sample_batch(
                    snap_seq,
                    valid_reqs,
                    weights=weights,
                    abort=state.stop.is_set,
                    pre_prompts=valid_prompts,
                    # Protect other runnable generations, even with different
                    # settings. Scoring and full continuations need no vLLM cache.
                    allow_chat_growth=not any(op not in in_batch and 0 < op.minimum <= limit for op in pending),
                    on_chunk=chunk_sender.send if chunk_sender is not None else None,
                )
                batch_ms = _elapsed_ms(started, device)
            except OpAborted:
                if chunk_sender is not None:
                    chunk_sender.flush()
                return [str(item.op["id"]) for item in pending]
            except Exception as exc:
                if chunk_sender is not None:
                    chunk_sender.flush()
                batch_ms = _elapsed_ms(started, device)
                err = failed_op("sample", exc, device)
                valid_ops = [item.op for item in batch]
                k = len(valid_ops)
                for i, sop in enumerate(valid_ops):
                    share = batch_ms // k + (1 if i < batch_ms % k else 0)
                    post(
                        str(sop["id"]),
                        {"status": "failed", "tokens": 0, "compute_ms": share, "error": err},
                    )
            else:
                if chunk_sender is not None:
                    chunk_sender.flush()
                k = len(valid_ops)
                for i, (sop, outcome) in enumerate(zip(valid_ops, outcomes)):
                    share = batch_ms // k + (1 if i < batch_ms % k else 0)
                    post(
                        str(sop["id"]),
                        {
                            "status": "done",
                            "result": outcome.result,
                            "tokens": outcome.tokens,
                            "prompt_tokens": outcome.prompt_tokens,
                            "sampled_tokens": outcome.sampled_tokens,
                            "compute_ms": share,
                        },
                    )
            completed = set(batch)
            pending = [item for item in pending if item not in completed]
        return []


def _download_request(worker: Any, job_dir: Path, op: dict[str, Any], label: str) -> dict[str, Any]:
    if op.get("request") is None and op.get("request_url"):
        path = job_dir / f"{label}.json"
        try:
            worker.client.download(str(op["request_url"]), path)
            op["request"] = json.loads(path.read_text())
        finally:
            path.unlink(missing_ok=True)
    return dict(op.get("request") or {})


def _load_session(
    worker: Any, state: Any, job_dir: Path, spec: dict[str, Any], device: Any, base: Any, resume: Any,
    resources: ExitStack,
) -> InteractiveSession:
    task = spec.get("task")
    if task is None:  # Older servers only sent the update strategy.
        task = "embedding" if spec["adapter"]["kind"] == "encoder_full" else "language"
    if task == "embedding":
        from .encoder_session import EncoderSession

        return EncoderSession(spec, job_dir, base, resume)
    if task != "language":
        raise RecipeConfigError(f"Unknown trainer task {task!r}.")

    sample_only = str(spec.get("mode") or "train") == "sample"
    adapter_dir = resume.checkpoint_dir if resume else (base.directory if base else None)
    engine = LoraEngine.load(
        str(spec["model"]),
        dict(spec["adapter"]),
        device=device,
        seed=0,
        adapter_dir=adapter_dir,
        max_seq_len=int(spec["max_seq_len"]),
        work_dir=job_dir,
        sample_only=sample_only,
    )
    resources.callback(engine.close)
    expected = spec.get("applied_seq")
    if resume:
        meta = engine.load_state(resume.checkpoint_dir)
        if not sample_only and expected is not None and int(meta.get("last_applied_seq", -1)) != int(expected):
            raise RecipeConfigError(
                f"The saved state applied ops through seq {meta.get('last_applied_seq')}, but the trainer applied {expected}: "
                "it is not the state to resume."
            )
    return _LanguageSession(engine, int(expected or 0), job_dir, worker, state, resources, device, sample_only)


def serve(worker: Any, job: dict[str, Any], state: Any, job_dir: Path) -> dict[str, Any]:
    """Runs a claimed trainer job until it closes, parks or fails; returns the worker's outcome."""
    from .backends import torch_common as tc
    spec = job["trainer"]
    worker._phase(state, "loading_model")
    resume = worker._load_resume(job, job_dir)
    base = worker._load_base(job, job_dir)
    device = tc.pick_device()
    tc.setup_torch(0)
    with ExitStack() as resources:
        try:
            session = _load_session(worker, state, job_dir, spec, device, base, resume, resources)
        except (RecipeConfigError, RecipeDataError) as exc:
            return worker._complete(state, {"status": "failed", "error": f"The trainer could not load: {exc}"[:4000]})
        return _drive(worker, state, job_dir, spec, device, session)


def _drive(
    worker: Any, state: Any, job_dir: Path, spec: dict[str, Any], device: Any, session: InteractiveSession,
) -> dict[str, Any]:
    from .bundles import bundle_directory

    sample_only = spec.get("mode") == "sample"
    sampling = session.sampling
    ref = worker._ref(state)
    ready = session.ready()
    # A drain during model loading still leaves the previous state intact.
    if state.stop_reason == "reclaimed":
        return worker._hand_back(state)
    worker._post(state, "ready", ready)
    worker._phase(state, "waiting")

    results = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grad-op-result")
    posted: list[Future[Any]] = []
    max_in_flight_results = 64

    def take(after_seq: int, wait_s: float) -> dict[str, Any]:
        def _next() -> dict[str, Any]:
            if state.stop.is_set():
                return {}
            return worker._post(state, "ops/next", {"after_seq": after_seq, "wait_s": wait_s}, attempts=3)

        out = worker._until_answered(f"ops/next after seq {after_seq}", _next)
        if state.stop.is_set():
            return {}
        op = out.get("op")
        if op:
            _download_request(worker, job_dir, op, f"op-{op['seq']}")
            if op["type"] not in ("save_state", "export"):
                try:
                    op["_execute"] = session.prepare(op)
                except Exception as exc:
                    op["_prepare_error"] = exc
        return out

    def _post_result(path: str, label: str, body: dict[str, Any], *, include_step: bool = False) -> None:
        from .worker import ServerError

        try:
            worker._until_answered(f"{label}'s result", lambda: worker._post(state, path, body, attempts=3))
        except ServerError as exc:
            if exc.status != 413 or body.get("status") != "done":
                raise
            fallback: dict[str, Any] = {
                "status": "failed",
                "tokens": body.get("tokens", 0),
                "compute_ms": body.get("compute_ms", 0),
                "error": {
                    "code": "result_too_large",
                    "message": f"The op's result exceeded the server's payload limit ({exc.detail or exc})."[:2000],
                },
            }
            if include_step:
                fallback["step"] = body.get("step", session.step)
            worker._until_answered(f"{label}'s 413 fallback", lambda: worker._post(state, path, fallback, attempts=3))

    def post(seq: int, body: dict[str, Any]) -> None:
        _post_result(f"ops/{seq}/result", f"op {seq}", body, include_step=True)

    def post_sample(op_id: str, body: dict[str, Any]) -> None:
        _post_result(f"samples/{op_id}/result", f"sample {op_id}", body)

    def settle(wait: bool = True) -> None:
        if wait:
            while posted:
                posted.pop(0).result()
            return
        while posted and posted[0].done():
            posted.pop(0).result()
        while len(posted) >= max_in_flight_results:
            posted.pop(0).result()

    def submit_result(fn: Callable[..., None], *args: Any) -> None:
        settle(wait=False)
        posted.append(results.submit(fn, *args))

    def save(
        reason: str,
        name: str | None = None,
        *,
        ttl_s: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """The state as a checkpoint (one per applied seq); returns its id."""
        directory = job_dir / f"state-{session.applied_seq}-{reason}"
        shutil.rmtree(directory, ignore_errors=True)
        session.save(directory)
        bundle = job_dir / f"state-{session.applied_seq}.grad.tar.gz"
        info = bundle_directory(directory, bundle, manifest=session.bundle_manifest("checkpoint"))
        shutil.rmtree(directory, ignore_errors=True)
        try:
            upload_id = worker._upload(state, "checkpoint", bundle, info.sha256, info.size_bytes)
        finally:
            bundle.unlink(missing_ok=True)
        payload: dict[str, Any] = {
            "seq": session.applied_seq,
            "step": session.step,
            "upload_id": upload_id,
            "reason": reason,
        }
        if name:
            payload["name"] = name
        if ttl_s is not None:
            payload["ttl_s"] = int(ttl_s)
        if metadata is not None:
            payload["metadata"] = metadata
        out = worker._post(state, "states", payload)
        return str(out["checkpoint_id"])

    def export(seq: int) -> tuple[str, dict[str, Any]]:
        directory = job_dir / f"export-{seq}"
        shutil.rmtree(directory, ignore_errors=True)
        session.export(directory)
        manifest = {**session.bundle_manifest("final"), "provenance": {"source": "trainer", "trainer_id": state.job_id}}
        bundle = job_dir / f"export-{seq}.grad.tar.gz"
        info = bundle_directory(directory, bundle, manifest=manifest)
        shutil.rmtree(directory, ignore_errors=True)
        try:
            upload_id = worker._upload(state, "artifact", bundle, info.sha256, info.size_bytes)
        finally:
            bundle.unlink(missing_ok=True)
        return upload_id, info.manifest

    fetcher = _Fetcher(take, state.stop)
    idle_since = time.monotonic()
    taken = session.applied_seq
    autosave_every = spec.get("autosave_every")
    try:
        while True:
            settle(wait=False)
            draining = state.stop.is_set()
            idle_left = float(spec["idle_timeout_s"]) - (time.monotonic() - idle_since)
            if draining or idle_left <= 0:
                settle()
                try:
                    checkpoint = None if sample_only else save("park")
                except BundleTooLarge as exc:
                    return worker._complete(state, {"status": "failed", "error": f"Cannot park without a current checkpoint. {exc}"})
                out = worker._post(state, "park", {"checkpoint_id": checkpoint, "draining": draining})
                if out.get("parked"):
                    state.final_status = "parked"
                    return {"job_id": state.job_id, "status": "parked"}
                idle_since = time.monotonic()  # ops arrived while it saved: keep serving
                continue
            answer = fetcher.get(taken, min(20.0, max(idle_left, 0.0)))
            if sampling is not None and "snapshots" in answer:
                sampling.sync_snapshots([int(s) for s in answer["snapshots"]])
            if answer.get("close"):
                settle()
                if not sample_only:
                    try:
                        save("close")
                    except BundleTooLarge as exc:
                        return worker._complete(state, {"status": "failed", "error": f"Cannot close without a final checkpoint. {exc}"})
                return worker._complete(state, {"status": "completed", "tokens_processed": 0})
            op = answer.get("op")
            samples_waiting = int(answer.get("samples") or 0) if sampling is not None else 0
            if not op and not samples_waiting:
                continue

            if op:
                seq, op_type, request = int(op["seq"]), str(op["type"]), dict(op.get("request") or {})
                prepared_err = op.get("_prepare_error")
                taken = seq
                # Prefetch the next op now unless a sample batch will claim right after this op
                # (in which case run_sample_batch prefetches after claim) or this is a snapshot
                # (whose result must land before the server marks it live for queued samples).
                if not samples_waiting and op_type != "snapshot":
                    fetcher.prefetch(taken, 20.0)
                worker._phase(state, "training")
                state.last_step_at = time.monotonic()
                body: dict[str, Any] = {"status": "done", "step": session.step}
                _sync(device)
                started = time.monotonic()
                try:
                    if prepared_err is not None:
                        raise prepared_err
                    if op_type == "save_state":
                        settle()
                        session.applied_seq = seq
                        body["checkpoint_id"] = save(
                            "save_state",
                            request.get("name"),
                            ttl_s=request.get("ttl_s"),
                            metadata=request.get("metadata"),
                        )
                    elif op_type == "export":
                        upload_id, manifest = export(seq)
                        body.update(upload_id=upload_id, manifest=manifest)
                    else:
                        outcome = op["_execute"]()
                        body.update(result=outcome.result, tokens=outcome.tokens, step=session.step)
                        if outcome.prompt_tokens or outcome.sampled_tokens:
                            body["prompt_tokens"] = outcome.prompt_tokens
                            body["sampled_tokens"] = outcome.sampled_tokens
                    body["compute_ms"] = _elapsed_ms(started, device)
                except OpAborted:
                    # Draining: it changed nothing; it runs again from the parked state.
                    fetcher.close()
                    settle()
                    post(seq, {"status": "requeue", "step": session.step, "compute_ms": 0})
                    taken = seq - 1
                    fetcher = _Fetcher(take, state.stop)
                    continue
                except Exception as exc:
                    # Raises when the trainer must fail (worker._run_claimed hands it back).
                    body = {
                        "status": "failed",
                        "step": session.step,
                        "compute_ms": _elapsed_ms(started, device),
                        "error": failed_op(op_type, exc, device),
                    }
                session.applied_seq = seq
                if op_type == "snapshot":
                    settle()
                    post(seq, body)
                else:
                    submit_result(post, seq, body)
                worker._phase(state, "waiting")
                idle_since = time.monotonic()
                if autosave_every and op_type == "optim_step" and body.get("result", {}).get("skipped") is False:
                    if session.step % int(autosave_every) == 0:
                        settle()
                        try:
                            save("autosave")
                        except BundleTooLarge as exc:
                            if not state.checkpoint_warning_sent:
                                logs.log("warn", f"Autosave skipped. {exc}")
                                state.checkpoint_warning_sent = True
                        else:
                            state.checkpoint_warning_sent = False

            if sampling is not None and samples_waiting and not state.stop.is_set():
                samples = sampling.claim_samples()
                if not samples:
                    continue
                fetcher.prefetch(taken, 20.0)
                worker._phase(state, "training")
                state.last_step_at = time.monotonic()
                unfinished = sampling.run_samples(samples, lambda key, result: submit_result(post_sample, key, result))
                if unfinished:
                    fetcher.close()
                    settle()
                    for key in unfinished:
                        post_sample(key, {"status": "requeue", "tokens": 0, "compute_ms": 0})
                    fetcher = _Fetcher(take, state.stop)
                    continue
                worker._phase(state, "waiting")
                idle_since = time.monotonic()
    finally:
        fetcher.close()
        results.shutdown(wait=True)
        del ref
        _sync(device)
