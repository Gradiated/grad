"""Trainer sessions: the op loop over a ``LoraEngine`` (docs/TRAINER_API.md).

``Session`` turns one op (its wire request: base64 tensors, chats) into engine calls and a wire
result, with no HTTP. ``serve`` is the worker's driver: it loads the engine, takes ops from
grad-server in seq order (prefetching the next while one runs, posting results in the
background), saves and parks the state when idle, and closes. An in-process driver (phase 3's
GRPORecipe) calls ``LoraEngine`` and the loss objects directly: the numerics are the engine's,
and this module is only the wire and the op queue.

Wire tensors are ``{"dtype": "int32"|"float32", "b64": ...}`` (little-endian).
"""

from __future__ import annotations

import base64
import json
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import logs
from .engine import AdamW, LoraEngine, OpAborted, SnapshotReleased
from .errors import RecipeConfigError, RecipeDataError
from .losses import Datum, from_wire
from .multimodal import MediaItem, check_op_media_bytes, load_processor, parse_media_list, tokenize_multimodal
from .sampler import SampleItem
from .templates import (
    InvalidContinuation,
    decode_raw,
    parse_assistant,
    render_chat,
    render_continuation_with_media,
)

_DTYPES = {"int32": "<i4", "float32": "<f4"}
PER_TOKEN_FIELDS = ("weights", "coefficients", "sampling_logprobs", "advantages")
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
        None if stop is None else tuple(stop),
    )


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
    if isinstance(exc, InvalidContinuation):
        return {"code": "invalid_continuation", "message": str(exc)[:2000]}
    if isinstance(exc, RecipeDataError):
        return {"code": "invalid_datum", "message": str(exc)[:2000]}
    if op_type == "optim_step" or isinstance(exc, (LeaseLost, ServerError, ServerUnreachable, _HandBack, _Unanswered)):
        raise exc
    oom = is_out_of_memory(exc)
    release_gpu_memory()
    if getattr(device, "type", None) == "cuda":
        import torch

        torch.cuda.synchronize(device)  # raises on a broken context: the trainer fails
    if not oom:
        from .worker import _log_traceback

        _log_traceback(f"trainer {op_type} op failed; the trainer's state is unchanged")
    message = "Out of GPU memory; send a smaller batch." if oom else f"The op failed: {type(exc).__name__}: {exc}"
    return {"code": "op_failed", "message": logs.redact_secrets(message)[:2000]}


def _sync(device: Any) -> None:
    if getattr(device, "type", None) == "cuda":
        import torch

        torch.cuda.synchronize(device)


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
        record_id: str = "datum",
    ) -> tuple[Datum, bool]:
        rendered = render_chat(
            messages,
            record_id=record_id,
            tools=tools,
            train_on=train_on,
            thinking=thinking,
            preserve_thinking=preserve_thinking,
            template_revision=self.template_revision,
        )
        with self._lock:
            tok = tokenize_multimodal(rendered, self.processor, self.tokenizer, max_len=self.max_len)
        weights = tok.trained.astype(np.float32)
        weights[:1] = 0.0
        return Datum(tokens=tok.input_ids, weights=weights, media=tok.media), tok.truncated

    def datums(self, data: list[dict[str, Any]]) -> tuple[list[Datum], int]:
        out, truncated = [], 0
        for i, d in enumerate(data):
            if "messages" in d:
                datum, cut = self.render(
                    d["messages"],
                    tools=d.get("tools"),
                    train_on=d.get("train_on", "last"),
                    thinking=d.get("thinking", "auto"),
                    record_id=f"data[{i}]",
                )
                out.append(datum)
                truncated += int(cut)
                continue
            fields = {k: decode(d[k]) for k in PER_TOKEN_FIELDS if d.get(k) is not None}
            media = parse_media_list(d.get("media"), where=f"data[{i}].media")
            out.append(Datum(tokens=decode(d["tokens"]).astype(np.int64), media=media, **fields))
        check_op_media_bytes((d.media for d in out), where="data")
        return out, truncated

    def prompt(self, p: dict[str, Any]) -> tuple[list[int], bool, tuple[MediaItem, ...]]:
        if "tokens" in p:
            media = parse_media_list(p.get("media"), where="prompt.media")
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
                    processor=self.processor,
                )
        rendered = render_chat(
            p["messages"],
            tools=p.get("tools"),
            thinking=p.get("thinking", "auto"),
            add_generation_prompt=True,
            enable_thinking=p.get("thinking", "auto") != "off",
            template_revision=self.template_revision,
        )
        with self._lock:
            tok = tokenize_multimodal(rendered, self.processor, self.tokenizer)
        return tok.input_ids.tolist(), False, tok.media

    def render_op(self, request: dict[str, Any]) -> Outcome:
        out = []
        media_groups: list[tuple[MediaItem, ...]] = []
        for i, d in enumerate(request["data"]):
            datum, cut = self.render(
                d["messages"],
                tools=d.get("tools"),
                train_on=d.get("train_on", "last"),
                thinking=d.get("thinking", "auto"),
                record_id=f"data[{i}]",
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

    def prepare(self, op_type: str, request: dict[str, Any]) -> Any:
        """Pre-render an op's chats/prompts off the GPU critical path."""
        if op_type in ("forward_backward", "forward"):
            return self.datums(request["data"])
        if op_type == "sample":
            return [self.prompt(p) for p in request["prompts"]]
        if op_type == "render":
            return self.render_op(request)
        return None


class Session:
    """One trainer's engine and the ops it runs. ``applied_seq`` is the last op applied (a
    saved state records it, and a resume checks it)."""

    def __init__(self, engine: LoraEngine, *, applied_seq: int = 0) -> None:
        self.engine = engine
        self.applied_seq = applied_seq
        self.renderer = TokenizerRenderer(
            engine.tokenizer, engine.template_revision, engine.max_len, processor=engine.processor
        )

    def datums(self, data: list[dict[str, Any]]) -> tuple[list[Datum], int]:
        """Wire datums as engine datums (chats rendered); and how many were cut to max_seq_len."""
        return self.renderer.datums(data)

    def prompt(self, p: dict[str, Any]) -> tuple[list[int], bool, tuple[MediaItem, ...]]:
        """A wire prompt's tokens, whether a ``continue`` reset, and its ordered media items."""
        return self.renderer.prompt(p)

    def sample(
        self,
        request: dict[str, Any],
        *,
        abort: Callable[[], bool] | None = None,
        weights: str = "current",
        seed: int | None = None,
        pre_prompts: list[tuple[list[int], bool, tuple[MediaItem, ...]]] | None = None,
    ) -> Outcome:
        """A ``sample`` request's result. A ``continue`` prompt's ``max_tokens`` is clamped to
        the room left in ``max_seq_len`` (none left: ``context_full``, no tokens); other prompts
        must fit. Every sample is parsed with the template (``message``, ``parsed``) from its
        tokens decoded with the special tokens kept. ``weights`` and ``seed`` override the
        request's (the sample lane samples a snapshot with a lane-private seed)."""
        results = self._sample(
            request,
            abort=abort,
            weights=weights,
            seed=request.get("seed") if seed is None else seed,
            pre_prompts=pre_prompts,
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
        self, request: dict[str, Any], prompts: list[tuple[list[int], bool, tuple[MediaItem, ...]]]
    ) -> None:
        """Validate one sample request's rendered prompts and generation parameters before batching,
        so a single bad prompt/op never poisons healthy sibling ops in a sample batch."""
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
        for i, (p, (tokens, _, _)) in enumerate(zip(wire, prompts)):
            if "continue" not in p and len(tokens) + asked > e.max_len:
                raise RecipeDataError(
                    f"prompts[{i}] has {len(tokens)} tokens; with max_tokens {asked} that is over this trainer's {e.max_len}."
                )

    def _sample(
        self,
        request: dict[str, Any],
        *,
        abort: Callable[[], bool] | None,
        weights: str,
        seed: int | None,
        pre_prompts: list[tuple[list[int], bool, tuple[MediaItem, ...]]] | None = None,
    ) -> list[tuple[dict[str, Any], int, int]]:
        """Per prompt: its wire result, prompt tokens (``num_samples × len(prompt)``), and
        sampled (completion) tokens."""
        e = self.engine
        wire = request["prompts"]
        prompts = [self.prompt(p) for p in wire] if pre_prompts is None else pre_prompts
        self.validate_sample_prompts(request, prompts)
        n = int(request.get("num_samples", 1))
        asked = int(request["max_tokens"])
        temperature = float(request.get("temperature", 1.0))
        top_p = float(request.get("top_p", 1.0))
        raw_top_k = request.get("top_k")
        top_k = None if raw_top_k is None else int(raw_top_k)
        top_logprobs = int(request.get("top_logprobs", 0) or 0)
        prompt_logprobs = bool(request.get("prompt_logprobs", False))
        stop_ids, stop_strings = e.resolve_stops(request.get("stop"))
        budgets = [
            min(asked, e.max_len - len(tokens)) if "continue" in p else asked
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
                continue
            item_seed = None if seed is None else (int(seed) + budget_rank[budget]) % (2**31)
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
                )
            )
        if full_plp_indices:
            with e._weights(weights):
                plps = e._prompt_logprobs(
                    [prompts[i][0] for i in full_plp_indices],
                    media=[prompts[i][2] for i in full_plp_indices],
                    abort=abort,
                )
            for i, plp in zip(full_plp_indices, plps):
                plp_list = plp.tolist()
                for s in groups[i]:
                    s["prompt_logprobs"] = plp_list
        if active_items:
            out = e.sample_many(active_items, weights=weights, abort=abort)
            for i, samples in zip(active_indices, out):
                groups[i] = samples
        results = []
        for p, (prompt, reset, _media), samples in zip(wire, prompts, groups):
            tools = (p.get("continue") or p).get("tools")
            with self.renderer._lock:
                raws = [decode_raw(e.tokenizer, s["tokens"]) for s in samples]
            parsed = [parse_assistant(raw, e.template_revision, tools) for raw in raws]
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
                        **({"top_logprobs": s["top_logprobs"]} if top_logprobs > 0 and "top_logprobs" in s else {}),
                    }
                    for s, (message, ok) in zip(samples, parsed)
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
        abort: Callable[[], bool] | None = None,
        pre_prompts: list[tuple[list[int], bool, tuple[MediaItem, ...]]] | None = None,
    ) -> list[Outcome]:
        """One ``generate`` for sample-lane ops of snapshot ``snapshot_seq`` that share a
        generation config (grad-server groups them; a seeded op comes alone): their prompts
        are concatenated, sampled with the snapshot's weights, and split back per op. It never
        touches the training RNG: an unseeded batch draws a seed of its own. HTTP-free, so an
        in-process driver calls it too."""
        import secrets

        if not requests:
            return []
        first = requests[0]
        key = _generation_key(first)
        if any(_generation_key(r) != key for r in requests[1:]):
            raise RecipeDataError("A sample batch mixes generation configs.")
        if len(requests) > 1 and any(r.get("seed") is not None for r in requests):
            raise RecipeDataError("A seeded sample op must run alone, not in a multi-op batch.")
        seed = first["seed"] if len(requests) == 1 and first.get("seed") is not None else secrets.randbelow(2**31)
        merged = {**first, "prompts": [p for r in requests for p in r["prompts"]]}
        results = self._sample(merged, abort=abort, weights=f"snapshot:{int(snapshot_seq)}", seed=seed, pre_prompts=pre_prompts)
        outcomes, at = [], 0
        for r in requests:
            mine = results[at : at + len(r["prompts"])]
            at += len(r["prompts"])
            prompt_tokens = sum(p for _, p, _ in mine)
            sampled_tokens = sum(s for _, _, s in mine)
            outcomes.append(
                Outcome(
                    {"results": [x for x, _, _ in mine]},
                    prompt_tokens + sampled_tokens,
                    prompt_tokens=prompt_tokens,
                    sampled_tokens=sampled_tokens,
                )
            )
        return outcomes

    def run(
        self,
        op_type: str,
        request: dict[str, Any],
        *,
        abort: Callable[[], bool] | None = None,
        seq: int | None = None,
        prepared: Any = None,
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
            datums, truncated = self.datums(request["data"]) if prepared is None else prepared
            m = e.forward_backward(datums, from_wire(request["loss"]), abort=abort, temperature=float(request.get("temperature", 1.0)))
            metrics = {k: m[k] for k in (*METRICS, *RL_METRICS) if k in m}
            if truncated:
                metrics["truncated"] = truncated
            return Outcome(
                {"loss": m["loss"], "loss_sum": m["loss_sum"], "weight_sum": m["weight_sum"], "metrics": metrics},
                int(m["tokens"]),
            )
        if op_type == "forward":
            datums, _ = self.datums(request["data"]) if prepared is None else prepared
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
            return self.sample(request, abort=abort, pre_prompts=prepared)
        if op_type == "render":
            return self.renderer.render_op(request) if prepared is None else prepared
        raise RecipeDataError(f"Op type {op_type!r} is not run by Session.run.")

    def save(self, directory: Path) -> None:
        self.engine.save_state(directory, last_applied_seq=self.applied_seq)

    def bundle_manifest(self, kind: str) -> dict[str, Any]:
        return {
            **self.engine.manifest(),
            "kind": kind,
            "format": "peft_lora",
            "recipe_kind": "sft",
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


def serve(worker: Any, job: dict[str, Any], state: Any, job_dir: Path) -> dict[str, Any]:
    """Runs a claimed trainer job until it closes, parks or fails; returns the worker's outcome."""
    import torch

    from .backends import torch_common as tc
    from .bundles import bundle_directory
    spec = job["trainer"]
    sample_only = str(spec.get("mode") or "train") == "sample"
    worker._phase(state, "loading_model")
    resume = worker._load_resume(job, job_dir)
    base = worker._load_base(job, job_dir)
    adapter_dir = resume.checkpoint_dir if resume else (base.directory if base else None)
    device = tc.pick_device()
    tc.setup_torch(0)
    engine: LoraEngine | None = None
    try:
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
        expected = spec.get("applied_seq")
        session = Session(engine, applied_seq=int(expected or 0))
        if resume:
            meta = engine.load_state(resume.checkpoint_dir)
            if not sample_only and expected is not None and int(meta.get("last_applied_seq", -1)) != int(expected):
                raise RecipeConfigError(
                    f"The saved state applied ops through seq {meta.get('last_applied_seq')}, but the trainer applied {expected}: "
                    "it is not the state to resume."
                )
    except (RecipeConfigError, RecipeDataError) as exc:
        if engine is not None:
            engine.close()
        return worker._complete(state, {"status": "failed", "error": f"The trainer could not load: {exc}"[:4000]})
    ref = worker._ref(state)
    worker._post(
        state,
        "ready",
        {
            "tokenizer_repo": engine.resolved.repo,
            "tokenizer_revision": engine.resolved.revision,
            "template_revision": engine.template_revision,
            "stop_token_ids": engine.stop_ids()[:64],
            "max_seq_len": engine.max_len,
        },
    )
    worker._phase(state, "waiting")

    results = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grad-op-result")
    posted: list[Future[Any]] = []
    # Dedicated tokenizer + processor for the prefetch thread so it never shares mutable Rust
    # tokenizer state with LoraEngine.sample on the main thread.
    prefetch_tok = tc.load_tokenizer(engine.resolved)
    prefetch_renderer = TokenizerRenderer(
        prefetch_tok,
        engine.template_revision,
        engine.max_len,
        processor=load_processor(engine.resolved, tokenizer=prefetch_tok),
    )
    max_in_flight_results = 64

    def _download_request(op: dict[str, Any], label: str) -> dict[str, Any]:
        if op.get("request") is None and op.get("request_url"):
            path = job_dir / f"{label}.json"
            try:
                worker.client.download(str(op["request_url"]), path)
                op["request"] = json.loads(path.read_text())
            finally:
                path.unlink(missing_ok=True)
        return dict(op.get("request") or {})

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
            req = _download_request(op, f"op-{op['seq']}")
            # Render chats and prompts on this prefetch thread, off the GPU critical path.
            try:
                op["_prepared"] = (prefetch_renderer.prepare(str(op["type"]), req), None)
            except Exception as exc:
                op["_prepared"] = (None, exc)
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
                fallback["step"] = body.get("step", engine.step)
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
        upload_id = worker._upload(state, "checkpoint", bundle, info.sha256, info.size_bytes)
        bundle.unlink(missing_ok=True)
        payload: dict[str, Any] = {
            "seq": session.applied_seq,
            "step": engine.step,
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
        engine.export_peft(directory)
        manifest = {**session.bundle_manifest("final"), "provenance": {"source": "trainer", "trainer_id": state.job_id}}
        bundle = job_dir / f"export-{seq}.grad.tar.gz"
        info = bundle_directory(directory, bundle, manifest=manifest)
        shutil.rmtree(directory, ignore_errors=True)
        upload_id = worker._upload(state, "artifact", bundle, info.sha256, info.size_bytes)
        bundle.unlink(missing_ok=True)
        return upload_id, manifest

    def run_sample_batch() -> bool:
        """Claim and run one sample-lane batch; returns True if draining aborted it."""
        nonlocal fetcher, idle_since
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
        sample_ops = list(claimed.get("ops") or [])
        if not sample_ops:
            return False
        # Prefetch the next train op (and fresh sample count) while this batch runs on GPU.
        fetcher.prefetch(taken, 20.0)
        worker._phase(state, "training")
        state.last_step_at = time.monotonic()

        # Download, render, and validate each op's prompts individually so one bad continue,
        # oversized chat, or out-of-vocab prompt fails only that op without poisoning siblings.
        grouped: dict[
            Any,
            tuple[int, list[dict[str, Any]], list[dict[str, Any]], list[tuple[list[int], bool, tuple[MediaItem, ...]]]],
        ] = {}
        for idx, sop in enumerate(sample_ops):
            op_id = str(sop["id"])
            try:
                req = _download_request(sop, f"sample-{op_id}")
                rendered_prompts = [session.prompt(p) for p in req["prompts"]]
                session.validate_sample_prompts(req, rendered_prompts)
                snap_seq = int(sop["snapshot_seq"])
                gkey: Any = (snap_seq, _generation_key(req), idx if req.get("seed") is not None else None)
            except Exception as exc:
                submit_result(
                    post_sample,
                    op_id,
                    {"status": "failed", "tokens": 0, "compute_ms": 0, "error": failed_op("sample", exc, device)},
                )
                continue
            if gkey not in grouped:
                grouped[gkey] = (snap_seq, [], [], [])
            _, g_ops, g_reqs, g_prompts = grouped[gkey]
            g_ops.append(sop)
            g_reqs.append(req)
            g_prompts.extend(rendered_prompts)

        groups_list = list(grouped.values())
        for g_pos, (snap_seq, valid_ops, valid_reqs, valid_prompts) in enumerate(groups_list):
            _sync(device)
            started = time.monotonic()
            try:
                outcomes = session.sample_batch(snap_seq, valid_reqs, abort=state.stop.is_set, pre_prompts=valid_prompts)
                batch_ms = _elapsed_ms(started, device)
            except OpAborted:
                fetcher.close()
                settle()
                for _, rem_ops, _, _ in groups_list[g_pos:]:
                    for sop in rem_ops:
                        post_sample(str(sop["id"]), {"status": "requeue", "tokens": 0, "compute_ms": 0})
                fetcher = _Fetcher(take, state.stop)
                return True
            except Exception as exc:
                batch_ms = _elapsed_ms(started, device)
                err = failed_op("sample", exc, device)
                k = len(valid_ops)
                for i, sop in enumerate(valid_ops):
                    share = batch_ms // k + (1 if i < batch_ms % k else 0)
                    submit_result(
                        post_sample,
                        str(sop["id"]),
                        {"status": "failed", "tokens": 0, "compute_ms": share, "error": err},
                    )
            else:
                k = len(valid_ops)
                for i, (sop, outcome) in enumerate(zip(valid_ops, outcomes)):
                    share = batch_ms // k + (1 if i < batch_ms % k else 0)
                    submit_result(
                        post_sample,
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
        worker._phase(state, "waiting")
        idle_since = time.monotonic()
        return False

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
                checkpoint = None if sample_only else save("park")
                out = worker._post(state, "park", {"checkpoint_id": checkpoint, "draining": draining})
                if out.get("parked"):
                    state.final_status = "parked"
                    return {"job_id": state.job_id, "status": "parked"}
                idle_since = time.monotonic()  # ops arrived while it saved: keep serving
                continue
            answer = fetcher.get(taken, min(20.0, max(idle_left, 0.0)))
            if "snapshots" in answer:
                active_snaps = [int(s) for s in answer["snapshots"]]
                if sample_only:
                    for snap_seq in active_snaps:
                        if snap_seq not in engine.snapshots:
                            engine.take_snapshot(snap_seq)
                engine.drop_snapshots(active_snaps)
            if answer.get("close"):
                settle()
                if not sample_only:
                    save("close")
                return worker._complete(state, {"status": "completed", "tokens_processed": 0})
            op = answer.get("op")
            samples_waiting = int(answer.get("samples") or 0)
            if not op and not samples_waiting:
                continue

            if op:
                seq, op_type, request = int(op["seq"]), str(op["type"]), dict(op.get("request") or {})
                prepared_val, prepared_err = op.get("_prepared", (None, None))
                taken = seq
                # Prefetch the next op now unless a sample batch will claim right after this op
                # (in which case run_sample_batch prefetches after claim) or this is a snapshot
                # (whose result must land before the server marks it live for queued samples).
                if not samples_waiting and op_type != "snapshot":
                    fetcher.prefetch(taken, 20.0)
                worker._phase(state, "training")
                state.last_step_at = time.monotonic()
                body: dict[str, Any] = {"status": "done", "step": engine.step}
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
                        outcome = session.run(op_type, request, abort=state.stop.is_set, seq=seq, prepared=prepared_val)
                        body.update(result=outcome.result, tokens=outcome.tokens, step=engine.step)
                        if outcome.prompt_tokens or outcome.sampled_tokens:
                            body["prompt_tokens"] = outcome.prompt_tokens
                            body["sampled_tokens"] = outcome.sampled_tokens
                    body["compute_ms"] = _elapsed_ms(started, device)
                except OpAborted:
                    # Draining: it changed nothing; it runs again from the parked state.
                    fetcher.close()
                    settle()
                    post(seq, {"status": "requeue", "step": engine.step, "compute_ms": 0})
                    taken = seq - 1
                    fetcher = _Fetcher(take, state.stop)
                    continue
                except Exception as exc:
                    # Raises when the trainer must fail (worker._run_claimed hands it back).
                    body = {
                        "status": "failed",
                        "step": engine.step,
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
                    if engine.step % int(autosave_every) == 0:
                        settle()
                        save("autosave")

            if samples_waiting and not state.stop.is_set():
                if run_sample_batch():
                    continue
    finally:
        fetcher.close()
        results.shutdown(wait=True)
        engine.close()
        del ref
        if device.type == "cuda":
            torch.cuda.synchronize()
