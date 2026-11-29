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

from .engine import AdamW, LoraEngine, OpAborted, SnapshotReleased
from .errors import RecipeConfigError, RecipeDataError
from .losses import Datum, from_wire
from .templates import InvalidContinuation, decode_raw, parse_assistant, render_continuation

_DTYPES = {"int32": "<i4", "float32": "<f4"}
PER_TOKEN_FIELDS = ("weights", "coefficients", "sampling_logprobs", "advantages")
METRICS = ("tokens", "trained_tokens", "token_accuracy")
RL_METRICS = ("kl_sample_train", "kl_sample_train_v2", "sample_train_max_diff", "ratio_mean", "ratio_max", "clip_fraction")


def decode(t: dict[str, Any]) -> np.ndarray:
    dtype = _DTYPES.get(str(t.get("dtype")))
    if dtype is None:
        raise RecipeDataError(f"Unknown tensor dtype {t.get('dtype')!r}.")
    return np.frombuffer(base64.b64decode(str(t.get("b64", ""))), dtype=dtype)


def encode(values: Any, dtype: str) -> dict[str, str]:
    array = np.ascontiguousarray(np.asarray(values, dtype=_DTYPES[dtype]))
    return {"dtype": dtype, "b64": base64.b64encode(array.tobytes()).decode("ascii")}


@dataclass
class Outcome:
    """An op's result (wire JSON) and the tokens it processed (what it bills)."""

    result: dict[str, Any]
    tokens: int


def _generation_key(request: dict[str, Any]) -> str:
    """What one ``generate`` call shares: everything but the prompts (and the seed: a seeded
    op runs alone)."""
    return json.dumps({k: v for k, v in request.items() if k not in ("prompts", "seed", "request_key", "deadline_s")}, sort_keys=True)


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
    return {"code": "op_failed", "message": message[:2000]}


class Session:
    """One trainer's engine and the ops it runs. ``applied_seq`` is the last op applied (a
    saved state records it, and a resume checks it)."""

    def __init__(self, engine: LoraEngine, *, applied_seq: int = 0) -> None:
        self.engine = engine
        self.applied_seq = applied_seq

    def datums(self, data: list[dict[str, Any]]) -> tuple[list[Datum], int]:
        """Wire datums as engine datums (chats rendered); and how many were cut to max_seq_len."""
        out, truncated = [], 0
        for i, d in enumerate(data):
            if "messages" in d:
                datum, cut = self.engine.render(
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
            out.append(Datum(tokens=decode(d["tokens"]).astype(np.int64), **fields))
        return out, truncated

    def prompt(self, p: dict[str, Any]) -> tuple[list[int], bool]:
        """A wire prompt's tokens, and whether a ``continue`` reset (its template rewrote history)."""
        if "tokens" in p:
            return decode(p["tokens"]).astype(np.int64).tolist(), False
        if "continue" in p:
            c = p["continue"]
            return render_continuation(
                self.engine.tokenizer,
                decode(c["tokens"]).astype(np.int64).tolist(),
                c["messages"],
                template_revision=self.engine.template_revision,
                tools=c.get("tools"),
                thinking=c.get("thinking", "auto"),
                preserve_thinking=bool(c.get("preserve_thinking", False)),
            )
        return self.engine.prompt_tokens(p["messages"], tools=p.get("tools"), thinking=p.get("thinking", "auto")), False

    def sample(
        self,
        request: dict[str, Any],
        *,
        abort: Callable[[], bool] | None = None,
        weights: str = "current",
        seed: int | None = None,
    ) -> Outcome:
        """A ``sample`` request's result. A ``continue`` prompt's ``max_tokens`` is clamped to
        the room left in ``max_seq_len`` (none left: ``context_full``, no tokens); other prompts
        must fit. Every sample is parsed with the template (``message``, ``parsed``) from its
        tokens decoded with the special tokens kept. ``weights`` and ``seed`` override the
        request's (the sample lane samples a snapshot with a lane-private seed)."""
        results = self._sample(request, abort=abort, weights=weights, seed=request.get("seed") if seed is None else seed)
        return Outcome({"results": [r for r, _ in results]}, sum(t for _, t in results))

    def _sample(
        self, request: dict[str, Any], *, abort: Callable[[], bool] | None, weights: str, seed: int | None
    ) -> list[tuple[dict[str, Any], int]]:
        """Per prompt: its wire result and the tokens it bills (``num_samples × prompt`` plus
        the generated tokens)."""
        e = self.engine
        wire = request["prompts"]
        prompts = [self.prompt(p) for p in wire]
        n = int(request.get("num_samples", 1))
        asked = int(request["max_tokens"])
        budgets = [min(asked, e.max_len - len(tokens)) if "continue" in p else asked for p, (tokens, _) in zip(wire, prompts)]
        groups: list[list[dict[str, Any]]] = [[] for _ in prompts]
        for budget in sorted(set(budgets)):
            index = [i for i, b in enumerate(budgets) if b == budget]
            if budget <= 0:
                empty = {"tokens": [], "logprobs": [], "text": "", "finish_reason": "context_full"}
                for i in index:
                    groups[i] = [dict(empty) for _ in range(n)]
                continue
            out = e.sample(
                [prompts[i][0] for i in index],
                num_samples=n,
                max_tokens=budget,
                temperature=float(request.get("temperature", 1.0)),
                top_p=float(request.get("top_p", 1.0)),
                stop=request.get("stop"),
                seed=seed,
                abort=abort,
                weights=weights,
            )
            for i, samples in zip(index, out):
                groups[i] = samples
        results = []
        for p, (prompt, reset), samples in zip(wire, prompts, groups):
            tools = (p.get("continue") or p).get("tools")
            parsed = [parse_assistant(decode_raw(e.tokenizer, s["tokens"]), e.template_revision, tools) for s in samples]
            result = {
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
                    }
                    for s, (message, ok) in zip(samples, parsed)
                ],
            }
            results.append((result, n * len(prompt) + sum(len(s["tokens"]) for s in samples)))
        return results

    def sample_batch(
        self, snapshot_seq: int, requests: list[dict[str, Any]], *, abort: Callable[[], bool] | None = None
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
        seed = first["seed"] if len(requests) == 1 and first.get("seed") is not None else secrets.randbelow(2**31)
        merged = {**first, "prompts": [p for r in requests for p in r["prompts"]]}
        results = self._sample(merged, abort=abort, weights=f"snapshot:{int(snapshot_seq)}", seed=seed)
        outcomes, at = [], 0
        for r in requests:
            mine = results[at : at + len(r["prompts"])]
            at += len(r["prompts"])
            outcomes.append(Outcome({"results": [x for x, _ in mine]}, sum(t for _, t in mine)))
        return outcomes

    def run(
        self, op_type: str, request: dict[str, Any], *, abort: Callable[[], bool] | None = None, seq: int | None = None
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
            datums, truncated = self.datums(request["data"])
            m = e.forward_backward(datums, from_wire(request["loss"]), abort=abort, temperature=float(request.get("temperature", 1.0)))
            metrics = {k: m[k] for k in (*METRICS, *RL_METRICS) if k in m}
            if truncated:
                metrics["truncated"] = truncated
            return Outcome(
                {"loss": m["loss"], "loss_sum": m["loss_sum"], "weight_sum": m["weight_sum"], "metrics": metrics},
                int(m["tokens"]),
            )
        if op_type == "forward":
            datums, _ = self.datums(request["data"])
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
            norm = e.optim_step(
                AdamW(
                    lr=float(request["lr"]),
                    beta1=float(request.get("beta1", 0.9)),
                    beta2=float(request.get("beta2", 0.95)),
                    eps=float(request.get("eps", 1e-8)),
                    weight_decay=float(request.get("weight_decay", 0.0)),
                    grad_clip_norm=float(request.get("grad_clip_norm", 1.0)),
                )
            )
            return Outcome({"step": e.step, "grad_norm": norm, "skipped": norm is None}, 0)
        if op_type == "sample":
            return self.sample(request, abort=abort)
        if op_type == "render":
            out = []
            for i, d in enumerate(request["data"]):
                datum, cut = e.render(
                    d["messages"],
                    tools=d.get("tools"),
                    train_on=d.get("train_on", "last"),
                    thinking=d.get("thinking", "auto"),
                    record_id=f"data[{i}]",
                )
                out.append({"tokens": encode(datum.tokens, "int32"), "weights": encode(datum.weights, "float32"), "truncated": cut})
            return Outcome({"data": out}, 0)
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
    worker._phase(state, "loading_model")
    resume = worker._load_resume(job, job_dir)
    base = worker._load_base(job, job_dir)
    adapter_dir = resume.checkpoint_dir if resume else (base.directory if base else None)
    device = tc.pick_device()
    tc.setup_torch(0)
    try:
        engine = LoraEngine.load(
            str(spec["model"]),
            dict(spec["adapter"]),
            device=device,
            seed=0,
            adapter_dir=adapter_dir,
            max_seq_len=int(spec["max_seq_len"]),
        )
        expected = spec.get("applied_seq")
        session = Session(engine, applied_seq=int(expected or 0))
        if resume:
            meta = engine.load_state(resume.checkpoint_dir)
            if expected is not None and int(meta.get("last_applied_seq", -1)) != int(expected):
                raise RecipeConfigError(
                    f"The saved state applied ops through seq {meta.get('last_applied_seq')}, but the trainer applied {expected}: "
                    "it is not the state to resume."
                )
    except (RecipeConfigError, RecipeDataError) as exc:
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

    def take(after_seq: int, wait_s: float) -> dict[str, Any]:
        out = worker._post(state, "ops/next", {"after_seq": after_seq, "wait_s": wait_s}, attempts=5)
        op = out.get("op")
        if op and op.get("request") is None and op.get("request_url"):
            path = job_dir / f"op-{op['seq']}.json"
            worker.client.download(str(op["request_url"]), path)
            op["request"] = json.loads(path.read_text())
            path.unlink(missing_ok=True)
        return out

    def post(seq: int, body: dict[str, Any]) -> None:
        worker._until_answered(f"op {seq}'s result", lambda: worker._post(state, f"ops/{seq}/result", body, attempts=3))

    def settle() -> None:
        for future in posted:
            future.result()
        posted.clear()

    def save(reason: str, name: str | None = None) -> str:
        """The state as a checkpoint (one per applied seq); returns its id."""
        directory = job_dir / f"state-{session.applied_seq}-{reason}"
        shutil.rmtree(directory, ignore_errors=True)
        session.save(directory)
        bundle = job_dir / f"state-{session.applied_seq}.grad.tar.gz"
        info = bundle_directory(directory, bundle, manifest=session.bundle_manifest("checkpoint"))
        shutil.rmtree(directory, ignore_errors=True)
        upload_id = worker._upload(state, "checkpoint", bundle, info.sha256, info.size_bytes)
        bundle.unlink(missing_ok=True)
        out = worker._post(
            state,
            "states",
            {"seq": session.applied_seq, "step": engine.step, "upload_id": upload_id, "reason": reason, **({"name": name} if name else {})},
        )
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

    fetcher = _Fetcher(take, state.stop)
    idle_since = time.monotonic()
    taken = session.applied_seq
    autosave_every = spec.get("autosave_every")
    try:
        while True:
            draining = state.stop.is_set()
            idle_left = float(spec["idle_timeout_s"]) - (time.monotonic() - idle_since)
            if draining or idle_left <= 0:
                settle()
                checkpoint = save("park")
                out = worker._post(state, "park", {"checkpoint_id": checkpoint, "draining": draining})
                if out.get("parked"):
                    state.final_status = "parked"
                    return {"job_id": state.job_id, "status": "parked"}
                idle_since = time.monotonic()  # ops arrived while it saved: keep serving
                continue
            answer = fetcher.get(taken, min(20.0, max(idle_left, 0.0)))
            if answer.get("close"):
                settle()
                save("close")
                return worker._complete(state, {"status": "completed", "tokens_processed": 0})
            op = answer.get("op")
            if not op:
                continue
            seq, op_type, request = int(op["seq"]), str(op["type"]), dict(op.get("request") or {})
            taken = seq
            fetcher.prefetch(taken, 20.0)
            worker._phase(state, "training")
            state.last_step_at = time.monotonic()
            body: dict[str, Any] = {"status": "done", "step": engine.step}
            try:
                if op_type == "save_state":
                    settle()
                    session.applied_seq = seq
                    body["checkpoint_id"] = save("save_state", request.get("name"))
                elif op_type == "export":
                    upload_id, manifest = export(seq)
                    body.update(upload_id=upload_id, manifest=manifest)
                else:
                    outcome = session.run(op_type, request, abort=state.stop.is_set)
                    body.update(result=outcome.result, tokens=outcome.tokens, step=engine.step)
            except OpAborted:
                # Draining: it changed nothing; it runs again from the parked state.
                fetcher.close()
                settle()
                post(seq, {"status": "requeue", "step": engine.step})
                taken = seq - 1
                fetcher = _Fetcher(take, state.stop)
                continue
            except Exception as exc:
                # Raises when the trainer must fail (worker._run_claimed hands it back).
                body = {"status": "failed", "step": engine.step, "error": failed_op(op_type, exc, device)}
            session.applied_seq = seq
            posted.append(results.submit(post, seq, body))
            worker._phase(state, "waiting")
            idle_since = time.monotonic()
            if autosave_every and op_type == "optim_step" and body.get("result", {}).get("skipped") is False:
                if engine.step % int(autosave_every) == 0:
                    settle()
                    save("autosave")
    finally:
        fetcher.close()
        results.shutdown(wait=True)
        del ref
        if device.type == "cuda":
            torch.cuda.synchronize()
