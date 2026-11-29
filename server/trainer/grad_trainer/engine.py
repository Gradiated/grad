"""``LoraEngine``: one LoRA-adapted causal LM on one device, and the numerics everything shares.

SFTRecipe trains through it and so do trainer sessions (``session.py``), so a recipe step and
a hand-written ``forward_backward`` + ``optim_step`` give the same losses:

- ``forward_backward(datums, loss)`` runs the packed (varlen on CUDA) path in micro-batches of
  ``micro_batch_tokens`` with chunked cross-entropy and adds the gradient to the pending one,
  atomically (an error or an abort leaves it as it was); ``loss`` is a weighted-sum strategy
  object (``losses.py``) over per-token log-probs.
- ``forward(datums, weights=...)`` returns per-token log-probs with the current adapter, the
  base (the LoRA disabled in place) or the starting adapter (swapped in place), so no second
  model is loaded.
- ``optim_step(AdamW(...))`` sets every AdamW field and applies the pending gradients; with
  none pending it is a no-op.
- ``sample(...)`` is HF ``generate`` with a KV cache and the LoRA active, batched to a KV
  budget.
- ``save_state`` / ``load_state`` keep the adapter, AdamW state, pending gradients, RNG, step
  and the last op applied: one path for save_state, parks and autosaves.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
from safetensors.torch import load_file

from .backends import torch_common as tc
from .errors import RecipeConfigError, RecipeDataError
from .losses import CrossEntropy, Datum, Loss
from .models import ResolvedModel, describe_model, resolve_model
from .telemetry import setup_step
from .templates import render_chat, tokenize_rendered

STATE_DIR = "trainer_state"
STATE_FILE = "engine.json"
FORWARD_WEIGHTS = ("current", "base", "initial")


@dataclass(frozen=True)
class AdamW:
    """Every field is applied on every step. The defaults are the recipes' (config.py)."""

    lr: float
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0


class OpAborted(Exception):
    """The op stopped between micro-batches or decode steps (the worker is draining); it
    changed nothing."""


Abort = Callable[[], bool] | None


class _SampledLogprobs:
    """A logits processor that keeps the log-prob of each sampled token under the raw logits
    (temperature 1, before top-p): ``generate`` hands custom processors the float32 logits
    before its temperature and top-p warpers, and the token sampled from step t's logits is
    the last of ``input_ids`` at step t + 1. It holds one step's ``[rows, vocab]``;
    ``output_logits=True`` kept every step's for the whole call (Qwen3: 608 KB a generated
    token, four times its KV cache at 8B), so a KV-budget batch ran out of GPU memory."""

    def __init__(self) -> None:
        self.last: torch.Tensor | None = None
        self.steps: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.last is not None:
            self.steps.append(self.last.gather(-1, input_ids[:, -1:]).squeeze(-1))
        self.last = torch.log_softmax(scores.float(), dim=-1)
        return scores

    def finish(self, new: torch.Tensor) -> torch.Tensor:
        """``[rows, steps]`` log-probs of ``new`` (the generated tokens)."""
        if self.last is not None:
            self.steps.append(self.last.gather(-1, new[:, len(self.steps) : len(self.steps) + 1]).squeeze(-1))
            self.last = None
        return torch.stack(self.steps, dim=1) if self.steps else new.new_zeros((new.shape[0], 0), dtype=torch.float32)


class LoraEngine:
    def __init__(
        self,
        *,
        resolved: ResolvedModel,
        tokenizer: Any,
        model: Any,
        lora: dict[str, Any],
        device: torch.device,
        max_len: int,
        micro_batch_tokens: int,
        template_revision: str,
    ) -> None:
        self.resolved = resolved
        self.tokenizer = tokenizer
        self.model = model
        self.lm = tc.base_causal_lm(model)
        self.lora = lora
        self.device = device
        self.max_len = max_len
        self.micro_batch_tokens = micro_batch_tokens
        # Rows x (prompt + max_tokens) per generate call, which sizes the KV cache: at 8B
        # (147 KB a token) the default 64K tokens is 9.6 GB.
        self.sample_batch_tokens = 4 * micro_batch_tokens
        self.template_revision = template_revision
        self.varlen = tc.uses_varlen(self.lm)
        self.pad_id = int(tokenizer.pad_token_id)
        self.params = tc.trainable_named(model)
        if not self.params:
            raise RecipeConfigError("Nothing to train: the model has no trainable parameters.")
        # Every optim_step sets the hyperparameters; these are placeholders.
        self.optimizer = torch.optim.AdamW(list(self.params.values()), lr=0.0, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
        self.step = 0
        # forward_backward calls whose gradients are pending.
        self.pending_calls = 0
        # The adapter the trainer started from when it isn't a fresh LoRA (forward weights="initial").
        self.initial: dict[str, torch.Tensor] | None = None

    @classmethod
    def load(
        cls,
        model_id: str,
        adapter: dict[str, Any],
        *,
        device: torch.device,
        seed: int,
        adapter_dir: Path | None = None,
        gradient_checkpointing: bool | None = None,
        micro_batch_tokens: int | None = None,
        max_seq_len: int | None = None,
        template_revision: str | None = None,
        resolved: ResolvedModel | None = None,
    ) -> LoraEngine:
        """The base from the models cache plus a fresh LoRA, or the adapter in ``adapter_dir``
        (an artifact's or a saved state's). ``gradient_checkpointing`` None: on CUDA only."""
        if resolved is None:
            with setup_step("model_download"):
                resolved = resolve_model(model_id)
        if resolved.family != "causal_lm":
            raise RecipeConfigError(f"Model '{model_id}' is a {resolved.family} model; a trainer needs a causal LM.")
        tokenizer = tc.load_tokenizer(resolved)
        with setup_step("model_load"):
            base = tc.load_causal_lm(resolved, device, packed=True)
        limit = int(getattr(base.config, "max_position_embeddings", 8192) or 8192)
        max_len = min(max_seq_len or min(limit, 8192), limit)
        checkpointing = device.type == "cuda" if gradient_checkpointing is None else gradient_checkpointing
        torch.manual_seed(seed)
        with setup_step("adapter"):
            if adapter_dir is None:
                model, lora = tc.apply_lora(base, adapter, checkpointing), tc.lora_settings(adapter)
            else:
                model, lora = tc.load_lora(base, adapter_dir, adapter, resolved, checkpointing)
        engine = cls(
            resolved=resolved,
            tokenizer=tokenizer,
            model=model,
            lora=lora,
            device=device,
            max_len=max_len,
            micro_batch_tokens=micro_batch_tokens or tc.default_micro_batch_tokens(base),
            template_revision=template_revision or resolved.template_revision,
        )
        if adapter_dir is not None:
            engine.initial = {n: p.detach().to("cpu", copy=True) for n, p in engine.params.items()}
        return engine

    # -- data -------------------------------------------------------------------------------
    def render(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        train_on: str = "last",
        thinking: str = "auto",
        preserve_thinking: bool = False,
        record_id: str = "datum",
    ) -> tuple[Datum, bool]:
        """``messages`` in the pinned chat template: tokens with weight 1.0 on the trained
        assistant tokens; True when it was cut to ``max_len``."""
        rendered = render_chat(
            messages,
            record_id=record_id,
            tools=tools,
            train_on=train_on,
            thinking=thinking,
            preserve_thinking=preserve_thinking,
            template_revision=self.template_revision,
        )
        tok = tokenize_rendered(rendered, self.tokenizer, max_len=self.max_len)
        weights = tok.trained.astype(np.float32)
        weights[:1] = 0.0
        return Datum(tokens=tok.input_ids, weights=weights), tok.truncated

    def prompt_tokens(
        self, messages: Sequence[dict[str, Any]], *, tools: Sequence[dict[str, Any]] | None = None, thinking: str = "auto"
    ) -> list[int]:
        """``messages`` and the assistant generation header: what ``sample`` continues."""
        rendered = render_chat(
            messages,
            tools=tools,
            thinking=thinking,
            add_generation_prompt=True,
            enable_thinking=thinking != "off",
            template_revision=self.template_revision,
        )
        return tokenize_rendered(rendered, self.tokenizer).input_ids.tolist()

    def check_tokens(self, datums: Sequence[Datum]) -> None:
        """Every datum fits the trainer and names only vocabulary ids (before any compute)."""
        vocab = int(self.lm.get_input_embeddings().num_embeddings)
        for i, d in enumerate(datums):
            n = len(d.tokens)
            if n < 1 or n > self.max_len:
                raise RecipeDataError(f"data[{i}] has {n} tokens; this trainer takes 1 to {self.max_len}.")
            if int(np.min(d.tokens)) < 0 or int(np.max(d.tokens)) >= vocab:
                raise RecipeDataError(f"data[{i}] has a token id outside the vocabulary (0..{vocab - 1}).")

    # -- compute ----------------------------------------------------------------------------
    def _micro(
        self, datums: Sequence[Datum], mask: Sequence[np.ndarray], values: dict[str, list[np.ndarray]], *, grad: bool, abort: Abort
    ) -> Iterator[tc.TokenLogprobs]:
        """Log-probs at the masked positions, one micro-batch at a time."""
        lengths = [len(d.tokens) for d in datums]
        examples = [(d.tokens, m != 0) for d, m in zip(datums, mask)]
        rows = tc.batch_rows(lengths, self.max_len, self.varlen)
        for group in tc.group_rows(rows, lengths, self.micro_batch_tokens):
            if abort is not None and abort():
                raise OpAborted()
            batch = tc.collate_packed(group, examples, self.pad_id, self.device, varlen=self.varlen, values=values)
            with torch.set_grad_enabled(grad):
                yield tc.packed_token_logprobs(self.lm, batch)

    def forward_backward(
        self, datums: Sequence[Datum], loss: Loss, *, backward: bool = True, abort: Abort = None
    ) -> dict[str, float]:
        """Adds the gradient of ``loss`` over ``datums`` to the pending one (``backward=False``:
        only the loss). Atomic: an error, or ``abort()`` returning True between micro-batches,
        leaves the pending gradient as it was.

        Returns ``loss`` (``scale * loss_sum``), ``loss_sum``, ``weight_sum``, ``tokens`` (every
        datum token), ``trained_tokens`` (the ones the loss reads) and ``token_accuracy``
        (argmax right, over those)."""
        prepared = loss.prepare(datums)
        values = {k: v for k, v in prepared.arrays.items() if k != "mask"}
        pending = {n: p.grad for n, p in self.params.items()}
        if backward:
            for p in self.params.values():
                p.grad = None
        loss_sum = 0.0
        correct = 0.0
        trained = 0
        try:
            for out in self._micro(datums, prepared.arrays["mask"], values, grad=backward, abort=abort):
                value = loss.terms(out.logprobs, out.values)
                if backward and value.requires_grad:  # a micro-batch the loss reads no token of adds nothing
                    (value * prepared.scale).backward()
                loss_sum += float(value.detach())
                correct += float(out.correct.sum())
                trained += int(out.logprobs.numel())
        except BaseException:
            if backward:
                for n, p in self.params.items():
                    p.grad = pending[n]
            raise
        if backward:
            for n, p in self.params.items():
                before = pending[n]
                if before is not None:
                    p.grad = before if p.grad is None else p.grad.add_(before)
            self.pending_calls += 1
        return {
            "loss": loss_sum * prepared.scale,
            "loss_sum": loss_sum,
            "weight_sum": prepared.weight_sum,
            "tokens": float(sum(len(d.tokens) for d in datums)),
            "trained_tokens": float(trained),
            "token_accuracy": correct / max(trained, 1),
        }

    @contextlib.contextmanager
    def _weights(self, which: str) -> Iterator[None]:
        """``current``: the trained adapter; ``base``: the LoRA disabled; ``initial``: the
        adapter the trainer started from (a fresh LoRA's is the base), swapped in place under
        no_grad and back."""
        if which not in FORWARD_WEIGHTS:
            raise RecipeDataError(f"weights must be one of {list(FORWARD_WEIGHTS)}, not {which!r}.")
        if which == "current":
            yield
            return
        if which == "base" or self.initial is None:
            with self.model.disable_adapter():
                yield
            return
        with torch.no_grad():
            saved = {n: p.detach().clone() for n, p in self.params.items()}
            for n, p in self.params.items():
                p.copy_(self.initial[n].to(p.device, p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in self.params.items():
                    p.copy_(saved[n])

    def forward(
        self, datums: Sequence[Datum], *, weights: str = "current", abort: Abort = None
    ) -> tuple[list[np.ndarray], dict[str, float] | None]:
        """Per-token log-probs ``[T]`` of every datum (index 0 is 0: nothing predicts it) under
        ``weights``, and the cross_entropy metrics when every datum carries weights."""
        mask = []
        for d in datums:
            m = np.ones(len(d.tokens), dtype=np.float32)
            m[:1] = 0.0
            mask.append(m)
        weighted = bool(datums) and all(d.weights is not None for d in datums)
        ce = CrossEntropy().prepare(datums) if weighted else None
        c = ce.arrays["c"] if ce else [np.zeros(len(d.tokens), np.float32) for d in datums]
        logprobs = [np.zeros(len(d.tokens), dtype=np.float32) for d in datums]
        loss_sum = 0.0
        correct = 0.0
        trained = 0
        with self._weights(weights):
            for out in self._micro(datums, mask, {"c": c}, grad=False, abort=abort):
                seg = out.segment.cpu().numpy()
                pos = out.position.cpu().numpy()
                lp = out.logprobs.float().cpu().numpy()
                for s in np.unique(seg):
                    rows = seg == s
                    logprobs[int(s)][pos[rows]] = lp[rows]
                if ce:
                    coef = out.values["c"]
                    loss_sum += float((coef * out.logprobs).sum())
                    correct += float((out.correct * (coef != 0)).sum())
                    trained += int((coef != 0).sum())
        if ce is None:
            return logprobs, None
        return logprobs, {
            "loss": loss_sum * ce.scale,
            "loss_sum": loss_sum,
            "weight_sum": ce.weight_sum,
            "tokens": float(sum(len(d.tokens) for d in datums)),
            "trained_tokens": float(trained),
            "token_accuracy": correct / max(trained, 1),
        }

    def optim_step(self, adam: AdamW) -> float | None:
        """One AdamW update from the pending gradients (then cleared), every hyperparameter set
        from ``adam``; returns their norm before clipping. Nothing pending: a no-op (None),
        because a zero-gradient AdamW step would still decay the weights and moments."""
        if self.pending_calls == 0:
            return None
        for group in self.optimizer.param_groups:
            group["betas"] = (adam.beta1, adam.beta2)
            group["eps"] = adam.eps
            group["weight_decay"] = adam.weight_decay
        norm = tc.optimizer_step(self.optimizer, list(self.params.values()), adam.lr, adam.grad_clip_norm)
        self.step += 1
        self.pending_calls = 0
        return norm

    def stop_ids(self) -> list[int]:
        """The base's end-of-turn and end-of-text ids: where ``sample`` stops by default."""
        ids: set[int] = set()
        for source in (getattr(self.lm, "generation_config", None), self.tokenizer):
            eos = getattr(source, "eos_token_id", None)
            ids.update([eos] if isinstance(eos, int) else list(eos or []))
        return sorted(ids)

    def sample(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        num_samples: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop: Sequence[str | int] | None = None,
        seed: int | None = None,
        abort: Abort = None,
    ) -> list[list[dict[str, Any]]]:
        """``num_samples`` continuations of each prompt with the current weights, batched to
        ``sample_batch_tokens``: tokens (a stop token included), text, the model's log-prob of
        each token (the raw logits: temperature 1, before top-p; close to what ``forward``
        scores, not bit-equal) and ``finish_reason`` (stop or length). ``stop`` None stops at
        ``stop_ids()``; a list of strings and token ids replaces them (``[]``: only
        ``max_tokens``)."""
        from transformers import GenerationConfig, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

        for i, p in enumerate(prompts):
            if len(p) + max_tokens > self.max_len:
                raise RecipeDataError(
                    f"prompts[{i}] has {len(p)} tokens; with max_tokens {max_tokens} that is over this trainer's {self.max_len}."
                )
        stop_ids = self.stop_ids() if stop is None else sorted({s for s in stop if isinstance(s, int)})
        stop_strings = [] if stop is None else [s for s in stop if isinstance(s, str)]

        class _Abort(StoppingCriteria):
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
                if abort is not None and abort():
                    raise OpAborted()
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        flat = [list(p) for p in prompts for _ in range(num_samples)]
        out: list[dict[str, Any]] = []
        forked = torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else [])
        with forked if seed is not None else contextlib.nullcontext():
            if seed is not None:
                torch.manual_seed(seed)
            for chunk in tc.chunk_by_tokens(range(len(flat)), [len(p) + max_tokens for p in flat], self.sample_batch_tokens):
                config = GenerationConfig(
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else 1.0,
                    top_p=top_p,
                    top_k=0,
                    eos_token_id=stop_ids or None,
                    pad_token_id=self.pad_id,
                    use_cache=True,
                    return_dict_in_generate=True,
                    **({"stop_strings": stop_strings} if stop_strings else {}),
                )
                result, width = tc.generate(
                    self.model,
                    [flat[i] for i in chunk],
                    pad_id=self.pad_id,
                    device=self.device,
                    config=config,
                    stopping_criteria=StoppingCriteriaList([_Abort()]),
                    logits_processor=LogitsProcessorList([scorer := _SampledLogprobs()]),
                    **({"tokenizer": self.tokenizer} if stop_strings else {}),
                )
                new = result.sequences[:, width:]
                logprobs = scorer.finish(new)
                for r in range(len(chunk)):
                    out.append(self._finish(new[r].tolist(), logprobs[r].tolist(), stop_ids, stop_strings))
        return [out[i * num_samples : (i + 1) * num_samples] for i in range(len(prompts))]

    def _finish(self, tokens: list[int], logprobs: list[float], stop_ids: list[int], stop_strings: list[str]) -> dict[str, Any]:
        end, finish = len(tokens), "length"
        hit = next((k for k, t in enumerate(tokens) if t in stop_ids), None)
        if hit is not None:
            end, finish = hit + 1, "stop"
        elif stop_strings:
            # Rows a stop string ended are padded to the batch's length.
            while end > 0 and tokens[end - 1] == self.pad_id:
                end -= 1
            text = self.tokenizer.decode(tokens[:end], skip_special_tokens=True)
            if end < len(tokens) or any(s in text for s in stop_strings):
                finish = "stop"
        return {
            "tokens": tokens[:end],
            "text": self.tokenizer.decode(tokens[:end], skip_special_tokens=True),
            "logprobs": logprobs[:end],
            "finish_reason": finish,
        }

    # -- state ------------------------------------------------------------------------------
    def export_peft(self, directory: Path) -> dict[str, Any]:
        """The PEFT adapter (``adapter_config.json`` + ``adapter_model.safetensors``) at ``directory``."""
        return tc.export_peft_adapter(self.model, directory, self.resolved)

    def manifest(self) -> dict[str, Any]:
        return {
            **describe_model(self.resolved),
            "template_revision": self.template_revision,
            "max_seq_len": self.max_len,
            "adapter": {**self.lora, "kind": "lora", "merge_on_export": False},
            "packing": "varlen" if self.varlen else "padded",
            "versions": tc.library_versions(),
            "deployable": True,
        }

    def snapshot(self, last_applied_seq: int) -> dict[str, Any]:
        """An in-memory copy of the state (on the CPU): all a save pauses the GPU for."""
        return {
            "params": {n: p.detach().to("cpu", copy=True) for n, p in self.params.items()},
            "grads": {n: p.grad.detach().to("cpu", copy=True) for n, p in self.params.items() if p.grad is not None},
            "optimizer": tc.to_cpu(self.optimizer.state_dict()),
            "rng": tc.rng_state(),
            "meta": {
                "version": 1,
                "step": self.step,
                "pending_calls": self.pending_calls,
                "last_applied_seq": last_applied_seq,
                "model": self.resolved.model_id,
                "lora": self.lora,
            },
        }

    def write_snapshot(self, snapshot: dict[str, Any], directory: Path) -> None:
        """A snapshot's files: the adapter (so the directory is also a ``peft_lora`` artifact)
        and ``trainer_state/`` (AdamW state, pending gradients and their call count, RNG, step,
        the last op applied, the starting adapter)."""
        tc.export_peft_adapter(self.model, directory, self.resolved, state_dict=snapshot["params"])
        state = directory / STATE_DIR
        tc.save_state_dict(snapshot["optimizer"], snapshot["rng"], state, extra={"grads": snapshot["grads"]})
        if self.initial is not None:
            tc.save_named(self.initial, state / "initial")
        (state / STATE_FILE).write_text(json.dumps(snapshot["meta"], sort_keys=True))

    def save_state(self, directory: Path, *, last_applied_seq: int = 0) -> None:
        """``write_snapshot(snapshot())``: save_state, parks and autosaves share this path."""
        self.write_snapshot(self.snapshot(last_applied_seq), directory)

    def load_state(self, directory: Path) -> dict[str, Any]:
        """Restores a saved state's AdamW state, pending gradients, RNG, step and starting adapter
        (the adapter weights came with ``LoraEngine.load(adapter_dir=directory)``); returns its
        metadata (``last_applied_seq``)."""
        state = directory / STATE_DIR
        try:
            meta = json.loads((state / STATE_FILE).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RecipeConfigError("The checkpoint has no trainer state; resume from a trainer's save_state.") from exc
        if meta.get("model") != self.resolved.model_id:
            raise RecipeConfigError(f"The checkpoint was saved by a {meta.get('model')} trainer, not {self.resolved.model_id}.")
        extra = tc.load_optimizer_state(self.optimizer, state)
        for name, grad in (extra.get("grads") or {}).items():
            param = self.params.get(name)
            if param is None:
                raise RecipeConfigError("Saved gradients don't match this model's trainable parameters.")
            param.grad = grad.to(param.device, param.dtype)
        initial = state / "initial" / "weights.safetensors"
        self.initial = load_file(str(initial)) if initial.is_file() else None
        self.step = int(meta["step"])
        self.pending_calls = int(meta.get("pending_calls", 0))
        return meta

    @staticmethod
    def saved_lora(directory: Path) -> dict[str, Any]:
        """The adapter settings a saved state was trained with."""
        meta = json.loads((directory / STATE_DIR / STATE_FILE).read_text())
        return dict(meta["lora"])
