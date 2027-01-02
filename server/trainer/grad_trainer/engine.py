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
- ``take_snapshot(seq)`` keeps a frozen copy of the adapter on the device; ``forward`` and
  ``sample`` take ``weights="snapshot:<seq>"`` (swapped in place, exactly, under no_grad).
- ``save_state`` / ``load_state`` keep the adapter, AdamW state, pending gradients, RNG, step,
  the last op applied and the live snapshots: one path for save_state, parks, autosaves and close.
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
import torch
from safetensors.torch import load_file

from .backends import torch_common as tc
from .backends.runtime import AdapterPrecision, TorchRuntime
from .errors import RecipeConfigError, RecipeDataError
from .losses import CrossEntropy, Datum, Loss
from .models import ResolvedModel, describe_model, resolve_model
from .multimodal import MediaItem, build_mm_inputs, group_mm_rows, load_processor, media_limit_error, tokenize_multimodal
from .sampler import HFSampler, SampleItem, Sampler, StreamCallback, _estimate_base_bytes_from_path, make_sampler
from .telemetry import setup_step
from .templates import end_of_turn_ids, render_chat

STATE_DIR = "trainer_state"
STATE_FILE = "engine.json"
FORWARD_WEIGHTS = ("current", "base", "initial")
SNAPSHOT_PREFIX = "snapshot:"


@dataclass(frozen=True)
class AdamW:
    """Every field is applied on every step. The defaults are the recipes' (config.py)."""

    lr: float
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0


class SnapshotReleased(RecipeDataError):
    """The snapshot an op names is not on this worker (released, or never taken): op error
    ``snapshot_released``."""


class OpAborted(Exception):
    """The op stopped between micro-batches or decode steps (the worker is draining); it
    changed nothing."""


Abort = Callable[[], bool] | None


class LoraEngine:
    def __init__(
        self,
        *,
        resolved: ResolvedModel,
        tokenizer: Any,
        model: Any = None,
        lora: dict[str, Any],
        device: torch.device,
        max_len: int,
        micro_batch_tokens: int,
        template_revision: str,
        work_dir: Path | None = None,
        sample_only: bool = False,
        processor: Any = None,
        runtime: TorchRuntime | None = None,
        model_config: Any = None,
        generation_config: Any = None,
        initial_adapter_dir: Path | None = None,
        initial_adapter: dict[str, Any] | None = None,
        auto_batch: bool = False,
    ) -> None:
        self.resolved = resolved
        self.tokenizer = tokenizer
        self.processor = processor
        self.sample_only = bool(sample_only)
        if model is None and not self.sample_only:
            raise RecipeConfigError("Training mode requires loaded model weights.")
        self.model = model
        self.lm = tc.base_causal_lm(model) if model is not None else None
        self.model_config = self.lm.config if self.lm is not None else model_config
        self.generation_config = getattr(self.lm, "generation_config", None) if self.lm is not None else generation_config
        self._initial_adapter_dir = initial_adapter_dir
        self._initial_adapter = dict(initial_adapter) if initial_adapter is not None else lora
        self._auto_batch = auto_batch
        self.lora = lora
        self.device = device
        self.max_len = max_len
        self.micro_batch_tokens = micro_batch_tokens
        self.work_dir = work_dir
        # Rows x (prompt + max_tokens) per generate call, which sizes the KV cache: at 8B
        # (147 KB a token) 64K tokens is 9.6 GB, and 128K tokens peaks at ~34 GB on an 80 GB GPU.
        self.runtime = runtime or TorchRuntime.for_device(device)
        self.sample_batch_tokens = self.runtime.backend.sample_budget(micro_batch_tokens)
        self.template_revision = template_revision
        self.precision = AdapterPrecision.configure(device, self.lm, lora, sample_only=sample_only)
        self.varlen = tc.uses_varlen(self.lm) if self.lm is not None else False
        self.pad_id = int(tokenizer.pad_token_id)
        self.optimizer: torch.optim.Optimizer | None = None
        if self.sample_only:
            if model is not None:
                self.params = tc.trainable_named(model) if hasattr(model, "peft_config") else {}
                for p in model.parameters():
                    p.requires_grad_(False)
                model.eval()
            else:
                self.params = {}
        else:
            self.params = tc.trainable_named(model)
            if not self.params:
                raise RecipeConfigError("Nothing to train: the model has no trainable parameters.")
            # Every optim_step sets the hyperparameters; these are placeholders.
            self.optimizer = self.runtime.adapter.optimizer(self.params.values())
        self.step = 0
        # Monotonic version bumped on every non-skipped optim_step and load_state (tracks weights="current").
        self._weights_version = 0
        # Monotonic version bumped whenever self.initial is replaced (tracks weights="initial").
        self._initial_version = 0
        # forward_backward calls whose gradients are pending.
        self.pending_calls = 0
        # Distinct loss names trained on this engine (persisted in engine.json for accurate export recipe_kind).
        self.loss_types: set[str] = set()
        # The adapter the trainer started from when it isn't a fresh LoRA (forward weights="initial").
        self.initial: dict[str, torch.Tensor] | None = None
        # Frozen copies of the adapter by snapshot seq, on the device (weights="snapshot:<seq>").
        self.snapshots: dict[int, dict[str, torch.Tensor]] = {}
        # Extracted external PEFT adapters cached on disk for hot-swap sampling (weights="checkpoint:<id>"|"artifact:<id>").
        self._external_adapters: dict[str, Path] = {}
        self._sampler: Sampler = make_sampler(self)

    def ensure_torch_model(self, *, replan_sampler: bool = True) -> None:
        """Lazily load PyTorch weights on demand for a vLLM-only ``sample_only`` engine.

        Called before in-process PyTorch operations (``forward``, ``HFSampler`` fallback/overflow,
        or ``export_peft``). Releases any active vLLM worker first so GPU VRAM is free before
        loading PyTorch weights.
        """
        if self.model is not None:
            return
        self._sampler.close()
        if self.device.type == "cuda" and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        rng = tc.rng_state()
        try:
            with setup_step("model_load"):
                base = self.runtime.adapter.load(self.resolved, self.runtime.backend, packed=True)
            micro_batch = tc.default_micro_batch_tokens(base, self.device) if self._auto_batch else self.micro_batch_tokens
            with setup_step("adapter"):
                model, lora = self.runtime.adapter.attach(
                    base, self.resolved, self._initial_adapter, self._initial_adapter_dir, False, sample_only=True
                )
        finally:
            tc.set_rng_state(rng)
        # Switch budgets only after a successful load. vLLM can use much larger batches than HF.
        self.micro_batch_tokens = micro_batch
        self.sample_batch_tokens = self.runtime.backend.sample_budget(micro_batch)
        self.model = model
        self.lm = tc.base_causal_lm(model)
        self.model_config = self.lm.config
        self.generation_config = getattr(self.lm, "generation_config", None)
        self.lora = lora
        self.varlen = tc.uses_varlen(self.lm)
        self.params = tc.trainable_named(model) if hasattr(model, "peft_config") else {}
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        if replan_sampler:
            # Prefer a warm worker alongside PyTorch. If both copies cannot fit,
            # strict mode can still score now and evict PyTorch on the next generation.
            self._sampler = make_sampler(self, strict_fallback=self._sampler)
        for seq in list(self.snapshots):
            if not self.snapshots[seq] and self.params:
                self.snapshots[seq] = {n: p.detach().clone() for n, p in self.params.items()}

    def release_torch_model(self) -> None:
        """Free a lazy read-only copy before restarting its vLLM-only worker."""
        if self.model is None:
            return
        assert self.sample_only
        self.params = {}
        # Lazy sessions have immutable weights and no restored snapshots.
        # Each snapshot is the starting adapter, which remains on disk.
        self.snapshots = {seq: {} for seq in self.snapshots}
        self.model = self.lm = None
        self.varlen = False
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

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
        work_dir: Path | None = None,
        sample_only: bool = False,
        runtime: TorchRuntime | None = None,
    ) -> LoraEngine:
        """The base from the models cache plus a fresh LoRA, or the adapter in ``adapter_dir``
        (an artifact's or a saved state's). ``gradient_checkpointing`` None: on accelerators only.
        When ``sample_only=True``, skips optimizer creation and gradient buffers (and on CUDA
        defers loading a duplicate in-process PyTorch copy when colocated vLLM can serve the
        session directly)."""
        if resolved is None:
            with setup_step("model_download"):
                resolved = resolve_model(model_id)
        if resolved.family != "causal_lm":
            raise RecipeConfigError(f"Model '{model_id}' is a {resolved.family} model; a trainer needs a causal LM.")
        tokenizer = tc.load_tokenizer(resolved)
        processor = load_processor(resolved, tokenizer=tokenizer)
        config = None
        est_bytes = 0
        if (
            sample_only
            and tc.nvidia(device)
            and not (adapter_dir and any((adapter_dir / STATE_DIR / "snapshots").glob("*/weights.safetensors")))
            and os.environ.get("GRAD_SAMPLER", "auto").strip().lower() != "hf"
        ):
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(str(resolved.path), trust_remote_code=False)
            est_bytes = _estimate_base_bytes_from_path(Path(resolved.path), config)
        # Without both hints, let the eager path inspect the model class and parameter count.
        if config is not None and getattr(config, "architectures", None) and est_bytes > 0:
            from transformers import GenerationConfig

            gen_config = GenerationConfig.from_model_config(config)
            gen_cfg_path = Path(resolved.path) / "generation_config.json"
            if gen_cfg_path.is_file():
                try:
                    raw_gen = json.loads(gen_cfg_path.read_text())
                    if isinstance(raw_gen, dict) and "eos_token_id" in raw_gen:
                        gen_config.eos_token_id = raw_gen["eos_token_id"]
                except (OSError, json.JSONDecodeError):
                    pass
            lora_preview = (
                tc.lora_settings(adapter)
                if adapter_dir is None
                else tc.validate_lora_adapter_dir(adapter_dir, adapter, resolved)
            )
            max_len = tc.text_max_len(config, max_seq_len)
            mbt = micro_batch_tokens or tc.default_micro_batch_tokens_for_params(est_bytes // 2, device)
            torch.manual_seed(seed)
            engine = cls(
                runtime=runtime,
                resolved=resolved,
                tokenizer=tokenizer,
                processor=processor,
                model=None,
                model_config=config,
                generation_config=gen_config,
                initial_adapter_dir=adapter_dir,
                initial_adapter=adapter,
                auto_batch=micro_batch_tokens is None,
                lora=lora_preview,
                device=device,
                max_len=max_len,
                micro_batch_tokens=mbt,
                template_revision=template_revision or resolved.template_revision,
                work_dir=work_dir,
                sample_only=True,
            )
            if isinstance(engine._sampler, HFSampler):
                engine.ensure_torch_model(replan_sampler=False)
            return engine
        with setup_step("model_load"):
            runtime = runtime or TorchRuntime.for_device(device)
            base = runtime.adapter.load(resolved, runtime.backend, packed=True)
        max_len = tc.text_max_len(base.config, max_seq_len)
        checkpointing = not sample_only and runtime.backend.checkpointing(gradient_checkpointing)
        torch.manual_seed(seed)
        with setup_step("adapter"):
            model, lora = runtime.adapter.attach(
                base, resolved, adapter, adapter_dir, checkpointing, sample_only=sample_only
            )
        engine = cls(
            runtime=runtime,
            resolved=resolved,
            tokenizer=tokenizer,
            processor=processor,
            model=model,
            lora=lora,
            device=device,
            max_len=max_len,
            micro_batch_tokens=micro_batch_tokens or tc.default_micro_batch_tokens(base, device),
            template_revision=template_revision or resolved.template_revision,
            work_dir=work_dir,
            sample_only=sample_only,
            initial_adapter_dir=adapter_dir,
        )
        if adapter_dir is not None and not sample_only:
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
        reasoning_effort: str | None = None,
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
            reasoning_effort=reasoning_effort,
            template_revision=self.template_revision,
        )
        tok = tokenize_multimodal(rendered, self.processor, self.tokenizer, max_len=self.max_len)
        weights = tok.trained.astype(np.float32)
        weights[:1] = 0.0
        return Datum(tokens=tok.input_ids, weights=weights, media=tok.media), tok.truncated

    def prompt_tokens(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        thinking: str = "auto",
        reasoning_effort: str | None = None,
    ) -> list[int]:
        """``messages`` and the assistant generation header: what ``sample`` continues."""
        rendered = render_chat(
            [{**m, "train": False} if isinstance(m, dict) else m for m in messages],
            tools=tools,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=True,
            enable_thinking=thinking != "off",
            template_revision=self.template_revision,
        )
        return tokenize_multimodal(rendered, self.processor, self.tokenizer).input_ids.tolist()

    def check_tokens(
        self, sequences: Sequence[Sequence[int] | np.ndarray], what: str = "data", *, check_max_len: bool = True
    ) -> None:
        """Every sequence fits the trainer and names only vocabulary ids, before any compute: a
        bad id would be an IndexError on the CPU and a device-side assert (a dead CUDA
        context) on a GPU."""
        if self.lm is not None:
            vocab = int(self.lm.get_input_embeddings().num_embeddings)
        else:
            cfg = self.model_config
            text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
            raw_vocab = getattr(text_cfg, "vocab_size", None) or getattr(cfg, "vocab_size", None)
            vocab = int(raw_vocab) if raw_vocab else len(self.tokenizer)
        for i, ids in enumerate(sequences):
            n = len(ids)
            if n < 1:
                raise RecipeDataError(f"{what}[{i}] has no tokens.")
            if check_max_len and n > self.max_len:
                raise RecipeDataError(f"{what}[{i}] has {n} tokens; this trainer takes 1 to {self.max_len}.")
            if int(np.min(ids)) < 0 or int(np.max(ids)) >= vocab:
                raise RecipeDataError(f"{what}[{i}] has a token id outside the vocabulary (0..{vocab - 1}).")

    # -- compute ----------------------------------------------------------------------------
    def _plan_micro(
        self,
        datums: Sequence[Datum],
        mask: Sequence[np.ndarray],
        *,
        paired: bool = False,
    ) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], list[list[list[int]]]]:
        """Plan micro-batch row groups. When ``paired`` is True, each even/odd pair ``(2k, 2k+1)``
        always lands in the same micro-batch."""
        keep = [i for i, m in enumerate(mask) if np.any(m[1:])]
        lengths = [len(d.tokens) for d in datums]
        examples = {i: (datums[i].tokens, mask[i] != 0) for i in keep}
        if paired:
            pairs = [(2 * k, 2 * k + 1) for k in range(len(datums) // 2) if 2 * k in examples and 2 * k + 1 in examples]
            groups: list[list[list[int]]] = []
            cur: list[list[int]] = []
            size = 0
            for c, r in pairs:
                if datums[c].media or datums[r].media:
                    # Keep both sides together and isolate their media budget.
                    if cur:
                        groups.append(cur)
                        cur, size = [], 0
                    groups.append([[c], [r]])
                elif self.varlen:
                    tokens = lengths[c] + lengths[r]
                    if cur and size + tokens > self.micro_batch_tokens:
                        groups.append(cur)
                        cur, size = [], 0
                    cur.append([c, r])
                    size += tokens
                else:
                    width = max(lengths[c], lengths[r])
                    if cur and max(size, width) * (len(cur) + 2) > self.micro_batch_tokens:
                        groups.append(cur)
                        cur, size = [], 0
                    cur.extend([[c], [r]])
                    size = max(size, width)
            if cur:
                groups.append(cur)
            return examples, groups
        # Scoring includes masked examples. Keep text on the same attention
        # kernel when a loss later filters out the last media example.
        groups = []
        media = [i for i in keep if datums[i].media]
        if not media or self.varlen:
            text = [i for i in keep if not datums[i].media] if media else keep
            pack_limit = min(self.max_len, self.micro_batch_tokens)
            rows = [[text[j] for j in row] for row in tc.batch_rows([lengths[i] for i in text], pack_limit, self.varlen)]
            groups = tc.group_rows(rows, lengths, self.micro_batch_tokens)
            if not media:
                return examples, groups
            keep = media
        rows = [[keep[j] for j in row] for row in tc.batch_rows([lengths[i] for i in keep], self.max_len, False)]
        media_counts = [
            (
                sum(1 for m in d.media if m.kind == "image"),
                sum(1 for m in d.media if m.kind == "audio"),
            )
            for d in datums
        ]
        groups.extend(group_mm_rows(rows, lengths, media_counts, self.micro_batch_tokens))
        return examples, groups

    def _run_groups(
        self,
        datums: Sequence[Datum],
        examples: dict[int, tuple[np.ndarray, np.ndarray]],
        groups: Sequence[list[list[int]]],
        values: dict[str, list[np.ndarray]],
        *,
        grad: bool,
        abort: Abort,
        temperature: float = 1.0,
        compute_entropy: bool = False,
    ) -> Iterator[tc.TokenLogprobs]:
        for group in groups:
            if abort is not None and abort():
                raise OpAborted()
            # Media examples always occupy their own row, including in pairs.
            has_media = any(datums[row[0]].media for row in group)
            batch = tc.collate_packed(
                group, examples, self.pad_id, self.device, varlen=self.varlen and not has_media, values=values
            )
            if has_media:
                mm_inputs = build_mm_inputs(
                    self.processor,
                    self.lm,
                    batch.input_ids,
                    [datums[row[0]].media for row in group],
                    device=self.device,
                )
                batch = replace(batch, mm_inputs=mm_inputs)
            with torch.set_grad_enabled(grad), self.precision.autocast():
                out = tc.packed_token_logprobs(self.lm, batch, temperature, compute_entropy=compute_entropy)
            yield out

    def _micro(
        self,
        datums: Sequence[Datum],
        mask: Sequence[np.ndarray],
        values: dict[str, list[np.ndarray]],
        *,
        grad: bool,
        abort: Abort,
        temperature: float = 1.0,
        paired: bool = False,
    ) -> Iterator[tc.TokenLogprobs]:
        """Log-probs at the masked positions (at ``temperature``), one micro-batch at a time. A
        datum with nothing masked costs no compute (and so no micro-batch is empty, which
        backward can't take)."""
        if not 0 < temperature <= 2:
            raise RecipeDataError(f"temperature must be in (0, 2], not {temperature}.")
        self.check_tokens([d.tokens for d in datums])
        examples, groups = self._plan_micro(datums, mask, paired=paired)
        return self._run_groups(
            datums, examples, groups, values, grad=grad, abort=abort, temperature=temperature
        )

    def forward_backward(
        self, datums: Sequence[Datum], loss: Loss, *, backward: bool = True, abort: Abort = None, temperature: float = 1.0
    ) -> dict[str, float]:
        """Adds the gradient of ``loss`` over ``datums`` to the pending one (``backward=False``:
        only the loss), with the log-probs at ``temperature``. Atomic: an error, or ``abort()``
        returning True between micro-batches, leaves the pending gradient as it was.

        Returns ``loss`` (``scale * loss_sum``), ``loss_sum``, ``weight_sum``, ``tokens`` (every
        datum token), ``trained_tokens`` (the ones the loss reads), ``token_accuracy`` (argmax
        right, over those) and the loss's own diagnostics (``Loss.stats``: means over the
        trained tokens, per-item count means, batch scalars, maxima)."""
        if self.sample_only:
            raise RecipeConfigError("This engine is in sample_only mode and does not accept forward_backward.")
        if not 0 < temperature <= 2:
            raise RecipeDataError(f"temperature must be in (0, 2], not {temperature}.")
        self._sampler.on_train_start()
        prepared = loss.prepare(datums)
        self.check_tokens([d.tokens for d in datums])
        examples, groups = self._plan_micro(datums, prepared.mask, paired=prepared.paired)
        stats = getattr(loss, "stats", None)
        segment_aware = bool(getattr(loss, "segment_aware", False))
        needs_entropy = bool(getattr(loss, "needs_entropy", False))
        loss_sum = 0.0
        correct = 0.0
        trained = 0
        sums: dict[str, float] = {}
        count_sums: dict[str, tuple[float, int]] = {}
        scalars: dict[str, float] = {}
        maxima: dict[str, float] = {}
        batch_context: dict[str, Any] | None = None
        with (
            torch.set_grad_enabled(backward),
            self.precision.adapter_casts(self.model),
            tc.accumulate_gradients(self.params) if backward else contextlib.nullcontext(),
        ):
            saved = None
            outputs = self._run_groups(
                datums, examples, groups, prepared.arrays, grad=backward, abort=abort,
                temperature=temperature, compute_entropy=needs_entropy,
            )
            if prepared.needs_batch_context and groups:
                # A mixed batch can split solely to keep text on varlen attention.
                # Retain both graphs only if all images and audio together
                # fit the media limits for one datum, regardless of row count.
                media = [item for i in examples for item in datums[i].media]
                combined = (
                    self.varlen and len(groups) == 2
                    and bool(media) and any(not datums[i].media for i in examples)
                    and (not backward or media_limit_error(media) is None)
                    and len(examples) * max(len(datums[i].tokens) for i in examples) <= self.micro_batch_tokens
                )
                if len(groups) == 1 or combined:
                    saved = list(outputs)
                    context_outputs = iter(saved)
                    outputs = iter(saved)
                else:
                    context_outputs = self._run_groups(
                        datums, examples, groups, prepared.arrays, grad=False, abort=abort, temperature=temperature
                    )
                state = loss.init_context()  # type: ignore[attr-defined]
                for out in context_outputs:
                    loss.accumulate_context(state, out.logprobs, out.values, out.segment)  # type: ignore[attr-defined]
                batch_context = loss.finalize_context(state)  # type: ignore[attr-defined]
            for out in outputs:
                # Streaming checks cancellation before each forward. Saved
                # forwards have already run, so check again before backward.
                if saved is not None and abort is not None and abort():
                    raise OpAborted()
                if segment_aware:
                    value = loss.terms(out.logprobs, out.values, segment=out.segment, context=batch_context)  # type: ignore[call-arg]
                else:
                    value = loss.terms(out.logprobs, out.values)
                if backward and value.requires_grad:  # a micro-batch the loss reads no token of adds nothing
                    (value * prepared.scale).backward()
                loss_sum += float(value.detach())
                correct += float(out.correct.sum())
                trained += int(out.logprobs.numel())
                if stats is not None:
                    if segment_aware:
                        extra = {"entropy": out.entropy} if needs_entropy else {}
                        raw_stats = stats(out.logprobs, out.values, segment=out.segment, context=batch_context, **extra)
                    elif needs_entropy:
                        raw_stats = stats(out.logprobs, out.values, entropy=out.entropy)
                    else:
                        raw_stats = stats(out.logprobs, out.values)
                    for name, (reduction, v) in raw_stats.items():
                        if reduction == "max":
                            fv = float(v)
                            maxima[name] = max(maxima[name], fv) if name in maxima else fv
                        elif reduction == "count_mean":
                            sv, cv = v
                            prev_s, prev_c = count_sums.get(name, (0.0, 0))
                            count_sums[name] = (prev_s + float(sv), prev_c + int(cv))
                        elif reduction == "scalar":
                            scalars[name] = float(v)
                        else:
                            sums[name] = sums.get(name, 0.0) + float(v)
        if backward:
            self.pending_calls += 1
            if getattr(loss, "name", None):
                self.loss_types.add(str(loss.name))
        return {
            "loss": loss_sum * prepared.scale,
            "loss_sum": loss_sum,
            "weight_sum": prepared.weight_sum,
            "tokens": float(sum(len(d.tokens) for d in datums)),
            "trained_tokens": float(trained),
            "token_accuracy": correct / max(trained, 1),
            **{name: total / max(trained, 1) for name, total in sums.items()},
            **{name: total / count for name, (total, count) in count_sums.items() if count > 0},
            **scalars,
            **maxima,
        }

    def take_snapshot(self, seq: int) -> None:
        """Freezes the adapter as it is now as snapshot ``seq``: a copy of every trainable
        parameter on the device (an adapter's size: about 350 MB in fp32 at 8B rank 32)."""
        key = int(seq)
        if key in self.snapshots:
            self._sampler.drop_snapshots(set(self.snapshots) - {key})
        self.snapshots[key] = {n: p.detach().clone() for n, p in self.params.items()}

    def drop_snapshots(self, keep: Iterable[int]) -> None:
        """Frees every snapshot not in ``keep``."""
        wanted = {int(s) for s in keep}
        for seq in [s for s in self.snapshots if s not in wanted]:
            del self.snapshots[seq]
        self._sampler.drop_snapshots(wanted)

    def register_external_adapter(self, key: str, directory: Path) -> None:
        """Register an extracted PEFT adapter directory for hot-swap ``sample`` under ``key``."""
        prev = self._external_adapters.get(key)
        if prev is not None and prev != directory:
            self._sampler.evict_adapter(key)
        self._external_adapters[key] = directory

    def evict_external_adapter(self, key: str) -> None:
        """Unregister a cached hot-swap adapter and release its sampler slot if loaded."""
        self._external_adapters.pop(key, None)
        self._sampler.evict_adapter(key)

    @contextlib.contextmanager
    def _weights(self, which: str) -> Iterator[None]:
        """``current``: the trained adapter; ``base``: the LoRA disabled; ``initial``: the
        adapter the trainer started from (a fresh LoRA's is the base); ``snapshot:<seq>``: a
        snapshot's frozen copy; or a registered external adapter key (``checkpoint:<id>`` /
        ``artifact:<id>``) for hot-swap sampling."""
        self.ensure_torch_model()
        if which in self._external_adapters:
            ext_dir = self._external_adapters[which]
            prev_configs = getattr(self.model, "peft_config", None) or {}
            if (
                prev_configs
                and hasattr(self.model, "load_adapter")
                and hasattr(self.model, "set_adapter")
                and hasattr(self.model, "delete_adapter")
            ):
                prev_active = getattr(self.model, "active_adapter", None)
                if not prev_active or prev_active not in prev_configs:
                    prev_active = next(iter(prev_configs))
                tmp_name = f"__grad_hs_{abs(hash((which, str(ext_dir)))) & 0xFFFFFFFF:x}"
                with torch.no_grad():
                    self.model.load_adapter(str(ext_dir), adapter_name=tmp_name, is_trainable=False)
                try:
                    with torch.no_grad():
                        self.model.set_adapter(tmp_name)
                    yield
                finally:
                    with torch.no_grad():
                        try:
                            self.model.set_adapter(prev_active)
                        finally:
                            self.model.delete_adapter(tmp_name)
                return
            from peft import PeftModel

            orig_model = self.model
            with torch.no_grad():
                peft_model = PeftModel.from_pretrained(orig_model, str(ext_dir), is_trainable=False)
            try:
                with torch.no_grad():
                    peft_model.to(self.device)
                    peft_model.eval()
                self.model = peft_model
                yield
            finally:
                with torch.no_grad():
                    self.model = peft_model.unload()
            return
        if which.startswith(SNAPSHOT_PREFIX):
            try:
                source: dict[str, torch.Tensor] | None = self.snapshots[int(which[len(SNAPSHOT_PREFIX) :])]
            except (KeyError, ValueError):
                raise SnapshotReleased(f"Snapshot {which[len(SNAPSHOT_PREFIX):]!r} is not live on this trainer (released, or never taken).") from None
        elif which not in FORWARD_WEIGHTS:
            raise RecipeDataError(f"weights must be one of {list(FORWARD_WEIGHTS)} or snapshot:<seq>, not {which!r}.")
        else:
            source = self.initial
        if which == "current":
            yield
            return
        if which == "initial" and self.sample_only:
            yield
            return
        if which == "base" or source is None:
            if not self.params:
                yield
                return
            with self.model.disable_adapter():
                yield
            return
        if not self.params:
            yield
            return
        with torch.no_grad():
            saved = {n: p.detach().clone() for n, p in self.params.items()}
        try:
            with torch.no_grad():
                for n, p in self.params.items():
                    p.copy_(source[n].to(p.device, p.dtype))
            yield
        finally:
            with torch.no_grad():
                for n, p in self.params.items():
                    p.copy_(saved[n])
            del saved

    def _prompt_logprobs(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        media: Sequence[tuple[MediaItem, ...]] | None = None,
        abort: Abort = None,
        temperature: float = 1.0,
    ) -> list[np.ndarray]:
        """Per-token log-probs ``[T]`` for each prompt under the currently active weights (index 0
        is 0: nothing predicts it), matching ``forward`` at ``temperature`` (``temperature=0``
        reports plain ``1.0`` log-probs)."""
        self.ensure_torch_model()
        self._sampler.on_train_start()
        eff_temp = 1.0 if temperature == 0.0 else float(temperature)
        media_seq = media if media is not None else [() for _ in prompts]
        datums = [
            Datum(tokens=np.asarray(p, dtype=np.int64), media=m)
            for p, m in zip(prompts, media_seq)
        ]
        mask = []
        for d in datums:
            m = np.ones(len(d.tokens), dtype=np.float32)
            m[:1] = 0.0
            mask.append(m)
        logprobs = [np.zeros(len(d.tokens), dtype=np.float32) for d in datums]
        with self.precision.adapter_casts(self.model):
            for out in self._micro(datums, mask, {}, grad=False, abort=abort, temperature=eff_temp):
                seg = out.segment.cpu().numpy()
                pos = out.position.cpu().numpy()
                lp = out.logprobs.float().cpu().numpy()
                for s in np.unique(seg):
                    rows = seg == s
                    logprobs[int(s)][pos[rows]] = lp[rows]
        return logprobs

    def forward(
        self, datums: Sequence[Datum], *, weights: str = "current", abort: Abort = None, temperature: float = 1.0
    ) -> tuple[list[np.ndarray], dict[str, float] | None]:
        """Per-token log-probs ``[T]`` of every datum (index 0 is 0: nothing predicts it) under
        ``weights`` at ``temperature``, and the cross_entropy metrics when every datum carries
        weights."""
        self.ensure_torch_model()
        self._sampler.on_train_start()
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
        with self._weights(weights), self.precision.adapter_casts(self.model):
            for out in self._micro(datums, mask, {"c": c}, grad=False, abort=abort, temperature=temperature):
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
        because a zero-gradient AdamW step would still decay the weights and moments. Calls
        that trained no token are a zero gradient, which torch's AdamW does step on."""
        if self.sample_only or self.optimizer is None:
            raise RecipeConfigError("This engine is in sample_only mode and does not accept optim_step.")
        self._sampler.on_train_start()
        if self.pending_calls == 0:
            return None
        for p in self.params.values():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        for group in self.optimizer.param_groups:
            group["betas"] = (adam.beta1, adam.beta2)
            group["eps"] = adam.eps
            group["weight_decay"] = adam.weight_decay
        norm = self.runtime.distribution.step(self.optimizer, self.params, adam.lr, adam.grad_clip_norm)
        self.step += 1
        self._weights_version += 1
        self.pending_calls = 0
        return norm

    def stop_ids(self) -> list[int]:
        """The base's end-of-turn and end-of-text ids: where ``sample`` stops by default. The
        template's own turn ends are always among them (Gemma 4 stops a tool-calling turn on
        ``<|tool_response>``, which its generation_config may not list)."""
        ids: set[int] = set(end_of_turn_ids(self.tokenizer, self.template_revision))
        for source in (getattr(self.lm, "generation_config", None) or self.generation_config, self.tokenizer):
            eos = getattr(source, "eos_token_id", None)
            ids.update([eos] if isinstance(eos, int) else list(eos or []))
        return sorted(ids)

    def resolve_stops(self, stop: Sequence[str | int] | None) -> tuple[list[int], list[str]]:
        """Normalize ``stop`` into ``(stop_ids, stop_strings)``."""
        ids = (
            self.stop_ids()
            if stop is None
            else sorted({s for s in stop if isinstance(s, int) and not isinstance(s, bool)})
        )
        strings = [s for s in stop or [] if isinstance(s, str) and s]
        return ids, strings

    def _validate_sample_params(
        self,
        *,
        num_samples: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int | None = None,
        top_logprobs: int = 0,
    ) -> None:
        if not (math.isfinite(temperature) and 0.0 <= temperature <= 2.0):
            raise RecipeDataError(f"temperature must be in [0, 2], not {temperature}.")
        if not (math.isfinite(top_p) and 0.0 < top_p <= 1.0):
            raise RecipeDataError(f"top_p must be in (0, 1], not {top_p}.")
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 1000)):
            raise RecipeDataError(f"top_k must be an integer in [1, 1000], not {top_k!r}.")
        if isinstance(top_logprobs, bool) or not isinstance(top_logprobs, int) or not (0 <= top_logprobs <= 20):
            raise RecipeDataError(f"top_logprobs must be an integer in [0, 20], not {top_logprobs!r}.")
        if num_samples < 1:
            raise RecipeDataError(f"num_samples must be >= 1, not {num_samples}.")
        if max_tokens < 0:
            raise RecipeDataError(f"max_tokens must be >= 0, not {max_tokens}.")

    def _uses_shared_rng(self) -> bool:
        """True when sampling uses HFSampler (shared global torch RNG); False for per-item seeded backends like vLLM."""
        from .sampler import HFSampler

        sampler = self._sampler
        return isinstance(sampler, HFSampler) or getattr(sampler, "_fallback", None) is not None

    def sample_max_len(self, required_tokens: int = 0, preferred_tokens: int = 0) -> int:
        """Effective maximum total tokens (prompt + max_tokens) for sampling.

        In strict vLLM mode the first call profiles the worker. Pass the requested
        budget to try a larger solo cache if the shared one is too small. In auto mode, items
        over vLLM's limit route to HFSampler so the full ``self.max_len`` remains available."""
        sampler = getattr(self, "_sampler", None)
        if sampler is not None and bool(getattr(sampler, "strict", False)):
            ensure = getattr(sampler, "ensure_ready", None)
            if required_tokens or preferred_tokens:
                cap = getattr(sampler, "context_cap", self.max_len)
                if required_tokens > cap:
                    measured = getattr(sampler, "_known_max_model_len", None)
                    return min(cap, measured) if isinstance(measured, int) and measured > 0 else cap
                # Plan first so a known-short shared worker need not be started.
                # A restarted worker must then report its actual KV capacity
                # before we validate raw prompts or clamp chat completions.
                ensure_capacity = getattr(sampler, "ensure_capacity", None)
                if callable(ensure_capacity):
                    ensure_capacity(required_tokens, preferred_tokens)
                if callable(ensure):
                    ensure()
            elif callable(ensure):
                # A metadata query after scoring must not evict PyTorch.
                if getattr(sampler, "_init_error", None) is not None:
                    ensure()
                elif getattr(sampler, "_known_max_model_len", None) is None:
                    solo = getattr(getattr(sampler, "_solo_context", None), "last", None)
                    if solo is not None:
                        return min(int(self.max_len), solo)
                    ensure()
            vllm_max = getattr(sampler, "max_model_len", None)
            if isinstance(vllm_max, int) and vllm_max > 0:
                return min(int(self.max_len), vllm_max)
        return int(self.max_len)

    def sample_many(
        self,
        items: Sequence[SampleItem],
        *,
        weights: str = "current",
        abort: Abort = None,
        on_chunk: StreamCallback = None,
    ) -> list[list[dict[str, Any]]]:
        """Generate continuations for a batch of ``SampleItem``s (possibly with different
        per-item ``max_tokens`` or ``seed``), delegating to the active ``Sampler``."""
        for i, item in enumerate(items):
            self._validate_sample_params(
                num_samples=item.num_samples,
                max_tokens=item.max_tokens,
                temperature=item.temperature,
                top_p=item.top_p,
                top_k=item.top_k,
                top_logprobs=item.top_logprobs,
            )
            if len(item.prompt_tokens) + item.max_tokens > self.max_len:
                raise RecipeDataError(
                    f"prompts[{i}] has {len(item.prompt_tokens)} tokens; with max_tokens {item.max_tokens} that is over this trainer's {self.max_len}."
                )
        if items:
            self.check_tokens([item.prompt_tokens for item in items], "prompts")
        scaled_plp_indices = [
            i for i, item in enumerate(items) if item.prompt_logprobs and item.temperature not in (0.0, 1.0)
        ]
        sampler_items: Sequence[SampleItem] = (
            [
                replace(item, prompt_logprobs=False)
                if item.prompt_logprobs and item.temperature not in (0.0, 1.0)
                else item
                for item in items
            ]
            if scaled_plp_indices
            else items
        )
        # Zero-token prompt scoring runs in PyTorch. Switch before dispatch so a
        # mixed streaming batch keeps its original sample indices.
        if self.model is None and any(item.max_tokens == 0 and item.prompt_logprobs for item in sampler_items):
            self.ensure_torch_model()
        results = self._sampler.sample_many(sampler_items, weights=weights, abort=abort, on_chunk=on_chunk)
        if scaled_plp_indices:
            by_temp: dict[float, list[int]] = {}
            for i in scaled_plp_indices:
                by_temp.setdefault(float(items[i].temperature), []).append(i)
            with self._weights(weights):
                for temp, idxs in by_temp.items():
                    plps = self._prompt_logprobs(
                        [items[i].prompt_tokens for i in idxs],
                        media=[items[i].media for i in idxs],
                        abort=abort,
                        temperature=temp,
                    )
                    for i, plp in zip(idxs, plps):
                        plp_list = plp.tolist()
                        for s in results[i]:
                            s["prompt_logprobs"] = plp_list
        return results

    def sample(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        num_samples: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int | None = None,
        top_logprobs: int = 0,
        prompt_logprobs: bool = False,
        stop: Sequence[str | int] | None = None,
        seed: int | None = None,
        abort: Abort = None,
        weights: str = "current",
        media: Sequence[tuple[MediaItem, ...]] | None = None,
        stream: bool = False,
        on_chunk: StreamCallback = None,
    ) -> list[list[dict[str, Any]]]:
        """``num_samples`` continuations of each prompt with the current weights, batched to
        ``sample_batch_tokens`` (longest first, so rows pad little): tokens (a stop token
        included), text, the log-prob each token had in the distribution it was drawn from
        (the model's logits over ``temperature``, truncated to ``top_k`` and renormalised over
        the ``top_p`` nucleus; ``temperature`` 0 is greedy and reports the plain log-probs; at
        temperature 1, top_k None and top_p 1 it is what ``forward`` scores, close but not
        bit-equal) and ``finish_reason`` (stop or length). When ``top_logprobs > 0`` each
        sample also carries per-token top-k ``{token_id, logprob}`` entries from that same
        processed distribution. When ``prompt_logprobs`` is True each sample carries the
        prompt's per-token log-probs (index 0 = 0.0). The request is the whole sampling setup:
        the checkpoint's generation_config adds nothing (``tc.generate``). ``stop`` None stops
        at ``stop_ids()``; a list of strings and token ids replaces them (``[]``: only
        ``max_tokens``). ``seed`` draws from its own generator; without one the trainer's RNG
        advances (a saved state keeps it), and an aborted call puts it back. ``weights`` as for
        ``forward`` (a snapshot's for the sample lane)."""
        self._validate_sample_params(
            num_samples=num_samples,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            top_logprobs=top_logprobs,
        )
        ids, strings = self.resolve_stops(stop)
        media_seq = media if media is not None else [() for _ in prompts]
        items = [
            SampleItem(
                prompt_tokens=list(p),
                num_samples=num_samples,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop_ids=list(ids),
                stop_strings=list(strings),
                seed=seed,
                top_k=top_k,
                top_logprobs=top_logprobs,
                prompt_logprobs=prompt_logprobs,
                media=m,
                stream=stream,
            )
            for p, m in zip(prompts, media_seq)
        ]
        return self.sample_many(items, weights=weights, abort=abort, on_chunk=on_chunk)

    def close(self) -> None:
        """Releases sampler resources (colocated worker subprocess, temp adapter dir)."""
        self._sampler.close()

    # -- state ------------------------------------------------------------------------------
    def export_peft(self, directory: Path) -> dict[str, Any]:
        """The PEFT adapter (``adapter_config.json`` + ``adapter_model.safetensors``) at ``directory``."""
        self.ensure_torch_model()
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

    def save_state(self, directory: Path, *, last_applied_seq: int = 0) -> None:
        """The state's files, one path for save_state, parks, autosaves and close: the adapter
        (so the directory is also a ``peft_lora`` artifact) and ``trainer_state/`` (AdamW
        state, pending gradients and their call count, RNG, step, the last op applied, the
        starting adapter). It runs between ops, so it reads the live tensors."""
        if self.sample_only or self.optimizer is None:
            raise RecipeConfigError("This engine is in sample_only mode and does not save optimizer state.")
        tc.export_peft_adapter(self.model, directory, self.resolved)
        state = directory / STATE_DIR
        grads = {n: p.grad for n, p in self.params.items() if p.grad is not None}  # torch.save copies off the GPU
        tc.save_state_dict(self.optimizer.state_dict(), tc.rng_state(), state, extra={"grads": grads})
        shutil.rmtree(state / "initial", ignore_errors=True)
        if self.initial is not None:
            tc.save_named(self.initial, state / "initial")
        shutil.rmtree(state / "snapshots", ignore_errors=True)
        for seq, weights in self.snapshots.items():
            tc.save_named(weights, state / "snapshots" / str(seq))
        meta = {
            "version": 1,
            "step": self.step,
            "pending_calls": self.pending_calls,
            "last_applied_seq": last_applied_seq,
            "model": self.resolved.model_id,
            "lora": self.lora,
            "loss_types": sorted(self.loss_types),
        }
        (state / STATE_FILE).write_text(json.dumps(meta, sort_keys=True))

    def load_state(self, directory: Path) -> dict[str, Any]:
        """Restores a saved state's AdamW state, pending gradients, RNG, step, starting adapter and
        snapshots (the adapter weights came with ``LoraEngine.load(adapter_dir=directory)``);
        returns its metadata (``last_applied_seq``)."""
        state = directory / STATE_DIR
        try:
            meta = json.loads((state / STATE_FILE).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RecipeConfigError("The checkpoint has no trainer state; resume from a trainer's save_state.") from exc
        if meta.get("model") != self.resolved.model_id:
            raise RecipeConfigError(f"The checkpoint was saved by a {meta.get('model')} trainer, not {self.resolved.model_id}.")
        if not self.sample_only:
            assert self.optimizer is not None
            extra = tc.load_optimizer_state(self.optimizer, state)
            for name, grad in (extra.get("grads") or {}).items():
                param = self.params.get(name)
                if param is None:
                    raise RecipeConfigError("Saved gradients don't match this model's trainable parameters.")
                param.grad = grad.to(param.device, param.dtype)
            initial = state / "initial" / "weights.safetensors"
            self.initial = load_file(str(initial)) if initial.is_file() else None
            self._initial_version += 1
        self._sampler.drop_snapshots(set())
        self.snapshots = {}
        snapshot_files = sorted((state / "snapshots").glob("*/weights.safetensors"))
        if snapshot_files:
            self.ensure_torch_model()
        for path in snapshot_files:
            loaded = load_file(str(path))
            if set(loaded) != set(self.params):
                raise RecipeConfigError("A saved snapshot doesn't match this model's trainable parameters.")
            self.snapshots[int(path.parent.name)] = {n: loaded[n].to(p.device, p.dtype) for n, p in self.params.items()}
        self.step = int(meta["step"])
        self._weights_version += 1
        self.pending_calls = 0 if self.sample_only else int(meta.get("pending_calls", 0))
        self.loss_types = {str(x) for x in (meta.get("loss_types") or ()) if isinstance(x, str)}
        return meta

    @staticmethod
    def saved_lora(directory: Path) -> dict[str, Any]:
        """The adapter settings a saved state was trained with."""
        meta = json.loads((directory / STATE_DIR / STATE_FILE).read_text())
        return dict(meta["lora"])
