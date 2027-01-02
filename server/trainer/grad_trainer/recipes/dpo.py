"""DPO: a LoRA policy against a frozen reference, the starting point of the run.

The reference is the base model with the adapter disabled or, when the run continues an
earlier artifact (for example SFT then DPO), that artifact's adapter, scored once before
any update.

Loss (``losses.DPO(beta)``, sigmoid form)::

    margin = beta * ((logp_policy(chosen) - logp_ref(chosen)) - (logp_policy(rejected) - logp_ref(rejected)))
    loss   = -log(sigmoid(margin))

where ``logp`` sums log-probabilities over the completion tokens. Accepted records:

- ``{"prompt": str | messages, "chosen": str | messages, "rejected": str | messages}``;
  with no ``prompt`` (or when ``chosen``/``rejected`` repeat a shared leading conversation
  prefix alongside ``prompt``, as in ``HuggingFaceH4/ultrafeedback_binarized``), the shared
  leading messages of ``chosen``/``rejected`` form the prompt.
- ``grad.trajectory/1`` records sharing a ``group_id`` with ``role: "chosen" | "rejected"``.

Pairs always stay on the same side of the split (``by_session`` is applied ``by_group``).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from ..backends import torch_common as tc
from ..backends.torch_task import TorchTask
from ..config import TrainSpec
from ..errors import RecipeConfigError, RecipeDataError
from ..multimodal import MediaItem, MediaTruncationError, build_mm_inputs, group_mm_rows, load_processor, tokenize_multimodal
from ..runner_types import BaseArtifact
from ..telemetry import setup_step
from ..trainer import EvalResult
from .base import RecipeRunner
from .data import Pair, iter_pairs

# Pairs per tokenizer call (two chats each).
ENCODE_BATCH = 128


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pair sigmoid DPO loss and reward margin."""
    margin = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
    return -F.logsigmoid(margin), margin


def resolve_beta(params: dict[str, Any]) -> float:
    loss = params.get("loss")
    beta = params.get("beta")
    if isinstance(loss, dict):
        kind = str(loss.get("kind", loss.get("type", "dpo"))).lower()
        beta = loss.get("beta", beta)
    else:
        kind = str(loss or "dpo").lower()
    if kind not in ("dpo", "sigmoid"):
        raise RecipeConfigError(
            f"DPORecipe supports loss=losses.DPO(beta=...) in v0; '{kind}' needs a custom loop."
        )
    beta = 0.1 if beta is None else float(beta)
    if not math.isfinite(beta) or beta <= 0:
        raise RecipeConfigError("DPO beta must be a positive number.")
    return beta


class DPOTask(TorchTask):
    kind = "dpo"
    metric_name = "preference_accuracy"
    metric_mode = "max"
    artifact_format = "peft_lora"

    def __init__(
        self,
        spec: TrainSpec,
        train: list[dict[str, Any]],
        held_out: list[dict[str, Any]],
        workdir: Path,
        base: BaseArtifact | None = None,
    ) -> None:
        super().__init__(spec, workdir)
        self.beta = resolve_beta(spec.params)
        self.resolved = self.resolve(spec.model, "causal_lm")
        self._template = self.template_revision(self.resolved)
        self.tokenizer = tc.load_tokenizer(self.resolved)
        self.processor = load_processor(self.resolved, tokenizer=self.tokenizer)
        base_lm = self.load_lm(self.resolved, packed=True)
        self.max_len = tc.model_max_len(base_lm, spec)
        # CUDA: a micro-batch's sequences run as one unpadded varlen row (no padding, no mask).
        self.varlen = tc.uses_varlen(base_lm)
        self.truncated = 0
        self.skipped_media_truncated = 0
        self.observed_modalities: set[str] = {"text"}
        # Pairs are encoded as they are read: only their tokens (and media) are kept.
        self.dropped = 0  # _encode_all adds pairs with nothing left to train
        dropped = [0]
        with setup_step("tokenize"):
            self.train_pairs, self.train_media = self._encode_all(
                iter_pairs(train, dropped, rule_version=spec.rule_version)
            )
            self.eval_pairs, self.eval_media = self._encode_all(
                iter_pairs(held_out, dropped, rule_version=spec.rule_version)
            )
        self.dropped += dropped[0]
        if not self.train_pairs:
            raise RecipeDataError(
                "DPO needs preference pairs: records with non-empty, different 'chosen' and 'rejected' "
                "(or grad.trajectory/1 records sharing a group_id with role chosen/rejected)."
            )
        if self.dropped:
            self.warnings.append(f"{self.dropped} records were not usable as preference pairs and were dropped.")
        self.model, self.lora = self.lora_model(base_lm, self.resolved, base)
        self.lm = tc.base_causal_lm(self.model)
        self.init_optimizer(self.model)
        self.pad_id = int(self.tokenizer.pad_token_id)
        self._ref_cache: dict[tuple[str, int], tuple[float, float]] = {}
        # The reference model is the starting point: the base model with the adapter
        # disabled, or the starting artifact's adapter, scored before any update.
        self.reference_model = "base model (adapter disabled)"
        if base is not None:
            self.reference_model = f"starting artifact {base.artifact_id}"
            with setup_step("reference"):
                self._score_reference("train", self.train_pairs, self.train_media)
                self._score_reference("eval", self.eval_pairs, self.eval_media)

    def _render_side(self, prompt: list[dict[str, Any]], completion: list[dict[str, Any]], rid: str) -> Any:
        messages = [{**m, "train": False} if m.get("role") == "assistant" else dict(m) for m in prompt]
        messages += [{**m, "train": True} for m in completion]
        return self.render(messages, rid)

    def _encode_all(
        self, pairs: Iterable[Pair]
    ) -> tuple[list[tuple[Any, Any]], list[tuple[tuple[MediaItem, ...], tuple[MediaItem, ...]]]]:
        """Each pair's (chosen, rejected) tokens and parallel media, ENCODE_BATCH pairs per tokenizer
        call for text-only pairs; multimodal pairs expand placeholders individually. A pair with nothing
        left to train on either side (or whose media would be truncated) is dropped."""
        out: list[tuple[Any, Any]] = []
        media_out: list[tuple[tuple[MediaItem, ...], tuple[MediaItem, ...]]] = []
        text_rendered: list[Any] = []

        def flush_text() -> None:
            if not text_rendered:
                return
            toks = self.tokenize_batch(text_rendered, self.max_len)
            for c, r in zip(toks[0::2], toks[1::2]):
                self.truncated += int(c.truncated) + int(r.truncated)
                if not (c.trained[1:].any() and r.trained[1:].any()):
                    self.dropped += 1
                    continue
                out.append(((c.input_ids, c.trained), (r.input_ids, r.trained)))
                media_out.append(((), ()))
            text_rendered.clear()

        for prompt, chosen, rejected, rid in pairs:
            c_ren = self._render_side(prompt, chosen, rid)
            r_ren = self._render_side(prompt, rejected, rid)
            if c_ren.media or r_ren.media:
                flush_text()
                try:
                    c_tok = tokenize_multimodal(c_ren, self.processor, self.tokenizer, max_len=self.max_len)
                    r_tok = tokenize_multimodal(r_ren, self.processor, self.tokenizer, max_len=self.max_len)
                except MediaTruncationError:
                    self.skipped_media_truncated += 1
                    self.dropped += 1
                    continue
                self.truncated += int(c_tok.truncated) + int(r_tok.truncated)
                if not (c_tok.trained[1:].any() and r_tok.trained[1:].any()):
                    self.dropped += 1
                    continue
                for m in (*c_tok.media, *r_tok.media):
                    self.observed_modalities.add(m.kind)
                out.append(((c_tok.input_ids, c_tok.trained), (r_tok.input_ids, r_tok.trained)))
                media_out.append((c_tok.media, r_tok.media))
            else:
                text_rendered.append(c_ren)
                text_rendered.append(r_ren)
                if len(text_rendered) >= 2 * ENCODE_BATCH:
                    flush_text()
        flush_text()
        return out, media_out

    def num_train_items(self) -> int:
        return len(self.train_pairs)

    def item_tokens(self, index: int) -> int:
        c, r = self.train_pairs[index]
        return len(c[0]) + len(r[0])

    def _sequence_logps(
        self,
        sequences: list[tuple[np.ndarray, np.ndarray]],
        media: list[tuple[MediaItem, ...]] | None = None,
    ) -> torch.Tensor:
        seq_media = media if media is not None else [() for _ in sequences]
        has_media = any(seq_media)
        if self.varlen and not has_media:
            batch = tc.collate_packed(
                [list(range(len(sequences)))],
                sequences,
                self.pad_id,
                self.device,
                varlen=True,
            )
            losses, seg, _ = tc.packed_token_losses(self.lm, batch)
            return torch.zeros(len(sequences), device=self.device).index_add(0, seg, -losses)
        batch = tc.collate_packed(
            [[i] for i in range(len(sequences))],
            sequences,
            self.pad_id,
            self.device,
            varlen=False,
        )
        if has_media:
            mm_inputs = build_mm_inputs(
                self.processor,
                self.lm,
                batch.input_ids,
                seq_media,
                device=self.device,
            )
            batch = replace(batch, mm_inputs=mm_inputs)
        losses, seg, _ = tc.packed_token_losses(self.lm, batch)
        return torch.zeros(len(sequences), device=self.device).index_add(0, seg, -losses)

    def _chunks(
        self,
        indices: Any,
        pairs: list[Any],
        media: list[tuple[tuple[MediaItem, ...], tuple[MediaItem, ...]]],
    ) -> list[list[int]]:
        """Micro-batches of pairs within ``micro_batch_tokens``: their tokens (varlen, text-only),
        else their padded size (two sequences per pair, padded to the longest, plus media caps)."""
        idx_list = list(indices)
        has_media = any(media[i][0] or media[i][1] for i in idx_list)
        if self.varlen and not has_media:
            lengths = [len(c[0]) + len(r[0]) for c, r in pairs]
            return tc.chunk_by_tokens(idx_list, lengths, self.micro_batch_tokens, padded=False)
        lengths = [max(len(c[0]), len(r[0])) for c, r in pairs]
        budget = max(1, self.micro_batch_tokens // 2)
        if not has_media:
            return tc.chunk_by_tokens(idx_list, lengths, budget)
        media_counts = [
            (
                sum(1 for m in (*cm, *rm) if m.kind == "image"),
                sum(1 for m in (*cm, *rm) if m.kind == "audio"),
            )
            for cm, rm in media
        ]
        groups = group_mm_rows([[i] for i in idx_list], lengths, media_counts, budget)
        return [[row[0] for row in grp] for grp in groups]

    def _score_reference(
        self,
        split: str,
        pairs: list[Any],
        media: list[tuple[tuple[MediaItem, ...], tuple[MediaItem, ...]]],
    ) -> None:
        for chunk in self._chunks(range(len(pairs)), pairs, media):
            self._reference(split, chunk, pairs, media, adapter=True)

    def _reference(
        self,
        split: str,
        indices: list[int],
        pairs: list[Any],
        media: list[tuple[tuple[MediaItem, ...], tuple[MediaItem, ...]]],
        *,
        adapter: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        missing = [i for i in indices if (split, i) not in self._ref_cache]
        if missing:
            seqs = [s for i in missing for s in pairs[i]]
            seq_media = [m for i in missing for m in media[i]]
            with torch.no_grad(), contextlib.nullcontext() if adapter else self.model.disable_adapter():
                logps = self._sequence_logps(seqs, seq_media).tolist()
            for k, i in enumerate(missing):
                self._ref_cache[(split, i)] = (logps[2 * k], logps[2 * k + 1])
        ref = [self._ref_cache[(split, i)] for i in indices]
        return (
            torch.tensor([r[0] for r in ref], device=self.device),
            torch.tensor([r[1] for r in ref], device=self.device),
        )

    def _run(self, split: str, indices: list[int], *, grad: bool) -> dict[str, float]:
        pairs = self.train_pairs if split == "train" else self.eval_pairs
        media = self.train_media if split == "train" else self.eval_media
        n = len(indices)
        totals = {"loss": 0.0, "margin": 0.0, "accuracy": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0}
        for chunk in self._chunks(indices, pairs, media):
            ref_c, ref_r = self._reference(split, chunk, pairs, media)
            with torch.set_grad_enabled(grad):
                seqs = [s for i in chunk for s in pairs[i]]
                seq_media = [m for i in chunk for m in media[i]]
                logps = self._sequence_logps(seqs, seq_media)
                pol_c, pol_r = logps[0::2], logps[1::2]
                losses, margins = dpo_loss(pol_c, pol_r, ref_c, ref_r, self.beta)
                loss = losses.sum() / n
                if grad:
                    loss.backward()
            totals["loss"] += float(loss.detach())
            totals["margin"] += float(margins.detach().sum()) / n
            totals["accuracy"] += float((margins.detach() > 0).float().sum()) / n
            totals["chosen_reward"] += float((self.beta * (pol_c - ref_c)).detach().sum()) / n
            totals["rejected_reward"] += float((self.beta * (pol_r - ref_r)).detach().sum()) / n
        return totals

    def accumulate(self, indices: list[int]) -> dict[str, float]:
        t = self._run("train", indices, grad=True)
        return {
            "loss": t["loss"],
            "reward_margin": t["margin"],
            "reward_accuracy": t["accuracy"],
            "chosen_reward": t["chosen_reward"],
            "rejected_reward": t["rejected_reward"],
        }

    def evaluate(self) -> EvalResult | None:
        if not self.eval_pairs:
            return None
        t = self._run("eval", list(range(len(self.eval_pairs))), grad=False)
        return EvalResult(
            score=t["accuracy"],
            metrics={"eval_loss": t["loss"], "eval_reward_margin": t["margin"]},
        )

    def export(self, directory: Path, params: dict[str, Any] | None = None) -> None:
        tc.export_peft_adapter(self.model, directory, self.resolved, state_dict=params)

    def manifest(self) -> dict[str, Any]:
        return {
            **self.base_manifest(self.resolved),
            "loss": {"kind": "dpo", "beta": self.beta},
            "reference_model": self.reference_model,
            "max_seq_len": self.max_len,
            "adapter": {**self.lora, "kind": "lora"},
            "modalities": [m for m in ("text", "image", "audio") if m in self.observed_modalities],
        }

    def final_report(self) -> dict[str, Any]:
        result = self.evaluate()
        warnings = [] if result else ["No held-out pairs: preference_accuracy is null."]
        if self.skipped_media_truncated:
            warnings.append(
                f"{self.skipped_media_truncated} multimodal pairs exceeded max_seq_len {self.max_len} "
                "and could not be truncated without splitting media tokens, so they were skipped."
            )
        report: dict[str, Any] = {
            "preference_accuracy": None if result is None else result.score,
            "eval_loss": None if result is None else result.metrics["eval_loss"],
            "reward_margin": None if result is None else result.metrics["eval_reward_margin"],
            "beta": self.beta,
            "train_pairs": len(self.train_pairs),
            "eval_pairs": len(self.eval_pairs),
            "dropped_records": self.dropped,
            "skipped_media_truncated": self.skipped_media_truncated,
            "truncated": self.truncated,
            "warnings": warnings,
        }
        return report


class DPORunner(RecipeRunner):
    kind = "dpo"
    continues_adapters = True

    def split_strategy(self, spec: TrainSpec) -> str:
        # Keep both sides of a pair together: by_group falls back to session_id, then id.
        return "by_group" if spec.split.strategy == "by_session" else spec.split.strategy

    def build_task(self, spec, train, held_out, workdir, base):  # type: ignore[no-untyped-def]
        return DPOTask(spec, train, held_out, workdir, base)
