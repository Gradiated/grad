"""SFT: LoRA on a causal LM with assistant-only, thinking-aware loss masks and packing.

On CUDA the examples of an optimizer batch are packed: a micro-batch is one unpadded row cut
at example boundaries for varlen flash attention, each example with its own position ids, so
no token attends across examples. Models whose layers can't be cut that way (linear
attention, see ``torch_common.packable``) and CPU runs train one example per padded row.
``reduction="per_example"`` averages the loss within each example and then
over the batch; ``"per_token"`` averages over every trained token in the batch. Both are
normalized over the whole optimizer batch, so micro-batching (gradient accumulation) gives
the same gradient as one big batch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..backends import torch_common as tc
from ..backends.torch_task import TorchTask
from ..config import TrainSpec
from ..engine import AdamW, LoraEngine
from ..errors import RecipeDataError
from ..losses import CrossEntropy, Datum
from ..multimodal import MediaItem, MediaTruncationError, tokenize_multimodal
from ..runner_types import BaseArtifact
from ..telemetry import setup_step
from ..trainer import EvalResult
from .base import RecipeRunner
from .data import record_id, record_messages


# Chats per tokenizer call: large enough to keep every core busy, small enough that the
# batch's Python token lists stay a few MB.
ENCODE_BATCH = 256

_PUBLIC_STAT_KEYS = (
    "skipped_no_messages",
    "skipped_no_trained_tokens",
    "skipped_media_truncated",
    "truncated",
)


def _empty_encode_stats() -> dict[str, int]:
    return {
        "skipped_no_messages": 0,
        "skipped_no_trained_tokens": 0,
        "skipped_truncated_no_trained_tokens": 0,
        "skipped_media_truncated": 0,
        "truncated": 0,
    }


def _no_train_examples_message(
    train_records: int,
    stats: dict[str, int],
    *,
    max_len: int,
    train_on: str,
) -> str:
    """Format an actionable, content-free error when all training split records are skipped."""
    prefix = "SFT needs at least one training record with a trained assistant turn."
    if train_records == 0:
        return (
            f"{prefix} Training split has 0 records (max_seq_len={max_len}, train_on='{train_on}'). "
            "Provide training records with user and assistant turns or lower eval_fraction."
        )

    no_messages = stats["skipped_no_messages"]
    no_trained = stats["skipped_no_trained_tokens"]
    truncated_no_trained = stats["skipped_truncated_no_trained_tokens"]
    untruncated_no_trained = no_trained - truncated_no_trained
    media_truncated = stats["skipped_media_truncated"]
    truncated = stats["truncated"]

    counts = [
        f"skipped_no_messages={no_messages}",
        f"skipped_no_trained_tokens={no_trained}",
        f"truncated={truncated}",
    ]
    if media_truncated:
        counts.append(f"skipped_media_truncated={media_truncated}")

    missing_turns = no_messages + untruncated_no_trained
    truncation_skips = truncated_no_trained + media_truncated

    reasons: list[str] = []
    guidance: list[str] = []
    if truncation_skips:
        reasons.append(
            f"{truncation_skips} record(s) may have lost all trained tokens to truncation at max_seq_len={max_len}"
        )
        guidance.append(
            f"increase max_seq_len above {max_len} or shorten prompts/inputs so assistant turns fit within the sequence limit"
        )
    if missing_turns:
        if truncation_skips:
            reasons.append(f"{missing_turns} record(s) had missing prompt or trained assistant turns")
        else:
            reasons.append(
                f"all {missing_turns} record(s) had missing prompt or trained assistant turns (not caused by truncation)"
            )
        guidance.append(
            f"ensure training records include prompt and non-empty assistant turns matching train_on='{train_on}'"
        )

    summary = (
        f"Training split tokenization skipped all {train_records} records "
        f"(max_seq_len={max_len}, train_on='{train_on}'; {', '.join(counts)})."
    )
    cause = f" Likely cause: {'; '.join(reasons)}."
    recovery = f" To fix: {'; or '.join(guidance)}."
    return f"{prefix} {summary}{cause}{recovery}"


class SFTTask(TorchTask):
    kind = "sft"
    metric_name = "eval_loss"
    metric_mode = "min"

    def __init__(
        self,
        spec: TrainSpec,
        train: list[dict[str, Any]],
        held_out: list[dict[str, Any]],
        workdir: Path,
        base: BaseArtifact | None = None,
    ) -> None:
        super().__init__(spec, workdir)
        self.resolved = self.resolve(spec.model, "causal_lm")
        self._template = self.template_revision(self.resolved)
        # The forward, backward and optimizer steps are the engine's, shared with trainer
        # sessions: a recipe step and a hand-written cross_entropy step are the same numbers.
        self.engine = LoraEngine.load(
            spec.model,
            spec.adapter,
            device=self.device,
            runtime=self.runtime,
            seed=spec.seed,
            adapter_dir=None if base is None else base.directory,
            gradient_checkpointing=tc.use_gradient_checkpointing(spec, self.device),
            micro_batch_tokens=spec.micro_batch_tokens,
            max_seq_len=spec.max_seq_len,
            template_revision=self._template,
            resolved=self.resolved,
        )
        self.tokenizer = self.engine.tokenizer
        self.model, self.lm, self.lora = self.engine.model, self.engine.lm, self.engine.lora
        self.params, self.optimizer = self.engine.params, self.engine.optimizer
        self.micro_batch_tokens = self.engine.micro_batch_tokens
        self.max_len, self.varlen = self.engine.max_len, self.engine.varlen
        self.merge = bool(spec.adapter.get("merge_on_export", False))
        if self.merge:
            tc.check_merged_export_fits(self.lm)
        self.stats = {key: 0 for key in _PUBLIC_STAT_KEYS}
        self.observed_modalities: set[str] = {"text"}
        with setup_step("tokenize"):
            self.train_examples, self.train_media, train_stats = self._encode(train)
            if not self.train_examples:
                raise RecipeDataError(
                    _no_train_examples_message(
                        len(train),
                        train_stats,
                        max_len=self.max_len,
                        train_on=self.spec.train_on,
                    )
                )
            self.eval_examples, self.eval_media, eval_stats = self._encode(held_out)
        for key in _PUBLIC_STAT_KEYS:
            self.stats[key] = train_stats[key] + eval_stats[key]
        self.artifact_format = "peft_lora"

    def _encode(
        self, records: list[dict[str, Any]]
    ) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[MediaItem, ...]], dict[str, int]]:
        out: list[tuple[np.ndarray, np.ndarray]] = []
        media_out: list[tuple[MediaItem, ...]] = []
        stats = _empty_encode_stats()
        text_batch = []

        def flush_text() -> None:
            if not text_batch:
                return
            for chat, tok in zip(text_batch, self.tokenize_batch(text_batch, self.max_len)):
                stats["truncated"] += int(tok.truncated)
                if not tok.trained[1:].any():
                    stats["skipped_no_trained_tokens"] += 1
                    if tok.truncated and bool(chat.trained_text):
                        stats["skipped_truncated_no_trained_tokens"] += 1
                    continue
                out.append((tok.input_ids, tok.trained))
                media_out.append(())
            text_batch.clear()

        for index, rec in enumerate(records):
            messages = record_messages(rec)
            if not messages:
                stats["skipped_no_messages"] += 1
            else:
                chat = self.render(messages, record_id(rec, index), tools=rec.get("tools"))
                if chat.media:
                    flush_text()
                    try:
                        tok = tokenize_multimodal(chat, self.engine.processor, self.tokenizer, max_len=self.max_len)
                    except MediaTruncationError:
                        stats["skipped_media_truncated"] += 1
                        continue
                    stats["truncated"] += int(tok.truncated)
                    if not tok.trained[1:].any():
                        stats["skipped_no_trained_tokens"] += 1
                        if tok.truncated and bool(chat.trained_text):
                            stats["skipped_truncated_no_trained_tokens"] += 1
                        continue
                    for m in tok.media:
                        self.observed_modalities.add(m.kind)
                    out.append((tok.input_ids, tok.trained))
                    media_out.append(tok.media)
                else:
                    text_batch.append(chat)
            if len(text_batch) == ENCODE_BATCH or index == len(records) - 1:
                flush_text()
        return out, media_out, stats

    def num_train_items(self) -> int:
        return len(self.train_examples)

    def item_tokens(self, index: int) -> int:
        return len(self.train_examples[index][0])

    def datums(
        self,
        examples: list[tuple[np.ndarray, np.ndarray]],
        media: list[tuple[MediaItem, ...]] | None = None,
    ) -> list[Datum]:
        """The batch as engine datums: cross-entropy weights for the configured reduction.
        ``per_token`` weighs every trained token 1; ``per_example`` weighs each example's
        trained tokens 1/count, so each example's weights add up to 1."""
        out = []
        media_items = media if media is not None else [() for _ in examples]
        for (ids, mask), ex_media in zip(examples, media_items):
            weights = mask.astype(np.float32)
            weights[:1] = 0.0
            if self.spec.reduction == "per_example":
                weights /= float(weights.sum())
            out.append(Datum(tokens=ids, weights=weights, media=ex_media))
        return out

    def _losses(
        self,
        examples: list[tuple[np.ndarray, np.ndarray]],
        media: list[tuple[MediaItem, ...]],
        *,
        grad: bool,
    ) -> tuple[float, float, int]:
        """Batch loss under the configured reduction (backward when ``grad``): the mean over
        trained tokens (``per_token``, CrossEntropy's default scale) or over examples."""
        scale = 1.0 / len(examples) if self.spec.reduction == "per_example" else None
        stats = self.engine.forward_backward(self.datums(examples, media), CrossEntropy(scale), backward=grad)
        return stats["loss"], stats["token_accuracy"], int(stats["trained_tokens"])

    def accumulate(self, indices: list[int]) -> dict[str, float]:
        loss, accuracy, trained = self._losses(
            [self.train_examples[i] for i in indices],
            [self.train_media[i] for i in indices],
            grad=True,
        )
        return {"loss": loss, "token_accuracy": accuracy, "trained_tokens": float(trained)}

    def train_step(self, indices: list[int], lr: float) -> dict[str, float]:
        stats = self.accumulate(indices)
        opt = self.spec.optimizer
        stats["grad_norm"] = self.engine.optim_step(
            AdamW(lr=lr, beta1=opt.betas[0], beta2=opt.betas[1], eps=opt.eps, weight_decay=opt.weight_decay, grad_clip_norm=opt.grad_clip)
        )
        return stats

    def evaluate(self) -> EvalResult | None:
        if not self.eval_examples:
            return None
        loss_sum = 0.0
        acc_weighted = 0.0
        total = 0
        # Evaluate in chunks of the training batch size; weight chunks so the result is the
        # same per-example (or per-token) mean over the whole eval set.
        chunk = self.spec.batch_size
        for start in range(0, len(self.eval_examples), chunk):
            part = self.eval_examples[start : start + chunk]
            part_media = self.eval_media[start : start + chunk]
            loss, acc, trained = self._losses(part, part_media, grad=False)
            weight = len(part) if self.spec.reduction == "per_example" else trained
            loss_sum += loss * weight
            acc_weighted += acc * trained
            total += trained
        denom = len(self.eval_examples) if self.spec.reduction == "per_example" else total
        return EvalResult(
            score=loss_sum / denom,
            metrics={"eval_token_accuracy": acc_weighted / max(total, 1)},
        )

    def export(self, directory: Path, params: dict[str, Any] | None = None) -> None:
        tc.export_peft_adapter(self.model, directory, self.resolved, state_dict=params)

    def export_final(self, directory: Path) -> None:
        if self.merge:
            tc.export_merged(self.model, self.tokenizer, directory, self.resolved, processor=self.engine.processor)
            self.artifact_format = "merged_safetensors"
        else:
            self.export(directory)

    def manifest(self) -> dict[str, Any]:
        return {
            **self.base_manifest(self.resolved),
            "reduction": self.spec.reduction,
            "max_seq_len": self.max_len,
            "adapter": {
                **self.lora,
                "kind": "lora",
                "merge_on_export": self.merge,
                **({"quantization": "nf4"} if self.spec.adapter.get("quantization") == "nf4" else {}),
            },
            "packing": "varlen" if self.varlen else "padded",
            "modalities": [m for m in ("text", "image", "audio") if m in self.observed_modalities],
        }

    def final_report(self) -> dict[str, Any]:
        result = self.evaluate()
        total = sum(len(e[0]) for e in self.train_examples)
        trained = sum(int(e[1][1:].sum()) for e in self.train_examples)
        report: dict[str, Any] = {
            "eval_loss": None if result is None else result.score,
            "eval_token_accuracy": None if result is None else result.metrics["eval_token_accuracy"],
            "train_examples": len(self.train_examples),
            "eval_examples": len(self.eval_examples),
            "trained_token_fraction": trained / total if total else 0.0,
            **self.stats,
            "warnings": [],
        }
        if result is None:
            report["warnings"].append("No held-out examples: eval_loss is null.")
        if self.stats["skipped_no_messages"]:
            report["warnings"].append(
                f"{self.stats['skipped_no_messages']} records had no prompt and answer to train on and were skipped."
            )
        if self.stats["skipped_no_trained_tokens"]:
            report["warnings"].append(
                f"{self.stats['skipped_no_trained_tokens']} records had no trained tokens left (train_on='{self.spec.train_on}', "
                f"max_seq_len {self.max_len}) and were skipped."
            )
        if self.stats["skipped_media_truncated"]:
            report["warnings"].append(
                f"{self.stats['skipped_media_truncated']} multimodal records exceeded max_seq_len {self.max_len} "
                "and could not be truncated without splitting media tokens, so they were skipped."
            )
        if self.stats["truncated"]:
            report["warnings"].append(
                f"{self.stats['truncated']} records were longer than {self.max_len} tokens and were truncated."
            )
        return report


class SFTRunner(RecipeRunner):
    kind = "sft"
    continues_adapters = True

    def build_task(self, spec, train, held_out, workdir, base):  # type: ignore[no-untyped-def]
        return SFTTask(spec, train, held_out, workdir, base)
