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
from ..losses import CrossEntropy, Datum
from ..multimodal import MediaItem, tokenize_multimodal
from ..runner_types import BaseArtifact
from .base import RecipeRunner
from .sft_examples import SFTExamples


class SFTTask(SFTExamples, TorchTask):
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
        self.prepare_examples(train, held_out)

    def encode_media(self, chat):
        return tokenize_multimodal(chat, self.engine.processor, self.tokenizer, max_len=self.max_len)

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

    def evaluate_batch(self, examples, media):
        return self._losses(examples, media, grad=False)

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


class SFTRunner(RecipeRunner):
    kind = "sft"
    continues_adapters = True

    def build_task(self, spec, train, held_out, workdir, base):  # type: ignore[no-untyped-def]
        return SFTTask(spec, train, held_out, workdir, base)
