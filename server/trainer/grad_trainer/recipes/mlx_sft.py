"""Local MLX LoRA for text SFT. The shared Grad loop owns ordering, LR, resume and selection."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.utils import load_model, quantize_model
import numpy as np

from ..backends.lora import lora_settings
from ..backends.text import ChatEncoding, load_tokenizer
from ..errors import RecipeConfigError, RecipeDataError
from ..models import describe_model, resolve_model
from .base import RecipeRunner
from .sft_examples import SFTExamples


def peft_weights(parameters):
    """MLX uses x @ A @ B, PEFT stores the two linear maps transposed."""
    out = {}
    for key, tensor in tree_flatten(parameters):
        layer, name = key.rsplit(".", 1)
        if not layer.startswith("language_model.model.layers.") or name not in ("lora_a", "lora_b"):
            raise RecipeConfigError(f"Unexpected MLX adapter tensor {key}")
        layer = layer.removeprefix("language_model.model.")
        out[f"base_model.model.model.language_model.{layer}.lora_{name[-1].upper()}.weight"] = mx.contiguous(tensor.T)
    return out


def supervised_loss(project, hidden, labels, chunk=128):
    """Bound the vocabulary projection for long replies, retaining only hidden states."""

    def score(states, targets):
        targets = mx.stop_gradient(targets)
        logits = project(states).astype(mx.float32)
        return nn.losses.cross_entropy(logits, targets, reduction="sum"), (logits.argmax(-1) == targets).sum()

    count = labels.size
    run = mx.checkpoint(score) if count > chunk else score
    loss = hits = 0
    for start in range(0, count, chunk):
        part, correct = run(hidden[start : start + chunk], labels[start : start + chunk])
        loss = loss + part
        hits = hits + correct
    return loss / count, hits


class MLXSFTTask(SFTExamples, ChatEncoding):
    def __init__(self, spec, train, held_out):
        self.spec = spec
        self.warnings = []
        self.resolved = resolve_model(spec.model)
        self._template = spec.template_revision or self.resolved.template_revision
        self.tokenizer = load_tokenizer(self.resolved)
        self.lora = lora_settings(spec.adapter)
        self.model, config = load_model(self.resolved.path, lazy=True)
        if bits := spec.raw.get("mlx_bits"):
            if bits not in (4, 8):
                raise RecipeConfigError("MLX LoRA supports 4-bit or 8-bit frozen weights.")
            self.model, config = quantize_model(self.model, config, group_size=64, bits=bits)
        if config["model_type"] != "qwen3_5":
            raise RecipeConfigError("MLX SFT requires Qwen3.5 text layers.")
        limit = config["text_config"]["max_position_embeddings"]
        self.max_len = min(spec.max_seq_len or limit, limit)
        self.prepare_examples(train, held_out)
        mx.random.seed(spec.seed)
        self.model.freeze()
        rank = self.lora["rank"]
        targets = set(self.lora["target_modules"])
        layers = [
            (key, LoRALinear.from_base(layer, r=rank, scale=self.lora["alpha"] / rank))
            for key, layer in self.model.named_modules()
            if key.startswith("language_model.model.layers.")
            and isinstance(layer, (nn.Linear, nn.QuantizedLinear))
            and key.rsplit(".", 1)[-1] in targets
        ]
        if targets != {key.rsplit(".", 1)[-1] for key, _ in layers}:
            raise RecipeConfigError("MLX could not attach all requested LoRA targets.")
        self.model.update_modules(tree_unflatten(layers))
        self.model.train()
        opt = spec.optimizer
        self.optimizer = optim.AdamW(
            spec.lr, betas=list(opt.betas), eps=opt.eps, weight_decay=opt.weight_decay, bias_correction=True
        )
        self.backward = nn.value_and_grad(self.model, self.loss)

    def encode_media(self, chat):
        raise RecipeDataError("MLX SFT supports text only. Use the default training engine for media.")

    def loss(self, ids, positions):
        # Project only supervised positions. Prompt tokens still participate in attention.
        lm = self.model.language_model
        hidden = lm.model(ids[None, :-1])[0, positions]
        project = lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
        return supervised_loss(project, hidden, ids[positions + 1])

    def evaluate_batch(self, examples, media):
        metrics, _ = self._batch(examples, grad=False)
        return metrics

    def _batch(self, examples, *, grad):
        # One record per microbatch, with the same reduction as a single logical batch.
        counts = [int(mask[1:].sum()) for _, mask in examples]
        total = sum(counts)
        loss_sum = correct = 0.0
        accumulated = None
        for (ids, mask), count in zip(examples, counts, strict=True):
            weight = 1 / len(counts) if self.spec.reduction == "per_example" else count / total
            args = mx.array(ids), mx.array(np.flatnonzero(mask[1:]).astype(np.int32))
            if grad:
                (loss, hits), gradients = self.backward(*args)
                scaled = tree_map(lambda g: g * weight, gradients)
                accumulated = scaled if accumulated is None else tree_map(mx.add, accumulated, scaled)
                mx.eval(accumulated)
            else:
                loss, hits = self.loss(*args)
            loss_sum += weight * loss.item()
            correct += hits.item()
        return (loss_sum, correct / total, total), accumulated

    def train_step(self, indices, lr):
        (loss, accuracy, trained), accumulated = self._batch([self.train_examples[i] for i in indices], grad=True)
        gradients, norm = optim.clip_grad_norm(accumulated, self.spec.optimizer.grad_clip or float("inf"))
        self.optimizer.learning_rate = lr
        self.optimizer.update(self.model, gradients)
        mx.eval(self.model.trainable_parameters(), self.optimizer.state, norm)
        return {"loss": loss, "token_accuracy": accuracy, "trained_tokens": trained, "grad_norm": norm.item()}

    def save_weights(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(directory / "mlx.safetensors"), dict(tree_flatten(self.model.trainable_parameters())))

    def load_weights(self, directory: Path):
        saved = mx.load(str(directory / "mlx.safetensors"))
        expected = dict(tree_flatten(self.model.trainable_parameters()))
        if saved.keys() != expected.keys() or any(v.shape != expected[k].shape for k, v in saved.items()):
            raise RecipeConfigError("MLX checkpoint does not match the requested adapter.")
        self.model.update(tree_unflatten(list(saved.items())))

    def save_state(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(directory / "adam.safetensors"), dict(tree_flatten(self.optimizer.state)))

    def load_state(self, directory: Path):
        state = mx.load(str(directory / "adam.safetensors"))
        self.optimizer.state = tree_unflatten(list(state.items()))

    def export(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        weights = peft_weights(self.model.trainable_parameters())
        mx.save_safetensors(str(directory / "adapter_model.safetensors"), weights, metadata={"format": "pt"})
        config = dict(
            peft_type="LORA",
            task_type="CAUSAL_LM",
            bias="none",
            inference_mode=True,
            base_model_name_or_path=self.resolved.repo,
            revision=self.resolved.revision,
            r=self.lora["rank"],
            lora_alpha=self.lora["alpha"],
            target_modules=self.lora["target_modules"],
            exclude_modules=r"(?!model\.language_model\.).*",
            lora_dropout=0.0,
        )
        (directory / "adapter_config.json").write_text(json.dumps(config))

    def manifest(self):
        return {
            **describe_model(self.resolved),
            "template_revision": self._template,
            "versions": {k: version(k) for k in ("mlx", "mlx-lm", "transformers")},
            "thinking": self.spec.thinking,
            "train_on": self.spec.train_on,
            "preserve_thinking": self.spec.preserve_thinking,
            "reduction": self.spec.reduction,
            "adapter": {**self.lora, "kind": "lora", "merge_on_export": False},
            "modalities": ["text"],
            "max_seq_len": self.max_len,
            "packing": "unpadded",
            "deployable": True,
        }


class MLXSFTRunner(RecipeRunner):
    kind = "sft"
    backend = "mlx"

    def build_task(self, spec, train, held_out, workdir, base):
        return MLXSFTTask(spec, train, held_out)
