"""Shared base for router and decision models: an LLM backbone (LoRA or frozen) with heads.

The input is the record's prompt rendered with the pinned chat template and the assistant
generation header; the feature is the hidden state of its last token. Heads are float32
linear layers saved to ``<name>_head.safetensors``; the LoRA backbone is a standard PEFT
adapter, so the artifact runs on the base model plus the heads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors.torch import save_file

from ..backends import torch_common as tc
from ..backends.torch_task import TorchTask
from ..config import TrainSpec
from ..errors import RecipeConfigError
from ..multimodal import MediaItem, build_mm_inputs, load_processor


class PooledLMTask(TorchTask):
    head_file = "head.safetensors"
    default_adapter_kind = "lora"
    add_generation_prompt = True
    #: Prompts are text only: no multimodal processor is loaded.
    text_only = False

    def __init__(self, spec: TrainSpec, workdir: Path) -> None:
        super().__init__(spec, workdir)
        self.resolved = self.resolve(spec.model, "causal_lm")
        self._template = self.template_revision(self.resolved)
        self.tokenizer = tc.load_tokenizer(self.resolved)
        self.processor = None if self.text_only else load_processor(self.resolved, tokenizer=self.tokenizer)
        self.base = self.load_base(self.resolved)
        self.max_len = tc.model_max_len(self.base, spec)
        self.hidden_size = int(self.base.config.get_text_config().hidden_size)
        self.pad_id = int(self.tokenizer.pad_token_id)
        self.adapter_kind = spec.adapter.get("kind", self.default_adapter_kind)
        if self.adapter_kind not in ("lora", "frozen_head"):
            raise RecipeConfigError(f"Adapter kind '{self.adapter_kind}' is not supported for {self.kind}.")

    def load_base(self, resolved: Any) -> Any:
        """The backbone: the whole causal LM (its language model is pooled)."""
        return self.load_lm(resolved)

    def build_backbone(self, heads: torch.nn.Module) -> None:
        torch.manual_seed(self.spec.seed)
        if self.adapter_kind == "lora":
            self.model = tc.apply_lora(self.base, self.spec.adapter, tc.use_gradient_checkpointing(self.spec, self.device))
            self.lora = tc.applied_lora_settings(self.model, self.spec.adapter)
        else:
            self.lora = None
            self.base.requires_grad_(False)
            self.model = self.base
        self.lm = tc.base_causal_lm(self.model)
        self.heads = heads.to(self.device)
        container = torch.nn.ModuleDict({"backbone": self.model, "heads": self.heads})
        self.init_optimizer(container)

    def pooled(
        self,
        sequences: list[list[int]],
        *,
        grad: bool,
        media: Sequence[tuple[MediaItem, ...]] | None = None,
    ) -> torch.Tensor:
        ids, mask = tc.padded_batch(sequences, self.pad_id, self.device)
        mm_inputs = (
            build_mm_inputs(self.processor, self.lm, ids, media, device=self.device)
            if media and any(media)
            else {}
        )
        with torch.set_grad_enabled(grad and self.adapter_kind == "lora"):
            hidden = self.lm.model(
                input_ids=ids,
                attention_mask=mask,
                **({"position_ids": None} if mm_inputs else {}),
                **mm_inputs,
            ).last_hidden_state
        return tc.last_token_pool(hidden, mask).float()

    def head_tensors(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().cpu().contiguous() for n, p in self.heads.state_dict().items()}

    def export_backbone(self, directory: Path, params: dict[str, Any] | None = None) -> None:
        """Adapter and heads; ``params`` (a snapshot named like ``self.params``) instead of live weights."""
        directory.mkdir(parents=True, exist_ok=True)
        part = lambda prefix: None if params is None else {k[len(prefix):]: v for k, v in params.items() if k.startswith(prefix)}  # noqa: E731
        if self.adapter_kind == "lora":
            tc.export_peft_adapter(self.model, directory, self.resolved, state_dict=part("backbone."))
        heads = self.head_tensors() if params is None else {**self.head_tensors(), **(part("heads.") or {})}
        save_file({n: t.contiguous() for n, t in heads.items()}, str(directory / self.head_file), metadata={"format": self.artifact_format})

    def chat_template_kwargs(self) -> dict[str, Any]:
        """Use the same template settings for training, render probes and exported bundles."""
        options: dict[str, Any] = {
            "add_generation_prompt": self.add_generation_prompt,
            "enable_thinking": self.spec.thinking != "off",
        }
        if self.spec.preserve_thinking:
            options["preserve_thinking"] = True
        if self.spec.reasoning_effort is not None:
            options["reasoning_effort"] = self.spec.reasoning_effort
        return options

    def backbone_manifest(self) -> dict[str, Any]:
        adapter: dict[str, Any] = {"kind": self.adapter_kind}
        if self.lora:
            adapter.update(self.lora)
        return {
            **self.base_manifest(self.resolved),
            "adapter": adapter,
            "pooling": "last_token",
            "input_format": "chat_template + assistant generation header",
            # How the prompt is rendered and cut: the base model's chat template with these
            # arguments, tokenized without special tokens, keeping the last max_seq_len tokens.
            "chat_template_kwargs": self.chat_template_kwargs(),
            "truncation_side": "left",
            "hidden_size": self.hidden_size,
            "max_seq_len": self.max_len,
        }
