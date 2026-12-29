"""Execution policies shared by recipe training and interactive LoRA sessions.

Keep device probing in torch_common so a platform backend has one place to
implement dtype, autocast, kernel selection and RNG capture.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

from ..config import OptimizerSpec
from ..errors import RecipeConfigError
from ..models import ResolvedModel
from . import torch_common as tc


@dataclass(frozen=True)
class DeviceBackend:
    device: torch.device

    def sample_budget(self, micro_batch_tokens: int) -> int:
        large = self.device.type == "cuda" and torch.cuda.get_device_properties(self.device).total_memory >= 60 * 2**30
        return (8 if large else 4) * micro_batch_tokens

    def checkpointing(self, override: bool | None) -> bool:
        return self.device.type != "cpu" if override is None else override


@dataclass(frozen=True)
class AdapterPrecision:
    """One precision per loaded model, independent of which prompts survive filtering."""

    device: torch.device
    bf16: bool = False

    @classmethod
    def configure(cls, device: torch.device, lm: Any, lora: dict[str, Any], *, sample_only: bool) -> AdapterPrecision:
        if (
            not sample_only
            and tc.nvidia(device)
            and getattr(lm.config, "model_type", None) in ("qwen3", "qwen3_5")
            and not getattr(lm, "is_loaded_in_4bit", False)
            and lm.dtype == torch.bfloat16
            and not lora.get("train_multimodal_projector")
        ):
            from . import lora_kernels, qwen_kernels

            if lm.config.model_type == "qwen3_5":
                qwen_kernels.install(lm)
            lora_kernels.install(lm)
            return cls(device, bf16=True)
        return cls(device)

    def autocast(self) -> Any:
        return tc.autocast(self.device) if self.bf16 else nullcontext()

    def adapter_casts(self, model: Any) -> Any:
        # Keep PEFT's FP32 adapter weights. Autocast handles projections,
        # including checkpoint replay after the forward autocast scope exits.
        if not self.bf16:
            return nullcontext()
        from peft.helpers import disable_input_dtype_casting

        return disable_input_dtype_casting(model)


class LoraStrategy:
    """Full precision or bf16 base with trainable PEFT adapters and AdamW."""

    def load(self, resolved: ResolvedModel, backend: DeviceBackend, *, packed: bool) -> Any:
        return tc.load_causal_lm(resolved, backend.device, packed=packed)

    def attach(
        self,
        base: Any,
        resolved: ResolvedModel,
        adapter: dict[str, Any],
        directory: Path | None,
        checkpointing: bool,
        *,
        sample_only: bool = False,
    ) -> tuple[Any, dict[str, Any]]:
        if directory is not None:
            return tc.load_lora(base, directory, adapter, resolved, checkpointing)
        if sample_only:
            return base, tc.lora_settings(adapter)
        model = tc.apply_lora(base, adapter, checkpointing)
        return model, tc.applied_lora_settings(model, adapter)

    def optimizer(
        self, params: Iterable[torch.nn.Parameter], lr: float = 0.0, opt: OptimizerSpec = OptimizerSpec()
    ) -> torch.optim.Optimizer:
        return tc.adamw(params, lr, opt)


class Nf4Strategy(LoraStrategy):
    """Keep the base frozen in 4-bit NF4. Optimizer and exported adapters stay standard LoRA."""

    def __init__(self, backend: DeviceBackend) -> None:
        if not tc.nvidia(backend.device):
            raise RecipeConfigError("QLoRA requires an NVIDIA CUDA device. Remove --qlora to train with standard LoRA.")
        try:
            import bitsandbytes  # noqa: F401
        except (ImportError, OSError) as exc:
            raise RecipeConfigError("QLoRA requires bitsandbytes. Install requirements-nf4.lock on the CUDA runtime.") from exc

    def load(self, resolved: ResolvedModel, backend: DeviceBackend, *, packed: bool) -> Any:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=tc.pick_dtype(backend.device),
        )
        model = tc.load_causal_lm(resolved, backend.device, packed=packed, quantization_config=config)
        if not getattr(model, "is_loaded_in_4bit", False):
            raise RecipeConfigError("QLoRA requires a 4-bit base, but this model did not load in 4-bit mode.")
        # apply_lora owns the checkpointing policy, including non-reentrant checkpointing.
        return prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)


class SingleDevice:
    """One local parameter set participates in each step and checkpoint."""

    def step(self, optimizer, params, lr, grad_clip):
        return tc.optimizer_step(optimizer, list(params.values()), lr, grad_clip)

    def snapshot(self, params, optimizer) -> dict[str, Any]:
        return {
            "params": {n: p.detach().to("cpu", copy=True) for n, p in params.items()},
            "optimizer": tc.to_cpu(optimizer.state_dict()),
            "rng": tc.rng_state(),
        }


@dataclass(frozen=True)
class TorchRuntime:
    backend: DeviceBackend
    adapter: LoraStrategy = LoraStrategy()
    distribution: SingleDevice = SingleDevice()

    @classmethod
    def for_device(cls, device: torch.device | None = None, *, quantization: str | None = None) -> TorchRuntime:
        backend = DeviceBackend(device or tc.pick_device())
        if quantization == "nf4":
            return cls(backend, Nf4Strategy(backend))
        if quantization is not None:
            raise RecipeConfigError("adapter.quantization must be 'nf4'.")
        return cls(backend)
