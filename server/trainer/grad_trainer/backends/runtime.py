"""Execution policies shared by recipe training and interactive LoRA sessions.

Keep device probing in torch_common so a platform backend has one place to
implement dtype, autocast, kernel selection and RNG capture.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

from ..config import OptimizerSpec
from ..models import ResolvedModel
from . import torch_common as tc


@dataclass(frozen=True)
class DeviceBackend:
    device: torch.device

    def sample_budget(self, micro_batch_tokens: int) -> int:
        large = self.device.type == "cuda" and torch.cuda.get_device_properties(self.device).total_memory >= 60 * 2**30
        return (8 if large else 4) * micro_batch_tokens

    def checkpointing(self, override: bool | None) -> bool:
        return self.device.type == "cuda" if override is None else override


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
    def for_device(cls, device: torch.device | None = None) -> TorchRuntime:
        return cls(DeviceBackend(device or tc.pick_device()))
