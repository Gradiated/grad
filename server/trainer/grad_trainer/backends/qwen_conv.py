"""Use the installed FLA convolution on uncached Qwen3.5 training batches."""

from __future__ import annotations

import importlib.util
from typing import Any

import torch
import torch.nn.functional as F

from .torch_common import nvidia


# Small projections are already fast with cuDNN. On H200 the crossover
# was between 24 and 32 million bf16 elements across the two head layouts.
_MIN_ELEMENTS = 32 * 1024 * 1024


class _TrainingConv(torch.nn.Module):
    def __init__(self, original: torch.nn.Module, kernel: Any):
        super().__init__()
        self.original = original
        self.kernel = kernel

    def forward(
        self, conv1d: torch.nn.Conv1d, hidden_states: torch.Tensor, cache: Any, layer_idx: int,
        activation: str | None = None, **kwargs: Any,
    ) -> torch.Tensor:
        if (
            cache is not None
            or hidden_states.numel() < _MIN_ELEMENTS
            or activation != "silu"
            or hidden_states.dtype != torch.bfloat16
            or not nvidia(hidden_states.device)
            or type(conv1d) is not torch.nn.Conv1d
            or conv1d.kernel_size != (4,)
            or conv1d.bias is not None
            or conv1d.weight.dtype != hidden_states.dtype
            or conv1d.weight.requires_grad
            or kwargs.get("cu_seqlens") is not None
            or kwargs.get("seq_idx") is not None
        ):
            return self.original(conv1d, hidden_states, cache, layer_idx, activation=activation, **kwargs)
        # FLA consumes [batch, time, channels] directly from the QKV projection.
        # Keep the bf16 rounding boundary before SiLU, as in the reference path.
        out, _ = self.kernel(hidden_states.transpose(1, 2), conv1d.weight.squeeze(1), conv1d.bias)
        return F.silu(out).transpose(1, 2)


def install(model: torch.nn.Module) -> None:
    if importlib.util.find_spec("causal_conv1d") is not None:
        return
    try:
        from fla.modules.causal_conv1d import causal_conv1d
    except (ImportError, OSError):
        return

    # Transformers provides a per-layer dispatch table through use_kernelized_func.
    # Leave other models and versions without this extension point alone.
    for layer in model.modules():
        funcs = getattr(layer, "_kernel_funcs", None)
        if not isinstance(funcs, dict):
            continue
        original = funcs.get("causal_conv1d_forward")
        if original is not None and not isinstance(original, _TrainingConv):
            funcs["causal_conv1d_forward"] = _TrainingConv(original, causal_conv1d)
