"""Model-local FLA kernels for Qwen3.5 training."""

from __future__ import annotations

import importlib.util
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F

from .torch_common import nvidia


# Small projections are already fast with cuDNN. On H200 the crossover
# was between 24 and 32 million bf16 elements across the two head layouts.
_MIN_ELEMENTS = 32 * 1024 * 1024
_BOUNDARY_KEYS = ("cu_seqlens", "cu_seq_lens_q", "cu_seq_lens_k", "seq_idx", "position_ids")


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
            or any(kwargs.get(k) is not None for k in _BOUNDARY_KEYS)
        ):
            return self.original(conv1d, hidden_states, cache, layer_idx, activation=activation, **kwargs)
        # FLA consumes [batch, time, channels] directly from the QKV projection.
        # Keep the bf16 rounding boundary before SiLU, as in the reference path.
        out, _ = self.kernel(hidden_states.transpose(1, 2), conv1d.weight.squeeze(1), conv1d.bias)
        return F.silu(out).transpose(1, 2)


def _install_norms(model: torch.nn.Module) -> None:
    try:
        from fla.modules.norm.fused_norm_gate import rms_norm_gated
        from fla.modules.norm.layernorm import rms_norm
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5RMSNormGated
    except (ImportError, OSError):
        return

    def enabled(layer: Any, x: torch.Tensor) -> bool:
        # Without checkpointing the frozen base can stay in eval mode. With
        # checkpointing the first training pass runs without gradients.
        return (
            (layer.training or torch.is_grad_enabled())
            and torch.is_autocast_enabled("cuda")
            and nvidia(x.device)
            and x.dtype == torch.bfloat16
            and not layer.weight.requires_grad
        )

    def norm(layer: Any, x: torch.Tensor) -> torch.Tensor:
        if not enabled(layer, x):
            return Qwen3_5RMSNorm.forward(layer, x)
        # Qwen stores an offset from one, unlike the gated norm below.
        return rms_norm(x, layer.weight.float() + 1.0, None, eps=layer.eps)

    def gated(layer: Any, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if not enabled(layer, hidden_states) or gate.dtype != hidden_states.dtype or layer.activation != "silu":
            return Qwen3_5RMSNormGated.forward(layer, hidden_states, gate)
        return rms_norm_gated(hidden_states, gate, layer.weight, None, eps=layer.variance_epsilon)

    # Keep module identity, hooks and parameter names intact for PEFT exports.
    forwards = {Qwen3_5RMSNorm: norm, Qwen3_5RMSNormGated: gated}
    for layer in model.modules():
        if type(layer) in forwards and "forward" not in vars(layer):
            layer.forward = MethodType(forwards[type(layer)], layer)


def install(model: torch.nn.Module) -> None:
    _install_norms(model)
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
