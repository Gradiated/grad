"""Model-local fast path for vanilla LoRA on frozen bf16 projections."""

from __future__ import annotations

from types import MethodType
from typing import Any

import torch

from . import torch_common as tc


def install(model: torch.nn.Module) -> None:
    from peft.tuners.lora.layer import Linear

    def project(layer: Any, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        # Keep PEFT in charge of adapter routing, variants and merged weights.
        if (
            args or kwargs or x.ndim < 2 or x.dtype != torch.bfloat16
            or not tc.nvidia(x.device) or not torch.is_autocast_enabled(x.device.type)
            or torch.get_autocast_dtype(x.device.type) != torch.bfloat16
            or layer.cast_input_dtype_enabled or layer.disable_adapters or layer.merged
            or len(layer.active_adapters) != 1
        ):
            return Linear.forward(layer, x, *args, **kwargs)
        name = layer.active_adapters[0]
        if name not in layer.lora_B or name in layer.lora_variant:
            return Linear.forward(layer, x)
        up = layer.lora_B[name]
        if not tc.plain_linear(up) or up.bias is not None or not tc.plain_linear(layer.base_layer):
            return Linear.forward(layer, x)

        # Fuse the scale and residual into the second projection. Autocast
        # and autograd own the casts and gradients of both FP32 parameters.
        base = layer.base_layer(x)
        hidden = layer.lora_A[name](layer.lora_dropout[name](x))
        return torch.addmm(
            base.flatten(0, -2), hidden.flatten(0, -2), up.weight.T, alpha=layer.scaling[name],
        ).view_as(base)

    for layer in model.modules():
        if (
            type(layer) is Linear and "forward" not in vars(layer)
            and tc.plain_linear(layer.base_layer) and not layer.base_layer.weight.requires_grad
        ):
            layer.forward = MethodType(project, layer)
