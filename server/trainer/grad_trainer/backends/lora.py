"""LoRA options also used in dependency-free local previews."""

from __future__ import annotations

from typing import Any

from ..errors import RecipeConfigError

DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def lora_settings(adapter: dict[str, Any]) -> dict[str, Any]:
    kind = adapter.get("kind", "lora")
    if kind != "lora":
        raise RecipeConfigError(f"This recipe trains LoRA adapters; adapter kind '{kind}' is not supported.")
    rank = int(adapter.get("rank", 32))
    alpha = int(adapter.get("alpha", 32))
    if rank < 1 or alpha < 1:
        raise RecipeConfigError("LoRA rank and alpha must be positive.")
    targets = adapter.get("target_modules") or list(DEFAULT_LORA_TARGETS)
    return {
        "rank": rank,
        "alpha": alpha,
        "target_modules": sorted(str(t) for t in targets),
        "train_multimodal_projector": bool(adapter.get("train_multimodal_projector", False)),
    }
