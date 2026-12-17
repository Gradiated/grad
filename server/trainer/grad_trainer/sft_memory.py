"""Local text SFT only. The Metal preview must work without importing torch."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from .placement import Device

_GIB = 2**30
# Leave space for the allocator, runtime and other users of the device.
_HEADROOM = 0.10


@dataclass(frozen=True)
class _Profile:
    layers: int
    heads: int
    hidden: int
    adapter_params_per_rank: int
    saved_kib_per_token: int
    h100_peak_gib: float


# Pinned decoder shapes from models.py. FP32 saved tensors are a reference
# PyTorch storage count, NOT a measured Metal peak. See the trainer README
# for the probe, the H100 reserved-memory measurements and their limitations.
_PROFILES = {
    "qwen/qwen3.5-0.8b": _Profile(24, 8, 1024, 399360, 6457, 6.9),
    "qwen/qwen3.5-2b": _Profile(24, 8, 2048, 681984, 7731, 11.3),
    "qwen/qwen3.5-4b": _Profile(32, 16, 2560, 1327104, 17271, 20.8),
    "qwen/qwen3.5-9b": _Profile(32, 16, 4096, 1818624, 19434, 33.1),
    "qwen/qwen3.8-27b": _Profile(64, 24, 5120, 4980736, 55548, 60.1),
}


def default_micro_batch_tokens_for_params(param_count: int) -> int:
    """Tokens per forward/backward chunk at the defaults, by base parameter count (measured on 80 GB)."""
    billions = param_count / 1e9
    if billions <= 16:
        return 16384
    if billions <= 24:
        return 8192
    return 4096


def estimate(config: dict, workload: dict, device: Device) -> dict | None:
    """Size the longest padded batch. A row is indivisible even above the cap."""
    profile = _PROFILES.get(config.get("model"))
    adapter = config.get("adapter", {})
    metal = device.id == "mps"
    if (
        not workload or not profile or not device.memory_gib
        or config.get("recipe_kind") != "sft" or not (metal or device.id.startswith("cuda:"))
        or adapter.get("quantization") or adapter.get("train_multimodal_projector")
        or adapter.get("target_modules") or config.get("gradient_checkpointing", "auto") != "auto"
    ):
        return None

    available = device.memory_gib
    if not metal:
        # Only the CUDA device probe loads torch. Never import it in a Metal preview.
        import torch

        if not torch.cuda.is_bf16_supported():
            return None
        # The second pass already owns the loaded model. Count allocator
        # reservations once, while excluding memory used by other processes.
        free, _ = torch.cuda.mem_get_info()
        available = min(available, (free + torch.cuda.memory_reserved()) / _GIB)

    width = min(workload["max_tokens"], config.get("max_seq_len") or workload["context_tokens"])
    batch = min(config["batch_size"], workload["train_items"])
    if width <= 0 or batch <= 0:
        return None
    rank = adapter.get("rank", 32)
    weights = workload["weights_gb"] * 1e9 * (2 if metal else 1)
    # FP32 adapter, gradient and two AdamW moments. The frozen base has none.
    state = profile.adapter_params_per_rank * rank * 16
    # Qwen3.5+ uses padded rows. Keep the existing size-based ceiling.
    ceiling = default_micro_batch_tokens_for_params(round(workload["param_billions"] * 1e9))
    # Chunked cross entropy: logits, log probabilities and backward workspace.
    ce_bytes = 3 * 4 * 248320
    if metal:
        # Gated DeltaNet pads the reference implementation to chunks of 64.
        # Allow a dense FP32 attention matrix per full-attention layer.
        per_token = profile.saved_kib_per_token * 1024
        attention = 4 * profile.heads * (profile.layers // 4) * width
    else:
        # BF16 checkpointing saves layer inputs. Approximate the remaining
        # token-dependent workspace from the rank-32 H100 reference run.
        residual = profile.h100_peak_gib * _GIB - weights - profile.adapter_params_per_rank * 32 * 16
        per_token = max(2 * profile.layers * profile.hidden, (residual - 1024 * ce_bytes) / ceiling)
        attention = 0

    # Charge each Metal row in DeltaNet chunks, including shorter groups
    # sharing a pass. The engine applies the same alignment during grouping.
    alignment = 64 if metal else 1
    row = width + (-width % alignment)

    def peak(tokens: int) -> float:
        return (weights + state + tokens * (per_token + attention) + min(tokens, 1024) * ce_bytes) / _GIB

    target = available * (1 - _HEADROOM)
    manual = config.get("micro_batch_tokens")
    full = row * batch
    # Prefer whole rows. If the longest cannot fit even alone, choose a
    # smaller cap for the rest and report the oversized row separately.
    unit = row if peak(row) <= target else alignment
    low, high = 1, max(1, min(full, ceiling) // unit)
    while low < high:
        mid = (low + high + 1) // 2
        if peak(mid * unit) <= target:
            low = mid
        else:
            high = mid - 1
    budget = manual or min(ceiling, low * unit)
    tokens = max(row, min(full, budget - budget % alignment))
    return {
        "backend": "mps" if metal else "cuda",
        "precision": "fp32" if metal else "bf16",
        "micro_batch_tokens": budget,
        "automatic": manual is None,
        "longest_row_tokens": width,
        "row_alignment": alignment,
        "context_tokens": workload["context_tokens"],
        "accumulation_steps": ceil(batch / max(1, budget // row)),
        "peak_gib": ceil(peak(tokens) * 100) / 100,
        "full_batch_gib": ceil(peak(full) * 100) / 100,
        "target_gib": round(target, 2),
        "over_target": peak(tokens) > target,
        "single_row_over_target": peak(row) > target,
    }


def sizing_warnings(memory: dict) -> list[str]:
    warnings = []
    if memory["single_row_over_target"]:
        warnings.append(
            "Even a single row may exceed the memory target. Shorten long records or use a larger device."
        )
    elif memory["over_target"]:
        warnings.append("This micro-batch exceeds the memory target. Omit --micro-batch-tokens for automatic sizing.")
    if memory["micro_batch_tokens"] < memory["longest_row_tokens"] and not memory["single_row_over_target"]:
        warnings.append("A single row can exceed --micro-batch-tokens. Rows are never split.")
    return warnings
