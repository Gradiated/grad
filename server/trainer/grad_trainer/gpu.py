"""GPU memory helpers that never import torch themselves (the worker also runs without it)."""

from __future__ import annotations

import gc
import sys
from typing import Any

from .devices import active_accelerator

ALLOC_CONF = "expandable_segments:True"


def _torch() -> Any:
    return sys.modules.get("torch")


def is_out_of_memory(exc: BaseException) -> bool:
    """True for torch's accelerator OOM, and for the allocator failures that surface as RuntimeError."""
    torch = _torch()
    oom_type = getattr(torch, "OutOfMemoryError", None) if torch is not None else None
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    text = str(exc)
    return isinstance(exc, RuntimeError) and ("out of memory" in text.lower() or "CUBLAS_STATUS_ALLOC_FAILED" in text)


def describe_gpu() -> str:
    """Device and memory information for out-of-memory diagnostics."""
    active = active_accelerator(_torch())
    if not active:
        return "CPU"
    name, runtime = active
    try:
        if name == "mps":
            return f"Apple Metal ({runtime.current_allocated_memory() / 1024**3:.1f} GiB allocated)"
        props = runtime.get_device_properties(runtime.current_device())
        peak = runtime.max_memory_allocated() / 1024**3
        return f"{props.name} ({props.total_memory / 1024**3:.1f} GiB, peak {peak:.1f} GiB allocated)"
    except Exception:  # pragma: no cover - best effort for an error message
        return f"a {name.upper()} GPU"


def release_gpu_memory() -> None:
    """Drop unreachable tensors and hand cached GPU memory back to the driver.

    Call it after the job's runner and outputs are out of scope, so another process (or the
    next job) can use the memory.
    """
    gc.collect()
    if active := active_accelerator(_torch()):
        name, runtime = active
        runtime.empty_cache()
        if name != "mps":
            runtime.reset_peak_memory_stats()
