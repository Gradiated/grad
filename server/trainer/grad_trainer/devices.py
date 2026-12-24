"""One physical allocation per process. PyTorch spells both HIP and CUDA 'cuda'."""

from __future__ import annotations

import os
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from typing import Any

_ACCELERATORS = ("cuda", "mps", "xpu")


def _torch_api(kind: str) -> str:
    return "cuda" if kind == "rocm" else kind


def accelerator(torch: Any, kind: str) -> Any | None:
    """Return the available PyTorch API for a device type or Grad backend."""
    api = _torch_api(kind)
    if api not in _ACCELERATORS:
        return None
    runtime = getattr(torch, api, None)
    if runtime is None:
        return None
    availability = torch.backends.mps if api == "mps" else runtime
    return runtime if availability.is_available() else None


def active_accelerator(torch: Any) -> tuple[str, Any] | None:
    """Inspect an active runtime for cleanup or telemetry without allocating a device."""
    requested = (os.environ.get("GRAD_TRAINER_DEVICE") or "auto").partition(":")[0]
    kinds = _ACCELERATORS if requested == "auto" else (requested,)
    for kind in kinds:
        # A broken driver must not hide an error from the training loop.
        with suppress(AttributeError, OSError, RuntimeError):
            runtime = accelerator(torch, kind)
            if runtime is not None and (kind == "mps" or runtime.is_initialized()):
                return _torch_api(kind), runtime
    return None


@dataclass(frozen=True)
class Device:
    backend: str
    target: str
    name: str
    memory_bytes: int
    cuda_uuid: str | None = None

    @property
    def memory_gib(self) -> float:
        # The worker protocol calls this memory_gb. Keep plans and claims
        # on the same conservative tenth of a GiB.
        return (self.memory_bytes * 10 // 2**30) / 10

    def gpu(self) -> dict[str, Any] | None:
        if self.backend == "cpu":
            return None
        return {"name": self.name[:200], "memory_gb": self.memory_gib}


def metal_device(recommended_bytes: int) -> Device:
    return Device("mps", "mps", "Apple Metal", recommended_bytes // 2)


def resolve(torch: Any, requested: str) -> Device:
    kind, sep, index = requested.partition(":")
    if sep and (kind not in ("cuda", "rocm", "xpu") or not index.isdecimal()):
        raise ValueError(f"Invalid training device {requested!r}")
    if kind == "auto":
        kind = next((api for api in _ACCELERATORS if accelerator(torch, api) is not None), "cpu")
        if kind == "cuda" and torch.version.hip:
            kind = "rocm"
    if kind == "cpu":
        return Device("cpu", "cpu", "CPU", 0)
    if kind not in (*_ACCELERATORS, "rocm"):
        raise ValueError(f"Unknown training device {requested!r}")
    runtime = accelerator(torch, kind)
    if kind == "mps":
        if runtime is None:
            raise RuntimeError("MPS unavailable. Use native arm64 Python and a Metal-capable PyTorch build.")
        return metal_device(runtime.recommended_max_memory())
    api = _torch_api(kind)
    if runtime is None or (api == "cuda" and bool(torch.version.hip) != (kind == "rocm")):
        raise RuntimeError(f"No {kind} device available in this PyTorch build")
    ordinal = int(index or 0)
    if ordinal >= runtime.device_count():
        raise RuntimeError(f"{requested} is outside the visible device set")
    runtime.set_device(ordinal)
    props = runtime.get_device_properties(ordinal)
    # The catalog models BF16 weights. Reserve twice the space on FP32-only builds.
    memory = props.total_memory
    if kind == "xpu" or (api == "cuda" and not runtime.is_bf16_supported()):
        memory //= 2
    # Match the actual CUDA allocation even when CUDA_VISIBLE_DEVICES remaps ordinals.
    uuid = getattr(props, "uuid", None) if kind == "cuda" and memory == props.total_memory else None
    return Device(kind, f"{api}:{ordinal}", props.name, memory, str(uuid) if uuid else None)


def probe(device: Device) -> None:
    import torch

    weight = torch.nn.Parameter(torch.ones((2, 2), device=device.target))
    optimizer = torch.optim.SGD([weight], lr=0.01)
    (weight @ weight).sum().backward()
    optimizer.step()
    if not bool(torch.isfinite(weight).all()) or not bool((weight < 1).all()):
        raise RuntimeError(f"{device.backend} optimizer probe failed")


@cache
def select(requested: str) -> Device:
    import torch

    device = resolve(torch, requested)
    if device.backend != "cpu":
        probe(device)
    return device


if __name__ == "__main__":
    import sys

    print(select(sys.argv[1]))


def token_budget(billions: float, backend: str | None) -> int:
    """Shared starting budget for previews without torch and actual optimizer batches."""
    if backend == "mps":
        return 2048
    if billions <= 16:
        return 16384
    return 8192 if billions <= 24 else 4096
