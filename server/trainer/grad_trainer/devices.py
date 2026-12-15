"""One physical allocation per process. PyTorch spells both HIP and CUDA 'cuda'."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any


@dataclass(frozen=True)
class Device:
    backend: str
    target: str
    name: str
    memory_bytes: int
    cuda_uuid: str | None = None

    def gpu(self) -> dict[str, Any] | None:
        if self.backend == "cpu":
            return None
        return {"name": self.name[:200], "memory_gb": int(self.memory_bytes / 2**30 * 10) / 10}


def resolve(torch: Any, requested: str) -> Device:
    kind, sep, index = requested.partition(":")
    if sep and (kind not in ("cuda", "rocm", "xpu") or not index.isdecimal()):
        raise ValueError(f"Invalid training device {requested!r}")
    if kind == "auto":
        if torch.cuda.is_available():
            kind = "rocm" if torch.version.hip else "cuda"
        elif torch.backends.mps.is_available():
            kind = "mps"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            kind = "xpu"
        else:
            kind = "cpu"
    if kind == "cpu":
        return Device("cpu", "cpu", "CPU", 0)
    if kind == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable. Use native arm64 Python and a Metal-capable PyTorch build.")
        return Device(kind, kind, "Apple Metal", torch.mps.recommended_max_memory() // 2)
    if kind not in ("cuda", "rocm", "xpu"):
        raise ValueError(f"Unknown training device {requested!r}")
    api = "cuda" if kind == "rocm" else kind
    runtime = getattr(torch, api, None)
    if runtime is None or not runtime.is_available() or (api == "cuda" and bool(torch.version.hip) != (kind == "rocm")):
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
