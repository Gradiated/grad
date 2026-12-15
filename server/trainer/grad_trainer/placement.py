"""Resolve a single host device once, before planning or claiming work."""

from __future__ import annotations

import os
from pathlib import Path
import platform
from dataclasses import dataclass

from .devices import select


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    memory_gib: float | None = None

    def activate(self) -> None:
        os.environ["GRAD_TRAINER_DEVICE"] = self.id
        # Let the shared worker advertise its own probed device and capabilities.
        os.environ.pop("GRAD_WORKER_GPU", None)
        if self.id == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, _, name = line.partition(":")
            if key.strip() == "model name" and name.strip():
                return name.strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "CPU"


def resolve_device(selector: str) -> Device:
    if selector == "cpu":
        return Device("cpu", cpu_name())
    if selector.partition(":")[0] not in ("auto", "cuda", "rocm", "mps", "xpu"):
        raise ValueError(f"Unknown device '{selector}'. Choose auto, cpu, mps, cuda:N, rocm:N or xpu:N.")
    device = select(selector)
    if device.backend == "cpu":
        return Device("cpu", cpu_name())
    # PyTorch spells ROCm devices cuda:N. Preserve the requested backend on re-entry.
    name = device.target.replace("cuda", device.backend, 1)
    return Device(name, device.name, round(device.memory_bytes / 2**30, 1))
