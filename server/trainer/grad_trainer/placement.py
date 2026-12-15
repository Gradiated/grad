"""Resolve a single host device once, before planning or claiming work."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    memory_gib: float | None = None

    def activate(self) -> None:
        os.environ["GRAD_TRAINER_DEVICE"] = self.id
        # The pull protocol uses "none" for CPU. Never re-probe physical GPU 0
        # after selecting a different logical device or forcing CPU execution.
        if self.memory_gib is None:
            os.environ["GRAD_WORKER_GPU"] = "none"
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        else:
            os.environ["GRAD_WORKER_GPU"] = json.dumps({"name": self.name, "memory_gb": self.memory_gib})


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
    if selector != "auto" and not re.fullmatch(r"cuda(?::[0-9]+)?", selector):
        raise ValueError(f"Unknown device '{selector}'. Choose auto, cpu, cuda or cuda:N.")
    import torch

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if selector == "auto" and not count:
        return Device("cpu", cpu_name())
    index = int(selector.partition(":")[2] or 0)
    if index >= count:
        raise ValueError(
            f"Device {selector} unavailable ({count} visible CUDA devices). Choose --device cpu or a visible GPU."
        )
    # Use torch's logical ordinal, respecting CUDA_VISIBLE_DEVICES and its ordering.
    torch.cuda.set_device(index)
    props = torch.cuda.get_device_properties(index)
    return Device(f"cuda:{index}", props.name, round(props.total_memory / 2**30, 1))
