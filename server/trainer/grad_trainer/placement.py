"""Resolve a single host device once, before planning or claiming work."""

from __future__ import annotations

import os
from pathlib import Path
import platform
from dataclasses import dataclass

from .devices import metal_device, select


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


def _metal_working_set() -> int | None:
    """Query MTLDevice without provisioning a Python training environment."""
    from ctypes import CDLL, c_char_p, c_uint64, c_void_p

    metal = CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    create = metal.MTLCreateSystemDefaultDevice
    create.argtypes = []
    create.restype = c_void_p
    objc = CDLL("/usr/lib/libobjc.A.dylib")
    selector = objc.sel_registerName
    selector.argtypes = [c_char_p]
    selector.restype = c_void_p
    send = objc.objc_msgSend
    send.argtypes = [c_void_p, c_void_p]
    device = create()
    if not device:
        return None
    try:
        send.restype = c_uint64
        return send(device, selector(b"recommendedMaxWorkingSetSize"))
    finally:
        send.restype = None
        send(device, selector(b"release"))


def preview_metal(selector: str) -> Device:
    try:
        recommended = _metal_working_set()
    except (OSError, AttributeError) as error:
        if selector != "auto":
            raise RuntimeError(f"Unable to query Metal: {error}") from error
        recommended = None
    if recommended is None:
        if selector == "auto":
            return Device("cpu", cpu_name())
        raise RuntimeError("No Metal device available. Use --device cpu.")
    device = metal_device(recommended)
    return Device(device.target, device.name, device.memory_gib)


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
    return Device(name, device.name, device.memory_gib)
