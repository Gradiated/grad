"""What this process may use: the container's cgroup CPU quota and memory limit, not the host's."""

from __future__ import annotations

import os
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cpus(root: Path = CGROUP) -> float:
    """CPUs this process may use: its affinity, capped by the container's CPU quota (cgroup v2
    ``cpu.max`` or v1 ``cpu.cfs_quota_us``), not the host's cores."""
    try:
        cpus = float(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        cpus = float(os.cpu_count() or 1)
    v2 = _read(root / "cpu.max")
    if v2:
        quota, _, period = v2.partition(" ")
        if quota != "max" and period:
            cpus = min(cpus, int(quota) / int(period))
        return cpus
    quota, period = _read(root / "cpu" / "cpu.cfs_quota_us"), _read(root / "cpu" / "cpu.cfs_period_us")
    if quota and period and int(quota) > 0:
        cpus = min(cpus, int(quota) / int(period))
    return cpus


def available_memory(root: Path = CGROUP) -> int | None:
    """Memory this process may still use: the host's MemAvailable, capped by the container's
    limit less its usage (cgroup v2 ``memory.max`` or v1 ``memory.limit_in_bytes``)."""
    free: int | None = None
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) * 1024
    except OSError:
        pass
    for limit_file, usage_file in (
        (root / "memory.max", root / "memory.current"),
        (root / "memory" / "memory.limit_in_bytes", root / "memory" / "memory.usage_in_bytes"),
    ):
        limit, usage = _read(limit_file), _read(usage_file)
        if limit and limit != "max" and limit.isdigit() and int(limit) < 1 << 60:
            room = max(0, int(limit) - int(usage or 0))
            free = room if free is None else min(free, room)
            break
    return free



def memory_limit(root: Path = CGROUP) -> int | None:
    """The container's memory limit (cgroup v2 ``memory.max`` or v1), or None when unlimited."""
    for path in (root / "memory.max", root / "memory" / "memory.limit_in_bytes"):
        text = _read(path)
        if text and text != "max" and text.isdigit() and int(text) < 1 << 60:
            return int(text)
    return None


def raise_open_files(target: int = 65536) -> int:
    """Raises this process's soft open-file limit (RLIMIT_NOFILE) towards ``target``, within its
    hard limit, and returns the soft limit. A safety net: folds open their inputs a few at a
    time, but a container's default soft limit (often 1,024) is easy to reach."""
    try:
        import resource  # noqa: PLC0415

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if soft != resource.RLIM_INFINITY and soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
            return want
        return soft
    except (ImportError, OSError, ValueError):
        return -1
