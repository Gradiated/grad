"""The bulk import path: a large JSONL upload parsed on every core.

A record costs the per-row path about 0.2 ms of one core (decode, parse, schema check,
segment row), about 5k trace-shaped records/s. For an uploaded JSONL file (plain or gzip) of
at least ``GRAD_IMPORT_BULK_MIN_BYTES``, the worker instead reads the file in line-aligned
chunks of ``GRAD_IMPORT_BULK_CHUNK_BYTES`` (64 MiB), and a pool of ``GRAD_IMPORT_PROCESSES`` processes turns each
chunk into one part, with the same code as the per-row path (``import_runner.emit_rows`` into
a ``PartWriter``). The parent uploads the parts in file order with contiguous seqs. At most
``processes + 1`` chunks are in flight, so memory stays bounded.

A record without an id is named from the chunk's index (``<job>:<attempt>:<chunk>:<row>``),
so a retried attempt still writes the same bytes. Each part holds one chunk, so the parts
differ from the per-row path's, but they hold the same records.
"""

from __future__ import annotations

import multiprocessing
import os
import shutil
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator

from . import import_runner, sources
from .parts import Part, PartWriter
from .runner_types import ImportSummary

#: Measured peak RSS of one pool process per byte of chunk (trace-shaped records): ~12x.
RSS_PER_CHUNK_BYTE = 12


def min_bytes() -> int:
    return int(os.environ.get("GRAD_IMPORT_BULK_MIN_BYTES") or 256 * 1024 * 1024)


def chunk_bytes() -> int:
    return int(os.environ.get("GRAD_IMPORT_BULK_CHUNK_BYTES") or 64 * 1024 * 1024)


CGROUP = Path("/sys/fs/cgroup")


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _cpus(root: Path = CGROUP) -> float:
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


def _available_memory(root: Path = CGROUP) -> int | None:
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


def processes(root: Path = CGROUP) -> int:
    """GRAD_IMPORT_PROCESSES, or one per CPU of the container's quota but one (at most 8),
    within half its free memory. A small import worker gets 1: the per-row path."""
    configured = os.environ.get("GRAD_IMPORT_PROCESSES")
    if configured:
        return max(1, int(configured))
    n = max(1, min(8, int(_cpus(root)) - 1))
    free = _available_memory(root)
    if free is not None:
        n = min(n, max(1, free // 2 // (RSS_PER_CHUNK_BYTE * chunk_bytes())))
    return n


def eligible(source: dict[str, Any], connector: str | None) -> bool:
    """A local JSONL file (plain or gzip) big enough to pay for a process pool."""
    if str(source.get("kind") or "file").lower() != "file" or not source.get("path"):
        return False
    path = Path(source["path"])
    fmt = str(source.get("format") or "auto").lower()
    if fmt not in ("auto", "jsonl") or not path.is_file() or path.stat().st_size < min_bytes():
        return False
    if connector is not None and connector not in import_runner.SUPPORTED_CONNECTORS:
        return False
    if processes() < 2:
        return False
    if fmt == "jsonl":
        return True
    # auto: not Parquet and not a JSON array (those keep the per-row path).
    if sources._sniff(path) == sources._PARQUET_MAGIC:
        return False
    with sources._open(path) as fh:
        head = fh.read(4096)
    return not head.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"[")


@dataclass
class _Chunk:
    index: int
    first_line: int
    lines: list[bytes]


@dataclass
class _Done:
    index: int
    part: Part | None
    summary: ImportSummary
    dropped: int
    reasons: list[str] = field(default_factory=list)


def _chunks(path: Path, chunk_bytes: int) -> Iterator[_Chunk]:
    with sources._open(path) as fh:
        index, first, size, lines = 0, 1, 0, []
        number = 0
        for number, line in enumerate(fh, start=1):
            lines.append(line)
            size += len(line)
            if size >= chunk_bytes:
                yield _Chunk(index, first, lines)
                index, first, size, lines = index + 1, number + 1, 0, []
        if lines:
            yield _Chunk(index, first, lines)


def _encode(chunk: _Chunk, connector: str | None, workdir: str, id_prefix: str) -> _Done:
    """One chunk → one part file (in a pool process)."""
    out = Path(workdir) / f"chunk-{chunk.index}"
    out.mkdir(parents=True, exist_ok=True)
    kept: list[Part] = []

    def keep(part: Part) -> None:
        # PartWriter deletes its file after upload: keep it for the parent.
        path = out / f"kept-{chunk.index}.parquet"
        os.replace(part.path, path)
        kept.append(replace(part, path=path))

    writer = PartWriter(out, keep, id_prefix=id_prefix, max_records=1 << 62, max_bytes=1 << 62, seq=chunk.index)
    summary = import_runner.emit_rows(sources.jsonl_rows(chunk.lines, chunk.first_line), connector, emit_batch=writer.write)
    writer.close()
    return _Done(chunk.index, kept[0] if kept else None, summary, writer.dropped, writer.reasons)


@dataclass
class BulkResult:
    summary: ImportSummary
    dropped: int
    reasons: list[str]
    parts: int


def run(
    path: Path,
    connector: str | None,
    *,
    workdir: Path,
    id_prefix: str,
    upload: Callable[[Part], None],
    check_stop: Callable[[], None] = lambda: None,
    workers: int | None = None,
    chunk_size: int | None = None,
) -> BulkResult:
    """Imports ``path`` with a process pool; ``upload`` receives the parts in order."""
    workers = workers or processes()
    total = ImportSummary(records=0, skipped=0, errors=[])
    dropped, reasons, seq = 0, [], 0
    workdir.mkdir(parents=True, exist_ok=True)
    pending: list[Future[_Done]] = []
    chunks = _chunks(path, chunk_size or chunk_bytes())

    def take(done: _Done) -> None:
        nonlocal dropped, seq
        total.records += done.summary.records
        total.skipped += done.summary.skipped
        room = import_runner.MAX_ERRORS + 1 - len(total.errors)
        total.errors.extend(done.summary.errors[: max(0, room)])
        dropped += done.dropped
        reasons.extend(done.reasons[: max(0, 100 - len(reasons))])
        if done.part is not None:
            try:
                upload(replace(done.part, seq=seq))
            finally:
                done.part.path.unlink(missing_ok=True)
            seq += 1
        shutil.rmtree(workdir / f"chunk-{done.index}", ignore_errors=True)

    # spawn, never fork: the worker process runs threads (leases, uploads) that a fork would
    # copy mid-lock.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        try:
            for chunk in chunks:
                check_stop()
                pending.append(pool.submit(_encode, chunk, connector, str(workdir), id_prefix))
                while len(pending) > workers:
                    take(pending.pop(0).result())
                    check_stop()
            while pending:
                take(pending.pop(0).result())
                check_stop()
        except BaseException:
            for f in pending:
                f.cancel()
            raise
    return BulkResult(total, dropped, reasons, seq)
