"""The bulk import path: a large JSONL upload parsed on every core.

A record costs the per-row path about 0.2 ms of one core (decode, parse, schema check,
segment row), about 5k trace-shaped records/s. For an uploaded JSONL file (plain or gzip) of
at least ``GRAD_IMPORT_BULK_MIN_BYTES``, the worker instead reads the file in line-aligned
chunks of ``GRAD_IMPORT_BULK_CHUNK_BYTES`` (64 MiB), and a pool of ``GRAD_IMPORT_PROCESSES`` processes turns each
chunk into one part, with the same code as the per-row path (``import_runner.emit_rows`` into
a ``PartWriter``). The parent uploads the parts in file order with contiguous seqs. At most
``processes + 1`` chunks are in flight, so memory stays bounded: a chunk is at most 1/16 over
its size, or one record if that is larger, and a record is at most
``sources.MAX_RECORD_BYTES`` (256 MiB; a longer one is dropped as it is read). The pool is
sized for chunks of the configured size, so a chunk that is one larger record is encoded
alone, after the chunks before it and before the next is read.

A record without an id is named from the chunk's index (``<job>:<attempt>:<chunk>:<row>``),
so its id doesn't depend on how the pool schedules chunks (a new attempt names it anew, as the
per-row path does). Each part holds one chunk, so the parts differ from the per-row path's, but
they hold the same records.
"""

from __future__ import annotations

import multiprocessing
import os
import shutil
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterator

from . import import_runner, limits, sources
from .parts import Part, PartWriter
from .runner_types import ImportSummary

#: Measured peak RSS of one pool process per byte of chunk (trace-shaped records): ~12x.
RSS_PER_CHUNK_BYTE = 12


def min_bytes() -> int:
    return int(os.environ.get("GRAD_IMPORT_BULK_MIN_BYTES") or 256 * 1024 * 1024)


def chunk_bytes() -> int:
    return int(os.environ.get("GRAD_IMPORT_BULK_CHUNK_BYTES") or 64 * 1024 * 1024)


CGROUP = limits.CGROUP
_cpus = limits.cpus
_available_memory = limits.available_memory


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
    lines: list[bytes | None]  # None: a record over max_record (sources.bounded_lines)
    max_record: int
    size: int = 0  # bytes of its lines


@dataclass
class _Done:
    index: int
    part: Part | None
    summary: ImportSummary
    dropped: int
    reasons: list[str] = field(default_factory=list)


def _chunks(path: Path, chunk_bytes: int) -> Iterator[_Chunk]:
    """Line-aligned chunks. A chunk ends with the line that takes it to ``chunk_bytes``, unless
    that line would take it more than 1/16 past: then the line starts the next chunk. So a chunk
    is at most ``chunk_bytes`` and 1/16 (or one record, if that is larger), and a file whose
    lines are all within that 1/16 is cut where it always was. A dropped record ends its chunk,
    so a run of them can't go on without a yield (where ``run`` checks for a stop)."""
    limit = sources.MAX_RECORD_BYTES
    slack = chunk_bytes // 16
    with sources._open(path) as fh:
        index, first, size, lines = 0, 1, 0, []
        for number, line in enumerate(sources.bounded_lines(fh, limit), start=1):
            length = len(line) if line is not None else 0
            if lines and size + length > chunk_bytes + slack:
                yield _Chunk(index, first, lines, limit, size)
                index, first, size, lines = index + 1, number, 0, []
            lines.append(line)
            size += length
            if size >= chunk_bytes or line is None:
                yield _Chunk(index, first, lines, limit, size)
                index, first, size, lines = index + 1, number + 1, 0, []
        if lines:
            yield _Chunk(index, first, lines, limit, size)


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
    summary = import_runner.emit_rows(sources.jsonl_rows(chunk.lines, chunk.first_line, limit=chunk.max_record), connector, emit_batch=writer.write)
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
    chunk_size = chunk_size or chunk_bytes()
    largest = chunk_size + chunk_size // 16
    chunks = _chunks(path, chunk_size)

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
                # A chunk past the chunk size and its slack is one large record (up to
                # sources.MAX_RECORD_BYTES): the pool isn't sized for several, so it is
                # encoded with nothing else in flight.
                alone = chunk.size > largest
                while alone and pending:
                    take(pending.pop(0).result())
                    check_stop()
                pending.append(pool.submit(_encode, chunk, connector, str(workdir), id_prefix))
                while alone and pending:
                    take(pending.pop(0).result())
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
