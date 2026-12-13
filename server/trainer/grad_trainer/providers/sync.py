"""SyncEngine: runs one incremental (or full) sync of a provider and emits record batches.

Watermark (opaque to grad-server, stored when the sync job completes): ``{"traces": T, "scores":
S, "rescanned": R}``. For most providers these are ISO timestamps: traces are fetched from T and
scores from S; at most every ``RESCAN_EVERY`` (``GRAD_SOURCES_RESCAN_EVERY_SECONDS``, 15 min,
recorded as R) scores are read from ``min(S, now - provider.rescan_window)`` instead, so edits
that keep a score's timestamp still land without re-reading the window every minute. Only rows up to ``now -
SETTLE`` are taken (providers expose writes with a delay); the rest are picked up next time, so
a re-sync of the same window emits nothing new. ``cursor_watermark`` providers keep their own
opaque cursor instead. ``full=True`` ignores the watermark, re-reads everything and first emits
the reset marker, so the new dataset version holds only what this sync read.

Before a trace is taken, the source's filters (``filters.py``), its ``sample_rate`` (by a hash of
the trace id, so a re-sync keeps the same sample; score updates follow their trace) and its
record budget (``max_records``: what is left of the source's per-sync and per-day caps; score
updates don't count) apply. Traces past the budget are left out, and the result counts every
trace each step left out.

The trace and score streams are fetched at the same time, each one page ahead of the records
being taken (``Prefetch``): two requests in flight at most, paced together by the provider's
``requests_per_minute`` (``HttpClient`` paces across threads and honours ``Retry-After``).

Records are deduped by provider trace id within a sync (an identical re-read is dropped, a
changed one is re-emitted and wins when the parts are merged). Score updates for the same trace
are merged before they are emitted, latest ``updated_at`` winning.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterator

from ..errors import PaginationLoopError, SourceUnreachableError
from ..records import RESET_RECORD, SCORE_FILTER, is_usable
from .base import Page, Provider, ScoreUpdate, identifier, iso, parse_time
from .filters import sampled
from .raw import revision_key

# Langfuse documents ~10 min before reads see new data. GRAD_SOURCES_SETTLE_SECONDS overrides
# it (the live tests' fake providers are consistent at once).
SETTLE = timedelta(seconds=float(os.environ.get("GRAD_SOURCES_SETTLE_SECONDS") or 600))
DEFAULT_BATCH_SIZE = 500
MAX_PAGES = 100_000
MAX_EMPTY_PAGES = 20  # some APIs (Langfuse) may return empty pages that still carry a cursor
MAX_ERRORS = 100
LEFT_OUT = b""  # _seen marker of a trace the filters, sampling or the cap left out
# How often a sync re-reads the feedback window for edits (between, scores are read from S).
RESCAN_EVERY = timedelta(seconds=float(os.environ.get("GRAD_SOURCES_RESCAN_EVERY_SECONDS") or 900))
# A sync's wall-clock cap, so one slow or huge source can't hold a shared import worker.
MAX_SYNC_SECONDS = float(os.environ.get("GRAD_SOURCES_SYNC_MAX_SECONDS") or 3600)


@dataclass
class SyncResult:
    records: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)
    watermark: dict[str, str | None] = field(default_factory=dict)
    traces: int = 0  # new trace records taken (what the caps count)
    filtered: int = 0
    sampled_out: int = 0
    capped: int = 0

    def notes(self) -> list[str]:
        """What the filters, sampling and caps left out, for the import's drop reasons."""
        return [
            f"{what}: {n} traces"
            for what, n in (("filtered out", self.filtered), ("sampled out", self.sampled_out), ("over the record cap", self.capped))
            if n
        ]


def pages(fetch: Callable[[str | None, str | None], Page], since: str | None, *, max_pages: int = MAX_PAGES) -> Iterator[Page]:
    """Follow ``cursor`` to the end. A repeated cursor, too many pages or too many empty pages
    raise ``PaginationLoopError`` instead of looping forever."""
    cursor: str | None = None
    seen: set[str] = set()
    empty = 0
    for _ in range(max_pages):
        page = fetch(since, cursor)
        yield page
        if not page.cursor:
            return
        if page.cursor in seen:
            raise PaginationLoopError(f"provider returned cursor {page.cursor[:40]!r} twice")
        # A page that moved the resume cursor made progress even with nothing for this pass (the
        # gradiated stream mixes traces and scores).
        empty = 0 if page.items or page.resume else empty + 1
        if empty >= MAX_EMPTY_PAGES:
            raise PaginationLoopError(f"provider returned {empty} empty pages in a row")
        seen.add(page.cursor)
        cursor = page.cursor
    raise PaginationLoopError(f"provider returned more than {max_pages} pages")


class Prefetch:
    """Iterates ``source`` on a thread, at most ``depth`` pages ahead of the caller, so the
    next page downloads while this one is processed. Errors surface on the caller's thread;
    ``close()`` stops the thread after its current request and waits for it, so a sync that
    returns (or fails) has no request still in flight."""

    _DONE = object()

    def __init__(self, source: Iterator[Page], depth: int = 1) -> None:
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(source,), daemon=True)
        self._thread.start()

    def _put(self, item: Any) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self, source: Iterator[Page]) -> None:
        try:
            for page in source:
                if not self._put(page):
                    return
            self._put(self._DONE)
        except BaseException as exc:  # handed to the consumer
            self._put(exc)

    def __iter__(self) -> Iterator[Page]:
        while True:
            item = self._queue.get()
            if item is self._DONE:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    # Longer than one provider response may take (http.py's per-response wall-clock limit).
    CLOSE_TIMEOUT = 150.0

    def close(self) -> None:
        self._stop.set()
        self._thread.join(self.CLOSE_TIMEOUT)


def _digest(record: dict[str, Any]) -> bytes:
    return hashlib.blake2b(json.dumps(record, sort_keys=True, default=str).encode(), digest_size=12).digest()


class SyncEngine:
    def __init__(
        self,
        provider: Provider,
        *,
        emit_batch: Callable[[list[dict[str, Any]]], None],
        batch_size: int = DEFAULT_BATCH_SIZE,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        max_pages: int = MAX_PAGES,
        max_seconds: float = MAX_SYNC_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sample_rate: float = 1.0,
        max_records: int | None = None,
        check_stop: Callable[[], None] | None = None,
    ) -> None:
        self.provider = provider
        self.emit_batch = emit_batch
        self.batch_size = max(1, batch_size)
        self.now = now
        self.max_pages = max_pages
        self.max_seconds = max_seconds
        self.clock = clock
        self.sample_rate = sample_rate
        self.max_records = max_records
        self.check_stop = check_stop

    def run(self, watermark: dict[str, Any] | None = None, *, full: bool = False) -> SyncResult:
        p = self.provider
        wm = {} if full or not isinstance(watermark, dict) else watermark
        now = self.now()
        self._deadline = self.clock() + self.max_seconds
        p.set_deadline(self._deadline)
        self._until = now - SETTLE
        self._result = SyncResult()
        self._seen: dict[str, bytes] = {}
        self._trace_times: dict[str, str] = {}
        self._trace_revs: dict[str, dict[str, tuple[int, int, str]]] = {}
        self._trace_score_keys: dict[str, set[str]] = {}
        self._trace_has_expected: set[str] = set()
        self._capped_rids: set[str] = set()
        self._pending_skips: set[str] = set()
        self._traces: dict[str, dict[str, Any]] = {}
        self._scores: dict[str, ScoreUpdate] = {}
        if full:
            # A rebuild: readers drop every part before this marker (records.merge_records).
            self.emit_batch([dict(RESET_RECORD)])

        traces_since = wm.get("traces")
        scores_since = wm.get("scores")
        rescanned = wm.get("rescanned")
        if not p.cursor_watermark and p.rescan_window:
            last = parse_time(rescanned)
            if parse_time(scores_since) and (last is None or now - last >= RESCAN_EVERY):
                scores_since = iso(min(parse_time(scores_since), now - p.rescan_window))  # type: ignore[type-var]
                rescanned = iso(now)
            elif not parse_time(scores_since):
                rescanned = iso(now)  # everything is read

        traces = Prefetch(pages(p.fetch_traces, traces_since, max_pages=self.max_pages))
        scores = Prefetch(pages(p.fetch_scores, scores_since, max_pages=self.max_pages))
        try:
            trace_resume = self._drain(traces, lambda raw: self._take_trace(raw, traces_since))
            self._result.skipped += len(self._pending_skips)
            self._pending_skips.clear()
            score_resume = self._drain(scores, lambda raw: self._take_score(raw, wm.get("scores")))
        finally:
            traces.close()
            scores.close()
        self._flush()
        if p.cursor_watermark:
            self._result.watermark = {"traces": trace_resume or traces_since, "scores": score_resume or wm.get("scores")}
        else:
            self._result.watermark = {"traces": iso(self._until), "scores": iso(self._until)}
            if rescanned:
                self._result.watermark["rescanned"] = rescanned
        return self._result

    # -- streams ------------------------------------------------------------------------

    def _drain(self, stream: Prefetch, take: Callable[[dict[str, Any]], None]) -> str | None:
        resume = None
        for page in stream:
            if self.check_stop is not None:
                self.check_stop()
            if self.clock() > self._deadline:
                raise SourceUnreachableError(
                    f"{self.provider.name} sync took longer than {self.max_seconds:.0f}s (GRAD_SOURCES_SYNC_MAX_SECONDS); "
                    "the next sync starts again from the last completed sync"
                )
            for raw in page.items:
                if self.check_stop is not None:
                    self.check_stop()
                try:
                    take(raw)
                except Exception as exc:  # one malformed row must not stop the sync
                    self._skip(f"{type(exc).__name__}: {exc}")
                # Outside the try: a failed part upload, a stop or a lost lease ends the sync.
                self._maybe_flush()
            resume = page.resume or resume
        return resume

    def _in_window(self, when: str | None, lower: str | None) -> bool:
        """Time-watermarked streams take rows in (lower, now - SETTLE]; rows without a time always."""
        if self.provider.cursor_watermark:
            return True
        at = parse_time(when)
        if at is None:
            return True
        low = parse_time(lower)
        return (low is None or at > low) and at <= self._until

    def _take_trace(self, raw: dict[str, Any], since: str | None) -> None:
        record = self.provider.to_record(raw)
        if record is None or not record.get("id"):
            self._skip("no trace id or no messages")
            return
        if not self._in_window(record.get("timestamp"), since):
            return
        rid = str(record["id"])
        filters = self.provider.filters
        if self._seen.get(rid) == LEFT_OUT:
            if rid in self._capped_rids and filters.matches(record) and (record.get("scores") or record.get("expected_output") is not None):
                self._add_score(ScoreUpdate(rid, record.get("scores") or {}, record.get("expected_output"), record.get("timestamp")))
            return  # a page boundary read again
        multi_gen = self.provider.multi_generation_traces
        if not filters.matches(record):
            if not multi_gen or (rid not in self._seen and is_usable(record)):
                self._leave_out(rid, "filtered")
            return
        if not sampled(rid, self.sample_rate):
            if not multi_gen or rid not in self._seen:
                self._leave_out(rid, "sampled_out")
            return
        if multi_gen and not is_usable(record):
            prev_ts = self._trace_times.get(rid)
            rec_ts = record.get("timestamp")
            scores = record.get("scores") or {}
            expected = record.get("expected_output")
            if prev_ts and rec_ts and str(rec_ts) < prev_ts:
                # Preserve non-conflicting score names without overwriting feedback from a newer trace row.
                seen_keys = self._trace_score_keys.get(rid, ())
                scores = {k: v for k, v in scores.items() if k not in seen_keys}
                if rid in self._trace_has_expected:
                    expected = None
            if scores or expected is not None:
                self._add_score(ScoreUpdate(rid, scores, expected, rec_ts))
            if rid not in self._seen:
                self._pending_skips.add(rid)
            return
        if rid not in self._seen and self.max_records is not None and self._result.traces >= self.max_records:
            # Over the budget: no new content, but feedback on a trace synced before still lands.
            if record.get("scores") or record.get("expected_output") is not None:
                self._add_score(ScoreUpdate(rid, record.get("scores") or {}, record.get("expected_output"), record.get("timestamp")))
            self._capped_rids.add(rid)
            self._leave_out(rid, "capped")
            return
        prev_ts = self._trace_times.get(rid)
        rec_ts = record.get("timestamp")
        obj_id = identifier(raw.get("id") or raw.get("uuid") or raw.get("score_id"))
        rec_rev = revision_key(self.provider.object_revision(raw))
        if multi_gen:
            same_ts = prev_ts is not None and rec_ts is not None and str(rec_ts) == prev_ts
            revs_for_ts = self._trace_revs.get(rid) if same_ts else None
            same_obj_older_rev = bool(
                revs_for_ts and obj_id is not None and obj_id in revs_for_ts and rec_rev < revs_for_ts[obj_id]
            )
            if (prev_ts and rec_ts and str(rec_ts) < prev_ts) or same_obj_older_rev:
                return
        rule = filters.score_rule()
        if rule:
            record["metadata"] = {**(record.get("metadata") or {}), SCORE_FILTER: rule}
        digest = _digest(record)
        if self._seen.get(rid) == digest:
            if multi_gen:
                self._record_trace_rev(rid, rec_ts, prev_ts, obj_id, rec_rev)
            return
        self._pending_skips.discard(rid)
        if rid not in self._seen:
            self._result.traces += 1
        self._seen[rid] = digest
        if multi_gen:
            self._record_trace_rev(rid, rec_ts, prev_ts, obj_id, rec_rev)
            if record.get("scores"):
                self._trace_score_keys.setdefault(rid, set()).update(record["scores"])
            if record.get("expected_output") is not None:
                self._trace_has_expected.add(rid)
        self._traces.pop(rid, None)
        self._traces[rid] = record
        if rid in self._scores and (record.get("scores") or record.get("expected_output") is not None):
            # Ensure a newer usable row's inline scores supersede any stale queued update.
            self._add_score(ScoreUpdate(rid, record.get("scores") or {}, record.get("expected_output"), record.get("timestamp")))

    def _record_trace_rev(
        self, rid: str, rec_ts: Any, prev_ts: str | None, obj_id: str | None, rec_rev: tuple[int, int, str]
    ) -> None:
        if not rec_ts:
            return
        ts = str(rec_ts)
        if prev_ts is None or ts > prev_ts:
            self._trace_times[rid] = ts
            self._trace_revs[rid] = {obj_id: rec_rev} if obj_id is not None else {}
        elif ts == prev_ts and obj_id is not None:
            cur = self._trace_revs.setdefault(rid, {})
            if obj_id not in cur or rec_rev > cur[obj_id]:
                cur[obj_id] = rec_rev

    def _leave_out(self, rid: str, why: str) -> None:
        self._pending_skips.discard(rid)
        self._seen[rid] = LEFT_OUT
        setattr(self._result, why, getattr(self._result, why) + 1)

    def _take_score(self, raw: dict[str, Any], since: str | None) -> None:
        update = self.provider.to_score_update(raw)
        if update is None or not (update.scores or update.expected_output is not None):
            return
        if not sampled(update.trace_id, self.sample_rate):
            return
        if not self._in_window(update.updated_at, since):
            return
        self._add_score(update)

    def _add_score(self, update: ScoreUpdate) -> None:
        old = self._scores.get(update.trace_id)
        self._scores[update.trace_id] = old.merge(update) if old else update

    # -- batching -----------------------------------------------------------------------

    def _maybe_flush(self) -> None:
        if len(self._traces) + len(self._scores) >= self.batch_size:
            self._flush()

    def _flush(self) -> None:
        batch = list(self._traces.values())
        for update in self._scores.values():
            record = update.to_record(self.provider.name)
            key = f"score:{update.trace_id}"
            digest = _digest(record)
            if self._seen.get(key) != digest:
                self._seen[key] = digest
                batch.append(record)
        self._traces, self._scores = {}, {}
        if batch:
            self.emit_batch(batch)
            self._result.records += len(batch)

    def _skip(self, message: str) -> None:
        self._result.skipped += 1
        if len(self._result.errors) < MAX_ERRORS:
            self._result.errors.append(f"{self.provider.name}: {message}")
