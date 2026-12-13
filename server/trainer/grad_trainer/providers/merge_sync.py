"""Merge bounded provider pages into a pinned version's Parquet state."""

from __future__ import annotations

import itertools
import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Protocol

from ..errors import PaginationLoopError, SourceAPIChangedError, SourceUnreachableError
from ..parts import record_error
from ..records import SCORE_FILTER, SCORE_UPDATE, is_usable
from ..segments import passes_score_filter, record_to_row
from .base import Page, Provider, Raw, iso, parse_time
from .filters import sampled
from .langfuse import BinaryMappingError, BinaryObservationError
from .langfuse_manifest import LangfuseManifestProvider
from .raw import ProviderObject, content_hash, raw_record, read_objects, revision_key
from .sync import MAX_EMPTY_PAGES, MAX_ERRORS, MAX_SYNC_SECONDS, RESCAN_EVERY, SETTLE

PROBE = "_grad_provider_revisions"
OWNER = "_grad_source_id"
PROJECT = "_grad_provider_project"
POLICY = "_grad_source_filter"
MAX_BATCH_PAGES = int(os.environ.get("GRAD_SOURCE_BATCH_PAGES") or 32)
MAX_BATCH_BYTES = int(os.environ.get("GRAD_SOURCE_BATCH_BYTES") or 64 * 1024 * 1024)
PROBE_IDS = 128
# Record IDs the cap kept hidden, retried first by the next sync (the oldest are dropped).
CAPPED = "capped_ids"
MAX_CAPPED = 10_000
LOOKUP_IDS = 32


class Lookup(Protocol):
    def __call__(
        self, ids: list[str], metadata_only: bool, cursor: str | None, replay_version: int | None = None, /
    ) -> dict[str, Any]: ...


@dataclass
class Result:
    from_: str | None = None
    to: str | None = None
    reconciled_from: str | None = None
    fetched_traces: int = 0
    fetched_scores: int = 0
    new_rows: int = 0
    updated_rows: int = 0
    filtered_rows: int = 0
    deferred_rows: int = 0
    sampled_out_rows: int = 0
    capped_rows: int = 0
    error_count: int = 0
    has_more: bool = False
    errors: list[str] = field(default_factory=list)
    checkpoint: dict[str, Any] = field(default_factory=dict)
    records: int = 0

    def stats(self) -> dict[str, Any]:
        return {
            "from": self.from_,
            "to": self.to,
            "reconciled_from": self.reconciled_from,
            "fetched_traces": self.fetched_traces,
            "fetched_scores": self.fetched_scores,
            "new_rows": self.new_rows,
            "updated_rows": self.updated_rows,
            "filtered_rows": self.filtered_rows,
            "deferred_rows": self.deferred_rows,
            "sampled_out_rows": self.sampled_out_rows,
            "capped_rows": self.capped_rows,
            "error_count": self.error_count,
            "checkpoint": self.checkpoint,
            "has_more": self.has_more,
        }

    def error(self, message: str) -> None:
        self.error_count += 1
        self.note(message)

    def note(self, message: str) -> None:
        if len(self.errors) < MAX_ERRORS:
            self.errors.append(message)


class Spool:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA cache_size = -4096")
        self.db.execute("PRAGMA temp_store = FILE")
        self.db.execute("""
            CREATE TABLE objects (
                record_id TEXT, kind TEXT, id TEXT,
                rev_kind INTEGER, rev_len INTEGER, rev TEXT, digest TEXT, data TEXT,
                id_hash BLOB,
                PRIMARY KEY (record_id, kind, id)
            ) WITHOUT ROWID
        """)
        self.db.execute("CREATE INDEX grouped ON objects (id_hash, record_id, kind, id)")
        self.db.execute("CREATE TABLE admissions (id TEXT PRIMARY KEY, data TEXT) WITHOUT ROWID")

    def admit(self, record: Raw) -> None:
        # A pinned lookup still sees the cap-hidden snapshot. Keep the newly
        # admitted version on disk alongside the page spool until merge.
        self.db.execute("INSERT INTO admissions VALUES (?, ?)", (record["id"], json.dumps(record, ensure_ascii=False)))

    def admission(self, rid: str) -> Raw:
        row = self.db.execute("SELECT data FROM admissions WHERE id = ?", (rid,)).fetchone()
        return json.loads(row[0])

    def add(self, rid: str, obj: ProviderObject) -> int:
        data = json.dumps(
            {
                "provider": obj.provider,
                "project": obj.project,
                "trace_id": obj.trace_id,
                "objects": [obj.to_wire()],
                "version": 1,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self.db.execute(
            """
            INSERT INTO objects VALUES (?,?,?,?,?,?,?,?,?)
            ON CONFLICT (record_id, kind, id) DO UPDATE SET
                rev_kind = excluded.rev_kind, rev_len = excluded.rev_len,
                rev = excluded.rev, digest = excluded.digest, data = excluded.data
            WHERE (excluded.rev_kind, excluded.rev_len, excluded.rev) >=
                (objects.rev_kind, objects.rev_len, objects.rev)
        """,
            (
                rid,
                obj.kind,
                obj.id,
                *revision_key(obj.revision),
                obj.hash,
                data,
                hashlib.md5(rid.encode()).digest()[:8],
            ),
        )
        return len(data.encode())

    def groups(self) -> Iterator[tuple[str, list[ProviderObject]]]:
        rows = self.db.execute("SELECT record_id, data FROM objects ORDER BY id_hash, record_id, kind, id")
        for rid, group in itertools.groupby(rows, key=lambda row: row[0]):
            yield rid, [obj for _, data in group for obj in read_objects(json.loads(data))]

    def close(self) -> None:
        self.db.close()


def _visible(record: Raw | None) -> bool:
    if not record:
        return False
    metadata = record.get("metadata") or {}
    if metadata.get("score_update") is True:
        return False
    return passes_score_filter(record_to_row(record, 0))


def _pending_batches(raw: Any) -> dict[str, Raw]:
    """Copy the batch index without mutating the committed snapshot."""
    saved = raw.get("pending_observations") if isinstance(raw, dict) else None
    if not isinstance(saved, dict):
        return {}
    if isinstance(saved.get("batch"), str):  # Earlier single-batch snapshots.
        return {saved["batch"]: saved}
    return dict(saved)


def _covered(existing: Raw | None, incoming: list[ProviderObject]) -> bool:
    revisions = (existing or {}).get("metadata", {}).get(PROBE)
    if not isinstance(revisions, list):
        return False
    previous = {(kind, ident): (revision_key(rev), digest) for kind, ident, rev, digest in revisions}
    # Covered: a newer revision is stored, or this exact one. An equal revision with other
    # content is a change the provider didn't version (an unfinished run, then finished).
    return all(
        (prior := previous.get((obj.kind, obj.id))) is not None
        and (prior[0] > obj.order[0] or prior == obj.order)
        for obj in incoming
    )


def _batched(items: Iterable[Any], n: int) -> Iterator[list[Any]]:
    feed = iter(items)
    while chunk := list(itertools.islice(feed, n)):
        yield chunk


class MergeSync:
    def __init__(
        self,
        provider: Provider,
        source: Raw,
        lookup: Lookup,
        emit_batch: Callable[[list[Raw]], None],
        workdir: Path,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        max_pages: int = MAX_BATCH_PAGES,
        max_bytes: int = MAX_BATCH_BYTES,
        check_stop: Callable[[], None] | None = None,
    ) -> None:
        self.provider = provider
        provider.whole_traces = True
        self.source = source
        self.lookup = lookup
        self.emit_batch = emit_batch
        self.workdir = workdir
        self.now = now()
        self.max_pages = max(1, max_pages)
        self.max_bytes = max(1, max_bytes)
        self.check_stop = check_stop
        self.watermark = dict(source.get("merge_watermark", source.get("watermark")) or {})
        self.result = Result(checkpoint=dict(self.watermark))
        self.deadline = time.monotonic() + MAX_SYNC_SECONDS
        self.sample_rate = float(source.get("sample_rate", 1.0))
        self.cap = source.get("max_records")
        self.scope = source.get("source_id")
        # A changed policy rereads and remaps this source's stored records it meets again.
        self.policy = content_hash({"filters": provider.spec.filters, "sample_rate": self.sample_rate})
        self.stalled = False
        self.manifest_batch: str | None = None
        self.pending_count = 0
        self.pending_errors: dict[str, str] = {}
        self.retired_pending: set[str] = set()
        self.more_observations = False
        self.capped: list[str] = []
        # Records the capped retry admitted: a later page of this sync updates them, uncharged.
        self.admitted: set[str] = set()
        self.sampled_out_retries: set[str] = set()
        self.legacy = bool(self.watermark and self.watermark.get("format") != 2 or self.watermark.get("legacy_ids"))

    def _ensure_time(self) -> None:
        if self.check_stop is not None:
            self.check_stop()
        if time.monotonic() > self.deadline:
            raise SourceUnreachableError(
                f"{self.provider.name} sync exceeded its job time limit; the checkpoint is unchanged"
            )

    def run(self) -> Result:
        if self.source.get("dataset_version"):
            # Waits until the pinned version is readable; the job's time limit starts after.
            self.lookup([], True, None)
            self.deadline = time.monotonic() + MAX_SYNC_SECONDS
        if self.source.get("replay"):
            self._replay()
            self._keep_capped()
            return self.result
        self.provider.set_deadline(self.deadline)
        repair = self.source.get("from") is not None
        full = self.source.get("full") is True
        self.provider.full_rescan = full
        manifest = self.source.get("manifest")
        explicit = repair or full or manifest is not None
        key = "manifest_batch" if manifest is not None else "requested_batch" if explicit else "forward_batch"
        mode = "manifest" if manifest is not None else "repair" if repair else "full" if full else "incremental"
        batch = self.watermark.get(key)
        targets = {"mode": mode, "from": self.source.get("from"), "to": self.source.get("to")}
        if manifest is None:
            targets["filter_policy"] = self.policy
        if manifest is not None:
            targets["manifest"] = {
                "key": manifest["key"],
                "upload_id": manifest["upload_id"],
                "files": {file["key"]: file["upload_id"] for file in manifest["files"]},
            }
            if isinstance(batch, dict) and batch.get("request") != targets:
                # A different export replaces an unfinished one (its staged files may be gone).
                previous = (batch.get("request") or {}).get("manifest") or {}
                self.result.note(f"Abandoned the unfinished import of Langfuse manifest {previous.get('key')}")
        if not isinstance(batch, dict) or batch.get("request") != targets:
            batch = self._start_batch(explicit, targets)
        self.result.to = batch["until"] if not self.provider.cursor_watermark else None
        self.result.from_ = batch["trace_since"] if not self.provider.cursor_watermark else None
        if isinstance(self.provider, LangfuseManifestProvider):
            self.result.from_, self.result.to = self.provider.window
        self.result.reconciled_from = batch.get("reconciled_from")
        until = parse_time(batch["until"])
        assert until is not None
        self.provider.set_sync_window(until)
        if isinstance(self.provider, LangfuseManifestProvider):
            self.manifest_batch = content_hash([self.scope, targets, batch["started"]])
            self.pending_count = batch.get("pending_count", 0)
            self.pending_errors = dict(batch.get("pending_errors", {}))

        spool = Spool(self.workdir / "provider-objects.sqlite")
        try:
            # Retry oldest first even if the provider no longer returns these objects.
            retry_ids = list(dict.fromkeys(self.result.checkpoint.pop(CAPPED, None) or []))
            self.capped.extend(self._remap(retry_ids, retry=spool))
            progressed = dict(batch)
            for name in ("trace", "score"):
                if not batch.get(f"{name}_done"):
                    progressed.update(self._fetch(spool, batch, name, until))
            for message in getattr(self.provider, "notes", ()):
                self.result.note(message)
            if self.manifest_batch:
                self.more_observations = not progressed.get("trace_done")
            for groups in _batched(spool.groups(), PROBE_IDS):
                self._ensure_time()
                self._merge(groups, spool)
            # Only retries with no fresh objects still need their stored snapshot.
            for ids in _batched(sorted(self.sampled_out_retries), LOOKUP_IDS):
                self._ensure_time()
                self._emit([item for rid in ids
                            if (item := self._sampled_record(rid, [], spool.admission(rid), cap_retry=True))])
            # A full last page can be followed by an empty EOF page. No
            # later object will trigger _candidate for an unresolved trace.
            if self.pending_count and not self.more_observations:
                # Older checkpoints predate the sampling high-water mark.
                if self.sample_rate < batch.get("pending_rate", 1.0):
                    self._reconcile_sampling(progressed)
                else:
                    progressed.pop("sampling_cursor", None)
            if self.pending_count:
                if not self.more_observations and not progressed.get("sampling_cursor"):
                    message = next(iter(self.pending_errors.values()), None)
                    raise BinaryObservationError(message or "Unresolved binary fields in Langfuse observations_v2 export")
                progressed.update(pending_count=self.pending_count, pending_errors=self.pending_errors)
                prior_rate = batch.get("pending_rate", 1.0) if batch.get("pending_count") else 0
                progressed["pending_rate"] = max(self.sample_rate, prior_rate)
            else:
                progressed.pop("pending_count", None)
                progressed.pop("pending_errors", None)
                progressed.pop("pending_rate", None)
        finally:
            spool.close()

        # A capped record is stored hidden with its feedback and retried by ID, so both
        # streams move on; raising the cap or a new UTC day drains the backlog.
        self._keep_capped()
        done = bool(progressed.get("trace_done") and progressed.get("score_done") and not self.pending_count)
        # Records held back by the cap are more to come: the API waits for the cap, not a continuation.
        self.result.has_more = (not done and not self.stalled) or bool(self.capped)
        checkpoint = self.result.checkpoint
        checkpoint["format"] = 2
        if self.legacy:
            checkpoint["legacy_ids"] = True
        if not done:
            checkpoint[key] = progressed
        else:
            checkpoint.pop(key, None)
            if not repair and (not full or not checkpoint.get("traces")):
                if self.provider.cursor_watermark:
                    for name, stream in (("trace", "traces"), ("score", "scores")):
                        if resume := progressed.get(f"{name}_resume"):
                            checkpoint[f"manifest_{stream}" if manifest is not None else stream] = resume
                else:
                    checkpoint["traces"] = checkpoint["scores"] = batch["until"]
                    if batch.get("reconciled_from") is not None or not batch["trace_since"]:
                        checkpoint["rescanned"] = batch.get("started", batch["until"])
        return self.result

    def _reconcile_sampling(self, batch: Raw) -> None:
        # A lower sample rate can exclude pending traces absent from the last
        # page. Rediscover their IDs from the staged export, without putting
        # an unbounded ID list in the checkpoint or scanning other sources.
        cursor = batch.pop("sampling_cursor", None)
        if batch.pop("sampling_rate", None) != self.sample_rate:
            cursor = None
        size = 0
        for _ in range(self.max_pages):
            self._ensure_time()
            page = self.provider.fetch_traces(None, cursor)
            ids: set[str] = set()
            for row in page.items:
                size += len(json.dumps(row, ensure_ascii=False).encode())
                trace_id = self.provider.trace_id(row)
                if not trace_id:
                    continue
                rid = self.provider.record_id(trace_id, project=self.provider.object_project(row))
                if not self._sampled(rid, trace_id):
                    ids.add(rid)
                    if self.legacy and len(trace_id) <= 2048:
                        ids.add(trace_id)
            for group in _batched(sorted(ids - self.retired_pending), LOOKUP_IDS):
                self._ensure_time()
                changed = []
                for old in self.lookup(group, False, None)["records"]:
                    if self.manifest_batch in _pending_batches(old.get("raw")):
                        item = self._sampled_record(old["id"], [], old, cap_retry=True)
                        if item is not None:
                            self.result.sampled_out_rows += 1
                            changed.append(item)
                self._emit(changed)
                if not self.pending_count:
                    return
            if not page.cursor:
                return
            cursor = page.cursor
            if size >= self.max_bytes:
                break
        batch.update(sampling_cursor=cursor, sampling_rate=self.sample_rate)

    def _start_batch(self, explicit: bool, targets: Raw) -> Raw:
        if targets.get("mode") == "manifest":
            traces, scores = self.watermark.get("manifest_traces"), self.watermark.get("manifest_scores")
        else:
            traces = self.watermark.get("traces") if not explicit else targets.get("from")
            scores = self.watermark.get("scores") if not explicit else targets.get("from")
        until = parse_time(targets.get("to"))
        if until is None:
            # Providers expose writes late: leave the newest SETTLE to the next sync.
            until = self.now if self.provider.cursor_watermark else self.now - SETTLE
            until = max([until, *(at for at in (parse_time(traces), parse_time(scores)) if at)])
        reconciled_from = None
        seconds = float(self.source.get("reconciliation_seconds", 3600))
        last = parse_time(self.watermark.get("rescanned"))
        every = min(RESCAN_EVERY, timedelta(seconds=seconds / 2))
        if (
            not explicit
            and not self.provider.cursor_watermark
            and seconds > 0
            and (last is None or self.now - last >= every)
        ):
            # Reread the window before the previous checkpoint, not just before now: an
            # object that became visible after that sync ran is older than its checkpoint,
            # however long ago the sync was (an hourly or daily schedule).
            window = timedelta(seconds=seconds)
            trace_at, score_at = parse_time(traces), parse_time(scores)
            traces = iso(min(trace_at, self.now) - window) if trace_at else None
            scores = iso(min(score_at, self.now) - window) if score_at else None
            starts = [parse_time(at) for at in (traces, scores) if at]
            if starts:
                reconciled_from = iso(min(starts))
        return {
            "request": targets,
            "trace_since": traces,
            "score_since": scores,
            "until": iso(until),
            "reconciled_from": reconciled_from,
            "started": iso(self.now),
        }

    def _fetch(self, spool: Spool, batch: Raw, stream: str, until: datetime) -> Raw:
        scores = stream == "score"
        fetch = self.provider.fetch_scores if scores else self.provider.fetch_traces
        convert = self.provider.score_object if scores else self.provider.trace_object
        cursor = batch.get(f"{stream}_cursor")
        since = batch.get(f"{stream}_since")
        lower = parse_time(since) if not self.provider.cursor_watermark else None
        resume = batch.get(f"{stream}_resume")
        pages = reached = int(batch.get(f"{stream}_pages") or 0)
        seen: set[str] = set()
        empty = 0
        size = 0
        restarted = False
        for _ in range(self.max_pages):
            self._ensure_time()
            try:
                page: Page = fetch(since, cursor)
            except SourceAPIChangedError:
                if cursor is None or restarted or self.provider.cursor_watermark:
                    raise
                # Some vendors expire pagination tokens. The pinned window can restart;
                # a replay of objects it already published costs no rows or new versions.
                cursor, resume, restarted = None, None, True
                reached, pages = pages, 0
                seen.clear()
                page = fetch(since, None)
            pages += 1
            if scores:
                self.result.fetched_scores += len(page.items)
            else:
                self.result.fetched_traces += len(page.items)
            for raw in page.items:
                if self.check_stop is not None:
                    self.check_stop()
                try:
                    item = convert(raw)
                    if item is None:
                        if not scores:
                            self.result.error(f"{self.provider.name} observation has no trace identity")
                        continue
                    at = parse_time(self.provider.object_time(item)) if not self.provider.cursor_watermark else None
                    if at is not None and ((lower is not None and at < lower) or at >= until):
                        continue
                    ident = self.provider.record_id(item.trace_id, project=item.project)
                    size += spool.add(ident, item)
                except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
                    self.result.error(f"{self.provider.name} {stream}: {type(error).__name__}")
            resume = page.resume or resume
            if not page.cursor:
                return {f"{stream}_done": True, f"{stream}_resume": resume}
            if page.cursor == cursor or page.cursor in seen:
                raise PaginationLoopError(f"{self.provider.name} {stream} cursor did not advance")
            seen.add(page.cursor)
            cursor = page.cursor
            empty = 0 if page.items or page.resume else empty + 1
            if empty >= MAX_EMPTY_PAGES:
                raise PaginationLoopError(f"{self.provider.name} returned too many empty {stream} pages")
            if size >= self.max_bytes:
                break
        if restarted and pages <= reached:
            # Restarting again would reread the same pages: don't continue automatically.
            self.stalled = True
            self.result.note(
                f"{self.provider.name} {stream} page cursor expired again before this sync passed page {reached} "
                "of its window; it stopped continuing, and the next sync resumes from the newest cursor"
            )
        return {f"{stream}_cursor": cursor, f"{stream}_resume": resume, f"{stream}_pages": pages}

    def _map(self, rid: str, objects: list[ProviderObject], old: Raw | None, excluded: str | None) -> Raw | None:
        content = self.provider.map_objects(objects, record_id=rid)
        if content is None and old and is_usable(old) and all(obj.kind == "score" for obj in objects):
            # A legacy record's feedback: its content has no stored trace object. A trace
            # whose current revision has no content is stored hidden instead.
            content = {**old, "raw": raw_record(objects)}
            self.provider.map_scores(content, objects)
        prior = (old or {}).get("metadata", {})
        # Several sources may select the same trace; keep the admitting source's rule.
        foreign = prior.get(OWNER) is not None and prior[OWNER] != self.scope and _visible(old)
        filters = self.provider.filters
        if content is not None and excluded is None and not filters.matches(content):
            # Hide a stored record and keep a trace a later object may still qualify (its
            # generation with the model). A definite miss with nothing stored stays out.
            if foreign or (old is None and not filters.undecided(content)):
                self.result.filtered_rows += 1
                return None
            excluded = "filters"
        rule = filters.score_rule()
        owner, policy = self.scope, self.policy
        if excluded is not None:
            # Hidden in every reader; a later revision or policy can admit it again.
            rule = {"provider_pending": True, "provider_excluded": excluded}
        elif content is None:
            rule = {"provider_pending": True}
        elif foreign:
            rule = prior.get(SCORE_FILTER)
            owner, policy = prior[OWNER], prior.get(POLICY)
        record = content or {"id": rid, "raw": raw_record(objects), "source": self.provider.name}
        metadata = {k: v for k, v in (record.get("metadata") or {}).items() if k != SCORE_FILTER}
        metadata[PROBE] = [[obj.kind, obj.id, obj.revision, obj.hash] for obj in objects]
        metadata[OWNER] = owner
        metadata[PROJECT] = objects[0].project
        metadata[POLICY] = policy
        metadata[SCORE_FILTER] = {**(rule or {}), "provider_snapshot": True}
        return {**record, "metadata": metadata}

    def _retire_pending(self, rid: str, old: Raw, batches: dict[str, Raw], record: Raw | None) -> Raw:
        # Retire the durable marker together with its checkpoint count. If
        # the replacement is excluded or invalid, preserve the prior mapping.
        if self.pending_count <= 0:
            raise BinaryObservationError("Inconsistent pending Langfuse observations")
        if record is None:
            cleaned = dict(old["raw"])
            if batches:
                cleaned["pending_observations"] = batches
            else:
                del cleaned["pending_observations"]
            record = {**old, "raw": cleaned}
            if record_error(record):
                raise BinaryObservationError("Cannot clear pending Langfuse observations")
        self.pending_count -= 1
        self.retired_pending.add(rid)
        self.pending_errors.pop(content_hash(rid), None)
        return record

    def _candidate(
        self, rid: str, objects: list[ProviderObject], old: Raw | None, excluded: str | None = None,
        *, cap_retry: bool = False,
    ) -> Raw | None:
        raw = (old or {}).get("raw")
        batches = _pending_batches(raw)
        # A cap retry maps committed data only.
        batch = None if cap_retry else self.manifest_batch
        pending = batches.pop(batch, None) if batch else None
        old_objects = read_objects(raw)
        if batch and self.scope:
            # A new export replaces this source's abandoned batch only.
            batches = {key: value for key, value in batches.items() if value.get("source_id") != self.scope}
        if pending:
            objects = self.provider.merge_objects(read_objects(pending), objects)
        try:
            record = self._map(rid, self.provider.merge_objects(old_objects, objects), old, excluded)
        except BinaryObservationError as error:
            if (excluded == "sample" or not batch or not self.more_observations
                    or (raw is not None and not isinstance(raw, dict))):
                raise
            # Keep incomplete objects out of the committed mapping. Existing
            # visible content and feedback stay usable until a later page
            # supplies the missing generation or superseding root.
            batches[batch] = {**raw_record(objects), "source_id": self.scope}
            prior = old or {
                "id": rid, "source": self.provider.name,
                "metadata": {OWNER: self.scope, PROJECT: objects[0].project,
                             SCORE_FILTER: {"provider_pending": True, "provider_snapshot": True}},
            }
            metadata = dict(prior.get("metadata") or {})
            # Even an already-known generation can complete a pending trace.
            metadata.pop(PROBE, None)
            record = {**prior, "metadata": metadata, "raw": {**(raw or {}), "pending_observations": batches}}
            if record_error(record):
                raise
            if not pending:
                self.pending_count += 1
            # Bound the checkpoint independently of the number of split traces.
            if len(self.pending_errors) < MAX_ERRORS or content_hash(rid) in self.pending_errors:
                self.pending_errors[content_hash(rid)] = str(error)
            self.result.deferred_rows += 1
            return record if record != old else None
        if record is not None and old is not None:
            # Keep feedback written through Grad, hidden or not: a score name the provider
            # doesn't produce, and (outside a replay, which applies a mapper change) a value
            # the provider has overwritten unless the provider's own value changed since.
            replay = self.source.get("replay") is True
            mapped = {} if replay else self.provider.map_objects(old_objects, record_id=rid) or {}
            before, after = mapped.get("scores") or {}, record.get("scores") or {}
            scores = dict(after)
            for name, score in (old.get("scores") or {}).items():
                if name not in after or not replay and before.get(name) != score and after[name] == before.get(name):
                    scores[name] = score
            if scores:
                record["scores"] = scores
            if "expected_output" in old:
                expected, theirs = old["expected_output"], mapped.get("expected_output")
                if record.get("expected_output") is None or (
                    not replay and expected != theirs and record["expected_output"] == theirs
                ):
                    record["expected_output"] = expected
        if record is not None and batches:
            # Other manifests, live syncs and cap retries can update the
            # committed objects while a batch still needs its own generation.
            record["raw"]["pending_observations"] = batches
            record["metadata"].pop(PROBE, None)
        if record == old:
            return None
        if record is not None and (error := record_error(record)):
            self.result.error(f"{self.provider.name} mapped an invalid dataset field: {error.partition(':')[0]}")
            record = None
        if pending:
            assert old is not None
            replacement = self._retire_pending(rid, old, batches, record)
            if record is None:
                return replacement
        if record is None:
            return None
        was_visible, is_visible = _visible(old) or rid in self.admitted, _visible(record)
        if is_visible and not was_visible:
            if self.cap is not None and self.result.new_rows >= self.cap:
                self.result.capped_rows += 1
                self.capped.append(rid)
                # Hidden with no policy, so a reread of its objects also retries it.
                metadata = record["metadata"]
                metadata[SCORE_FILTER] = {"provider_pending": True, "provider_excluded": "cap", "provider_snapshot": True}
                metadata[POLICY] = None
                return record if record != old else None
            self.result.new_rows += 1
        elif is_visible:
            self.result.updated_rows += 1
        else:
            rule = record["metadata"][SCORE_FILTER]
            if rule.get("provider_excluded") is None and rule.get("provider_pending"):
                self.result.deferred_rows += 1
            elif rule.get("provider_excluded") != "sample":  # the caller counts sampling
                self.result.filtered_rows += 1
        return record

    def _emit(self, records: list[Raw]) -> None:
        if records:
            self.emit_batch(records)
            self.result.records += len(records)

    def _merge(self, groups: list[tuple[str, list[ProviderObject]]], spool: Spool) -> None:
        ids = [rid for rid, _ in groups]
        if self.legacy:
            ids.extend(objects[0].trace_id for _, objects in groups if len(objects[0].trace_id) <= 2048)
        probe = (
            {r["id"]: r for r in self.lookup(ids, True, None)["records"]} if self.source.get("dataset_version") else {}
        )
        if self.legacy:
            # A legacy score update stored before its trace names its provider only in the
            # top-level source, which the metadata probe doesn't return.
            unknown = sorted(
                {objects[0].trace_id for _, objects in groups}
                & {rid for rid, r in probe.items() if r.get("metadata", {}).get(SCORE_UPDATE) is True}
            )
            for record in self.lookup(unknown, False, None)["records"] if unknown else ():
                probe[record["id"]] = {**probe[record["id"]], "source": record.get("source")}
        changed: list[tuple[str, list[ProviderObject], str | None]] = []
        for rid, objects in groups:
            # Keep preexisting IDs when importing the old single-provider trace format.
            original = objects[0].trace_id
            stored = probe.get(original, {})
            legacy = stored.get("metadata", {})
            if (
                rid not in probe
                and self.legacy
                and (legacy.get("source") or legacy.get(SCORE_UPDATE) is True and stored.get("source")) == self.provider.name
                and legacy.get(PROJECT, objects[0].project) == objects[0].project
            ):
                rid = original
            if rid in self.sampled_out_retries:
                self.sampled_out_retries.remove(rid)
                changed.append((rid, objects, "sample"))
                continue
            previous = probe.get(rid, {}).get("metadata", {})
            shared = previous.get(OWNER, self.scope) != self.scope
            policy_changed = previous.get(OWNER) == self.scope and previous.get(POLICY) != self.policy
            if not self._sampled(rid, original):
                self.result.sampled_out_rows += 1
                # Under its current policy, a stored record of this source is hidden already.
                # Pending records omit the revision probe, even when another
                # source owns the visible trace. Check their batch IDs in raw.
                if rid in probe and (
                    (not shared and previous.get(POLICY) != self.policy)
                    or (self.pending_count and PROBE not in previous)
                ):
                    changed.append((rid, objects, "sample"))
                continue
            if rid in self.admitted and _covered(probe.get(rid), objects):
                continue  # the retry this run admitted it with these objects
            # Another source's record may be hidden under its rules; ours apply then.
            if policy_changed or shared or not _covered(probe.get(rid), objects):
                changed.append((rid, objects, None))
        for batch in _batched(changed, LOOKUP_IDS):
            ids = [rid for rid, _, _ in batch if rid in probe and rid not in self.admitted]
            known = {r["id"]: r for r in self.lookup(ids, False, None)["records"]} if ids else {}
            known.update((rid, spool.admission(rid)) for rid, _, _ in batch if rid in self.admitted)
            self._emit(
                [
                    record
                    for rid, objects, excluded in batch
                    if (record := self._guarded(rid, objects, known.get(rid), excluded)) is not None
                ]
            )

    def _sampled_record(self, rid: str, objects: list[ProviderObject], old: Raw, cap_retry: bool) -> Raw | None:
        # Retire only this manifest's incomplete batch, even on a cap retry
        # that will never see another page for the trace.
        batches = _pending_batches(old.get("raw"))
        pending = batches.pop(self.manifest_batch, None)
        cleaned = self._retire_pending(rid, old, batches, None) if pending else old
        prior = cleaned.get("metadata") or {}
        if prior.get(OWNER, self.scope) != self.scope:
            return cleaned if pending else None
        if not cap_retry and not self.source.get("replay"):
            # Keep valid incoming revisions and feedback available for replay.
            # An excluded update that cannot map must not block the manifest.
            try:
                if pending:
                    objects = self.provider.merge_objects(read_objects(pending), objects)
                updated = self._candidate(rid, objects, cleaned, "sample")
            except (BinaryMappingError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
                updated = None
            if updated is not None:
                return updated
        hidden = {"provider_pending": True, "provider_excluded": "sample", "provider_snapshot": True}
        metadata = {**prior, POLICY: self.policy, SCORE_FILTER: hidden}
        return {**cleaned, "metadata": metadata} if pending or metadata != prior else None

    def _guarded(
        self, rid: str, objects: list[ProviderObject], old: Raw | None, excluded: str | None,
        *, cap_retry: bool = False,
    ) -> Raw | None:
        """``_candidate``, skipping a record whose provider data the mapper can't read."""
        try:
            if excluded == "sample" and old:
                return self._sampled_record(rid, objects, old, cap_retry)
            return self._candidate(rid, objects, old, excluded, cap_retry=cap_retry)
        except BinaryMappingError:
            if isinstance(self.provider, LangfuseManifestProvider):
                raise
            self.result.error(f"Cannot map stored binary Langfuse fields for trace {content_hash(rid)[:12]}")
            return None
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
            self.result.error(f"{self.provider.name} record could not be mapped: {type(error).__name__}")
            return None

    def _sampled(self, rid: str, trace_id: str) -> bool:
        return sampled(rid if not self.legacy else trace_id, self.sample_rate)

    def _replay(self) -> None:
        checkpoint = self.result.checkpoint
        batch = checkpoint.get("replay_batch")
        if not isinstance(batch, dict) or batch.get("policy") != self.policy:
            batch = {"version": int(self.source["dataset_version"]), "cursor": None, "policy": self.policy}
        cursor = batch["cursor"]
        seen: set[str] = set()
        for _ in range(self.max_pages):
            self._ensure_time()
            page = self.lookup([], False, cursor, batch["version"])
            self._remap([r["id"] for r in page["records"] if self._owns_raw(r)])
            if self.result.capped_rows:
                break
            next_cursor = page.get("cursor")
            if not next_cursor:
                checkpoint.pop("replay_batch", None)
                return
            if next_cursor == cursor or next_cursor in seen:
                raise PaginationLoopError("stored provider data cursor did not advance")
            seen.add(next_cursor)
            cursor = next_cursor
        self.result.has_more = True
        checkpoint["replay_batch"] = {**batch, "cursor": cursor}

    def _remap(self, ids: list[str], *, retry: Spool | None = None) -> list[str]:
        """Maps this source's stored records again under the current mapper and policy. A
        capped retry stops at the byte budget or the cap and returns the IDs left."""
        size = 0
        for start in range(0, len(ids), LOOKUP_IDS):
            if retry and (size >= self.max_bytes or self.cap is not None and self.result.new_rows >= self.cap):
                if self.cap is not None and self.result.new_rows >= self.cap:
                    self.result.capped_rows += len(ids) - start
                return ids[start:]
            self._ensure_time()
            changed = []
            for record in self.lookup(ids[start : start + LOOKUP_IDS], False, None)["records"]:
                size += len(json.dumps(record, ensure_ascii=False, default=str))
                if not self._owns_raw(record):
                    continue
                excluded = None
                if not self._sampled(record["id"], str(record["raw"].get("trace_id"))):
                    self.result.sampled_out_rows += 1
                    if retry:
                        # A fresh page can still complete pending observations.
                        # Delay hiding this record until its objects are merged.
                        retry.admit(record)
                        self.sampled_out_retries.add(record["id"])
                        continue
                    excluded = "sample"
                if item := self._guarded(record["id"], read_objects(record["raw"]), record, excluded,
                                         cap_retry=retry is not None):
                    changed.append(item)
                    if retry and _visible(item):
                        retry.admit(item)
                        self.admitted.add(item["id"])
            self._emit(changed)
        return []

    def _keep_capped(self) -> None:
        checkpoint = self.result.checkpoint
        capped = list(dict.fromkeys([*(checkpoint.pop(CAPPED, None) or []), *self.capped]))
        if len(capped) > MAX_CAPPED:
            self.result.note(
                f"{len(capped) - MAX_CAPPED} capped records are no longer retried by ID; a full rescan admits them"
            )
            capped = capped[-MAX_CAPPED:]
        if capped:
            checkpoint[CAPPED] = capped

    def _owns_raw(self, record: Raw) -> bool:
        raw = record.get("raw")
        return (
            isinstance(raw, dict)
            and raw.get("provider") == self.provider.name
            and record.get("metadata", {}).get(OWNER) == self.scope
        )
