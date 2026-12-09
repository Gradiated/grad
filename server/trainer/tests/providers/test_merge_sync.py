from __future__ import annotations

import unittest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from grad_trainer.errors import SourceAPIChangedError
from grad_trainer.providers.base import Page, SourceSpec, iso
from grad_trainer.providers.filters import sampled
from grad_trainer.providers.langfuse import LangfuseProvider
from grad_trainer.providers.merge_sync import MergeSync, PROBE
from grad_trainer.segments import record_to_row, passes_score_filter

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=timezone.utc)
STARTED = iso(NOW - timedelta(seconds=30))


def trace(ident: str, *, time: str = STARTED, project: str = "production") -> dict[str, Any]:
    return {
        "traceId": ident,
        "id": f"root-{ident}",
        "type": "GENERATION",
        "projectId": project,
        "startTime": time,
        "input": "Question",
        "output": "Answer",
        "model": "model",
    }


def score(
    ident: str, value: Any, *, score_id: str = "feedback", kind: str = "NUMERIC", edited: int = 0
) -> dict[str, Any]:
    return {
        "id": score_id,
        "subject": {"kind": "trace", "id": ident},
        "projectId": "production",
        "name": "review",
        "timestamp": STARTED,
        "updatedAt": iso(NOW + timedelta(minutes=edited)),
        "dataType": kind,
        "value": value,
    }


class Provider(LangfuseProvider):
    def __init__(self, traces=(), scores=(), *, filters=None, fail=False):
        super().__init__(SourceSpec(project_scope="production", filters=filters or {}))
        self.traces, self.scores, self.fail = list(traces), list(scores), fail
        self.calls = []

    def fetch_traces(self, since, cursor):
        self.calls.append(("traces", since, cursor))
        start = int(cursor or 0)
        end = start + 2
        return Page(self.traces[start:end], str(end) if end < len(self.traces) else None)

    def fetch_scores(self, since, cursor):
        self.calls.append(("scores", since, cursor))
        if self.fail:
            raise ConnectionError("provider page interrupted")
        return Page(self.scores)


class Dataset:
    def __init__(self):
        self.records = {}
        self.checkpoint = {}
        self.version = 0
        self.lookups = []
        self.versions = {}
        self.replay_page_size = 100

    def lookup(self, ids, metadata_only, cursor, replay_version=None):
        self.lookups.append((ids, metadata_only))
        if replay_version is not None:
            snapshot = list(self.versions[replay_version].values())
            at = int(cursor or 0)
            end = at + self.replay_page_size
            return {"records": snapshot[at:end], "cursor": str(end) if end < len(snapshot) else None}
        results = [self.records[rid] for rid in ids if rid in self.records]
        if metadata_only:
            results = [{k: v for k, v in record.items() if k != "raw"} for record in results]
        return {"records": results, "cursor": None}

    def sync(self, path: Path, provider: Provider, *, now=NOW, max_pages=32, publish=True, **options):
        out = []
        work = path / str(len(list(path.iterdir())))
        work.mkdir()
        engine = MergeSync(
            provider,
            {"source_id": "source", "dataset_version": self.version, "watermark": self.checkpoint, **options},
            self.lookup,
            out.extend,
            work,
            now=lambda: now,
            max_pages=max_pages,
        )
        result = engine.run()
        if publish:
            self.checkpoint = result.checkpoint
            if out:
                self.version += 1
                self.records.update({row["id"]: row for row in out})
                self.versions[self.version] = deepcopy(self.records)
        return result


class MergeSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = Path(self.enterContext(TemporaryDirectory()))

    def test_fresh_trace_and_identical_retry_only_reads_revision_probe(self) -> None:
        dataset = Dataset()
        provider = Provider([trace("a")], [score("a", 0.9)])
        outcome = dataset.sync(self.path, provider)
        assert (outcome.fetched_traces, outcome.fetched_scores, outcome.new_rows, outcome.updated_rows) == (1, 1, 1, 0)
        assert dataset.version == 1
        repair = {"from": STARTED, "to": iso(NOW)}
        assert dataset.sync(self.path, provider, **repair).records == 0
        assert dataset.version == 1
        assert len([ids for ids, _ in dataset.lookups if ids]) == 1
        assert all(metadata_only for _, metadata_only in dataset.lookups)
        assert dataset.records[provider.record_id("a", project="production")]["metadata"][PROBE]


    def test_partial_fetch_and_pre_publish_crash_do_not_move_checkpoint(self) -> None:
        dataset = Dataset()
        with self.assertRaises(ConnectionError):
            dataset.sync(self.path, Provider([trace("a")], fail=True))
        result = dataset.sync(self.path, Provider([trace("a")]), publish=False)
        assert result.records == 1
        assert dataset.version == 0 and not dataset.checkpoint and not dataset.records
        assert dataset.sync(self.path, Provider([trace("a")])).new_rows == 1


    def test_late_feedback_then_root_and_out_of_order_score_edit(self) -> None:
        dataset = Dataset()
        interval = {"from": STARTED, "to": iso(NOW + timedelta(minutes=30))}
        provider = Provider(scores=[score("a", 0.8, edited=10), score("a", "corrected", score_id="fix", kind="CORRECTION")])
        assert dataset.sync(self.path, provider, **interval).deferred_rows == 1
        ident = provider.record_id("a", project="production")
        assert not passes_score_filter(record_to_row(dataset.records[ident], 0))
        provider = Provider([trace("a")], [score("a", 0.1)])
        added = dataset.sync(self.path, provider, **interval)
        assert added.new_rows == 1 and not added.deferred_rows
        record = dataset.records[ident]
        assert record["scores"] == {"review": 0.8}
        assert record["expected_output"] == "corrected"
        assert dataset.sync(self.path, Provider(scores=[score("a", 0.1)]), **interval).records == 0
        edited = dataset.sync(self.path, Provider(scores=[score("a", 1, edited=20)]), **interval)
        assert edited.updated_rows == 1 and not edited.new_rows and edited.fetched_traces == 0
        assert dataset.records[ident]["scores"] == {"review": 1}


    def test_reconciliation_finds_trace_after_forward_checkpoint_and_repair_noops(self) -> None:
        dataset = Dataset()
        assert dataset.sync(self.path, Provider()).records == 0
        assert dataset.checkpoint["traces"] == iso(NOW)
        lazy = Provider([trace("late")])
        assert dataset.sync(self.path, lazy, now=NOW + timedelta(minutes=1)).records == 0
        result = dataset.sync(self.path, lazy, now=NOW + timedelta(minutes=16))
        # The reread starts a window before the previous checkpoint (NOW + 1 minute).
        assert result.reconciled_from == iso(NOW - timedelta(minutes=59))
        assert result.new_rows == 1
        checkpoint = dict(dataset.checkpoint)
        assert dataset.sync(self.path, lazy, **{"from": STARTED, "to": iso(NOW)}).records == 0
        assert dataset.checkpoint == checkpoint


    def test_hourly_schedule_reconciles_trace_that_arrived_after_the_last_sync(self) -> None:
        dataset = Dataset()
        assert dataset.sync(self.path, Provider()).records == 0
        # Started five minutes before that sync, readable only after it.
        late = Provider([trace("late", time=iso(NOW - timedelta(minutes=5)))])
        result = dataset.sync(self.path, late, now=NOW + timedelta(minutes=61))
        assert result.new_rows == 1
        assert result.reconciled_from == iso(NOW - timedelta(hours=1))


    def test_changed_object_with_unchanged_revision_replaces_the_stored_one(self) -> None:
        dataset = Dataset()
        ident = Provider().record_id("a", project="production")
        repair = {"from": STARTED, "to": iso(NOW)}
        for output in ("partial", "final", "edited", "x", "y", "z"):
            changed = dataset.sync(self.path, Provider([{**trace("a"), "output": output}]), **repair)
            assert changed.records == 1, output
            (stored,) = [obj for obj in dataset.records[ident]["raw"]["objects"] if obj["kind"] == "observation"]
            assert stored["payload"]["output"] == output
        # The same content again is covered by the stored revision probe.
        assert dataset.sync(self.path, Provider([{**trace("a"), "output": "z"}]), **repair).records == 0


    def test_score_filter_and_cap_backlog_and_replay(self) -> None:
        dataset = Dataset()
        filter_ = {"min_score": 0.5}
        provider = Provider([trace("a"), trace("b"), trace("c")], [score("a", 0.6), score("b", 0.9)], filters=filter_)
        assert dataset.sync(self.path, provider, max_records=1).capped_rows == 1
        assert "forward_batch" in dataset.checkpoint
        second = dataset.sync(self.path, provider, max_records=2)
        assert (second.new_rows, second.capped_rows, second.has_more) == (1, 0, False)
        assert sum(passes_score_filter(record_to_row(r, 0)) for r in dataset.records.values()) == 2
        provider = Provider(filters=filter_)
        assert dataset.sync(self.path, provider, replay=True).records == 0
        assert not provider.calls
        for record in dataset.records.values():
            record["raw"]["mapper_version"] = 0
        assert dataset.sync(self.path, provider, replay=True).records == 3
        assert dataset.sync(self.path, provider, replay=True).records == 0


    def test_bulk_repair_is_bounded_and_can_resume_provider_cursor(self) -> None:
        dataset = Dataset()
        provider = Provider([trace(str(i)) for i in range(7)])
        interval = {"from": STARTED, "to": iso(NOW)}
        for i, count in enumerate([2, 2, 2, 1]):
            outcome = dataset.sync(self.path, provider, max_pages=1, **interval)
            assert (outcome.new_rows, outcome.has_more) == (count, i < 3)
        assert len(dataset.records) == 7
        assert "traces" not in dataset.checkpoint
        assert dataset.sync(self.path, provider, max_pages=1, **interval).records == 0


    def test_legacy_record_id_survives_repair_and_projects_are_distinct(self) -> None:
        dataset = Dataset()
        dataset.records["a"] = {
            "id": "a",
            "messages": [{"role": "user", "content": "old prompt"}],
            "metadata": {"source": "langfuse"},
        }
        dataset.version = 1
        dataset.checkpoint = {"traces": iso(NOW), "scores": iso(NOW)}
        repair = {"from": STARTED, "to": iso(NOW)}
        provider = Provider([trace("a")])
        assert dataset.sync(self.path, provider, **repair).updated_rows == 1
        assert list(dataset.records) == ["a"]
        assert dataset.sync(self.path, provider, **repair).records == 0
        different_project = Provider([trace("a", project="development")])
        assert dataset.sync(self.path, different_project, **repair).new_rows == 1
        assert set(dataset.records) == {"a", different_project.record_id("a", project="development")}


    def test_another_sources_filter_cannot_hide_a_visible_record(self) -> None:
        dataset = Dataset()
        original = Provider([trace("a")], [score("a", 0.6)])
        result = dataset.sync(self.path, original, source_id="original")
        assert result.new_rows == 1
        strict = Provider([trace("a")], [score("a", 0.7, edited=10)], filters={"min_score": 0.95})
        result = dataset.sync(self.path, strict, source_id="strict", **{"from": STARTED, "to": iso(NOW)})
        assert result.updated_rows == 1
        assert result.filtered_rows == 0
        assert passes_score_filter(record_to_row(next(iter(dataset.records.values())), 0))


    def test_an_expired_page_cursor_restarts_the_same_repair_window(self) -> None:
        class ExpiringProvider(Provider):
            expired = False

            def fetch_traces(self, since, cursor):
                if cursor and self.expired:
                    self.expired = False
                    raise SourceAPIChangedError("expired provider cursor")
                return super().fetch_traces(since, cursor)

        dataset = Dataset()
        provider = ExpiringProvider([trace(str(i)) for i in range(3)])
        interval = {"from": STARTED, "to": iso(NOW)}
        assert dataset.sync(self.path, provider, max_pages=1, **interval).new_rows == 2
        provider.expired = True
        result = dataset.sync(self.path, provider, max_pages=2, **interval)
        assert (result.new_rows, result.records, result.has_more) == (1, 1, False)
        assert len(dataset.records) == 3


    def test_mapping_replay_resumes_discovery_and_preserves_a_newer_score(self) -> None:
        dataset = Dataset()
        dataset.replay_page_size = 1
        dataset.sync(self.path, Provider([trace("a"), trace("b"), trace("c")]))
        for row in dataset.records.values():
            row["raw"]["mapper_version"] = 0
        original = dataset.version
        targets = list(dataset.records.values())
        first = dataset.sync(self.path, Provider(), replay=True, max_pages=1)
        assert first.records == 1 and first.has_more
        assert first.checkpoint["replay_batch"]["version"] == original
        second = targets[1]["raw"]["trace_id"]
        repair = {"from": STARTED, "to": iso(NOW)}
        assert dataset.sync(self.path, Provider(scores=[score(second, 0.96, edited=10)]), **repair).updated_rows == 1
        last = dataset.sync(self.path, Provider(), replay=True, max_pages=2)
        assert last.records == 1 and not last.has_more
        assert dataset.records[targets[1]["id"]]["scores"] == {"review": 0.96}
        assert "replay_batch" not in dataset.checkpoint


    def test_full_rescan_keeps_stable_sampling_and_does_not_remove_absent_objects(self) -> None:
        dataset = Dataset()
        traces = [trace(str(i)) for i in range(13)]
        provider = Provider(traces)
        identities = [provider.record_id(str(i), project="production") for i in range(len(traces))]
        selected = {rid for rid in identities if sampled(rid, 0.5)}
        original = dataset.sync(self.path, provider, sample_rate=0.5)
        assert set(dataset.records) == selected
        assert original.sampled_out_rows == len(traces) - len(selected)
        version = dataset.version

        rescan = dataset.sync(self.path, Provider(traces[1:]), full=True, sample_rate=0.5)
        assert rescan.records == 0
        assert set(dataset.records) == selected
        assert dataset.version == version
