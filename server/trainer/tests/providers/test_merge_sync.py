from __future__ import annotations

import json
import unittest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import mock

from grad_trainer.errors import InvalidManifestError, SourceAPIChangedError
from grad_trainer.providers.base import Page, SourceSpec, iso
from grad_trainer.providers.filters import sampled
from grad_trainer.providers.langfuse import LangfuseProvider
from grad_trainer.providers.langfuse_manifest import LangfuseManifestProvider
from grad_trainer.providers.merge_sync import MergeSync, PROBE
from grad_trainer.segments import record_to_row, passes_score_filter, row_to_record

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
        if metadata_only:  # as the API's probe: id, kind (as the score_update flag) and metadata
            results = [{"id": record["id"], "metadata": record.get("metadata") or {}} for record in results]
        return {"records": results, "cursor": None}

    def sync(self, path: Path, provider: Provider, *, now=NOW, max_pages=32, max_bytes=64 << 20, publish=True, **options):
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
            max_bytes=max_bytes,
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
        # These fakes are consistent at once; test_forward_sync_leaves_the_settle_window covers it.
        self.enterContext(mock.patch("grad_trainer.providers.merge_sync.SETTLE", timedelta(0)))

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
        assert len(dataset.checkpoint["capped_ids"]) == 1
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

    def test_rescan_applies_current_filters_and_sample_to_reread_records(self) -> None:
        dataset = Dataset()
        traces = [{**trace(str(i)), "environment": "prod" if i % 2 else "dev"} for i in range(13)]
        provider = Provider(traces)
        ids = {str(i): provider.record_id(str(i), project="production") for i in range(len(traces))}
        assert dataset.sync(self.path, provider).new_rows == 13

        def visible() -> set[str]:
            return {rid for rid, row in dataset.records.items() if passes_score_filter(record_to_row(row, 0))}

        prod = Provider(traces, filters={"environment": "prod"})
        tightened = dataset.sync(self.path, prod, full=True)
        assert (tightened.filtered_rows, tightened.updated_rows, tightened.new_rows) == (7, 6, 0)
        assert visible() == {ids[str(i)] for i in range(1, 13, 2)}
        hidden = dataset.records[ids["0"]]
        assert hidden["raw"]["objects"] and hidden["metadata"][PROBE] and hidden["metadata"]["_grad_source_id"] == "source"
        version = dataset.version
        assert dataset.sync(self.path, prod, full=True).records == 0
        assert dataset.version == version

        selected = {ids[str(i)] for i in range(1, 13, 2) if sampled(ids[str(i)], 0.5)}
        sampled_down = dataset.sync(self.path, prod, full=True, sample_rate=0.5)
        assert sampled_down.sampled_out_rows == 13 - len({rid for rid in ids.values() if sampled(rid, 0.5)})
        assert visible() == selected
        assert not sampled_down.new_rows
        assert dataset.sync(self.path, prod, full=True, sample_rate=0.5).records == 0

        restored = dataset.sync(self.path, provider, full=True)
        assert restored.new_rows == 13 - len(selected)
        assert visible() == set(ids.values())

    def test_a_reconciled_record_that_no_longer_matches_becomes_hidden(self) -> None:
        dataset = Dataset()
        provider = Provider([trace("a")], [score("a", 0.6)])
        assert dataset.sync(self.path, provider).new_rows == 1
        ident = provider.record_id("a", project="production")
        dataset.records[ident]["scores"]["human"] = 1.0  # feedback written through Grad
        strict = Provider([trace("a")], [score("a", 0.6)], filters={"min_score": 0.9})
        result = dataset.sync(self.path, strict, now=NOW + timedelta(minutes=16))
        assert result.reconciled_from and (result.filtered_rows, result.updated_rows) == (1, 0)
        record = dataset.records[ident]
        assert not passes_score_filter(record_to_row(record, 0))
        assert record["scores"] == {"review": 0.6, "human": 1.0}
        relaxed = Provider([trace("a")], [score("a", 0.6)], filters={"min_score": 0.5})
        assert dataset.sync(self.path, relaxed, **{"from": STARTED, "to": iso(NOW)}).new_rows == 1
        assert dataset.records[ident]["scores"] == {"review": 0.6, "human": 1.0}

    def test_grad_feedback_on_a_hidden_record_survives_a_provider_revision(self) -> None:
        dataset = Dataset()
        repair = {"from": STARTED, "to": iso(NOW)}
        root = {**trace("a"), "type": "SPAN", "model": None}
        assert dataset.sync(self.path, Provider([root], filters={"model": "gpt"}), **repair).filtered_rows == 1
        ident = Provider().record_id("a", project="production")
        dataset.records[ident]["scores"] = {"human": 1.0}
        dataset.records[ident]["expected_output"] = "better"
        edited = Provider([{**root, "output": "Edited"}], filters={"model": "gpt"})
        assert dataset.sync(self.path, edited, **repair).filtered_rows == 1
        record = dataset.records[ident]
        assert (record["scores"], record["expected_output"]) == ({"human": 1.0}, "better")
        assert record["messages"][-1]["content"] == "Edited"

    def test_a_root_without_the_filtered_model_waits_for_its_generation(self) -> None:
        dataset = Dataset()
        repair = {"from": STARTED, "to": iso(NOW)}
        filters = {"model": "gpt"}
        root = {**trace("a"), "type": "SPAN", "model": None}
        generation = {**trace("a"), "id": "generation", "parentObservationId": "root-a", "model": "gpt", "input": None, "output": None}
        first = dataset.sync(self.path, Provider([root], filters=filters), **repair)
        assert (first.filtered_rows, first.new_rows, first.records) == (1, 0, 1)
        ident = Provider().record_id("a", project="production")
        assert not passes_score_filter(record_to_row(dataset.records[ident], 0))
        later = dataset.sync(self.path, Provider([generation], filters=filters), **repair)
        assert (later.new_rows, later.filtered_rows) == (1, 0)
        record = dataset.records[ident]
        assert record["metadata"]["model"] == "gpt" and record["messages"][0]["content"] == "Question"

        other = {**trace("b"), "model": "other"}
        definite = dataset.sync(self.path, Provider([other], filters=filters), **repair)
        assert (definite.filtered_rows, definite.records) == (1, 0)
        assert Provider().record_id("b", project="production") not in dataset.records

    def test_forward_sync_leaves_the_settle_window_for_the_next_sync(self) -> None:
        settle = timedelta(minutes=10)
        self.enterContext(mock.patch("grad_trainer.providers.merge_sync.SETTLE", settle))
        dataset = Dataset()
        provider = Provider([trace("recent"), trace("older", time=iso(NOW - timedelta(minutes=20)))])
        first = dataset.sync(self.path, provider, reconciliation_seconds=0)
        assert (first.new_rows, first.to) == (1, iso(NOW - settle))
        assert dataset.checkpoint["traces"] == iso(NOW - settle)
        later = dataset.sync(self.path, provider, now=NOW + timedelta(minutes=11), reconciliation_seconds=0)
        assert later.new_rows == 1 and later.from_ == iso(NOW - settle)
        repair = dataset.sync(self.path, Provider([trace("now")]), **{"from": STARTED, "to": iso(NOW)})
        assert repair.to == iso(NOW) and repair.new_rows == 1

    def test_an_expiring_cursor_that_cannot_pass_its_last_page_stops_continuing(self) -> None:
        class ExpiringProvider(Provider):
            def fetch_traces(self, since, cursor):
                if cursor and not self.calls:
                    self.calls.append(("expired", since, cursor))
                    raise SourceAPIChangedError("expired provider cursor")
                return super().fetch_traces(since, cursor)

        dataset = Dataset()
        traces = [trace(str(i)) for i in range(5)]
        interval = {"from": STARTED, "to": iso(NOW)}
        assert dataset.sync(self.path, ExpiringProvider(traces), max_pages=1, **interval).has_more
        stuck = dataset.sync(self.path, ExpiringProvider(traces), max_pages=1, **interval)
        assert not stuck.has_more and not stuck.error_count
        assert "expired again" in stuck.errors[0]
        assert dataset.checkpoint["requested_batch"]["trace_pages"] == 1
        finished = dataset.sync(self.path, ExpiringProvider(traces), max_pages=3, **interval)
        assert not finished.has_more and not finished.errors
        assert len(dataset.records) == 5

    def staged_observations(self, rows, *, filters=None, scores_type=None, scores=()):
        import pyarrow as pa
        import pyarrow.parquet as pq

        directory = Path(self.enterContext(TemporaryDirectory(dir=self.path)))
        files, paths = [], {}
        for i, row in enumerate([*rows, *scores]):
            kind = "observations_v2" if i < len(rows) else "scores"
            key = f"exports/production/{kind}/{i}.parquet"
            path = paths[key] = directory / f"{i}.parquet"
            data = {"trace_id": "t", **row}
            inline = data.pop("scores", None) if scores_type is not None else None
            table = pa.Table.from_pylist([data])
            if scores_type is not None:
                table = table.append_column("scores", pa.array([inline], type=scores_type))
            pq.write_table(table, path)
            files.append({"key": key, "table": kind, "format": "parquet",
                          "rowCount": 1, "sizeBytes": path.stat().st_size})
        manifest = {"version": 1, "projectId": "production", "files": files,
                    "window": {"minTimestamp": STARTED, "maxTimestamp": iso(NOW)}}
        key = "exports/production/manifests/export.json"
        claim = {"key": key, "upload_id": "export", "files": [{"key": k, "upload_id": str(i)} for i, k in enumerate(paths)]}

        def sync(dataset, **limits):
            provider = LangfuseManifestProvider(SourceSpec(filters=filters or {}), key, manifest, paths.__getitem__)
            provider.page_size = 1
            return dataset.sync(self.path, provider, manifest=claim, **limits)
        return sync

    def test_manifest_binary_score_is_checked_only_after_sampling(self):
        root = {"id": "root", "type": "SPAN", "start_time": STARTED, "input": "hello"}
        sync = self.staged_observations([root], scores=[
            {"id": "s", "name": "quality", "data_type": "NUMERIC", "value": b"unused"},
        ])
        result = sync(Dataset(), sample_rate=0.0)
        self.assertEqual((result.sampled_out_rows, result.error_count, result.has_more), (1, 0, False))
        with self.assertRaisesRegex(InvalidManifestError, "Binary content .*scores export"):
            sync(Dataset())

        dataset = Dataset()
        dataset.sync(self.path, Provider([trace("t")], [score("t", 0.8)]))
        before, = deepcopy(dataset.records).values()
        result = sync(dataset, sample_rate=0.0)
        self.assertEqual((result.sampled_out_rows, result.error_count, result.has_more), (1, 0, False))
        hidden, = dataset.records.values()
        self.assertFalse(passes_score_filter(record_to_row(hidden, 0)))
        self.assertEqual(hidden["raw"], before["raw"])
        self.assertEqual(hidden["scores"], before["scores"])

    def test_live_sync_isolates_a_stored_binary_score(self):
        dataset = Dataset()
        self.staged_observations([
            {"id": "other", "trace_id": "other", "type": "SPAN", "input": "hello"},
        ], scores=[{"id": "s", "name": "quality", "data_type": "NUMERIC", "value": b"private"}])(dataset)
        before = deepcopy(dataset.records)
        result = dataset.sync(self.path, Provider([trace("t"), trace("ok")]))
        self.assertEqual((result.error_count, result.new_rows), (1, 1))
        self.assertNotIn("private", str(result.errors))
        self.assertEqual({key: dataset.records[key] for key in before}, before)
        self.assertEqual(dataset.checkpoint["traces"], iso(NOW))

    def test_unusable_structured_numeric_scores_remain_raw(self):
        for value in ({"image": b"private"}, [b"private"]):
            with self.subTest(value=value):
                dataset = Dataset()
                self.staged_observations([{"id": "root", "type": "SPAN", "input": "hello"}], scores=[
                    {"id": "s", "name": "quality", "data_type": "NUMERIC", "value": value},
                ])(dataset)
                record, = dataset.records.values()
                self.assertNotIn("quality", record.get("scores", {}))
                self.assertIn("<7 bytes omitted>", json.dumps(record["raw"]))

    def test_unused_end_times_stay_raw_in_parquet_manifests(self):
        root = {"id": "root", "type": "SPAN", "start_time": STARTED, "input": "hello"}
        for field in ("end_time", "endTime"):
            with self.subTest(field=field):
                dataset = Dataset()
                sync = self.staged_observations([{**root, field: b"private"}])
                self.assertEqual(sync(dataset).new_rows, 1)
                record, = dataset.records.values()
                self.assertEqual(record["messages"][0]["content"], "hello")
                self.assertEqual(record["timestamp"], STARTED)
                self.assertIn("<7 bytes omitted>", json.dumps(record["raw"]))
                self.assertNotIn("private", json.dumps(record))
                self.assertEqual(sync(dataset).records, 0)
        with self.assertRaisesRegex(InvalidManifestError, "Binary content"):
            self.staged_observations([{**root, "start_time": b"private"}])(Dataset())

    def test_manifest_uses_first_valid_revision_and_selected_start(self):
        root = {"id": "root", "type": "SPAN", "start_time": STARTED, "input": "hello"}
        for field in ("created_at", "createdAt", "created", "modified_at", "timestamp"):
            with self.subTest(field=field):
                dataset = Dataset()
                sync = self.staged_observations([{**root, "updated_at": iso(NOW), field: b"unused"}])
                self.assertEqual(sync(dataset).new_rows, 1)
                record, = dataset.records.values()
                self.assertEqual(record["timestamp"], STARTED)
                self.assertIn("<6 bytes omitted>", json.dumps(record["raw"]))
        for fields in ({"updated_at": "bad", "created_at": b"private"},
                       {"updated_at": iso(NOW), "start_time": None, "timestamp": b"private"}):
            with self.assertRaisesRegex(InvalidManifestError, "Binary content"):
                self.staged_observations([{**root, **fields}])(Dataset())

    def test_nested_arrow_score_maps_survive_manifest_staging(self):
        import pyarrow as pa

        root = {"id": "root", "type": "SPAN", "input": "q"}
        for outer in ("map", "struct"):
            for value, dtype in ((0.75, pa.float64()), (b"private", pa.binary())):
                with self.subTest(outer=outer, dtype=dtype):
                    inner = pa.map_(pa.string(), dtype)
                    scores_type = pa.map_(pa.string(), inner) if outer == "map" else pa.struct([("quality", inner)])
                    scores = {"quality": [("avg", value)]}
                    sync = self.staged_observations([{**root, "scores": scores}], scores_type=scores_type)
                    dataset = Dataset()
                    if isinstance(value, bytes):
                        with self.assertRaisesRegex(InvalidManifestError, "Binary content.*scores"):
                            sync(dataset)
                        child = {"id": "child", "parent_observation_id": "root", "scores": scores}
                        self.staged_observations([child, root], scores_type=scores_type)(dataset)
                        record, = dataset.records.values()
                        self.assertNotIn("quality", record.get("scores", {}))
                        self.assertIn("<7 bytes omitted>", json.dumps(record["raw"]))
                    else:
                        self.assertEqual(sync(dataset).new_rows, 1)
                        record, = dataset.records.values()
                        self.assertEqual(record["scores"], {"quality": value})
        dataset = Dataset()
        self.staged_observations([{**root, "scores": {"quality": [["avg", "0.75"]]}}])(dataset)
        record, = dataset.records.values()
        self.assertNotIn("quality", record.get("scores", {}))

    def test_manifest_validation_across_batches(self):
        sync = self.staged_observations([
            {"id": "root", "type": "SPAN", "input": "hello", "usage_details": {"input": b"private"}},
            {"id": "other", "trace_id": "other", "type": "SPAN", "input": "another"},
            {"id": "gen", "type": "GENERATION", "parent_observation_id": "root",
             "output": b"unused", "usage_details": {"input": 21}},
        ])
        complete = Dataset()
        sync(complete)
        for limit in ({"max_pages": 1}, {"max_bytes": 1}):
            with self.subTest(limit=limit):
                dataset = Dataset()
                first = sync(dataset, **limit)
                self.assertEqual((first.has_more, first.new_rows, first.deferred_rows), (True, 0, 1))
                self.assertNotIn("private", json.dumps(dataset.records))
                self.assertNotIn("private", json.dumps(first.checkpoint))
                self.assertTrue(sync(dataset, **limit).has_more)
                dataset.records = {rid: row_to_record(record_to_row(row, 0)) for rid, row in dataset.records.items()}
                self.assertEqual(sync(dataset, **limit).new_rows, 1)
                self.assertFalse(sync(dataset, **limit).has_more)
                self.assertEqual(dataset.records, complete.records)
                self.assertIn("<6 bytes omitted>", json.dumps(dataset.records))
                self.assertNotIn("manifest_batch", dataset.checkpoint)

    def test_manifest_pending_preserves_visible_content_and_feedback(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}], [score("t", 0.8)]))
        rid, = dataset.records
        before = dataset.records[rid]
        sync = self.staged_observations([
            {"id": "root-t", "type": "SPAN", "start_time": STARTED,
             "input": "edited", "usage_details": {"input": b"private"}},
            {"id": "g", "type": "GENERATION", "parent_observation_id": "root-t", "usage_details": {"input": 42}},
        ])
        self.assertEqual(sync(dataset, max_pages=1).deferred_rows, 1)
        current = dataset.records[rid]
        self.assertTrue(passes_score_filter(record_to_row(current, 0)))
        self.assertEqual(current["messages"], before["messages"])
        self.assertEqual(current["scores"], before["scores"])
        self.assertEqual(sync(dataset).updated_rows, 1)
        self.assertEqual(dataset.records[rid]["scores"], before["scores"])
        self.assertEqual(dataset.records[rid]["messages"][0]["content"], "edited")
        self.assertNotIn("pending_observations", dataset.records[rid]["raw"])

    def test_deferral_preserves_same_batch_cap_admission(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}]), max_records=0)
        rid, = dataset.records
        sync = self.split_manifest()
        first = sync(dataset, max_pages=1, max_records=1)
        self.assertEqual((first.new_rows, first.deferred_rows), (1, 1))
        self.assertTrue(passes_score_filter(record_to_row(dataset.records[rid], 0)))
        self.assertIn("pending_observations", dataset.records[rid]["raw"])
        last = sync(dataset, max_records=0)
        self.assertEqual((last.new_rows, last.updated_rows, last.capped_rows), (0, 1, 0))
        self.assertEqual(dataset.records[rid]["metrics"]["input_tokens"], 42)

    def test_sampling_change_retires_unvisited_pending_at_manifest_eof(self):
        for owner in ("source", "other"):
            with self.subTest(owner=owner):
                dataset = Dataset()
                dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}]), source_id=owner)
                rid, = dataset.records
                sync = self.staged_observations([
                    {"id": "root-t", "type": "SPAN", "input": "edited", "start_time": STARTED,
                     "usage_details": {"input": b"private"}},
                    {"id": "other", "trace_id": "u", "type": "SPAN", "input": "other"},
                ])
                self.assertEqual(sync(dataset, max_pages=1).deferred_rows, 1)
                self.assertFalse(sync(dataset, sample_rate=0.0).has_more)
                self.assertNotIn("manifest_batch", dataset.checkpoint)
                record = dataset.records[rid]
                self.assertNotIn("pending_observations", record["raw"])
                self.assertEqual(record["messages"][0]["content"], "Question")
                self.assertEqual(passes_score_filter(record_to_row(record, 0)), owner == "other")

    def test_pending_sampling_scan_resumes_and_handles_pre_rate_checkpoints(self):
        dataset = Dataset()
        sync = self.staged_observations([
            {"id": "a", "trace_id": "a", "input": "valid"},
            {"id": "b", "trace_id": "b", "input": "ok", "usage_details": {"input": b"private"}},
            {"id": "c", "trace_id": "c", "input": "ok", "usage_details": {"input": b"private"}},
        ])
        for _ in range(3):
            self.assertTrue(sync(dataset, max_pages=1).has_more)
        batch = dataset.checkpoint["manifest_batch"]
        self.assertEqual(batch["pending_count"], 2)
        del batch["pending_rate"]
        for remaining in (2, 1):
            self.assertTrue(sync(dataset, max_pages=1, sample_rate=0.0).has_more)
            batch = dataset.checkpoint["manifest_batch"]
            self.assertTrue(batch["sampling_cursor"])
            self.assertEqual(batch["pending_count"], remaining)
        self.assertFalse(sync(dataset, max_pages=1, sample_rate=0.0).has_more)
        self.assertNotIn("manifest_batch", dataset.checkpoint)
        self.assertFalse(any("pending_observations" in rec["raw"] for rec in dataset.records.values()))

    def test_duplicate_capped_ids_only_admit_once(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([trace("t")]), max_records=0)
        dataset.checkpoint["capped_ids"] *= 2
        result = dataset.sync(self.path, Provider(), max_records=2)
        self.assertEqual(result.new_rows, 1)
        self.assertNotIn("capped_ids", dataset.checkpoint)

    def test_sampled_out_cap_retry_merges_newer_manifest_objects(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([trace("t")]), max_records=0)
        rid, = dataset.records
        sync = self.staged_observations([
            {"id": "root-t", "type": "GENERATION", "input": "newer", "updated_at": iso(NOW)},
        ])
        result = sync(dataset, max_records=2, sample_rate=0.0)
        self.assertEqual((result.sampled_out_rows, result.new_rows, result.has_more), (1, 0, False))
        self.assertFalse(passes_score_filter(record_to_row(dataset.records[rid], 0)))
        self.assertNotIn("capped_ids", dataset.checkpoint)
        dataset.sync(self.path, Provider(), replay=True)
        self.assertEqual(dataset.records[rid]["messages"][0]["content"], "newer")

    def test_sampled_out_cap_retry_can_complete_a_pending_root(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}]), max_records=0)
        rid, = dataset.records
        sync = self.staged_observations([
            {"id": "root-t", "type": "SPAN", "input": "edited", "start_time": STARTED,
             "usage_details": {"input": b"unused"}},
            {"id": "g", "type": "GENERATION", "parent_observation_id": "root-t",
             "model": "model", "usage_details": {"input": 42}},
        ])
        self.assertEqual(sync(dataset, max_pages=1, max_records=0).deferred_rows, 1)
        self.assertFalse(sync(dataset, max_records=2, sample_rate=0.0).has_more)
        row = dataset.records[rid]
        self.assertFalse(passes_score_filter(record_to_row(row, 0)))
        self.assertEqual(row["messages"][0]["content"], "edited")
        self.assertEqual(row["metrics"]["input_tokens"], 42)
        self.assertNotIn("pending_observations", row["raw"])

    def test_sampled_out_cap_retry_retires_pending_without_a_later_observation(self):
        for revisit in (False, True):
            with self.subTest(revisit=revisit):
                dataset = Dataset()
                dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}]), max_records=0)
                rid, = dataset.records
                sync = self.staged_observations([
                    {"id": "root-t", "type": "SPAN", "input": "edited", "start_time": STARTED,
                     "usage_details": {"input": b"private"}},
                    {"id": "other", "trace_id": "t" if revisit else "u", "type": "SPAN", "input": "other"},
                ])
                sync(dataset, max_pages=1, max_records=0)
                self.assertEqual(dataset.checkpoint["manifest_batch"]["pending_count"], 1)
                result = sync(dataset, max_records=2, sample_rate=0.0)
                self.assertFalse(result.has_more)
                self.assertNotIn("manifest_batch", dataset.checkpoint)
                self.assertNotIn("pending_observations", dataset.records[rid]["raw"])
                self.assertFalse(passes_score_filter(record_to_row(dataset.records[rid], 0)))

    def test_capped_retry_preserves_pending_until_later_generation(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}]), max_records=0)
        rid, = dataset.records
        sync = self.staged_observations([
            {"id": "root-t", "type": "SPAN", "start_time": STARTED, "input": "edited",
             "usage_details": {"input": b"private"}},
            {"id": "other", "trace_id": "u", "type": "SPAN", "input": "other"},
            {"id": "g", "type": "GENERATION", "parent_observation_id": "root-t",
             "model": "model", "usage_details": {"input": 42}},
        ])
        sync(dataset, max_pages=1, max_records=0)
        pending = dataset.records[rid]["raw"]["pending_observations"]
        sync(dataset, max_pages=1, max_records=3)
        self.assertEqual(dataset.records[rid]["raw"].get("pending_observations"), pending)
        self.assertNotIn(PROBE, dataset.records[rid]["metadata"])
        self.assertFalse(sync(dataset).has_more)
        self.assertEqual(dataset.records[rid]["messages"][0]["content"], "edited")
        self.assertEqual(dataset.records[rid]["metrics"]["input_tokens"], 42)
        self.assertNotIn("pending_observations", dataset.records[rid]["raw"])

    def test_filtered_resolution_clears_pending_once_and_preserves_foreign_content(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}]), source_id="other")
        rid, = dataset.records
        before = deepcopy(dataset.records[rid])
        generation = {"id": "g", "type": "GENERATION", "parent_observation_id": "root-t",
                      "model": "model", "usage_details": {"input": 42}}
        sync = self.staged_observations([
            {"id": "root-t", "type": "SPAN", "start_time": STARTED, "input": "edited",
             "usage_details": {"input": b"private"}},
            generation,
            {"id": "u", "trace_id": "u", "type": "SPAN", "input": "u", "usage_details": {"input": b"private"}},
            {**generation, "usage_details": {"input": 43}},
        ], filters={"model": "another"})
        sync(dataset, max_pages=1)
        self.assertEqual(sync(dataset, max_pages=1).filtered_rows, 1)
        self.assertEqual(dataset.records[rid]["raw"], before["raw"])
        self.assertEqual(dataset.records[rid]["messages"], before["messages"])
        self.assertEqual(dataset.records[rid]["metadata"]["_grad_source_id"], "other")
        sync(dataset, max_pages=1)
        sync(dataset, max_pages=1)
        self.assertEqual(dataset.checkpoint["manifest_batch"]["pending_count"], 1)
        with self.assertRaisesRegex(InvalidManifestError, "usage"):
            sync(dataset)

    def split_manifest(self):
        return self.staged_observations([
            {"id": "root-t", "type": "SPAN", "start_time": STARTED, "input": "edited",
             "usage_details": {"input": b"private"}},
            {"id": "g", "type": "GENERATION", "parent_observation_id": "root-t",
             "model": "model", "usage_details": {"input": 42}},
        ])

    def test_sampling_down_preserves_valid_updates_for_replay(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([trace("t")], [score("t", 0.1)]))
        rid, = dataset.records
        dataset.records[rid]["scores"]["local"] = 0.6
        edit = {**trace("t"), "input": "edited", "updatedAt": iso(NOW + timedelta(minutes=1))}
        fresh = Provider([edit], [score("t", 0.9, edited=1)])
        result = dataset.sync(self.path, fresh, full=True, sample_rate=0.0, now=NOW + timedelta(minutes=3))
        self.assertEqual(result.sampled_out_rows, 1)
        self.assertFalse(passes_score_filter(record_to_row(dataset.records[rid], 0)))
        dataset.sync(self.path, Provider(), replay=True)
        restored = dataset.records[rid]
        self.assertTrue(passes_score_filter(record_to_row(restored, 0)))
        self.assertEqual(restored["messages"][0]["content"], "edited")
        self.assertEqual(restored["scores"], {"review": 0.9, "local": 0.6})

    def test_sampling_down_keeps_a_pending_root_completed_by_the_last_page(self):
        dataset = Dataset()
        sync = self.staged_observations([
            {"id": "root-t", "type": "SPAN", "input": "edited", "usage_details": {"input": b"unused"}},
            {"id": "g", "type": "GENERATION", "parent_observation_id": "root-t",
             "model": "model", "usage_details": {"input": 42}},
        ])
        self.assertEqual(sync(dataset, max_pages=1).deferred_rows, 1)
        self.assertFalse(sync(dataset, sample_rate=0.0).has_more)
        record, = dataset.records.values()
        self.assertFalse(passes_score_filter(record_to_row(record, 0)))
        self.assertNotIn("pending_observations", record["raw"])
        self.assertEqual(record["messages"][0]["content"], "edited")
        self.assertEqual(record["metrics"]["input_tokens"], 42)

    def test_sampled_out_manifest_hides_stored_trace_on_invalid_binary_update(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}], [score("t", 0.8)]))
        rid, = dataset.records
        before = deepcopy(dataset.records[rid])
        sync = self.staged_observations([
            {"id": "root-t", "input": "edited", "type": "SPAN", "start_time": STARTED, "version": b"unused"},
        ])
        result = sync(dataset, sample_rate=0.0)
        self.assertEqual((result.sampled_out_rows, result.deferred_rows, result.has_more), (1, 0, False))
        self.assertNotIn("manifest_batch", dataset.checkpoint)
        record = dataset.records[rid]
        self.assertFalse(passes_score_filter(record_to_row(record, 0)))
        for field in ("scores", "messages", "raw"):
            self.assertEqual(record[field], before[field])
        self.assertEqual(sync(dataset, sample_rate=0.0).records, 0)

    def test_sampling_out_an_incomplete_manifest_preserves_the_committed_trace(self):
        for existing in (True, False):
            with self.subTest(existing=existing):
                dataset = Dataset()
                if existing:
                    dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}], [score("t", 0.8)]))
                sync = self.staged_observations([
                    {"id": "root-t", "input": "edited", "type": "SPAN", "start_time": STARTED,
                     "usage_details": {"input": b"bad"}},
                    {"id": "child", "parent_observation_id": "root-t", "type": "SPAN"},
                ])
                self.assertEqual(sync(dataset, max_pages=1).deferred_rows, 1)
                result = sync(dataset, sample_rate=0.0)
                self.assertFalse(result.has_more)
                self.assertEqual(result.sampled_out_rows, 1)
                record, = dataset.records.values()
                self.assertNotIn("pending_observations", record["raw"])
                self.assertFalse(passes_score_filter(record_to_row(record, 0)))
                if existing:
                    self.assertEqual(record["messages"][0]["content"], "Question")
                    self.assertEqual(record["scores"]["review"], 0.8)

    def test_sampling_out_a_pending_manifest_preserves_the_other_source(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}], [score("t", 0.8)]), source_id="other")
        rid, = dataset.records
        before = deepcopy(dataset.records[rid])
        sync = self.split_manifest()
        self.assertEqual(sync(dataset, max_pages=1).deferred_rows, 1)
        self.assertEqual(dataset.checkpoint["manifest_batch"]["pending_count"], 1)
        result = sync(dataset, sample_rate=0.0)
        self.assertFalse(result.has_more)
        self.assertEqual(result.sampled_out_rows, 1)
        self.assertNotIn("manifest_batch", dataset.checkpoint)
        self.assertEqual(dataset.records[rid]["raw"], before["raw"])
        self.assertEqual(dataset.records[rid]["messages"], before["messages"])
        self.assertEqual(dataset.records[rid]["scores"], before["scores"])
        self.assertEqual(dataset.records[rid]["metadata"]["_grad_source_id"], "other")
        self.assertEqual(sync(dataset, sample_rate=0.0).records, 0)

    def test_sampling_change_retires_only_the_current_batch(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}]), source_id="owner")
        rid, = dataset.records
        sync = self.split_manifest()
        sync(dataset, source_id="a", max_pages=1)
        checkpoint = deepcopy(dataset.checkpoint)
        first = deepcopy(dataset.records[rid])
        dataset.checkpoint = {}
        sync(dataset, source_id="b", max_pages=1)
        self.assertEqual(len(dataset.records[rid]["raw"]["pending_observations"]), 2)
        self.assertFalse(sync(dataset, source_id="b", sample_rate=0.0).has_more)
        self.assertEqual(dataset.records[rid], first)
        dataset.checkpoint = checkpoint
        self.assertFalse(sync(dataset, source_id="a").has_more)
        self.assertNotIn("pending_observations", dataset.records[rid]["raw"])
        self.assertEqual(dataset.records[rid]["metrics"]["input_tokens"], 42)

    def test_invalid_replacement_clears_durable_pending_state(self):
        dataset = Dataset()
        dataset.sync(self.path, Provider([{**trace("t"), "type": "SPAN"}]))
        rid, = dataset.records
        before = deepcopy(dataset.records[rid])
        sync = self.staged_observations([
            {"id": "root-t", "type": "SPAN", "start_time": STARTED, "session_id": "x" * 161,
             "usage_details": {"input": b"private"}},
            {"id": "g", "type": "GENERATION", "model": "model", "parent_observation_id": "root-t",
             "usage_details": {"input": 42}},
        ])
        self.assertEqual(sync(dataset, max_pages=1).deferred_rows, 1)
        result = sync(dataset, max_pages=1)
        self.assertEqual(result.error_count, 1)
        self.assertNotIn("pending_count", dataset.checkpoint["manifest_batch"])
        self.assertEqual(dataset.records[rid]["raw"], before["raw"])
        self.assertEqual(dataset.records[rid]["messages"], before["messages"])
        self.assertFalse(sync(dataset).has_more)

    def test_live_binary_selection_isolated_after_staged_sync(self):
        dataset = Dataset()
        self.staged_observations([
            {"id": "root-t", "type": "SPAN", "input": "original", "model": "text", "start_time": STARTED},
            {"id": "g", "type": "GENERATION", "parent_observation_id": "root-t", "model": b"private"},
        ])(dataset)
        rid, = dataset.records
        before = deepcopy(dataset.records[rid])
        live = Provider([{**trace("t"), "model": None, "type": "SPAN"}, trace("ok")])
        result = dataset.sync(self.path, live)
        self.assertEqual((result.error_count, result.new_rows), (1, 1))
        self.assertNotIn("private", str(result.errors))
        self.assertEqual(dataset.records[rid], before)
        self.assertEqual(dataset.checkpoint["traces"], iso(NOW))

    def test_binary_inline_scores_only_block_selected_root(self):
        bad = {"quality": {"avg": b"private"}}
        root = {"id": "root", "type": "SPAN", "input": "q", "scores": {"quality": {"avg": 0.75}}}
        child = {"id": "child", "parent_observation_id": "root", "type": "SPAN", "scores": bad}
        dataset = Dataset()
        self.staged_observations([child, root])(dataset)
        record, = dataset.records.values()
        self.assertEqual(record["scores"], {"quality": 0.75})
        self.assertIn("<7 bytes omitted>", json.dumps(record["raw"]))
        with self.assertRaisesRegex(InvalidManifestError, "Binary content.*row 0"):
            self.staged_observations([{**root, "scores": bad}])(Dataset())

    def test_overlapping_manifests_resolve_only_their_own_pending_observations(self):
        dataset = Dataset()

        def export(name):
            return self.staged_observations([
                {"id": "root-" + name, "type": "SPAN", "input": name, "usage_details": {"input": b"private"}},
                {"id": "gen-" + name, "type": "GENERATION", "parent_observation_id": "root-" + name,
                 "usage_details": {"input": 42}},
            ])

        first, second = export("a"), export("b")
        self.assertEqual(first(dataset, source_id="a", max_pages=1).deferred_rows, 1)
        checkpoint = deepcopy(dataset.checkpoint)
        dataset.checkpoint = {}
        self.assertEqual(second(dataset, source_id="b", max_pages=1).deferred_rows, 1)
        self.assertEqual(second(dataset, source_id="b").new_rows, 1)
        rid, = dataset.records
        record = dataset.records[rid] = row_to_record(record_to_row(dataset.records[rid], 0))
        self.assertEqual(record["messages"][0]["content"], "b")
        self.assertNotIn(PROBE, record["metadata"])
        self.assertNotIn("private", json.dumps(record))
        dataset.checkpoint = checkpoint
        self.assertFalse(first(dataset, source_id="a").has_more)
        record = dataset.records[rid]
        self.assertEqual(record["messages"][0]["content"], "a")
        self.assertEqual({o["id"] for o in record["raw"]["objects"]}, {"root-a", "root-b", "gen-a", "gen-b"})
        self.assertNotIn("pending_observations", record["raw"])
        self.assertIn(PROBE, record["metadata"])

    def test_live_and_manifest_updates_preserve_earlier_single_batch_snapshots(self):
        for live in (False, True):
            with self.subTest(live=live):
                dataset = Dataset()
                sync = self.staged_observations([
                    {"id": "a", "type": "SPAN", "input": "first", "usage_details": {"input": b"private"}},
                    {"id": "g", "type": "GENERATION", "parent_observation_id": "a", "usage_details": {"input": 42}},
                ])
                sync(dataset, max_pages=1)
                checkpoint = dataset.checkpoint
                dataset.checkpoint = {}
                rid, = dataset.records
                raw = dataset.records[rid]["raw"]
                (batch, saved), = raw["pending_observations"].items()
                raw["pending_observations"] = {**saved, "batch": batch}
                del raw["pending_observations"]["source_id"]
                other = {"id": "b", "type": "SPAN", "input": "second"}
                if live:
                    provider = Provider([{**other, "traceId": "t", "projectId": "production"}])
                    dataset.sync(self.path, provider, source_id="other")
                else:
                    self.staged_observations([other])(dataset, source_id="other")
                self.assertEqual(dataset.records[rid]["messages"][0]["content"], "second")
                dataset.checkpoint = checkpoint
                self.assertFalse(sync(dataset).has_more)
                self.assertEqual(dataset.records[rid]["messages"][0]["content"], "first")
                self.assertEqual(dataset.records[rid]["metrics"]["input_tokens"], 42)
                self.assertNotIn("pending_observations", dataset.records[rid]["raw"])

    def test_only_selected_root_supplies_trace_metadata(self):
        fields = {"release": "r", "version": "v", "environment": "prod", "tags": ["tag"],
                  "user_id": "u", "session_id": "s"}
        root = {"id": "root", "type": "SPAN", "input": "keep", **fields}
        binary = {key: [b"private"] if key == "tags" else b"private" for key in fields}
        child = {"id": "child", "parent_observation_id": "root", "type": "SPAN", **binary}
        dataset = Dataset()
        self.staged_observations([child, root])(dataset)
        record, = dataset.records.values()
        self.assertEqual(record["session_id"], "s")
        for key in fields.keys() - {"session_id"}:
            self.assertEqual(record["metadata"][key], fields[key])
        self.assertIn("<7 bytes omitted>", json.dumps(record["raw"]))
        for key, value in binary.items():
            with self.subTest(key=key), self.assertRaisesRegex(InvalidManifestError, "Binary .*row 0"):
                self.staged_observations([{**root, key: value}])(Dataset())

    def test_usage_totals_ignore_only_unselected_binary_counters(self):
        for kind in ("GENERATION", None):
            dataset = Dataset()
            self.staged_observations([
                {"id": "root", "type": "SPAN", "input": "q", "model": "main"},
                {"id": "g", "type": "GENERATION", "parent_observation_id": "root", "model": "main",
                 "usage_details": {"input": 4, "output": 2}},
                {"id": "g2", "type": kind, "parent_observation_id": "root", "model": "other",
                 "usage_details": {"input": b"private", "output": 3}},
            ])(dataset)
            record, = dataset.records.values()
            self.assertEqual(record["metrics"]["trace_input_tokens"], 4)
            self.assertEqual(record["metrics"]["trace_output_tokens"], 5)
            self.assertEqual(record["metrics"]["input_tokens"], 4)

    def test_binary_generation_label_does_not_match_literal_marker(self):
        dataset = Dataset()
        self.staged_observations([
            {"id": "root", "type": "SPAN", "input": "keep", "model": "<6 bytes omitted>"},
            {"id": "child", "type": "GENERATION", "parent_observation_id": "root", "model": b"unused"},
        ])(dataset)
        record, = dataset.records.values()
        self.assertEqual(record["metadata"]["model"], "<6 bytes omitted>")

    def test_manifest_unresolved_binary_at_eof_keeps_checkpoint(self):
        sync = self.staged_observations([{"id": "root", "type": "SPAN", "input": "ok",
                                         "usage_details": {"input": b"private"}}])
        dataset = Dataset()
        self.assertTrue(sync(dataset, max_pages=1).has_more)
        before = deepcopy(dataset.checkpoint)
        for _ in range(2):
            with self.assertRaisesRegex(InvalidManifestError, "usage.*observations_v2.*row 0"):
                sync(dataset, max_pages=1)
            self.assertEqual(dataset.checkpoint, before)

    def test_manifest_pending_count_outlives_error_sample(self):
        sync = self.staged_observations([
            {"id": "r", "type": "SPAN", "input": "a", "usage_details": {"input": b"private"}},
            {"id": "s", "trace_id": "u", "type": "SPAN", "input": "b", "usage_details": {"input": b"private"}},
            {"id": "g", "type": "GENERATION", "parent_observation_id": "r", "usage_details": {"input": 1}},
        ])
        dataset = Dataset()
        with mock.patch("grad_trainer.providers.merge_sync.MAX_ERRORS", 1):
            sync(dataset, max_pages=1)
            sync(dataset, max_pages=1)
            batch = dataset.checkpoint["manifest_batch"]
            self.assertEqual((batch["pending_count"], len(batch["pending_errors"])), (2, 1))
            sync(dataset, max_pages=1)
            self.assertEqual(dataset.checkpoint["manifest_batch"]["pending_count"], 1)
            with self.assertRaisesRegex(InvalidManifestError, "Unresolved binary fields"):
                sync(dataset, max_pages=1)

    def test_manifest_binary_fallback_only_when_selected(self):
        for has_input in (True, False):
            sync = self.staged_observations([
                {"id": "root", "type": "SPAN", "input": "hello" if has_input else None},
                {"id": "gen", "type": "GENERATION", "parent_observation_id": "root", "output": b"private"},
            ])
            dataset = Dataset()
            if has_input:
                self.assertEqual(sync(dataset).new_rows, 1)
                record, = dataset.records.values()
                self.assertEqual(record["messages"], [{"role": "user", "content": "hello"}])
                self.assertIn("<7 bytes omitted>", json.dumps(record["raw"]))
            else:
                with self.assertRaisesRegex(InvalidManifestError, "observations_v2.*row 0"):
                    sync(dataset)

    def test_a_different_manifest_replaces_an_unfinished_one(self) -> None:
        def export(name: str, count: int) -> tuple[LangfuseManifestProvider, dict[str, Any]]:
            folder = self.path / name
            folder.mkdir()
            rows = [{"id": f"{name}-{i}", "trace_id": f"{name}-{i}", "project_id": "production", "type": "GENERATION",
                     "start_time": STARTED, "input": "Question", "output": "Answer"} for i in range(count)]
            data = folder / "observations.jsonl"
            data.write_text("".join(json.dumps(row) + "\n" for row in rows))
            key = f"exports/production/observations_v2/{name}.jsonl"
            manifest = {
                "version": 1, "projectId": "production", "window": {"minTimestamp": STARTED, "maxTimestamp": iso(NOW)},
                "files": [{"key": key, "table": "observations_v2", "format": "jsonl-raw", "rowCount": count,
                           "sizeBytes": data.stat().st_size}],
            }
            provider = LangfuseManifestProvider(
                SourceSpec(project_scope="production"), f"exports/production/manifests/{name}.json", manifest, {key: data}.__getitem__
            )
            provider.page_size = 1
            claim = {"key": provider.key, "upload_id": name, "files": [{"key": key, "upload_id": f"{name}-file"}]}
            return provider, claim

        dataset = Dataset()
        stale, stale_claim = export("stale", 3)
        assert dataset.sync(self.path, stale, max_pages=1, manifest=stale_claim).has_more
        assert "manifest_batch" in dataset.checkpoint
        fresh, fresh_claim = export("fresh", 2)
        result = dataset.sync(self.path, fresh, manifest=fresh_claim)
        assert (result.new_rows, result.has_more, result.error_count) == (2, False, 0)
        assert "Abandoned the unfinished import" in result.errors[0]
        assert "manifest_batch" not in dataset.checkpoint and "manifest_traces" in dataset.checkpoint

    def test_a_trace_another_source_keeps_hidden_is_admitted_by_this_source(self) -> None:
        dataset = Dataset()
        repair = {"from": STARTED, "to": iso(NOW)}
        traces = [{**trace("a"), "environment": "dev"}]
        hidden = dataset.sync(self.path, Provider(traces, [score("a", 0.2)], filters={"min_score": 0.5}), source_id="strict", **repair)
        assert (hidden.filtered_rows, hidden.new_rows) == (1, 0)
        admitted = dataset.sync(self.path, Provider(traces, [score("a", 0.2)]), source_id="open", **repair)
        assert admitted.new_rows == 1
        record = next(iter(dataset.records.values()))
        assert passes_score_filter(record_to_row(record, 0)) and record["metadata"]["_grad_source_id"] == "open"
        assert dataset.sync(self.path, Provider(traces, [score("a", 0.2)], filters={"min_score": 0.5}), source_id="strict", **repair).records == 0

    def test_grad_feedback_with_a_provider_name_wins_until_the_provider_value_changes(self) -> None:
        dataset = Dataset()
        repair = {"from": STARTED, "to": iso(NOW)}
        fix = score("a", "provider fix", score_id="fix", kind="CORRECTION")
        assert dataset.sync(self.path, Provider([trace("a")], [score("a", 0.8), fix]), **repair).new_rows == 1
        ident = Provider().record_id("a", project="production")
        # Grad scoring overwrote the provider's name and wrote one of its own.
        dataset.records[ident]["scores"].update(review=0.3, human=1.0)
        dataset.records[ident]["expected_output"] = "grad fix"
        edited = dataset.sync(self.path, Provider([{**trace("a"), "output": "Edited"}]), **repair)
        assert edited.updated_rows == 1
        record = dataset.records[ident]
        assert (record["scores"], record["expected_output"]) == ({"review": 0.3, "human": 1.0}, "grad fix")
        newer = [score("a", 0.9, edited=10), {**fix, "value": "newer fix", "updatedAt": iso(NOW + timedelta(minutes=10))}]
        assert dataset.sync(self.path, Provider(scores=newer), **repair).updated_rows == 1
        record = dataset.records[ident]
        assert (record["scores"], record["expected_output"]) == ({"review": 0.9, "human": 1.0}, "newer fix")

    def test_a_mapping_replay_applies_provider_values_and_keeps_grad_only_feedback(self) -> None:
        dataset = Dataset()
        fix = score("a", "provider fix", score_id="fix", kind="CORRECTION")
        assert dataset.sync(self.path, Provider([trace("a")], [score("a", 0.8), fix])).new_rows == 1
        ident = Provider().record_id("a", project="production")
        record = dataset.records[ident]
        record["scores"].update(review=0.3, human=1.0)  # stored under an older mapper, plus Grad's own
        record["expected_output"] = "older mapping"
        record["raw"]["mapper_version"] = 0
        assert dataset.sync(self.path, Provider(), replay=True).updated_rows == 1
        record = dataset.records[ident]
        assert (record["scores"], record["expected_output"]) == ({"review": 0.8, "human": 1.0}, "provider fix")

    def test_a_field_limited_export_of_the_same_revision_keeps_api_fields(self) -> None:
        from dataclasses import replace

        from grad_trainer.providers.raw import FIELDS_LIMITED, merge_objects

        api = Provider().trace_object({**trace("a"), "updatedAt": STARTED, "metadata": {"team": "support"}, "output": "Old"})
        export = Provider().trace_object({**trace("a"), "updatedAt": STARTED, "output": "New", "model": None})
        (merged,) = merge_objects([api], [replace(export, omissions=(FIELDS_LIMITED,))])
        assert merged.payload["metadata"] == {"team": "support"} and merged.payload["output"] == "New"
        assert merged.payload["model"] == "model" and merged.omissions == api.omissions
        (replaced,) = merge_objects([api], [export])
        assert replaced == export

    def test_a_legacy_score_update_stored_before_its_trace_keeps_its_id(self) -> None:
        dataset = Dataset()
        dataset.records["a"] = {"id": "a", "source": "langfuse", "metadata": {"score_update": True}, "scores": {"review": 0.7}}
        dataset.version = 1
        dataset.checkpoint = {"traces": iso(NOW), "scores": iso(NOW)}
        result = dataset.sync(self.path, Provider([trace("a")]), **{"from": STARTED, "to": iso(NOW)})
        assert result.new_rows == 1 and list(dataset.records) == ["a"]
        record = dataset.records["a"]
        assert record["scores"] == {"review": 0.7} and record["messages"][0]["content"] == "Question"

    def test_a_sustained_cap_still_advances_feedback_and_keeps_capped_feedback(self) -> None:
        dataset = Dataset()
        assert dataset.sync(self.path, Provider([trace("v")])).new_rows == 1
        fresh = iso(NOW + timedelta(seconds=10))
        scores = [{**score("v", 0.5), "timestamp": fresh}, {**score("n", 0.9), "timestamp": fresh}]
        provider = Provider([trace("n", time=fresh)], scores)
        later = NOW + timedelta(minutes=1)
        capped = dataset.sync(self.path, provider, now=later, max_records=0, reconciliation_seconds=0)
        assert (capped.capped_rows, capped.updated_rows, capped.new_rows) == (1, 1, 0)
        ident = Provider().record_id
        assert "forward_batch" not in dataset.checkpoint
        assert dataset.checkpoint["capped_ids"] == [ident("n", project="production")]
        assert dataset.records[ident("v", project="production")]["scores"] == {"review": 0.5}
        assert not passes_score_filter(record_to_row(dataset.records[ident("n", project="production")], 0))
        again = dataset.sync(self.path, Provider(), now=later, max_records=0, reconciliation_seconds=0)
        assert (again.records, again.capped_rows) == (0, 1)
        retry = dataset.sync(self.path, Provider(), now=later, max_records=1, reconciliation_seconds=0)
        assert (retry.new_rows, retry.capped_rows, retry.has_more) == (1, 0, False)
        assert "capped_ids" not in dataset.checkpoint
        admitted = dataset.records[ident("n", project="production")]
        assert passes_score_filter(record_to_row(admitted, 0)) and admitted["scores"] == {"review": 0.9}

    def test_late_feedback_admission_held_by_the_cap_is_retried_without_provider_data(self) -> None:
        dataset = Dataset()
        filters = {"min_score": 0.5}
        assert dataset.sync(self.path, Provider([trace("h")], [score("h", 0.2)], filters=filters)).filtered_rows == 1
        later = NOW + timedelta(minutes=1)
        feedback = Provider(scores=[{**score("h", 0.9, edited=5), "timestamp": iso(NOW + timedelta(seconds=10))}], filters=filters)
        capped = dataset.sync(self.path, feedback, now=later, max_records=0, reconciliation_seconds=0)
        assert (capped.capped_rows, capped.fetched_traces, capped.has_more) == (1, 0, True)
        assert "forward_batch" not in dataset.checkpoint
        ident = Provider().record_id("h", project="production")
        assert not passes_score_filter(record_to_row(dataset.records[ident], 0))
        retry = dataset.sync(self.path, Provider(filters=filters), now=later, max_records=1, reconciliation_seconds=0)
        assert (retry.new_rows, retry.fetched_traces, retry.fetched_scores) == (1, 0, 0)
        assert passes_score_filter(record_to_row(dataset.records[ident], 0))
        assert dataset.records[ident]["scores"] == {"review": 0.9}

    def test_a_pushed_row_with_a_trace_id_is_not_taken_over_by_a_legacy_sync(self) -> None:
        dataset = Dataset()
        dataset.records["a"] = {"id": "a", "source": "langfuse", "prompt": "pushed"}
        dataset.version = 1
        dataset.checkpoint = {"traces": iso(NOW), "scores": iso(NOW)}
        result = dataset.sync(self.path, Provider([trace("a")]), **{"from": STARTED, "to": iso(NOW)})
        assert result.new_rows == 1
        assert dataset.records["a"] == {"id": "a", "source": "langfuse", "prompt": "pushed"}
        assert Provider().record_id("a", project="production") in dataset.records

    def test_a_capped_retry_and_a_newer_revision_in_one_sync_admit_once(self) -> None:
        dataset = Dataset()
        repair = {"from": STARTED, "to": iso(NOW + timedelta(hours=1))}
        assert dataset.sync(self.path, Provider([trace("n")]), max_records=0, **repair).capped_rows == 1
        revised = {**trace("n"), "output": "Edited", "updatedAt": iso(NOW + timedelta(minutes=5))}
        result = dataset.sync(self.path, Provider([revised]), max_records=1, **repair)
        assert (result.new_rows, result.updated_rows, result.capped_rows) == (1, 1, 0)
        record = dataset.records[Provider().record_id("n", project="production")]
        assert passes_score_filter(record_to_row(record, 0)) and record["messages"][-1]["content"] == "Edited"
        assert "capped_ids" not in dataset.checkpoint

    def test_a_malformed_provider_record_is_skipped_not_the_batch(self) -> None:
        from grad_trainer.providers.langsmith import LangSmithProvider

        class Runs(LangSmithProvider):
            def __init__(self, runs):
                super().__init__(SourceSpec(project_scope="production"))
                self.runs = runs

            def fetch_traces(self, since, cursor):
                return Page(self.runs)

            def fetch_scores(self, since, cursor):
                return Page([])

        def run(ident, **extra):
            return {"id": ident, "trace_id": ident, "start_time": STARTED, "inputs": {"question": "Q"},
                    "outputs": {"answer": "A"}, **extra}

        dataset = Dataset()
        result = dataset.sync(self.path, Runs([run("good"), run("bad", extra={"metadata": ["not", "a", "map"]})]),
                              **{"from": STARTED, "to": iso(NOW)})
        assert (result.new_rows, result.error_count) == (1, 1)
        assert "could not be mapped: AttributeError" in result.errors[0]

    def test_a_capped_backlog_drains_in_byte_bounded_batches(self) -> None:
        dataset = Dataset()
        traces = [trace(str(i)) for i in range(5)]
        repair = {"from": STARTED, "to": iso(NOW)}
        assert dataset.sync(self.path, Provider(traces), max_records=0, **repair).capped_rows == 5
        backlog = list(dataset.checkpoint["capped_ids"])
        self.enterContext(mock.patch("grad_trainer.providers.merge_sync.LOOKUP_IDS", 2))
        progress = []
        for _ in range(3):
            result = dataset.sync(self.path, Provider(), max_bytes=1, now=NOW + timedelta(minutes=1), reconciliation_seconds=0)
            progress.append((result.new_rows, result.capped_rows, result.has_more))
        # Unfinished but not capped: grad-server continues the sync at once.
        assert progress == [(2, 0, True), (2, 0, True), (1, 0, False)]
        assert "capped_ids" not in dataset.checkpoint
        assert all(passes_score_filter(record_to_row(dataset.records[rid], 0)) for rid in backlog)

    def test_a_trace_revision_without_content_is_hidden_not_kept_from_the_old_record(self) -> None:
        dataset = Dataset()
        repair = {"from": STARTED, "to": iso(NOW)}
        assert dataset.sync(self.path, Provider([trace("a")]), **repair).new_rows == 1
        cleared = {**trace("a"), "input": None, "output": None, "updatedAt": iso(NOW + timedelta(minutes=1))}
        result = dataset.sync(self.path, Provider([cleared]), **repair)
        assert (result.updated_rows, result.deferred_rows) == (0, 1)
        record = dataset.records[Provider().record_id("a", project="production")]
        assert not passes_score_filter(record_to_row(record, 0))

    def test_a_full_rescan_sends_only_provider_specific_filters(self) -> None:
        calls = []

        class Http:
            def get(self, path, **params):
                calls.append(params)
                return {"data": [], "meta": {}}

        filters = {"environment": "prod", "tags": ["t"], "name": "n", "from": STARTED}
        for options in ({}, {"full": True}, {"from": STARTED, "to": iso(NOW)}):
            provider = LangfuseProvider(SourceSpec(project_scope="production", filters=filters))
            provider.__dict__["http"] = Http()
            Dataset().sync(self.path, provider, **options)
        incremental, full, repair = (call for call in calls if "fields" in call and "environment" in call)
        for pushed in (incremental, repair):
            assert pushed["environment"] == ["prod"] and pushed["filter"] and pushed["fromStartTime"] >= STARTED
        assert (full["environment"], full["filter"], full["fromStartTime"]) == (None, None, None)

        from grad_trainer.providers.langsmith import LangSmithProvider

        own = LangSmithProvider(SourceSpec(filters={"filter": "eq(status, 'success')", "tags": ["t"]}))
        own.full_rescan = True
        assert own._filter() == "eq(status, 'success')"
