"""Worker protocol v1 tests against an in-process fake grad-server."""

from __future__ import annotations

import contextlib
from datetime import timedelta
import io
import json
import os
import signal
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from unittest import mock
from pathlib import Path
from typing import Any

from fixtures.fake_protocol_server import FakeProtocolServer, segment_bytes
from fixtures.stub_runners import StubImporter, StubRunner

from grad_trainer import worker as worker_module
from grad_trainer.bundles import bundle_directory, extract_bundle
from grad_trainer.worker import (
    FileToken,
    ProtocolClient,
    ServerError,
    TrainerWorker,
    WorkerAuthError,
    worker_from_env,
    worker_token_from_env,
)

KEY = "grad_worker_key"


def train_job(
    job_id: str = "run_1",
    *,
    attempt: int = 1,
    dataset_url: str = "/v1/trainer-jobs/run_1/dataset",
    resume: dict | None = None,
    base: dict | None = None,
) -> dict[str, Any]:
    return {
        "id": job_id,
        "kind": "train",
        "attempt": attempt,
        "lease_seconds": 60,
        "lease_expires_at": "2026-11-27T12:01:00Z",
        "run": {
            "id": job_id,
            "workspace_id": "ws",
            "name": "demo",
            "recipe_kind": "sft",
            "resolved_config": {"recipe_kind": "sft", "lr": 0.001},
            "total_steps": 3,
        },
        "import": None,
        "price_per_million_tokens": 0.4,
        "max_cost_usd": 2.5,
        "dataset": {"version": 1, "record_count": 2, "download_url": dataset_url},
        "resume": resume,
        "base": base,
    }


def import_job(source: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "imp_1",
        "kind": "import",
        "attempt": 1,
        "lease_seconds": 60,
        "lease_expires_at": "2026-11-27T12:01:00Z",
        "run": None,
        "import": {
            "id": "imp_1",
            "workspace_id": "ws",
            "dataset": "d",
            "source": source,
            "connector": "auto",
        },
        "price_per_million_tokens": None,
        "max_cost_usd": None,
        "dataset": None,
        "resume": None,
    }


# The job's dataset: two records in one segment.
DATASET = [{"id": "r1", "messages": [{"role": "user", "content": "hi"}]}, {"id": "r2", "messages": [{"role": "user", "content": "yo"}]}]


class WorkerProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        self.addCleanup(self.tmp.cleanup)

    def server(self, **kwargs: Any) -> FakeProtocolServer:
        srv = FakeProtocolServer(api_key=KEY, **kwargs)
        if "/v1/trainer-jobs/run_1/dataset" not in srv.blobs:
            srv.serve_dataset([DATASET])
        srv.__enter__()
        self.addCleanup(srv.__exit__)
        return srv

    def worker(
        self,
        srv: FakeProtocolServer,
        runner: Any = None,
        importer: Any = None,
        **kwargs: Any,
    ) -> TrainerWorker:
        client = ProtocolClient(srv.base_url, KEY, retry_base_s=0.01, retry_cap_s=0.02)
        return TrainerWorker(
            server_url=srv.base_url,
            worker_id="w-test",
            workdir=self.tmp.name,
            recipe_runner_factory=lambda _kind: runner or StubRunner(),
            import_runner=importer or StubImporter(),
            recipes=["sft"],
            heartbeat_interval_s=kwargs.pop("heartbeat_interval_s", 0.05),
            client=client,
            **kwargs,
        )

    def test_happy_path_train(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner()
        with contextlib.redirect_stdout(io.StringIO()) as err:
            result = self.worker(srv, runner).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertIn("claimed train job run_1 attempt 1", err.getvalue())

        claim = srv.bodies("claim")[0]
        self.assertRegex(claim.pop("worker_id"), r"^w-test-[0-9a-f]{6}$")
        self.assertEqual(
            claim,
            {
                "lease_seconds": 180,
                "kinds": ["train", "import", "trainer", "dataset"],
                # Without them grad-server hands this worker no provider syncs or dataset jobs.
                "capabilities": ["source_merge_sync", "export_include_raw", "dataset_provider_snapshots"],
                "recipes": ["sft"],
                "device": "cpu",
            },
        )
        call = runner.calls[0]
        self.assertEqual(len(call["records"]), 2)
        self.assertEqual(call["budget"].max_cost_usd, 2.5)
        self.assertEqual(call["budget"].price_per_million_tokens, 0.4)
        self.assertIsNone(call["resume"])

        progress = srv.bodies("progress")
        self.assertEqual([p["metric"]["step"] for p in progress], [1, 2, 3])
        self.assertTrue(
            all(p["attempt"] == 1 and "timestamp" in p["metric"] for p in progress)
        )

        uploads = srv.bodies("uploads")
        self.assertEqual([u["kind"] for u in uploads], ["checkpoint", "artifact"])
        puts = [r for r in srv.requests if r.method == "PUT"]
        self.assertEqual(puts[0].headers["x-amz-checksum-sha256"], "abc")
        for u, put in zip(uploads, puts):
            self.assertEqual(len(put.body), u["size_bytes"])

        ckpt = srv.bodies("checkpoints")[0]
        self.assertEqual(
            (ckpt["step"], ckpt["upload_id"], ckpt["format"]), (2, "upl_1", "peft_lora")
        )

        complete = srv.bodies("complete")[0]
        self.assertEqual(complete["status"], "completed")
        self.assertEqual(complete["upload_id"], "upl_2")
        self.assertEqual(complete["format"], "peft_lora")
        self.assertEqual(
            complete["tokens_processed"], 300
        )  # max(reported 150, metered 300)
        self.assertEqual(complete["eval_report"]["eval_loss"], 0.1)

        bundle = Path(self.tmp.name) / "artifact.tgz"
        bundle.write_bytes(srv.uploads["upl_2"])
        manifest = extract_bundle(bundle, Path(self.tmp.name) / "x")
        self.assertEqual(manifest["format"], "peft_lora")
        self.assertIn("adapter_model.safetensors", manifest["files"])
        self.assertIn("eval_report_sha256", manifest)
        self.assertEqual((manifest["kind"], manifest["format_version"]), ("final", 2))
        # The server gets the bundle's own manifest, file map included.
        self.assertEqual(complete["manifest"], manifest)

    def test_completed_run_sends_its_examples_and_a_cancelled_one_does_not(self) -> None:
        example = {"id": "e0", "record_id": "r1", "session_id": None, "fold": "report", "messages": [], "truncated": False, "router": None, "decision": None}
        for status, sent in (("completed", [example]), ("cancelled", None)):
            with self.subTest(status=status):
                srv = self.server(jobs=[train_job()])
                with contextlib.redirect_stdout(io.StringIO()):
                    self.worker(srv, StubRunner(status=status, examples=[example])).run_once()
                self.assertEqual(srv.bodies("complete")[0].get("examples"), sent)

    def test_bundle_that_breaks_its_format_spec_fails_the_job(self) -> None:
        srv = self.server(jobs=[train_job()])
        self.worker(srv, StubRunner(checkpoint_at=None, manifest={"kind": "final"})).run_once()
        complete = srv.bodies("complete")[0]
        self.assertEqual(complete["status"], "failed")
        self.assertIn("manifest.json does not match manifest.schema.json", complete["error"])
        self.assertEqual(srv.bodies("uploads"), [])

    def test_resume_downloads_and_extracts_checkpoint(self) -> None:
        src = Path(self.tmp.name) / "ckpt"
        src.mkdir()
        (src / "optimizer.pt").write_bytes(b"opt")
        archive = Path(self.tmp.name) / "ckpt.tgz"
        bundle_directory(src, archive, manifest={"kind": "checkpoint"}, validate=False)
        srv = self.server(
            jobs=[
                train_job(
                    attempt=2,
                    resume={
                        "checkpoint_id": "ckpt_9",
                        "step": 10,
                        "download_url": "/blobs/objects?key=ck",
                    },
                )
            ]
        )
        srv.blobs["/blobs/objects"] = archive.read_bytes()
        runner = StubRunner(checkpoint_at=None)
        self.worker(srv, runner).run_once()
        call = runner.calls[0]
        self.assertEqual(call["resume"].step, 10)
        self.assertIn("Loaded checkpoint at step 10", [event.get("message") for event in srv.bodies("events")])
        self.assertEqual(call["resume_files"], ["manifest.json", "optimizer.pt"])
        self.assertEqual(srv.bodies("progress")[0]["metric"]["step"], 11)
        self.assertEqual(srv.bodies("complete")[0]["attempt"], 2)

    def test_continued_training_loads_the_verified_starting_artifact(self) -> None:
        src = Path(self.tmp.name) / "sft-artifact"
        src.mkdir()
        (src / "adapter_config.json").write_text("{}")
        archive = Path(self.tmp.name) / "sft.tgz"
        info = bundle_directory(src, archive, manifest={"format": "peft_lora"}, validate=False)
        base = {"artifact_id": "sft@2026-11-27-1", "sha256": info.sha256, "download_url": "/blobs/base"}
        srv = self.server(jobs=[train_job(base=base), train_job("run_2", base={**base, "sha256": "0" * 64})])
        srv.blobs["/blobs/base"] = archive.read_bytes()
        runner = StubRunner(checkpoint_at=None)
        self.worker(srv, runner).run_once()
        call = runner.calls[0]
        self.assertEqual(call["base"].artifact_id, "sft@2026-11-27-1")
        self.assertEqual(call["base_files"], ["adapter_config.json", "manifest.json"])

        # A tampered download fails the job before any training.
        self.worker(srv, runner).run_once()
        self.assertEqual(len(runner.calls), 1)
        failed = srv.bodies("complete")[-1]
        self.assertEqual(failed["status"], "failed")
        self.assertIn("sha256", failed["error"])

    def test_cancel_from_progress_completes_cancelled_without_upload(self) -> None:
        # Short steps report in the background: the second step's answer (stop) lands
        # while the third trains. Long steps wait for it and stop right after the second.
        for max_step_s, steps in ((10.0, 3), (0.0, 2)):
            with self.subTest(background_report_max_step_s=max_step_s):
                srv = self.server(
                    jobs=[train_job()],
                    progress_reply=lambda n: {
                        "should_stop": n >= 2,
                        "stop_reason": "cancelled",
                        "status": "cancelled",
                    },
                )
                worker = self.worker(srv, StubRunner(checkpoint_at=None))
                worker.background_report_max_step_s = max_step_s
                worker.run_once()
                complete = srv.bodies("complete")[0]
                self.assertEqual(complete["status"], "cancelled")
                self.assertNotIn("upload_id", complete)
                self.assertEqual(complete["tokens_processed"], 100 * steps)
                self.assertEqual(len(srv.bodies("progress")), steps)  # every report is in before /complete
                self.assertEqual(srv.bodies("uploads"), [])

    def test_background_step_reports_do_not_hold_up_training(self) -> None:
        srv = self.server(jobs=[train_job()], progress_delay_s=0.3)
        runner = StubRunner(checkpoint_at=None, steps=6, step_sleep=0.3)
        started = time.monotonic()
        self.worker(srv, runner).run_once()
        took = time.monotonic() - started
        self.assertEqual([b["metric"]["step"] for b in srv.bodies("progress")], [1, 2, 3, 4, 5, 6])
        self.assertEqual(srv.bodies("complete")[0]["status"], "completed")
        # In order, one at a time, each sent while the next step trains: about 6 x 0.3 s of
        # steps plus the first report (no step time yet) and the last (before /complete),
        # instead of 6 x (0.3 + 0.3) s in line.
        self.assertLess(took, 6 * 0.6 - 0.4)

    def test_budget_stop_maps_to_stopped_budget_and_uploads(self) -> None:
        for reason in ("budget", "insufficient_balance"):
            with self.subTest(reason):
                srv = self.server(
                    jobs=[train_job()],
                    progress_reply=lambda n, r=reason: {"should_stop": n >= 0, "stop_reason": r},
                )
                self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
                complete = srv.bodies("complete")[0]
                self.assertEqual(complete["status"], "stopped_budget")
                # The server tells a cap stop from a balance stop by the reason we send.
                self.assertEqual(complete["stop_reason"], reason)
                self.assertIn("upload_id", complete)

    def test_heartbeat_should_stop_cancels(self) -> None:
        srv = self.server(
            jobs=[train_job()],
            heartbeat_reply=lambda n: (
                200,
                {
                    "status": "cancelled",
                    "should_stop": True,
                    "stop_reason": "cancelled",
                    "lease_expires_at": "x",
                },
            ),
        )
        self.worker(
            srv, StubRunner(steps=200, checkpoint_at=None, step_sleep=0.02)
        ).run_once()
        self.assertEqual(srv.bodies("complete")[0]["status"], "cancelled")
        self.assertLess(len(srv.bodies("progress")), 200)

    def test_lease_lost_on_heartbeat_never_completes(self) -> None:
        srv = self.server(jobs=[train_job()], heartbeat_reply=lambda n: (409, {}))
        runner = StubRunner(steps=200, checkpoint_at=None, step_sleep=0.02)
        result = self.worker(srv, runner).run_once()
        self.assertEqual(result, {"job_id": "run_1", "status": "lease_lost"})
        self.assertEqual(srv.bodies("complete"), [])
        # The run stops at the next step: no final eval or export for another attempt's job.
        self.assertEqual(runner.exports, 0)

    def test_lease_lost_during_progress_skips_final_export(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(checkpoint_at=None)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)

        def lose_lease(state, trackers, metric):
            state.lease_lost = True
            state.request_stop("lease_lost")
            return state.stop.is_set()

        with mock.patch.object(worker, "_report_step", side_effect=lose_lease):
            result = worker.run_once()

        self.assertEqual(result["status"], "lease_lost")
        self.assertEqual(srv.bodies("complete"), [])
        self.assertEqual(runner.exports, 0)

    def test_lease_lost_after_reclaim_prevents_emergency_checkpoint(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(checkpoint_at=None)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)

        def reclaim(state, now):
            worker.request_shutdown(grace_s=60)

        def lose_lease(state, trackers, metric):
            self.assertEqual(state.stop_reason, "reclaimed")
            state.lease_lost = True
            state.request_stop("lease_lost")
            return True

        with mock.patch.object(worker, "_report_setup", side_effect=reclaim), mock.patch.object(
            worker, "_report_step", side_effect=lose_lease
        ):
            result = worker.run_once()

        self.assertEqual(result["status"], "lease_lost")
        self.assertFalse(any(e.get("phase") == "checkpointing" for e in srv.bodies("events")))
        self.assertEqual(srv.bodies("uploads"), [])
        self.assertEqual(srv.bodies("complete"), [])
        self.assertEqual(runner.exports, 0)

    def test_reclaim_never_checkpoints_a_queued_report(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv, StubRunner(steps=1, checkpoint_at=None), heartbeat_interval_s=60)
        pending = Future()

        def reclaim(state, now):
            state.checkpoint_seconds = 29.8
            worker.request_shutdown(grace_s=30)

        with mock.patch.object(worker, "_report_setup", side_effect=reclaim), mock.patch.object(
            worker._reports, "submit", return_value=pending
        ), mock.patch.object(worker_module, "_HAND_BACK_SETTLE_S", 0):
            result = worker.run_once()
        self.assertEqual(result["status"], "abandoned")
        self.assertEqual(srv.bodies("progress"), [])
        self.assertEqual(srv.bodies("checkpoints"), [])
        self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 100)

    def test_reclaim_allows_slow_tracker_when_dispatch_fits_before_save(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv, StubRunner(steps=1, checkpoint_at=None), heartbeat_interval_s=60)

        def reclaim(state, now):
            state.checkpoint_seconds = 5
            worker.request_shutdown(grace_s=30)

        with mock.patch.object(worker, "_report_setup", side_effect=reclaim), mock.patch.object(
            worker_module.Loggers, "log", side_effect=lambda point: time.sleep(1.25)
        ):
            worker.run_once()
        self.assertEqual([p["metric"]["step"] for p in srv.bodies("progress")], [1])
        self.assertEqual([c["step"] for c in srv.bodies("checkpoints")], [1])
        self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 100)

    def test_reclaim_does_not_checkpoint_while_tracker_blocks_dispatch(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv, StubRunner(steps=1, checkpoint_at=None), heartbeat_interval_s=60)
        entered = threading.Event()
        release = threading.Event()
        report = worker._report_step

        def delayed_log(point):
            entered.set()
            release.wait(5)

        def reclaim(state, trackers, metric):
            state.checkpoint_seconds = 29.8
            worker.request_shutdown(grace_s=30)
            stop = report(state, trackers, metric)
            self.assertTrue(entered.wait(5))
            return stop

        with mock.patch.object(worker_module.Loggers, "log", side_effect=delayed_log), mock.patch.object(
            worker, "_report_step", side_effect=reclaim
        ), mock.patch.object(worker_module, "_HAND_BACK_SETTLE_S", 0):
            try:
                result = worker.run_once()
            finally:
                release.set()
                worker._reports.shutdown(wait=True)
        self.assertEqual(result["status"], "abandoned")
        self.assertEqual(srv.bodies("progress"), [])
        self.assertEqual(srv.bodies("checkpoints"), [])
        self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 100)

    def test_reclaim_does_not_checkpoint_while_preparing_progress(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv, StubRunner(steps=1, checkpoint_at=None), heartbeat_interval_s=60)
        entered, release = threading.Event(), threading.Event()
        report = worker._report_step

        def delayed_token():
            if threading.current_thread().name.startswith("grad-progress") and not entered.is_set():
                entered.set()
                release.wait(5)
            return KEY

        def reclaim(state, trackers, metric):
            state.checkpoint_seconds = 29.8
            worker.request_shutdown(grace_s=30)
            with mock.patch.object(worker.client, "_token", side_effect=delayed_token):
                result = report(state, trackers, metric)
                self.assertTrue(entered.wait(5))
                return result

        with mock.patch.object(worker, "_report_step", side_effect=reclaim), mock.patch.object(
            worker_module, "_HAND_BACK_SETTLE_S", 0
        ):
            try:
                worker.run_once()
            finally:
                release.set()
                worker._reports.shutdown(wait=True)
        self.assertEqual(srv.bodies("checkpoints"), [])
        self.assertEqual(srv.bodies("progress"), [])
        self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 100)

    def test_reclaim_saves_checkpoint_while_progress_is_in_flight(self) -> None:
        # A first step normally waits and a short step overlaps.
        for last_step, delayed_step in [(1, 1), (2, 2)]:
            with self.subTest(last_step=last_step, delayed_step=delayed_step):
                self._reclaim_during_progress(last_step, delayed_step)

    def _reclaim_during_progress(self, last_step: int, delayed_step: int) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=last_step, checkpoint_at=None)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        report = worker._report_step
        transport = worker.client._opener.open
        sent = threading.Event()
        saved = threading.Event()
        waited_for_checkpoint = []
        events_before_save = []

        def reclaim(state, trackers, metric):
            if metric["step"] == last_step:
                worker.request_shutdown(grace_s=30)
            stop = report(state, trackers, metric)
            if metric["step"] == delayed_step:
                self.assertTrue(sent.wait(5))
            return stop

        def delayed_progress(request, **kwargs):
            path = request.full_url
            if path.endswith("/events") and sent.is_set() and not saved.is_set():
                events_before_save.append(json.loads(request.data)["type"])
            if path.endswith("/progress") and json.loads(request.data)["metric"]["step"] == delayed_step:
                sent.set()
                waited_for_checkpoint.append(saved.wait(5))
            response = transport(request, **kwargs)
            if path.endswith("/checkpoints"):
                saved.set()
            return response

        with mock.patch.object(worker, "_report_step", side_effect=reclaim), mock.patch.object(
            worker.client._opener, "open", side_effect=delayed_progress
        ):
            result = worker.run_once()

        self.assertEqual(waited_for_checkpoint, [True])
        self.assertEqual(events_before_save, [])
        self.assertEqual([c["step"] for c in srv.bodies("checkpoints")], [last_step])
        self.assertNotIn("attempt_tokens", srv.bodies("checkpoints")[0]["metadata"])
        self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], last_step * 100)
        self.assertEqual(result["status"], "abandoned")
        self.assertEqual(runner.exports, 0)

    def test_reclaim_has_time_for_previous_reply_before_saving_current_step(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv, StubRunner(steps=2, checkpoint_at=None), heartbeat_interval_s=60)
        pending = Future()
        report = worker._report_step
        waits = []

        def interrupt(state, trackers, metric):
            if metric["step"] == 2:
                state.checkpoint_seconds = 8
                state.progress = pending
                worker.request_shutdown(grace_s=30)
            return report(state, trackers, metric)

        def reply(futures, timeout):
            if futures == (pending,):
                waits.append(timeout)
                pending.set_result({})
            else:
                futures[0].result(timeout=5)

        with mock.patch.object(worker, "_report_step", side_effect=interrupt), mock.patch.object(
            worker_module, "wait", side_effect=reply
        ):
            worker.run_once()
        self.assertTrue(waits and 0 < waits[0] <= 22)
        self.assertEqual([p["metric"]["step"] for p in srv.bodies("progress")], [1, 2])
        self.assertEqual([c["step"] for c in srv.bodies("checkpoints")], [2])

    def test_reclaim_does_not_checkpoint_a_step_blocked_by_an_earlier_report(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=3, checkpoint_at=None)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        pending = Future()
        first = Future()
        first.set_result({})

        def interrupt(futures, timeout):
            self.assertEqual(futures, (pending,))
            self.assertEqual(worker._current.step, 3)
            worker.request_shutdown(grace_s=30)

        with mock.patch.object(worker._reports, "submit", side_effect=[first, pending]) as submitted, mock.patch.object(
            worker_module, "wait", side_effect=interrupt
        ), mock.patch.object(pending, "result", return_value={}) as reply:
            result = worker.run_once()

        self.assertEqual(submitted.call_count, 2)
        reply.assert_called_once_with(timeout=worker_module._HAND_BACK_SETTLE_S)
        self.assertEqual(srv.bodies("checkpoints"), [])
        self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 300)
        self.assertEqual(result["status"], "abandoned")
        self.assertEqual(runner.exports, 0)

    def test_reclaim_interrupts_a_progress_wait_already_in_flight(self) -> None:
        worker = self.worker(self.server(jobs=[]), StubRunner())
        pending = Future()
        state = worker_module._JobState(job_id="job", attempt=1, progress=pending)

        def reclaim(futures, timeout):
            self.assertEqual(futures, (pending,))
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 0.1)
            state.reclaim_deadline = time.monotonic() + 30
            state.request_stop("reclaimed")

        with mock.patch.object(worker_module, "wait", reclaim):
            worker._settle_progress(state)
        self.assertIs(state.progress, pending)
        pending.set_result({})
        worker._settle_progress(state)
        self.assertIsNone(state.progress)

    def test_ordinary_stops_finish_trackers_after_the_last_log(self) -> None:
        for reason in ("cancelled", "budget"):
            with self.subTest(reason=reason):
                worker = self.worker(self.server(jobs=[train_job()]))
                pending = Future()
                events = []

                def stop(job, run, state, *args):
                    state.progress = pending
                    state.request_stop(reason)
                    return {"status": "cancelled"}

                def finish_log(futures, timeout):
                    self.assertEqual(futures, (pending,))
                    events.append("log")
                    pending.set_result({})

                with mock.patch.object(worker, "_train", side_effect=stop), mock.patch.object(
                    worker_module, "wait", side_effect=finish_log
                ), mock.patch.object(worker_module, "_HAND_BACK_SETTLE_S", 0), mock.patch.object(
                    worker_module.Loggers, "finish", side_effect=lambda status: events.append("finish")
                ):
                    worker.run_once()
                self.assertEqual(events, ["log", "finish"])

    def test_reclaim_interrupts_a_quiet_tracker_wait(self) -> None:
        worker = self.worker(self.server(jobs=[]))
        pending = Future()
        state = worker_module._JobState(job_id="job", attempt=1, progress=pending)
        state.request_stop("cancelled")

        def reclaim(futures, timeout):
            state.reclaim_deadline = time.monotonic()

        with mock.patch.object(worker_module, "wait", side_effect=reclaim) as waiting, mock.patch.object(
            worker_module, "_HAND_BACK_SETTLE_S", 0
        ):
            worker._settle_progress(state, quiet=True)
        waiting.assert_called_once()
        self.assertIsNone(state.progress)
        self.assertFalse(pending.done())
        pending.cancel()

    def test_reclaim_before_evaluation_and_after_last_step_bounds_progress_wait(self) -> None:
        for before_eval in (True, False):
            with self.subTest(before_eval=before_eval):
                srv = self.server(jobs=[train_job()])
                runner = StubRunner(steps=2, checkpoint_at=None)
                worker = self.worker(srv, runner, heartbeat_interval_s=60)
                run = runner.run
                waits = []

                def delayed(timeout=None):
                    waits.append(timeout)
                    raise TimeoutError

                def reclaim(*args, callbacks, **kwargs):
                    phase = callbacks.on_phase

                    def enter(name, step):
                        if name == "evaluating":
                            if not before_eval:
                                return
                            worker.request_shutdown(grace_s=30)
                        phase(name, step)

                    callbacks.on_phase = enter
                    if not before_eval:
                        callbacks.before_export = None
                    result = run(*args, callbacks=callbacks, **kwargs)
                    if not before_eval:
                        worker.request_shutdown(grace_s=30)
                    return result

                pending = Future()
                pending.result = delayed
                submit = worker._reports.submit
                with mock.patch.object(runner, "run", side_effect=reclaim), mock.patch.object(
                    worker._reports, "submit", side_effect=lambda fn: submit(fn) if worker._current.step == 1 else pending
                ):
                    result = worker.run_once()

                self.assertEqual(waits, [worker_module._HAND_BACK_SETTLE_S])
                self.assertEqual(runner.exports, 0 if before_eval else 1)
                self.assertEqual(result["status"], "abandoned")
                self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 200)
                self.assertEqual(srv.bodies("uploads"), [])

    def test_reclaim_allows_completed_output_after_bounded_progress_reply(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=2, checkpoint_at=None)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        run = runner.run
        pending = Future()

        def finish(*args, callbacks, **kwargs):
            output = run(*args, callbacks=callbacks, **kwargs)
            worker._current.progress = pending
            worker.request_shutdown(grace_s=30)
            return output

        with mock.patch.object(runner, "run", side_effect=finish), mock.patch.object(
            pending, "result", return_value={}
        ) as reply:
            result = worker.run_once()

        reply.assert_called_once_with(timeout=worker_module._HAND_BACK_SETTLE_S)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(srv.bodies("uploads")), 1)
        self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 200)

    def test_reclaim_delivers_already_exported_spending_stop_with_grace(self) -> None:
        for reason in ("budget", "insufficient_balance"):
            with self.subTest(reason=reason):
                srv = self.server(jobs=[train_job()])
                runner = StubRunner(steps=1, checkpoint_at=None, status="cancelled")
                worker = self.worker(srv, runner, heartbeat_interval_s=60)
                run = runner.run

                def finish(*args, **kwargs):
                    output = run(*args, **kwargs)
                    worker._current.request_stop(reason)
                    worker.request_shutdown(grace_s=30)
                    return output

                with mock.patch.object(runner, "run", side_effect=finish):
                    worker.run_once()
                complete, = srv.bodies("complete")
                self.assertEqual((complete["status"], complete["stop_reason"]), ("stopped_budget", reason))
                self.assertIn("upload_id", complete)
                self.assertTrue(complete["manifest"])

    def test_reclaim_before_step_callback_saves_even_after_an_ordinary_stop(self) -> None:
        for reason in ("cancelled", "budget", "insufficient_balance"):
            with self.subTest(reason=reason):
                srv = self.server(jobs=[train_job()])
                runner = StubRunner(steps=2, checkpoint_at=None)
                worker = self.worker(srv, runner, heartbeat_interval_s=60)

                def stop_then_reclaim(state, now):
                    state.request_stop(reason)
                    worker.request_shutdown(grace_s=30)
                    self.assertEqual(state.stop_reason, reason)

                with mock.patch.object(worker, "_report_setup", side_effect=stop_then_reclaim):
                    result = worker.run_once()

                self.assertEqual([c["step"] for c in srv.bodies("checkpoints")], [1])
                self.assertEqual(runner.exports, 0)
                complete, = srv.bodies("complete")
                self.assertEqual(complete["tokens_processed"], 100)
                self.assertNotIn("upload_id", complete)
                if reason == "cancelled":
                    self.assertEqual(result["status"], "abandoned")
                    self.assertEqual(complete["reason"], "compute_reclaimed")
                else:
                    self.assertEqual(result["status"], "stopped_budget")
                    self.assertEqual(complete["stop_reason"], reason)
                    self.assertNotIn("reason", complete)

    def test_reclaim_without_a_new_checkpoint_does_not_export_on_a_spending_stop(self) -> None:
        for reason in ("budget", "insufficient_balance"):
            for final_phase in (True, False):
                with self.subTest(reason=reason, final_phase=final_phase):
                    srv = self.server(jobs=[train_job()])
                    runner = StubRunner(steps=1, checkpoint_at=None)
                    worker = self.worker(srv, runner, heartbeat_interval_s=60)
                    run = runner.run

                    def interrupt(*args, callbacks, **kwargs):
                        step = callbacks.on_step
                        phase = callbacks.on_phase

                        def reclaim(metric):
                            worker.request_shutdown(grace_s=30)
                            worker._current.request_stop(reason)
                            return step(metric)

                        callbacks.on_step = reclaim
                        callbacks.on_checkpoint = lambda *args: None  # already saved
                        if not final_phase:
                            callbacks.before_export = None
                        callbacks.on_phase = lambda name, n: phase(name, n) if final_phase or name != "evaluating" else None
                        return run(*args, callbacks=callbacks, **kwargs)

                    with mock.patch.object(runner, "run", side_effect=interrupt):
                        worker.run_once()

                    self.assertEqual(runner.exports, 0 if final_phase else 1)
                    self.assertEqual(srv.bodies("uploads"), [])
                    complete, = srv.bodies("complete")
                    self.assertEqual((complete["status"], complete["stop_reason"]), ("stopped_budget", reason))
                    self.assertEqual(complete["tokens_processed"], 100)

    def test_post_stop_evaluation_can_save_before_the_export_lease_check(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=2, checkpoint_at="on_stop")
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        run = runner.run
        pending = Future()

        def stop(*args, callbacks, **kwargs):
            step = callbacks.on_step

            def evaluate_after_stop(metric):
                step(metric)
                state = worker._current
                state.request_stop("budget")
                state.progress = pending
                worker.request_shutdown(grace_s=30)
                callbacks.on_phase("evaluating", metric["step"])
                return True

            callbacks.on_step = evaluate_after_stop
            return run(*args, callbacks=callbacks, **kwargs)

        with mock.patch.object(runner, "run", side_effect=stop), mock.patch.object(
            pending, "result", side_effect=TimeoutError
        ):
            result = worker.run_once()
        self.assertEqual([c["step"] for c in srv.bodies("checkpoints")], [1])
        self.assertEqual(result["status"], "stopped_budget")
        self.assertEqual(runner.exports, 0)

    def test_in_loop_evaluation_defers_stop_until_trained_step_is_reported(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=2, checkpoint_at=None)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        run = runner.run

        def evaluate(*args, callbacks, **kwargs):
            on_step = callbacks.on_step

            def evaluated(metric):
                pending = worker._current.progress = Future()
                pending.set_result({"should_stop": True, "stop_reason": "budget"})
                callbacks.on_phase("evaluating", metric["step"])
                return on_step({**metric, "eval_metrics": {"score": 0.8}})

            callbacks.on_step = evaluated
            return run(*args, callbacks=callbacks, **kwargs)

        with mock.patch.object(runner, "run", side_effect=evaluate), mock.patch.object(
            worker_module.Loggers, "log"
        ) as log:
            worker.run_once()

        report, = srv.bodies("progress")
        metric = report["metric"]
        log.assert_called_once_with(metric)
        self.assertEqual((metric["step"], metric["tokens"], metric["loss"]), (1, 100, 1.0))
        self.assertEqual(metric["eval_metrics"], {"score": 0.8})
        self.assertEqual(srv.bodies("complete")[0]["status"], "stopped_budget")

    def test_checkpoint_stop_reply_keeps_next_trained_metric(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=3, checkpoint_at=None)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        run = runner.run

        def checkpoint(*args, callbacks, **kwargs):
            on_step = callbacks.on_step

            def reported(metric):
                stop = on_step(metric)
                if metric["step"] == 1:
                    pending = worker._current.progress = Future()
                    pending.set_result({"should_stop": True, "stop_reason": "budget"})
                    callbacks.on_phase("checkpointing", 1)
                return stop

            callbacks.on_step = reported
            return run(*args, callbacks=callbacks, **kwargs)

        with mock.patch.object(runner, "run", side_effect=checkpoint):
            worker.run_once()
        self.assertEqual([p["metric"]["step"] for p in srv.bodies("progress")], [1, 2])
        self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 200)

    def test_in_loop_evaluation_still_propagates_lease_loss(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=1)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)

        def evaluate(*args, callbacks, **kwargs):
            pending = worker._current.progress = Future()
            pending.set_exception(worker_module.LeaseLost())
            callbacks.on_phase("evaluating", 1)
            self.fail("evaluation started after lease loss")

        with mock.patch.object(runner, "run", side_effect=evaluate):
            self.assertEqual(worker.run_once()["status"], "lease_lost")
        self.assertEqual(srv.bodies("progress"), [])
        self.assertEqual(srv.bodies("complete"), [])

    def test_periodic_phases_leave_successful_replies_for_step_reporting(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=1, checkpoint_at=None)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        run = runner.run

        def periodic(*args, callbacks, **kwargs):
            state = worker._current
            pending = state.progress = Future()
            with mock.patch.object(worker_module, "wait", side_effect=AssertionError("waited for progress")):
                callbacks.on_phase("checkpointing", 1)
                callbacks.on_phase("evaluating", 2)
                self.assertIs(state.progress, pending)
                pending.set_result({})
                callbacks.on_phase("checkpointing", 2)
                self.assertIs(state.progress, pending)
            return run(*args, callbacks=callbacks, **kwargs)

        with mock.patch.object(runner, "run", side_effect=periodic):
            self.assertEqual(worker.run_once()["status"], "completed")
        self.assertEqual(len(srv.bodies("progress")), 1)

    def test_periodic_checkpoint_surfaces_lease_loss(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=1)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)

        def checkpoint(*args, callbacks, **kwargs):
            pending = worker._current.progress = Future()
            pending.set_exception(worker_module.LeaseLost())
            callbacks.on_phase("checkpointing", 1)
            self.fail("checkpoint started after lease loss")

        with mock.patch.object(runner, "run", side_effect=checkpoint):
            self.assertEqual(worker.run_once()["status"], "lease_lost")
        self.assertEqual(srv.bodies("complete"), [])

    def test_tracker_sees_spending_stop_after_hand_back_waits_for_progress(self) -> None:
        for expired in (False, True):
            with self.subTest(expired=expired):
                srv = self.server(jobs=[train_job()])
                worker = self.worker(srv, heartbeat_interval_s=60)
                pending = Future()
                waiting = threading.Event()
                completed = threading.Event()
                draining = threading.Event()
                result = pending.result
                post = worker._post

                def delayed(timeout=None):
                    waiting.set()
                    return result(timeout=timeout)

                def observe(state, suffix, *args, **kwargs):
                    if suffix == "complete" and not draining.wait(3):
                        raise AssertionError("worker did not wait for completion")
                    response = post(state, suffix, *args, **kwargs)
                    if suffix == "complete":
                        completed.set()
                    return response

                def interrupt(job, run, state, *args):
                    state.progress = pending
                    wait = state.hand_back_done.wait

                    def drain(timeout):
                        draining.set()
                        pending.set_result({"should_stop": True, "stop_reason": "insufficient_balance"})
                        return wait(timeout=timeout)

                    state.hand_back_done.wait = drain
                    if expired:
                        state.reclaim_deadline = time.monotonic()
                        worker._arm_deadline(state, 0)
                    else:
                        worker.request_shutdown(grace_s=0)
                    if waiting.wait(3):
                        raise worker_module.LeaseLost()
                    raise AssertionError("hand-back did not start")

                with mock.patch.object(pending, "result", side_effect=delayed), mock.patch.object(
                    worker, "_post", side_effect=observe
                ), mock.patch.object(worker, "_train", side_effect=interrupt), mock.patch.object(
                    worker_module.Loggers, "finish"
                ) as tracker:
                    self.assertEqual(worker.run_once()["status"], "handed_back")
                    self.assertTrue(completed.is_set())

                tracker.assert_called_once_with("stopped_budget")
                complete, = srv.bodies("complete")
                self.assertEqual((complete["status"], complete["stop_reason"]), ("stopped_budget", "insufficient_balance"))

    def test_shutdown_bounds_the_wait_for_a_stuck_hand_back(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv, heartbeat_interval_s=60)
        sending = threading.Event()
        release = threading.Event()
        post = worker._post
        states = []

        def block(state, suffix, *args, **kwargs):
            if suffix == "complete":
                sending.set()
                if not release.wait(5):
                    raise AssertionError("shutdown waited past the bound")
            return post(state, suffix, *args, **kwargs)

        def interrupt(job, run, state, *args):
            states.append(state)
            worker.request_shutdown(grace_s=0)
            if not sending.wait(3):
                raise AssertionError("hand-back did not start")
            return worker._hand_back(state)  # a competing caller must not send again

        with mock.patch.object(worker_module, "_HAND_BACK_EXIT_WAIT_S", 0), mock.patch.object(
            worker, "_post", side_effect=block
        ), mock.patch.object(worker, "_train", side_effect=interrupt):
            try:
                self.assertEqual(worker.run_once()["status"], "handed_back")
                self.assertTrue(sending.is_set())
                self.assertFalse(states[0].hand_back_done.is_set())
            finally:
                release.set()
            self.assertTrue(states[0].hand_back_done.wait(3))
        self.assertEqual(len(srv.bodies("complete")), 1)

    def test_full_export_timeout_keeps_a_ready_reply_for_hand_back(self) -> None:
        srv = self.server(jobs=[])
        worker = self.worker(srv)
        pending = Future()
        state = worker_module._JobState(job_id="j1", attempt=1, progress=pending, reclaim_deadline=time.monotonic() + 30)
        with mock.patch.object(pending, "result", side_effect=TimeoutError), self.assertRaises(worker_module._HandBack):
            worker._settle_progress(state, before_export=True)
        pending.set_result({"should_stop": True, "stop_reason": "insufficient_balance"})
        worker._hand_back(state)
        complete, = srv.bodies("complete")
        self.assertEqual((complete["status"], complete["stop_reason"]), ("stopped_budget", "insufficient_balance"))

    def test_short_export_wait_preserves_reply_for_hand_back(self) -> None:
        srv = self.server(jobs=[])
        worker = self.worker(srv)
        pending = Future()
        state = worker_module._JobState(job_id="j1", attempt=1, progress=pending, reclaim_deadline=time.monotonic())
        with self.assertRaises(worker_module._HandBack):
            worker._settle_progress(state, before_export=True)
        pending.set_result({"should_stop": True, "stop_reason": "budget"})
        worker._hand_back(state)
        complete, = srv.bodies("complete")
        self.assertEqual((complete["status"], complete["stop_reason"]), ("stopped_budget", "budget"))

    def test_tracker_cleanup_before_deadline_thread_preserves_spending_reply(self) -> None:
        srv = self.server(jobs=[])
        worker = self.worker(srv)
        pending = Future()
        state = worker_module._JobState(job_id="j1", attempt=1, progress=pending, reclaim_deadline=time.monotonic())
        state.request_stop("reclaimed")
        worker._settle_progress(state, quiet=True)
        pending.set_result({"should_stop": True, "stop_reason": "insufficient_balance"})
        worker._hand_back(state)
        complete, = srv.bodies("complete")
        self.assertEqual((complete["status"], complete["stop_reason"]), ("stopped_budget", "insufficient_balance"))
        self.assertTrue(state.hand_back_done.is_set())

    def test_worker_errors_remain_errors_after_a_spending_stop(self) -> None:
        srv = self.server(jobs=[train_job(), train_job()])
        worker = self.worker(srv)

        def crash(job, state, job_dir):
            state.request_stop("insufficient_balance")
            state.max_tokens = 500
            raise OSError("bundle failed")

        def unanswered(job, state, job_dir):
            state.request_stop("budget")
            state.max_tokens = 600
            raise worker_module._Unanswered("completion timed out")

        for fail in (crash, unanswered):
            with mock.patch.object(worker, "_run_train", side_effect=fail), contextlib.redirect_stdout(io.StringIO()):
                worker.run_once()
        first, second = srv.bodies("complete")
        for body, tokens in ((first, 500), (second, 600)):
            self.assertEqual(body["status"], "abandoned")
            self.assertEqual(body["reason"], "worker_error")
            self.assertNotIn("stop_reason", body)
            self.assertEqual(body["tokens_processed"], tokens)
        self.assertEqual(second["error"], "completion timed out")

    def test_expired_checkpoint_deadline_still_settles_spending_stop(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv)
        state = worker_module._JobState(job_id="j1", attempt=1, reclaim_deadline=time.monotonic() - 1)
        state.request_stop("reclaimed")
        pending = state.progress = Future()
        observed = []

        def delayed(timeout=None):
            observed.append((state.handed_back, state.final_status, timeout))
            if not timeout:
                raise TimeoutError
            return {"should_stop": True, "stop_reason": "insufficient_balance"}

        with mock.patch.object(pending, "result", side_effect=delayed):
            worker._hand_back(state)

        self.assertEqual(observed, [(True, "abandoned", worker_module._HAND_BACK_SETTLE_S)])
        complete, = srv.bodies("complete")
        self.assertEqual((complete["status"], complete["stop_reason"]), ("stopped_budget", "insufficient_balance"))

    def test_ordinary_stop_during_previous_report_keeps_final_metric(self) -> None:
        for reason in ("budget", "cancelled"):
            with self.subTest(reason=reason):
                srv = self.server(jobs=[])
                worker = self.worker(srv)
                state = worker_module._JobState(job_id="j1", attempt=1)
                pending = state.progress = Future()
                trackers = mock.Mock()
                metric = {"step": 3, "tokens": 300, "loss": 0.1, "eval_metrics": {"score": 0.8}}
                wait = worker_module.wait

                def stop(futures, timeout):
                    if futures != (pending,):
                        return wait(futures, timeout=timeout)
                    if not state.stop.is_set():
                        state.request_stop(reason)
                    else:
                        pending.set_result({})

                with mock.patch.object(worker_module, "wait", side_effect=stop):
                    self.assertTrue(worker._report_step(state, trackers, metric))

                trackers.log.assert_called_once()
                report, = srv.bodies("progress")
                self.assertEqual(report["metric"], trackers.log.call_args.args[0])
                self.assertEqual(report["metric"]["eval_metrics"], metric["eval_metrics"])

    def test_reclaim_honors_balance_reply_received_during_hand_back(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv)
        state = worker_module._JobState(job_id="j1", attempt=1, max_tokens=300)
        state.request_stop("reclaimed")
        state.progress = Future()
        state.progress.set_result({"should_stop": True, "stop_reason": "insufficient_balance"})

        worker._hand_back(state)

        complete, = srv.bodies("complete")
        self.assertEqual(state.final_status, "stopped_budget")
        self.assertEqual(complete["status"], "stopped_budget")
        self.assertEqual(complete["stop_reason"], "insufficient_balance")
        self.assertEqual(complete["tokens_processed"], 300)
        self.assertNotIn("reason", complete)

    def test_spending_stop_counts_final_step_when_reclaim_interrupts_settlement(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=2, checkpoint_at="on_stop")
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        pending = Future()
        run = runner.run

        def stop(*args, callbacks, **kwargs):
            step = callbacks.on_step

            def finish(metric):
                if metric["step"] == 2:
                    worker._current.request_stop("insufficient_balance")
                    worker._current.progress = pending
                return step(metric)

            callbacks.on_step = finish
            return run(*args, callbacks=callbacks, **kwargs)

        def interrupt(futures, timeout):
            if futures == (pending,):
                worker.request_shutdown(grace_s=30)
            else:
                futures[0].result(timeout=5)

        with mock.patch.object(runner, "run", side_effect=stop), mock.patch.object(
            worker_module, "wait", side_effect=interrupt
        ), mock.patch.object(pending, "result", side_effect=TimeoutError):
            result = worker.run_once()
        self.assertEqual(result["status"], "stopped_budget")
        self.assertEqual([c["step"] for c in srv.bodies("checkpoints")], [2])
        self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 200)

    def test_reclaim_during_cancel_does_not_checkpoint_an_unreported_step(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=2, checkpoint_at=None)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        settle = worker._settle_progress

        def cancel(state, now):
            state.request_stop("cancelled")

        def interrupt(state, **kwargs):
            if state.stop_reason == "cancelled" and state.reclaim_deadline is None:
                worker.request_shutdown(grace_s=30)
            return settle(state, **kwargs)

        with mock.patch.object(worker, "_report_setup", side_effect=cancel), mock.patch.object(
            worker, "_settle_progress", side_effect=interrupt
        ):
            result = worker.run_once()

        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(srv.bodies("progress"), [])
        self.assertEqual(srv.bodies("checkpoints"), [])

    def test_ordinary_stop_waits_for_final_lease_reply_before_export(self) -> None:
        for reason in ("cancelled", "budget"):
            with self.subTest(reason=reason):
                srv = self.server(jobs=[train_job()])
                runner = StubRunner(steps=2, checkpoint_at=None)
                worker = self.worker(srv, runner, heartbeat_interval_s=60)
                pending = Future()
                submit = worker._reports.submit
                wait = worker_module.wait

                def report(fn):
                    if worker._current.step != 2:
                        return submit(fn)
                    worker._current.request_stop(reason)
                    return pending

                def reply(futures, timeout):
                    if futures == (pending,):
                        pending.set_exception(worker_module.LeaseLost())
                    return wait(futures, timeout=timeout)

                with mock.patch.object(worker._reports, "submit", side_effect=report), mock.patch.object(
                    worker_module, "wait", side_effect=reply
                ), mock.patch.object(worker_module, "_HAND_BACK_SETTLE_S", 0):
                    result = worker.run_once()

                self.assertEqual(result["status"], "lease_lost")
                self.assertEqual(runner.exports, 0)
                self.assertEqual(srv.bodies("uploads"), [])
                self.assertEqual(srv.bodies("complete"), [])

    def test_final_background_progress_conflict_prevents_export(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=2, checkpoint_at=None)
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        post = worker.client.post_json
        settle = worker._settle_progress
        waiting = threading.Event()

        def delayed_conflict(path, body, **kwargs):
            if path.endswith("/progress") and body["metric"]["step"] == 2:
                # The last reply cannot arrive until the worker waits for it.
                if not waiting.wait(5):
                    raise TimeoutError("final report was never joined")
                raise ServerError(409, "lease_lost", "lease lost", path)
            return post(path, body, **kwargs)

        def settle_progress(state, **kwargs):
            if state.step == 2 and state.progress is not None:
                waiting.set()
            return settle(state, **kwargs)

        with mock.patch.object(worker.client, "post_json", side_effect=delayed_conflict), mock.patch.object(
            worker, "_settle_progress", side_effect=settle_progress
        ):
            result = worker.run_once()

        self.assertTrue(waiting.is_set())
        self.assertEqual(result["status"], "lease_lost")
        self.assertEqual(runner.exports, 0)
        self.assertEqual(srv.bodies("uploads"), [])
        self.assertEqual(srv.bodies("complete"), [])

    def _run_until_progress(self, worker: TrainerWorker, srv: FakeProtocolServer, n: int) -> tuple[threading.Thread, dict]:
        out: dict = {}
        thread = threading.Thread(target=lambda: out.setdefault("result", worker.run_once()))
        thread.start()
        for _ in range(500):
            if len(srv.bodies("progress")) >= n:
                break
            threading.Event().wait(0.01)
        return thread, out

    def test_reclaimed_compute_saves_the_current_step_and_hands_the_run_back(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv, StubRunner(steps=200, checkpoint_at=None, step_sleep=0.03))
        with contextlib.redirect_stdout(io.StringIO()) as local_log:
            thread, out = self._run_until_progress(worker, srv, 3)
            worker.request_shutdown()
            worker.request_shutdown()  # a second notice changes nothing
            thread.join(10)
        progress = [b["metric"]["step"] for b in srv.bodies("progress")]
        checkpoint = srv.bodies("checkpoints")
        self.assertEqual([c["step"] for c in checkpoint], [progress[-1]])
        self.assertEqual(progress[-1], progress[0] + len(progress) - 1)
        complete = srv.bodies("complete")[0]
        self.assertEqual((complete["status"], complete["reason"]), ("abandoned", "compute_reclaimed"))
        self.assertEqual(complete["tokens_processed"], 100 * len(progress))
        self.assertEqual(out["result"]["status"], "abandoned")
        events = srv.bodies("events")
        phases = [e["phase"] for e in events if e["type"] == "phase"]
        self.assertEqual(phases, ["loading_model", "training"])
        logs = [e["message"] for e in events if e["type"] == "log"]
        self.assertTrue(logs[0].startswith("Ready to train in "), logs)
        self.assertIn(f"saving a checkpoint at step {progress[-1]}", local_log.getvalue())
        self.assertNotIn("spot", json.dumps(events).lower())
        self.assertNotIn("preempt", json.dumps(events).lower())

    def test_reclaimed_compute_without_time_to_save_hands_back_at_once(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(
            srv, StubRunner(steps=50, checkpoint_at=None, step_sleep=0.4), reclaim_grace_s=0.1
        )
        with contextlib.redirect_stdout(io.StringIO()):
            thread, out = self._run_until_progress(worker, srv, 2)
            worker.request_shutdown()
            for _ in range(100):  # handed back before the running step ends
                if srv.bodies("complete"):
                    break
                threading.Event().wait(0.01)
            self.assertEqual(len(srv.bodies("progress")), 2)
            thread.join(10)
        self.assertEqual(srv.bodies("checkpoints"), [])
        complete = srv.bodies("complete")
        self.assertEqual(len(complete), 1)
        self.assertEqual((complete[0]["status"], complete[0]["reason"]), ("abandoned", "compute_reclaimed"))
        self.assertEqual(complete[0]["tokens_processed"], 200)
        self.assertEqual(out["result"]["status"], "handed_back")

    def test_reclaim_during_a_slow_checkpoint_upload_hands_back_when_the_grace_ends(self) -> None:
        # Chaos r2: SIGTERM while a checkpoint is uploading. The save doesn't fit the
        # grace, so the attempt must be handed back (a preemption, requeued now)
        # before SIGKILL, not left to expire as a failed attempt.
        srv = self.server(jobs=[train_job()], put_delay_s=3.0)
        worker = self.worker(srv, StubRunner(steps=50, checkpoint_at=2, step_sleep=0.01), reclaim_grace_s=0.3)
        with contextlib.redirect_stderr(io.StringIO()):
            out: dict = {}
            thread = threading.Thread(target=lambda: out.setdefault("result", worker.run_once()))
            thread.start()
            for _ in range(500):  # the checkpoint's PUT is in flight
                if any(r.method == "PUT" for r in srv.requests) or srv.bodies("uploads"):
                    break
                threading.Event().wait(0.01)
            worker.request_shutdown()
            for _ in range(150):
                if srv.bodies("complete"):
                    break
                threading.Event().wait(0.01)
            complete = srv.bodies("complete")
            self.assertEqual(len(complete), 1, "not handed back within the grace")
            self.assertEqual((complete[0]["status"], complete[0]["reason"]), ("abandoned", "compute_reclaimed"))
            thread.join(10)
        self.assertEqual(srv.bodies("checkpoints"), [])  # the late upload never registers
        self.assertEqual(len(srv.bodies("complete")), 1)
        self.assertEqual(out["result"]["status"], "handed_back")

    def test_reclaim_before_training_hands_back_and_crash_reports_worker_error(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv)
        worker._current = state = worker_module._JobState(job_id="run_1", attempt=1)
        state.phase = "loading_model"
        worker.request_shutdown()
        for _ in range(200):
            if srv.bodies("complete"):
                break
            threading.Event().wait(0.01)
        self.assertEqual(srv.bodies("complete")[0]["reason"], "compute_reclaimed")
        uploading = worker_module._JobState(job_id="run_2", attempt=1)
        uploading.phase = "uploading"
        worker._current = uploading
        worker.request_shutdown()
        self.assertFalse(uploading.handed_back)
        self.assertIsNotNone(uploading.reclaim_deadline)

    def test_aws_notice_during_final_evaluation_event_preserves_export_grace(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=1, checkpoint_at=None, status="cancelled")
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        phase = worker._phase

        def notice(state, name, step=None):
            if name == "evaluating":
                state.request_stop("insufficient_balance")
                state.checkpoint_seconds = 80
                worker._watch_aws_notice(poll_s=0, notice=lambda: 90)
            return phase(state, name, step)

        with mock.patch.object(worker, "_phase", side_effect=notice), mock.patch.object(worker, "_arm_deadline") as arm:
            worker.run_once()
        arm.assert_called_once()
        self.assertAlmostEqual(arm.call_args.args[1], 85, delta=0.1)
        complete, = srv.bodies("complete")
        self.assertEqual(complete["status"], "stopped_budget")
        self.assertIn("upload_id", complete)

    def test_aws_notice_during_final_progress_preserves_export_grace(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=1, checkpoint_at=None, status="cancelled")
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        settle = worker._settle_progress

        def notice(state, **kwargs):
            if kwargs.get("before_export") and state.reclaim_deadline is None:
                state.request_stop("insufficient_balance")
                state.checkpoint_seconds = 80
                pending = state.progress = Future()
                worker._watch_aws_notice(poll_s=0, notice=lambda: 90)
                pending.set_result({})
            return settle(state, **kwargs)

        with mock.patch.object(worker, "_settle_progress", side_effect=notice), mock.patch.object(
            worker, "_arm_deadline"
        ) as arm:
            worker.run_once()
        arm.assert_called_once()
        self.assertAlmostEqual(arm.call_args.args[1], 85, delta=0.1)
        complete, = srv.bodies("complete")
        self.assertEqual(complete["status"], "stopped_budget")
        self.assertIn("upload_id", complete)

    def test_aws_notice_after_progress_drain_preserves_final_export(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=1, checkpoint_at=None, status="cancelled")
        worker = self.worker(srv, runner, heartbeat_interval_s=60)
        run = runner.run

        def finish(*args, callbacks, **kwargs):
            drain = callbacks.before_export

            def notice():
                worker._current.request_stop("insufficient_balance")
                drain()
                worker._current.checkpoint_seconds = 80
                worker._watch_aws_notice(poll_s=0, notice=lambda: 90)

            callbacks.before_export = notice
            return run(*args, callbacks=callbacks, **kwargs)

        with mock.patch.object(runner, "run", side_effect=finish), mock.patch.object(worker, "_arm_deadline") as arm:
            worker.run_once()
        arm.assert_called_once()
        self.assertAlmostEqual(arm.call_args.args[1], 85, delta=0.1)
        complete, = srv.bodies("complete")
        self.assertEqual((complete["status"], complete["stop_reason"]), ("stopped_budget", "insufficient_balance"))
        self.assertIn("upload_id", complete)
        phases = [e["phase"] for e in srv.bodies("events") if e["type"] == "phase"]
        self.assertEqual(phases[-2:], ["uploading", "completing"])

    def test_reclaim_keeps_checkpoint_failure_warnings(self) -> None:
        worker = self.worker(self.server(jobs=[]))
        state = worker_module._JobState(job_id="j1", attempt=1, reclaim_deadline=time.monotonic() + 30,
                                        emergency=True, phase="training")
        with mock.patch.object(worker, "_post") as post:
            worker._phase(state, "checkpointing", 1)
            post.assert_not_called()
            worker._note(state, "warning", "checkpoint failed")
        post.assert_called_once()
        self.assertEqual(post.call_args.args[1], "events")
        self.assertEqual(post.call_args.args[2]["message"], "checkpoint failed")

    def test_aws_notice_reserves_completion_even_with_stalled_progress(self) -> None:
        srv = self.server(jobs=[])
        for notice, grace, delay, wait_s in [
            (90, 75, 0, 10), (90, 75, 4, 6), (9, 0, 0, 4), (3, 0, 0, 0),
        ]:
            with self.subTest(notice=notice, delay=delay):
                worker = self.worker(srv)
                pending = Future()
                state = worker_module._JobState(job_id="j1", attempt=1, phase="training", progress=pending)
                worker._current = state
                with mock.patch.object(worker_module.time, "monotonic", return_value=100.0) as clock, mock.patch.object(
                    worker, "_arm_deadline"
                ) as arm, mock.patch.object(pending, "result", side_effect=TimeoutError) as reply, mock.patch.object(
                    worker, "_post"
                ) as post:
                    worker._watch_aws_notice(poll_s=0, notice=lambda: notice)
                    arm.assert_called_once_with(state, grace)
                    clock.return_value += grace + delay
                    worker._hand_back(state)
                    reply.assert_called_once_with(timeout=wait_s)
                    post.assert_called_once()
                    self.assertEqual(post.call_args.args[1], "complete")

    def test_aws_termination_notice_is_treated_like_sigterm_with_its_grace(self) -> None:
        srv = self.server(jobs=[])
        worker = self.worker(srv, termination_notice="aws")
        with mock.patch.object(worker, "request_shutdown") as shutdown:
            notices = iter([None, 90.0])
            worker._watch_aws_notice(poll_s=0.001, notice=lambda: next(notices))
        shutdown.assert_called_once_with(grace_s=85.0)
        # A longer configured grace (the chart's drain window) never outlasts the instance.
        long_grace = self.worker(srv, termination_notice="aws", reclaim_grace_s=270.0)
        with mock.patch.object(long_grace, "request_shutdown") as shutdown:
            long_grace._watch_aws_notice(poll_s=0.001, notice=lambda: 90.0)
        shutdown.assert_called_once_with(grace_s=85.0)
        with self.assertRaises(ValueError):
            self.worker(srv, termination_notice="gcp")

        class Resp(io.BytesIO):
            def __enter__(self):  # type: ignore[no-untyped-def]
                return self

            def __exit__(self, *_a):  # type: ignore[no-untyped-def]
                return None

        class Opener:
            def __init__(self, bodies: list[Any]) -> None:
                self.bodies = bodies

            def open(self, req, timeout):  # type: ignore[no-untyped-def]
                body = self.bodies.pop(0)
                if isinstance(body, Exception):
                    raise body
                return Resp(body)

        soon = (worker_module.datetime.now(worker_module.timezone.utc) + timedelta(seconds=120)).isoformat()
        cases = [
            ([b"tok", json.dumps({"action": "terminate", "time": soon}).encode()], 115.0),
            ([b"tok", OSError("404")], None),
            ([b"tok", b'{"action": "stop"}'], 0.0),
        ]
        for bodies, expected in cases:
            with mock.patch.object(worker_module.urllib.request, "build_opener", return_value=Opener(bodies)):
                got = worker_module.aws_termination_notice()
            if expected is None:
                self.assertIsNone(got)
            else:
                self.assertGreaterEqual(got, expected)

    def test_gpu_detection_and_env(self) -> None:
        ok = mock.Mock(return_value=mock.Mock(stdout="NVIDIA H100 80GB HBM3, 81559\n"))
        self.assertEqual(worker_module.detect_gpu(ok), {"name": "NVIDIA H100 80GB HBM3", "memory_gb": 79.6})
        self.assertIsNone(worker_module.detect_gpu(mock.Mock(side_effect=OSError("no nvidia-smi"))))
        self.assertIsNone(worker_module._gpu_from_env("none"))
        self.assertTrue(worker_module._gpu_from_env(None))
        self.assertEqual(worker_module._gpu_from_env('{"name": "L4", "memory_gb": 22.5}'), {"name": "L4", "memory_gb": 22.5})
        with self.assertRaises(ValueError):
            worker_module._gpu_from_env('{"name": "L4"}')
        srv = self.server(jobs=[train_job()])
        self.worker(srv, gpu={"name": "L4", "memory_gb": 22.5}).run_once()
        self.assertEqual(srv.bodies("claim")[0]["gpu"], {"name": "L4", "memory_gb": 22.5})
        self.assertEqual(srv.bodies("claim")[0]["device"], "gpu")
        cpu = self.server(jobs=[])
        self.worker(cpu, gpu=None).run_once()
        self.assertEqual(cpu.bodies("claim")[0]["device"], "cpu")
        self.assertNotIn("gpu", cpu.bodies("claim")[0])

    def test_out_of_memory_retries_once_with_half_the_micro_batch(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(oom_runs=1, checkpoint_at=None)
        with contextlib.redirect_stdout(io.StringIO()) as err:
            result = self.worker(srv, runner).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual([c["config"].get("micro_batch_tokens") for c in runner.calls], [None, 8192])
        self.assertIn("Traceback", err.getvalue())  # the OOM is logged with its traceback
        self.assertIn("retrying job run_1 once with micro_batch_tokens=8192", err.getvalue())

    def test_out_of_memory_twice_fails_naming_model_and_gpu(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(oom_runs=2, checkpoint_at=None)
        with contextlib.redirect_stdout(io.StringIO()):
            self.worker(srv, runner).run_once()
        self.assertEqual(len(runner.calls), 2)
        error = srv.bodies("complete")[0]["error"]
        self.assertEqual(srv.bodies("complete")[0]["status"], "failed")
        for text in ("qwen/qwen3-8b", "micro_batch_tokens=8192", "FakeGPU (80.0 GiB)", "already retried", "min_gpu_memory_gb"):
            self.assertIn(text, error)

    def test_gpu_memory_is_released_after_every_job(self) -> None:
        srv = self.server(jobs=[train_job()])
        with mock.patch("grad_trainer.worker.release_gpu_memory") as release:
            self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
        release.assert_called_once_with()

    def test_unknown_recipe_completes_failed(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv)

        def factory(kind: str) -> Any:
            raise ValueError(f"Unsupported recipe kind '{kind}'")

        worker.recipe_runner_factory = factory
        worker.run_once()
        self.assertIn("Unsupported recipe kind", srv.bodies("complete")[0]["error"])

    def test_checkpoint_conflict_is_ignored(self) -> None:
        srv = self.server(jobs=[train_job()], checkpoint_status=409)
        result = self.worker(srv).run_once()
        self.assertEqual(result["status"], "completed")

    def test_transient_errors_are_retried(self) -> None:
        srv = self.server(
            jobs=[train_job()], fail_next={"claim": [503], "complete": [503, 502]}
        )
        result = self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(srv.calls("complete")), 3)

    def test_complete_outlasts_a_server_outage_and_keeps_the_bundle(self) -> None:
        # More consecutive failures than one retry round (complete_attempts=2).
        srv = self.server(jobs=[train_job()], fail_next={"complete": [503] * 5})
        worker = self.worker(srv, StubRunner(checkpoint_at=None), complete_attempts=2)
        result = worker.run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(srv.calls("complete")), 6)
        self.assertEqual(len(set(b["upload_id"] for b in srv.bodies("complete"))), 1)

    def test_lost_acks_on_the_artifact_upload_ticket_dont_cost_the_attempt(self) -> None:
        # The chaos flake (CI, 3 of ~10 runs): a fault proxy over a failing-over API lost the
        # ticket's response on each of its 3 tries; the attempt crashed (worker_error) and the
        # run finished one attempt later. Lost responses past one retry round are retried in place.
        srv = self.server(jobs=[train_job()], fail_next={"uploads": [0, 0, 0, 0, 503]})
        result = self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(srv.calls("uploads")), 6)
        self.assertEqual([b["status"] for b in srv.bodies("complete")], ["completed"])
        self.assertEqual(len(srv.uploads), 1)

    def test_lost_acks_on_an_import_part_ticket_dont_cost_the_attempt(self) -> None:
        srv = self.server(jobs=[import_job({"kind": "upload", "upload_id": "upl_x", "format": "jsonl", "download_url": "/blobs/objects?key=raw"})])
        srv.blobs["/blobs/objects"] = b'{"a": 1}\n'
        srv.fail_next["uploads"] = [0, 0, 0, 0]
        result = self.worker(srv, importer=StubImporter(batches=2, batch_size=3)).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual([b["status"] for b in srv.bodies("complete")], ["completed"])
        self.assertEqual(srv.bodies("parts")[0]["count"], 6)

    def test_an_import_that_loses_grad_server_mid_run_is_handed_back_not_failed(self) -> None:
        # An API restart while a part registers: another attempt restages from scratch (the
        # server drops this attempt's parts); failing it lost the user's import.
        srv = self.server(jobs=[import_job({"kind": "upload", "upload_id": "upl_x", "format": "jsonl", "download_url": "/blobs/objects?key=raw"})])
        srv.blobs["/blobs/objects"] = b'{"a": 1}\n'
        srv.fail_next["parts"] = [503] * 5
        result = self.worker(srv, importer=StubImporter(batches=2, batch_size=3)).run_once()
        self.assertEqual(result["status"], "abandoned")
        complete = srv.bodies("complete")[0]
        self.assertEqual((complete["status"], complete["reason"]), ("abandoned", "worker_error"))

    def test_complete_stops_retrying_when_the_lease_is_lost(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"complete": [503, 409]})
        result = self.worker(srv, StubRunner(checkpoint_at=None), complete_attempts=1).run_once()
        self.assertEqual(result["status"], "lease_lost")

    def test_source_sync_conflicts_are_not_a_lost_lease(self) -> None:
        class Client:
            def __init__(self, code: str) -> None:
                self.code = code

            def post_json(self, url: str, body: dict[str, Any], attempts: int = 3) -> dict[str, Any]:
                raise ServerError(409, self.code, "conflict", url)

        for code in ("source_dataset_version_changed", "source_removed"):
            worker = TrainerWorker(
                server_url="http://grad.invalid", worker_id="w-test", workdir=self.tmp.name,
                recipe_runner_factory=lambda _kind: StubRunner(), import_runner=StubImporter(),
                recipes=["sft"], client=Client(code),
            )
            state = worker_module._JobState(job_id="imp_1", attempt=1, kind="import")
            for suffix in ("complete", "source-records"):
                with self.assertRaises(ServerError) as raised:
                    worker._post(state, suffix, {})
                self.assertEqual(raised.exception.code, code)
            self.assertFalse(state.lease_lost)
        worker = TrainerWorker(
            server_url="http://grad.invalid", worker_id="w-test", workdir=self.tmp.name,
            recipe_runner_factory=lambda _kind: StubRunner(), import_runner=StubImporter(),
            recipes=["sft"], client=Client("lease_lost"),
        )
        state = worker_module._JobState(job_id="imp_1", attempt=1, kind="import")
        with self.assertRaises(worker_module.LeaseLost):
            worker._post(state, "complete", {})
        self.assertTrue(state.lease_lost)
        # A lookup that lost the lease stops the sync; a missing pinned version is its error.
        state = worker_module._JobState(job_id="imp_1", attempt=1, kind="import")
        with self.assertRaises(worker_module.LeaseLost):
            worker._post(state, "source-records", {})
        self.assertTrue(state.lease_lost)

        class Missing:
            def post_json(self, url: str, body: dict[str, Any], attempts: int = 3) -> dict[str, Any]:
                raise ServerError(404, "dataset_version_not_found", "not found", url)

        worker.client = Missing()  # type: ignore[assignment]
        state = worker_module._JobState(job_id="imp_1", attempt=1, kind="import")
        with self.assertRaises(ServerError):
            worker._post(state, "source-records", {})
        self.assertFalse(state.lease_lost)

    def test_a_result_the_server_never_takes_is_handed_back_after_the_bound(self) -> None:
        # Heartbeats go through but the artifact's upload ticket answers 5xx for good (a
        # server bug for one payload): the attempt used to hold its lease and GPU forever.
        srv = self.server(jobs=[train_job()], fail_next={"uploads": [503] * 100_000})
        worker = self.worker(srv, StubRunner(checkpoint_at=None))
        worker.give_up_s = 0.3
        out: dict = {}
        thread = threading.Thread(target=lambda: out.setdefault("result", worker.run_once()), daemon=True)
        with contextlib.redirect_stdout(io.StringIO()):
            thread.start()
            thread.join(10)
        self.assertFalse(thread.is_alive(), "the final upload was retried past its bound")
        complete = srv.bodies("complete")
        self.assertEqual(len(complete), 1)
        self.assertEqual((complete[0]["status"], complete[0]["reason"]), ("abandoned", "worker_error"))
        self.assertIn("did not take the artifact upload for 0 min", complete[0]["error"])
        self.assertEqual(complete[0]["tokens_processed"], 300)
        warnings = [e["message"] for e in srv.bodies("events") if e.get("type") == "warning"]
        self.assertTrue(any("was handed back: grad-server did not take" in w for w in warnings), warnings)
        self.assertEqual(out["result"]["status"], "abandoned")

    def test_spending_stop_interrupted_during_delivery_requeues_export(self) -> None:
        for reason in ("budget", "insufficient_balance"):
            for target in ("artifact upload", "/complete"):
                with self.subTest(reason=reason, target=target):
                    srv = self.server(jobs=[train_job()])
                    worker = self.worker(srv, StubRunner(steps=1, checkpoint_at=None, status="stopped_budget"))
                    retry = worker._until_answered

                    def interrupt(what, call):
                        if what == target:
                            worker._current.request_stop(reason)
                            worker.request_shutdown()
                            raise worker_module._HandBack()
                        return retry(what, call)

                    with mock.patch.object(worker, "_until_answered", side_effect=interrupt):
                        worker.run_once()
                    body, = srv.bodies("complete")
                    self.assertEqual((body["status"], body["reason"]), ("abandoned", "compute_reclaimed"))
                    self.assertNotIn("stop_reason", body)

    def test_a_sigterm_during_a_flaky_final_upload_is_a_preemption(self) -> None:
        # The retry loop ends at the shutdown; that hand-back is compute_reclaimed (not counted
        # toward max_attempts), not a crash (worker_error).
        srv = self.server(jobs=[train_job()], fail_next={"uploads": [503] * 100_000})
        worker = self.worker(srv, StubRunner(checkpoint_at=None))
        out: dict = {}
        thread = threading.Thread(target=lambda: out.setdefault("result", worker.run_once()), daemon=True)
        with contextlib.redirect_stdout(io.StringIO()):
            thread.start()
            for _ in range(500):
                if srv.calls("uploads"):
                    break
                threading.Event().wait(0.01)
            worker.request_shutdown()
            thread.join(10)
        self.assertFalse(thread.is_alive())
        complete = srv.bodies("complete")
        self.assertEqual(len(complete), 1)
        self.assertEqual((complete[0]["status"], complete[0]["reason"]), ("abandoned", "compute_reclaimed"))
        self.assertEqual(out["result"]["status"], "abandoned")

    def test_watchdog_waits_for_reclaim_owner_before_exiting(self) -> None:
        srv = self.server()
        worker = self.worker(srv)
        state = worker_module._JobState(job_id="run_1", attempt=1)
        worker._current = state
        sending = threading.Event()
        release = threading.Event()
        post = worker._post
        wait = state.hand_back_done.wait
        exits = []
        worker._exit = lambda code: exits.append((code, state.hand_back_done.is_set()))

        def delayed(*args, **kwargs):
            sending.set()
            release.wait(5)
            return post(*args, **kwargs)

        def reclaim(*args):
            worker._arm_deadline(state, 0)
            sending.wait(3)

        def drain(timeout):
            release.set()
            return wait(timeout=timeout)

        with mock.patch.object(worker, "_note", side_effect=reclaim), mock.patch.object(
            worker, "_post", side_effect=delayed
        ), mock.patch.object(state.hand_back_done, "wait", side_effect=drain) as waited:
            try:
                worker._abandon_stalled(state, 2000.0)
            finally:
                release.set()
                self.assertTrue(wait(3))
        self.assertEqual(exits, [(70, True)])
        waited.assert_called_once_with(timeout=worker_module._HAND_BACK_EXIT_WAIT_S)
        complete, = srv.bodies("complete")
        self.assertEqual(complete["reason"], "compute_reclaimed")

    def test_watchdog_exits_if_reclaim_owner_is_stuck(self) -> None:
        worker = self.worker(self.server())
        state = worker_module._JobState(job_id="run_1", attempt=1)
        state.mark_hand_back()
        state.hand_back_started = True
        exits = []
        worker._exit = exits.append
        with mock.patch.object(worker_module, "_HAND_BACK_EXIT_WAIT_S", 0), mock.patch.object(
            state.hand_back_done, "wait", wraps=state.hand_back_done.wait
        ) as waited:
            worker._abandon_stalled(state, 2000.0)
        waited.assert_called_once_with(timeout=0)
        self.assertEqual(exits, [70])

    def test_the_hung_step_watchdog_exits_even_with_a_step_report_hung_in_flight(self) -> None:
        # A hung training step and a hung tracker call together: the hand-back used to wait
        # for that report forever, so the exit (and the GPU's release) never came.
        srv = self.server()
        worker = self.worker(srv)
        state = worker_module._JobState(job_id="run_1", attempt=1)
        state.phase, state.max_tokens = "training", 500
        state.progress = Future()  # never resolves
        exits: list[int] = []
        worker._exit = exits.append
        with mock.patch.object(worker_module, "_HAND_BACK_SETTLE_S", 0.2, create=True), contextlib.redirect_stdout(io.StringIO()):
            thread = threading.Thread(target=worker._abandon_stalled, args=(state, 2000.0), daemon=True)
            thread.start()
            thread.join(5)
        self.assertEqual(exits, [70])
        complete = srv.bodies("complete")
        self.assertEqual((complete[0]["status"], complete[0]["reason"]), ("abandoned", "worker_error"))
        self.assertEqual(complete[0]["tokens_processed"], 500)
        # Nothing stops the exit, not even a hand-back that blows up.
        with mock.patch.object(worker, "_hand_back", side_effect=RuntimeError("boom")), contextlib.redirect_stdout(io.StringIO()):
            worker._abandon_stalled(worker_module._JobState(job_id="run_2", attempt=1), 2000.0)
        self.assertEqual(exits, [70, 70])

    def test_unexpected_error_abandons_instead_of_dropping_the_job(self) -> None:
        # The artifact upload ticket keeps failing: the job is handed back.
        srv = self.server(jobs=[train_job()], fail_next={"uploads": [400]})
        result = self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
        complete = srv.bodies("complete")[-1]
        self.assertEqual(complete["status"], "abandoned")
        self.assertEqual(complete["tokens_processed"], 300)  # the attempt is still billed
        self.assertEqual(result["status"], "abandoned")

    def test_heartbeat_retries_fast_after_a_failure(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"heartbeat": [503]})
        worker = self.worker(
            srv, StubRunner(steps=150, checkpoint_at=None, step_sleep=0.01), heartbeat_interval_s=0.2
        )
        with mock.patch("grad_trainer.worker.random.uniform", return_value=0.05):
            worker.run_once()
        self.assertGreaterEqual(len(srv.calls("heartbeat")), 3)

    def test_sigterm_abandons_running_job(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(
            srv,
            StubRunner(steps=500, checkpoint_at=None, step_sleep=0.01),
            poll_interval_s=0.01,
        )
        previous = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
        self.addCleanup(signal.signal, signal.SIGTERM, previous[0])
        self.addCleanup(signal.signal, signal.SIGINT, previous[1])
        timer = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM))
        timer.start()
        self.assertEqual(worker.serve_forever(), 0)
        timer.cancel()
        complete = srv.bodies("complete")[0]
        self.assertEqual(complete["status"], "abandoned")
        self.assertEqual(len(srv.calls("claim")), 1)

    def test_auth_failure_exits_with_clear_message(self) -> None:
        srv = self.server()
        srv.api_key = "other-key"
        worker = self.worker(srv)
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stderr):
            code = worker.serve_forever()
        self.assertEqual(code, 2)
        self.assertIn("rejected the worker token (HTTP 401", stderr.getvalue())
        self.assertIn("TRAINER_API_KEY", stderr.getvalue())
        with self.assertRaises(WorkerAuthError):
            worker.claim()

    def test_unreachable_server_is_reported(self) -> None:
        worker = TrainerWorker(
            server_url="http://127.0.0.1:9",
            client=ProtocolClient(
                "http://127.0.0.1:9", KEY, retry_base_s=0.001, retry_cap_s=0.001
            ),
            recipes=["sft"],
            poll_interval_s=0.01,
        )
        stderr = io.StringIO()
        threading.Timer(0.2, worker.request_shutdown).start()
        with contextlib.redirect_stdout(stderr):
            self.assertEqual(worker.serve_forever(), 0)
        self.assertIn(
            "grad-server unreachable at http://127.0.0.1:9", stderr.getvalue()
        )

    def test_redirects_are_refused(self) -> None:
        other = self.server()
        srv = self.server(redirect_claim_to=f"{other.base_url}/v1/trainer-jobs/claim")
        with self.assertRaises(ServerError) as ctx:
            self.worker(srv).claim()
        self.assertEqual(ctx.exception.code, "redirect")
        self.assertEqual(other.requests, [])

    def test_foreign_origin_urls_get_no_authorization(self) -> None:
        storage = self.server()
        blob = segment_bytes(DATASET)
        storage.blobs["/seg.parquet"] = blob
        srv = self.server(jobs=[train_job()], upload_origin=storage.base_url)
        plan = {"format": "grad.dataset/2", "version": 1, "record_count": 2, "bucket_bits": 0, "base": [],
                "deltas": [{"url": f"{storage.base_url}/seg.parquet", "bytes": len(blob), "rows": 2}]}  # fmt: skip
        srv.blobs["/v1/trainer-jobs/run_1/dataset"] = json.dumps(plan).encode()
        result = self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
        self.assertEqual(result["status"], "completed")
        foreign = [r for r in storage.requests if r.method in ("GET", "PUT")]
        self.assertEqual({r.method for r in foreign}, {"GET", "PUT"})
        self.assertTrue(all("authorization" not in r.headers for r in foreign))
        self.assertTrue(
            all(r.headers.get("authorization") == f"Bearer {KEY}" for r in srv.requests)
        )

    def test_storage_errors_never_quote_presigned_credentials(self) -> None:
        # r8 P2-20: a failed presigned download posted its full URL and the S3 error XML.
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Storage(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                body = b"<Error><AWSAccessKeyId>AKIAEXAMPLE</AWSAccessKeyId></Error>"
                self.send_response(403)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Storage)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/bucket/blob?X-Amz-Credential=ASIA1&X-Amz-Security-Token=TOKEN1&X-Amz-Signature=SIG1"
        client = ProtocolClient("http://grad-api.invalid:8787", KEY)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ServerError) as ctx:
            client.download(url, Path(tmp) / "x", attempts=1)
        message = str(ctx.exception)
        self.assertIn("HTTP 403", message)
        self.assertIn("/bucket/blob", message)
        for leaked in ("ASIA1", "TOKEN1", "SIG1", "X-Amz", "AKIAEXAMPLE", "<Error>"):
            self.assertNotIn(leaked, message)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(Exception) as ctx:
            client.download("http://127.0.0.1:9/x?X-Amz-Signature=SIG2", Path(tmp) / "x", attempts=1)
        self.assertNotIn("SIG2", str(ctx.exception))

    def test_a_storage_403_fails_the_job_not_the_worker_token(self) -> None:
        # An expired or refused presigned URL is storage's answer, not grad-server rejecting
        # the worker key: it used to raise WorkerAuthError and exit the worker (code 2).
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Storage(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                return

            def do_GET(self) -> None:
                body = b"<Error><Code>AccessDenied</Code><Message>Request has expired</Message></Error>"
                self.send_response(403)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Storage)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/bucket/ckpt?X-Amz-Signature=SIG"
        srv = self.server(jobs=[train_job(attempt=2, resume={"checkpoint_id": "c", "step": 2, "download_url": url})])
        result = self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
        self.assertEqual(result["status"], "failed")
        complete = srv.bodies("complete")[0]
        self.assertIn("HTTP 403", complete["error"])
        self.assertNotIn("SIG", complete["error"])

    def test_import_upload_job_posts_batches_and_summary(self) -> None:
        srv = self.server(
            jobs=[
                import_job(
                    {
                        "kind": "upload",
                        "upload_id": "upl_x",
                        "format": "jsonl",
                        "download_url": "/blobs/objects?key=raw",
                    }
                )
            ]
        )
        srv.blobs["/blobs/objects"] = b'{"a": 1}\n'
        # The part's registration response is lost after the server staged it: the
        # worker re-posts the same part (same seq), which the server dedupes.
        srv.fail_next["parts"] = [0]
        importer = StubImporter(batches=2, batch_size=3)
        result = self.worker(srv, importer=importer).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(importer.sources[0]["kind"], "file")
        self.assertEqual(importer.sources[0]["format"], "jsonl")
        self.assertEqual(importer.sources[0]["content"], b'{"a": 1}\n')
        self.assertIsNone(importer.sources[0]["connector"])
        # One small part: both batches, ids assigned deterministically.
        self.assertEqual([b["seq"] for b in srv.bodies("parts")], [0, 0])
        self.assertEqual([b["kind"] for b in srv.bodies("uploads")], ["records"])
        [part] = srv.parts()[:1]
        self.assertEqual([r["messages"][0]["content"] for r in part], ["0-0", "0-1", "0-2", "1-0", "1-1", "1-2"])
        self.assertTrue(all(r["id"].startswith("rec_") for r in part))
        self.assertEqual(srv.bodies("parts")[0]["count"], 6)
        complete = srv.bodies("complete")[0]
        self.assertEqual(
            complete["import_summary"],
            {
                "dropped_count": 1,
                "drop_reasons": ["line 4: invalid JSON (Expecting value)"],
            },
        )

    def test_a_large_jsonl_upload_takes_the_bulk_path(self) -> None:
        lines = [json.dumps({"id": f"r{i}", "messages": [{"role": "user", "content": f"q{i}"}]}) for i in range(300)]
        lines += ["{broken", json.dumps({"id": "r3", "metadata": {"score_update": True}, "scores": {"q": 1.0}})]
        srv = self.server(
            jobs=[import_job({"kind": "upload", "upload_id": "upl_b", "format": "jsonl", "download_url": "/blobs/objects?key=raw"})]
        )
        srv.blobs["/blobs/objects"] = ("\n".join(lines) + "\n").encode()
        env = {"GRAD_IMPORT_BULK_MIN_BYTES": "1024", "GRAD_IMPORT_BULK_CHUNK_BYTES": "4096", "GRAD_IMPORT_PROCESSES": "2"}
        with mock.patch.dict(os.environ, env), mock.patch.object(worker_module.bulk_import, "run", wraps=worker_module.bulk_import.run) as bulk:
            result = self.worker(srv, importer=worker_module.connector_import_runner).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(bulk.call_count, 1)
        bodies = srv.bodies("parts")
        self.assertGreater(len({b["seq"] for b in bodies}), 3, "one part per chunk")
        self.assertEqual(sorted({b["seq"] for b in bodies}), list(range(len({b["seq"] for b in bodies}))))
        records = [r for part in srv.parts() for r in part]
        self.assertEqual([r["id"] for r in records if "messages" in r], [f"r{i}" for i in range(300)])
        self.assertEqual(sum(b["score_updates"] for b in bodies), 1)
        complete = srv.bodies("complete")[0]
        self.assertEqual(complete["import_summary"]["dropped_count"], 1)
        self.assertIn("invalid JSON", complete["import_summary"]["drop_reasons"][0])

    def test_a_sync_whose_dataset_changed_is_handed_back_as_busy(self) -> None:
        # Out of attempts, grad-server then fails it without counting it against the source.
        class Changed:
            def run(self, source, connector, **_):  # type: ignore[no-untyped-def]
                raise ServerError(409, "source_dataset_version_changed", "moved", "/x")

        srv = self.server(jobs=[import_job({"kind": "provider", "provider": "langfuse"})])
        with contextlib.redirect_stdout(io.StringIO()):
            self.worker(srv, importer=Changed()).run_once()
        complete = srv.bodies("complete")[0]
        self.assertEqual(
            (complete["status"], complete["reason"], complete["error_code"]),
            ("abandoned", "worker_error", "source_dataset_busy"),
        )

    def test_an_unreadable_manifest_fails_with_its_own_code(self) -> None:
        # grad-server doesn't count it against the source (no back-off, no pause); any other
        # failure of a manifest sync (its time limit, say) still counts.
        from grad_trainer.errors import InvalidManifestError, SourceUnreachableError

        def failing(error: Exception) -> Any:
            class Importer:
                def run(self, source, connector, **_):  # type: ignore[no-untyped-def]
                    raise error

            return Importer()

        manifest = {"kind": "provider", "provider": "langfuse", "manifest": {"key": "m", "files": []}}
        invalid = InvalidManifestError("Langfuse manifest is missing its files list")
        cases = (
            (manifest, invalid, "invalid_source_manifest"),
            ({**manifest, "manifest": None}, invalid, None),
            (manifest, SourceUnreachableError("The sync reached its time limit"), None),
        )
        for source, error, code in cases:
            srv = self.server(jobs=[import_job(source)])
            with contextlib.redirect_stdout(io.StringIO()):
                self.worker(srv, importer=failing(error)).run_once()
            complete = srv.bodies("complete")[0]
            self.assertEqual(complete["status"], "failed")
            self.assertEqual(complete.get("error_code"), code)

    def test_finished_import_flushes_after_a_late_stop_only_with_its_lease(self) -> None:
        job = import_job({"kind": "hf", "repo": "org/fixture"})
        for reason in ("cancelled", "shutdown", "lease_lost", "handed_back"):
            with self.subTest(reason=reason):
                srv = self.server(jobs=[])
                importer = StubImporter(batches=1, batch_size=2)
                worker = self.worker(srv, importer=importer)
                state = worker_module._JobState(job_id="imp_1", attempt=1, kind="import")
                directory = Path(self.tmp.name) / reason
                directory.mkdir()
                run = importer.run

                def finish(*args, **kwargs):
                    summary = run(*args, **kwargs)
                    state.lease_lost = reason == "lease_lost"
                    state.handed_back = reason == "handed_back"
                    state.request_stop(reason)
                    return summary

                state_lost = reason in ("lease_lost", "handed_back")
                with mock.patch.object(importer, "run", side_effect=finish):
                    if state_lost:
                        with self.assertRaises(worker_module.LeaseLost):
                            worker._run_import(job, state, directory)
                    else:
                        worker._run_import(job, state, directory)
                if state_lost:
                    self.assertEqual(srv.bodies("uploads"), [])
                    self.assertEqual(srv.bodies("complete"), [])
                else:
                    self.assertEqual([p["count"] for p in srv.bodies("parts")], [2])
                    self.assertEqual([p["status"] for p in srv.bodies("complete")], ["completed"])

    def test_import_reclaim_has_one_owner_and_preserves_the_reason(self) -> None:
        from grad_trainer import import_runner

        job = import_job({"kind": "hf", "repo": "org/fixture"})
        for handed_back in (False, True):
            srv = self.server(jobs=[])
            worker = self.worker(srv, importer=import_runner)
            state = worker_module._JobState(job_id="imp_1", attempt=1, kind="import")
            directory = Path(self.tmp.name) / str(handed_back)
            directory.mkdir()

            def rows():
                state.handed_back = handed_back
                state.request_stop("reclaimed")
                yield "row 0", None, "skipped"

            with mock.patch.object(import_runner, "hf_rows", return_value=rows()):
                if handed_back:
                    with self.assertRaises(worker_module.LeaseLost):
                        worker._run_import(job, state, directory)
                    self.assertEqual(srv.bodies("complete"), [])
                    worker._hand_back(state)
                else:
                    worker._run_import(job, state, directory)
            self.assertEqual(len(srv.bodies("complete")), 1)
            self.assertEqual(srv.bodies("complete")[0]["reason"], "compute_reclaimed")

    def test_lost_lease_stops_an_import_even_if_every_row_is_skipped(self) -> None:
        from grad_trainer import import_runner

        job = import_job({"kind": "hf", "repo": "org/fixture"})
        srv = self.server(jobs=[])
        worker = self.worker(srv, importer=import_runner)
        state = worker_module._JobState(job_id="imp_1", attempt=1, kind="import")
        extra_rows = []

        def skipped():
            yield "row 0", None, "binary metadata.model"
            state.lease_lost = True
            state.stop.set()
            yield "row 1", None, "binary metadata.model"
            extra_rows.append("row 2")
            yield "row 2", None, "binary metadata.model"

        with mock.patch.object(import_runner, "hf_rows", return_value=skipped()):
            with self.assertRaises(worker_module.LeaseLost):
                worker._run_import(job, state, Path(self.tmp.name))

        self.assertEqual(extra_rows, [])
        self.assertEqual(srv.bodies("complete"), [])
        self.assertEqual(srv.bodies("parts"), [])

    def test_invalid_benchmark_record_cannot_publish_a_partial_dataset(self) -> None:
        from grad_trainer import import_runner

        source = {"kind": "hf", "repo": "org/fixture", "benchmark": "mmlu"}
        srv = self.server(jobs=[import_job(source)])
        worker = self.worker(srv, importer=import_runner)
        rows = [("row 0", {"prompt": "keep"}, None), ("row 1", {"prompt": "bad", "metadata": [1]}, None)]
        with mock.patch.object(import_runner, "hf_rows", return_value=rows):
            worker.run_once()
        complete, = srv.bodies("complete")
        self.assertEqual(complete["status"], "failed")
        self.assertIn("benchmark row failed dataset validation", complete["error"])
        self.assertEqual(srv.bodies("parts"), [])

    def test_import_hf_source_passes_through_and_chunks(self) -> None:
        hf = {
            "kind": "hf",
            "repo": "openai/gsm8k",
            "split": "train",
            "config": "main",
            "columns": {"prompt": "question"},
            "limit": 5,
        }
        srv = self.server(jobs=[import_job(hf)])
        importer = StubImporter(batches=1, batch_size=10_001)
        with mock.patch("grad_trainer.parts.PART_RECORDS", 10_000):
            self.worker(srv, importer=importer).run_once()
        self.assertEqual(importer.sources[0]["repo"], "openai/gsm8k")
        self.assertEqual([len(p) for p in srv.parts()], [10_000, 1])
        self.assertEqual([b["seq"] for b in srv.bodies("parts")], [0, 1])

    def test_gradiated_source_sync_pages_through_the_server_and_reports_the_watermark(self) -> None:
        from grad_trainer import import_runner

        trace = {"type": "trace", "trace_id": "t1", "messages": [{"role": "user", "content": "q"}], "metadata": {"model": "m"}}
        score = {"type": "score", "trace_id": "t1", "name": "thumbs", "value": 1, "updated_at": "2026-11-27T10:00:00Z"}
        srv = self.server(jobs=[import_job({"kind": "provider", "provider": "gradiated", "watermark": {"traces": "c0", "scores": "c0"}})])
        page = {"records": [trace, score], "cursor": "c1", "has_more": False}
        srv.source_pages = [page, page]  # one pass for traces, one for scores
        result = self.worker(srv, importer=import_runner).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual([b["cursor"] for b in srv.bodies("source-page")], ["c0", "c0"])
        self.assertTrue(all(b["attempt"] == 1 and b["worker_id"].startswith("w-test-") for b in srv.bodies("source-page")))
        records = [r for p in srv.parts() for r in p]
        self.assertEqual([r["id"] for r in records], ["t1", "t1"])
        self.assertEqual(srv.bodies("complete")[0]["import_summary"]["watermark"], {"traces": "c1", "scores": "c1"})
        self.assertEqual(srv.bodies("complete")[0]["import_summary"]["traces"], 1)

    def test_failed_sync_never_echoes_the_secret(self) -> None:
        class Leaky:
            def run(self, source, connector, *, emit_batch, workdir, source_page=None):  # type: ignore[no-untyped-def]
                raise RuntimeError(f"auth failed for {source['secret']} (public {source['secret'].split(':')[0]})")

        srv = self.server(jobs=[import_job({"kind": "provider", "provider": "langfuse", "secret": "pk-lf-abcd:sk-lf-wxyz"})])
        result = self.worker(srv, importer=Leaky()).run_once()
        self.assertEqual(result["status"], "failed")
        error = srv.bodies("complete")[0]["error"]
        self.assertNotIn("sk-lf-wxyz", error)
        self.assertNotIn("pk-lf-abcd", error)
        self.assertIn("auth failed for ***", error)

    def test_training_merges_score_updates_into_their_records(self) -> None:
        srv = self.server(jobs=[train_job(dataset_url="/blobs/data")])
        srv.serve_dataset(
            [
                [{"id": "t1", "messages": [{"role": "user", "content": "q"}], "scores": {"thumbs": 0.0}}],
                [{"id": "t1", "scores": {"thumbs": 1.0}, "metadata": {"score_update": True}}],
            ],
            url="/blobs/data",
        )
        runner = StubRunner(checkpoint_at=None)
        self.worker(srv, runner).run_once()
        self.assertEqual(runner.calls[0]["records"], [{"id": "t1", "messages": [{"role": "user", "content": "q"}], "scores": {"thumbs": 1.0}}])

    def test_a_download_cut_short_is_retried(self) -> None:
        # http.client reads a body shorter than its Content-Length as a clean end of stream.
        srv = self.server(jobs=[train_job()])
        srv.truncate["/blobs/seg-0"] = 2
        runner = StubRunner(checkpoint_at=None)
        result = self.worker(srv, runner).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(runner.calls[0]["records"]), 2)
        self.assertEqual(len(srv.calls("seg-0")), 3)

    def test_a_download_that_keeps_failing_hands_the_attempt_back(self) -> None:
        # A storage outage during setup is not the run's fault: requeue, don't fail.
        srv = self.server(jobs=[train_job()])
        srv.truncate["/blobs/seg-0"] = 99
        runner = StubRunner(checkpoint_at=None)
        result = self.worker(srv, runner).run_once()
        self.assertEqual(result["status"], "abandoned")
        complete = srv.bodies("complete")[0]
        self.assertEqual((complete["status"], complete["reason"]), ("abandoned", "worker_error"))
        self.assertIn("download ended after", complete["error"])
        warning = [e for e in srv.bodies("events") if e.get("type") == "warning"]
        self.assertIn("will be retried", warning[0]["message"])
        self.assertEqual(runner.calls, [])

    def test_a_corrupt_segment_hands_the_attempt_back(self) -> None:
        srv = self.server(jobs=[train_job()])
        srv.blobs["/blobs/seg-0"] = srv.blobs["/blobs/seg-0"][:-12]  # no footer: the object ended early
        result = self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
        self.assertEqual(result["status"], "abandoned")
        self.assertIn("truncated or corrupt", srv.bodies("complete")[0]["error"])

    def test_a_full_disk_hands_the_attempt_back(self) -> None:
        # The worker's disk, not the run: another worker may have room.
        import errno

        srv = self.server(jobs=[train_job()])
        full = OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(worker_module.MergedDataset, "from_plan", side_effect=full):
            result = self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
        self.assertEqual(result["status"], "abandoned")
        self.assertIn("No space left", srv.bodies("complete")[0]["error"])

    def test_a_transient_model_download_failure_hands_the_attempt_back(self) -> None:
        from grad_trainer.errors import ModelUnavailableError

        class HubDown(StubRunner):
            def run(self, *args: Any, **kwargs: Any) -> Any:
                raise ModelUnavailableError("Hub timed out", transient=True)

        srv = self.server(jobs=[train_job(), train_job()])
        self.assertEqual(self.worker(srv, HubDown()).run_once()["status"], "abandoned")

        class Gone(StubRunner):
            def run(self, *args: Any, **kwargs: Any) -> Any:
                raise ModelUnavailableError("no such repo")

        self.assertEqual(self.worker(srv, Gone()).run_once()["status"], "failed")

    def test_a_bundle_over_the_upload_cap_fails_the_run_and_warns_on_checkpoints(self) -> None:
        # grad-server refuses tickets over 5 GiB: no attempt could upload it, so don't retry.
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(steps=4, checkpoint_at=(1, 2))
        with mock.patch.object(worker_module, "MAX_UPLOAD_BYTES", 64):
            result = self.worker(srv, runner).run_once()
        self.assertEqual(result["status"], "failed")
        self.assertIn("an upload may be", srv.bodies("complete")[0]["error"])
        self.assertEqual(srv.bodies("uploads"), [])
        warnings = [e["message"] for e in srv.bodies("events") if e.get("type") == "warning"]
        # Two failed checkpoints in a row: one warning.
        self.assertEqual(len(warnings), 1)
        self.assertIn("checkpoint at step 1 was not saved", warnings[0])

    def test_notes_from_two_threads_never_share_a_seq(self) -> None:
        # The server keeps one note per seq: a shared seq silently drops a warning.
        srv = self.server()
        worker = self.worker(srv)
        state = worker_module._JobState(job_id="run_1", attempt=1)
        threads = [threading.Thread(target=lambda: [worker._note(state, "log", "m") for _ in range(25)]) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        seqs = [e["seq"] for e in srv.bodies("events")]
        self.assertEqual(sorted(seqs), list(range(100)))

    def test_a_sigterm_landing_while_a_note_holds_the_lock_does_not_deadlock(self) -> None:
        # The SIGTERM handler runs on the training thread, between two bytecodes of whatever it
        # was doing: inside _note's critical section, a plain Lock deadlocked the worker.
        srv = self.server()
        worker = self.worker(srv)
        state = worker_module._JobState(job_id="run_1", attempt=1)
        state.phase = "training"
        worker._current = state

        def note_interrupted_by_sigterm() -> None:
            with worker._lock:  # where _note is when the signal lands
                worker.request_shutdown(grace_s=60)

        thread = threading.Thread(target=note_interrupted_by_sigterm, daemon=True)
        thread.start()
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive(), "request_shutdown deadlocked on the worker lock")
        self.assertEqual(state.stop_reason, "reclaimed")

    def test_a_hung_training_step_hands_the_run_back_and_restarts_the_worker(self) -> None:
        # The heartbeat thread would keep a hung run's lease (and its GPU) forever.
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv, StubRunner(steps=3, checkpoint_at=None, step_sleep=1.5), stall_min_s=0.4)
        exits: list[int] = []
        worker._exit = exits.append
        worker.run_once()
        self.assertEqual(exits, [70])
        complete = srv.bodies("complete")[0]
        self.assertEqual((complete["status"], complete["reason"]), ("abandoned", "worker_error"))
        warning = [e["message"] for e in srv.bodies("events") if e.get("type") == "warning"]
        self.assertIn("No training step finished", warning[0])
        # A steady run is never flagged: steps well inside the limit.
        srv2 = self.server(jobs=[train_job()])
        steady = self.worker(srv2, StubRunner(steps=6, checkpoint_at=None, step_sleep=0.1), stall_min_s=0.4)
        steady._exit = exits.append
        self.assertEqual(steady.run_once()["status"], "completed")
        self.assertEqual(exits, [70])

    def test_kinds_from_the_environment(self) -> None:
        srv = self.server()
        worker = worker_from_env(
            {"GRAD_SERVER_URL": srv.base_url, "TRAINER_API_KEY": KEY, "GRAD_WORKER_KINDS": " import, "}
        )
        self.assertEqual(worker.kinds, ["import", "dataset"])
        self.assertIsNone(worker.claim())
        self.assertEqual(json.loads(srv.calls("claim")[0].body)["kinds"], ["import", "dataset"])
        self.assertEqual(worker_from_env({"GRAD_SERVER_URL": srv.base_url}).kinds, ["train", "import", "trainer", "dataset"])
        with self.assertRaisesRegex(ValueError, "subset of train, import.*grad-server worker --kinds eval"):
            worker_from_env({"GRAD_WORKER_KINDS": "train,eval"})

    def test_two_processes_with_one_configured_id_hold_distinct_leases(self) -> None:
        # r8 B7: twins (or a restart) sharing GRAD_WORKER_ID must not share a lease.
        a = worker_from_env({"GRAD_SERVER_URL": "http://x", "GRAD_WORKER_ID": "pod-0"})
        b = worker_from_env({"GRAD_SERVER_URL": "http://x", "GRAD_WORKER_ID": "pod-0"})
        self.assertNotEqual(a.worker_id, b.worker_id)
        self.assertTrue(a.worker_id.startswith("pod-0-") and b.worker_id.startswith("pod-0-"))
        self.assertLessEqual(len(worker_from_env({"GRAD_SERVER_URL": "http://x", "GRAD_WORKER_ID": "p" * 160}).worker_id), 160)

    def test_idle_claim_returns_none(self) -> None:
        srv = self.server()
        self.assertIsNone(self.worker(srv).run_once())
        self.assertRegex(json.loads(srv.calls("claim")[0].body)["worker_id"], r"^w-test-[0-9a-f]{6}$")

    def test_slow_first_step_emits_progress_events_while_compiling_or_warming_up(self) -> None:
        from unittest import mock

        # Cold TRITON_CACHE_DIR on a GPU worker with Triton installed: a slow first step emits
        # compiling-kernel log events before step 1 completes, even when heartbeat_interval_s is long.
        cold_dir = Path(self.tmp.name) / "triton-empty"
        cold_dir.mkdir()
        srv = self.server(jobs=[train_job()])
        with (
            mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": str(cold_dir)}),
            mock.patch.object(worker_module, "_triton_installed", return_value=True),
        ):
            worker = self.worker(
                srv,
                StubRunner(steps=1, checkpoint_at=None, step_sleep=0.3),
                gpu={"name": "NVIDIA H200", "memory_gb": 140.0},
                heartbeat_interval_s=60.0,
                setup_notice_s=0.05,
                setup_progress_interval_s=0.1,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                result = worker.run_once()
        self.assertEqual(result["status"], "completed")
        logs = [e["message"] for e in srv.bodies("events") if e.get("type") == "log"]
        compile_logs = [m for m in logs if "Compiling GPU kernels for the first step" in m]
        self.assertTrue(compile_logs, logs)
        self.assertTrue(any(m.startswith("Ready to train in ") for m in logs), logs)

        # Warm TRITON_CACHE_DIR (or CPU worker): slow first step uses the neutral message.
        warm_dir = Path(self.tmp.name) / "triton-warm"
        warm_dir.mkdir()
        (warm_dir / "cached.cubin").write_bytes(b"ok")
        srv2 = self.server(jobs=[train_job()])
        with (
            mock.patch.dict(os.environ, {"TRITON_CACHE_DIR": str(warm_dir)}),
            mock.patch.object(worker_module, "_triton_installed", return_value=True),
        ):
            worker2 = self.worker(
                srv2,
                StubRunner(steps=1, checkpoint_at=None, step_sleep=0.25),
                gpu={"name": "NVIDIA H200", "memory_gb": 140.0},
                heartbeat_interval_s=60.0,
                setup_notice_s=0.05,
                setup_progress_interval_s=0.2,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                result2 = worker2.run_once()
        self.assertEqual(result2["status"], "completed")
        logs2 = [e["message"] for e in srv2.bodies("events") if e.get("type") == "log"]
        prep_logs = [m for m in logs2 if "Preparing the first training step" in m]
        self.assertTrue(prep_logs, logs2)
        self.assertFalse(any("Compiling GPU kernels" in m for m in logs2), logs2)
        self.assertTrue(any(m.startswith("Ready to train in ") for m in logs2), logs2)

        # Unresolvable home directory never crashes cache detection.
        with mock.patch.object(Path, "home", side_effect=RuntimeError("no home")):
            self.assertFalse(worker_module._triton_cache_is_cold({}))

    def test_blocked_setup_events_do_not_delay_heartbeats(self) -> None:
        srv = self.server(jobs=[train_job()])
        notice_entered = threading.Event()
        release_notice = threading.Event()
        worker = self.worker(
            srv,
            StubRunner(steps=1, checkpoint_at=None, step_sleep=0.45),
            heartbeat_interval_s=0.06,
            setup_notice_s=0.05,
            setup_progress_interval_s=0.1,
        )
        orig_post = worker.client.post_json

        def slow_log_event(path: str, payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            if path.endswith("/events") and payload.get("type") == "log" and "Ready to train" not in str(payload.get("message", "")):
                notice_entered.set()
                release_notice.wait(timeout=5.0)
            return orig_post(path, payload, **kwargs)

        worker.client.post_json = slow_log_event  # type: ignore[method-assign]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                thread = threading.Thread(target=worker.run_once)
                thread.start()
                self.assertTrue(notice_entered.wait(timeout=3.0), "expected setup progress event to fire")
                # While the setup log /events POST is blocked, heartbeats must keep renewing the lease.
                deadline = time.monotonic() + 2.0
                while len(srv.calls("heartbeat")) < 3 and time.monotonic() < deadline:
                    time.sleep(0.02)
                heartbeats_while_blocked = len(srv.calls("heartbeat"))
                release_notice.set()
                thread.join(timeout=10.0)
        finally:
            release_notice.set()
        self.assertGreaterEqual(heartbeats_while_blocked, 3)


if __name__ == "__main__":
    unittest.main()


class WorkerTokenTests(unittest.TestCase):
    """GRAD_WORKER_TOKEN / GRAD_WORKER_TOKEN_FILE (rotation) and keeping tokens out of logs."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "token"

    def server(self, key: str) -> FakeProtocolServer:
        srv = FakeProtocolServer(api_key=key)
        srv.__enter__()
        self.addCleanup(srv.__exit__)
        return srv

    def test_token_precedence(self) -> None:
        self.path.write_text("from-file\n")
        file_env = {"GRAD_WORKER_TOKEN_FILE": str(self.path), "TRAINER_API_KEY": "static"}
        self.assertEqual(worker_token_from_env({"GRAD_WORKER_TOKEN": " tok ", **file_env}), "tok")
        source = worker_token_from_env(file_env)
        self.assertIsInstance(source, FileToken)
        self.assertEqual(source(), "from-file")  # type: ignore[operator]
        self.assertEqual(worker_token_from_env({"TRAINER_API_KEY": "static"}), "static")
        self.assertEqual(worker_token_from_env({"GRADIATED_API_KEY": "g"}), "g")
        self.assertIsNone(worker_token_from_env({}))

    def test_token_file_is_reread_on_every_request(self) -> None:
        self.path.write_text("tok-1")
        srv = self.server("tok-1")
        worker = worker_from_env({"GRAD_SERVER_URL": srv.base_url, "GRAD_WORKER_TOKEN_FILE": str(self.path)})
        self.assertIsNone(worker.claim())
        self.path.write_text("tok-2\n")
        srv.api_key = "tok-2"
        self.assertIsNone(worker.claim())
        self.assertEqual(
            [c.headers["authorization"] for c in srv.calls("claim")],
            ["Bearer tok-1", "Bearer tok-2"],
        )

    def test_a_401_rereads_a_rotated_token_once(self) -> None:
        srv = self.server("new")
        reads = iter(["old", "new", "new"])
        client = ProtocolClient(srv.base_url, lambda: next(reads))
        self.assertEqual(client.post_json("/v1/trainer-jobs/claim", {"worker_id": "w"}), {"protocol": mock.ANY, "job": None})
        self.assertEqual(
            [c.headers["authorization"] for c in srv.calls("claim")],
            ["Bearer old", "Bearer new"],
        )
        # An unchanged token is not retried: the 401 stands.
        stale = ProtocolClient(srv.base_url, lambda: "old")
        with self.assertRaises(WorkerAuthError):
            stale.post_json("/v1/trainer-jobs/claim", {"worker_id": "w"})
        self.assertEqual(len(srv.calls("claim")), 3)

    def test_rejected_and_missing_tokens_never_reach_the_log(self) -> None:
        self.path.write_text("gradwt_secret_token_value")
        srv = self.server("something-else")
        worker = worker_from_env({"GRAD_SERVER_URL": srv.base_url, "GRAD_WORKER_TOKEN_FILE": str(self.path)})
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stderr):
            self.assertEqual(worker.serve_forever(), 2)
        self.assertIn("GRAD_WORKER_TOKEN_FILE", stderr.getvalue())
        self.assertNotIn("gradwt_secret_token_value", stderr.getvalue())
        self.assertNotIn("gradwt_secret", repr(worker.client._token))

        missing = FileToken(Path(self.tmp.name) / "absent")
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stderr):
            self.assertIsNone(missing())
            self.assertIsNone(missing())
        self.assertEqual(stderr.getvalue().count("cannot read GRAD_WORKER_TOKEN_FILE"), 1)
        (Path(self.tmp.name) / "absent").write_text("  ")
        self.assertIsNone(missing())

    def test_max_jobs_exits_cleanly_after_reaching_limit(self) -> None:
        worker = worker_from_env({"GRAD_SERVER_URL": "http://127.0.0.1:1", "GRAD_MAX_JOBS": "1", "GRAD_POLL_INTERVAL_S": "0.01"})
        self.assertEqual(worker.max_jobs, 1)
        results = iter([None, {"status": "completed"}, {"status": "completed"}])
        calls = 0

        def fake_run_once() -> dict[str, str] | None:
            nonlocal calls
            calls += 1
            return next(results)

        worker.run_once = fake_run_once  # type: ignore[method-assign]
        self.assertEqual(worker.serve_forever(), 0)
        self.assertEqual(calls, 2)

        unlimited = worker_from_env({"GRAD_SERVER_URL": "http://127.0.0.1:1", "GRAD_MAX_JOBS": "0"})
        self.assertIsNone(unlimited.max_jobs)
        with self.assertRaises(ValueError):
            worker_from_env({"GRAD_SERVER_URL": "http://127.0.0.1:1", "GRAD_MAX_JOBS": "-1"})
