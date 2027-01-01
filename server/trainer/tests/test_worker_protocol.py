"""Worker protocol v1 tests against an in-process fake grad-server."""

from __future__ import annotations

import contextlib
import errno
import fcntl
from datetime import timedelta
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from unittest import mock
from pathlib import Path
from typing import Any, Callable

from fixtures.fake_protocol_server import FakeProtocolServer, checkpoint_reason, segment_bytes
from fixtures.stub_runners import STUB_MANIFEST, StubImporter, StubRunner, write_lora

from grad_trainer import worker as worker_module
from grad_trainer.bundles import bundle_directory, extract_bundle
from grad_trainer.devices import Device
from grad_trainer.telemetry import WorkerTelemetry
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


class _CheckpointLabels(WorkerTelemetry):
    """Worker telemetry that keeps the reason of each checkpoint the worker saved."""

    def __init__(self) -> None:
        super().__init__(gpus=lambda: [])
        self.reasons: list[str] = []
        self.failed: list[str] = []  # the reasons of checkpoints it failed to save
        self.conflicts: list[str] = []

    def observe_checkpoint(self, seconds: float | None, *, reason: str = "periodic", ok: bool | None = True) -> None:
        (self.conflicts if ok is None else self.reasons if ok else self.failed).append(reason)
        super().observe_checkpoint(seconds, reason=reason, ok=ok)


class _ReportFails(_CheckpointLabels):
    """Worker telemetry that raises ``error`` after counting each saved checkpoint."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def observe_checkpoint(self, seconds: float | None, *, reason: str = "periodic", ok: bool | None = True) -> None:
        super().observe_checkpoint(seconds, reason=reason, ok=ok)
        if ok:
            raise self.error


class _SavesBeforeItsStep(StubRunner):
    """Hands step 3's checkpoint over before that step's on_step, as a Hugging Face callback
    can, on a writer thread. on_step(3) waits for ``noticed`` (the reclaim notice is out)
    and for ``held()`` (the checkpoint's held upload or registration reached the server),
    then opens ``gate``, which holds it."""

    def __init__(
        self, *, noticed: threading.Event, held: Callable[[], bool], gate: threading.Event, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.noticed, self.held, self.gate = noticed, held, gate

    def run(self, config, records, *, callbacks, workdir, **kwargs):  # type: ignore[no-untyped-def]
        def on_step(metric: dict[str, Any]) -> bool | str:
            if metric["step"] != 3:
                return callbacks.on_step(metric)
            ckpt = Path(workdir) / "ckpt-3"
            write_lora(ckpt)
            metadata = {"artifact_format": "peft_lora", "manifest": STUB_MANIFEST, "reason": "periodic"}
            with ThreadPoolExecutor(1) as writer:
                saved = writer.submit(callbacks.on_checkpoint, 3, None, ckpt, metadata)
                try:
                    assert self.noticed.wait(10), "the reclaim notice never went out"
                    for _ in range(1000):
                        if self.held():
                            break
                        time.sleep(0.01)
                    assert self.held(), "the held request never reached the server"
                    stop = callbacks.on_step(metric)
                finally:
                    self.gate.set()
                saved.result()  # its hand-back surfaces here, as the loop's writer's does
            return True if stop else stop  # step 3 is saved: a "checkpoint" stop needs no more

        return super().run(
            config, records, callbacks=replace(callbacks, on_step=on_step), workdir=workdir, **kwargs
        )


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

    def test_busy_machine_leaves_assignment_unclaimed(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv, StubRunner())
        path = str(Path(self.tmp.name) / "performance.lock")
        with mock.patch.dict(os.environ, GRAD_COMPUTE_LOCK=path):
            with open(path, "ab") as held:
                fcntl.flock(held, fcntl.LOCK_SH)
                with mock.patch.object(worker, "claim", side_effect=AssertionError):
                    self.assertIsNone(worker._poll())
            self.assertEqual(worker._poll()["status"], "completed")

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
                "capabilities": ["source_merge_sync", "export_include_raw", "dataset_provider_snapshots", "encoder_trainer_v1"],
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
        runner = StubRunner(checkpoint_at=12)
        self.worker(srv, runner).run_once()
        call = runner.calls[0]
        self.assertEqual(call["resume"].step, 10)
        self.assertEqual(call["resume_files"], ["manifest.json", "optimizer.pt"])
        self.assertEqual(srv.bodies("progress")[0]["metric"]["step"], 11)
        self.assertEqual(srv.bodies("checkpoints")[0]["tokens_processed"], 200)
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

    def test_progress_recovers_mid_run_outage_and_lost_final_response(self) -> None:
        # The worker makes two transport attempts per step. Lose 17 reports
        # and both responses for the last step, as on a flapping tunnel.
        accepted = []

        def record(_: int) -> dict[str, Any]:
            accepted.append(srv.bodies("progress")[-1]["metric"])
            return {}

        srv = self.server(
            jobs=[train_job()],
            fail_next={"progress": [None] * 2 + [503, 429] * 17 + [None] * 38 + [0, 0]},
            progress_reply=record,
        )
        with mock.patch.object(worker_module.Loggers, "log") as log:
            result = self.worker(srv, StubRunner(steps=41, checkpoint_at=None)).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(log.call_count, 41)
        self.assertEqual([m["step"] for m in accepted], list(range(1, 42)))
        self.assertEqual(accepted, [call.args[0] for call in log.call_args_list])

    def test_reconnected_progress_checks_current_usage_before_replaying_history(self) -> None:
        def balance(_):
            body = srv.bodies("progress")[-1]
            used = body.get("tokens_processed", body["metric"]["tokens"])
            return {"should_stop": used >= 400, "stop_reason": "insufficient_balance"}

        srv = self.server(jobs=[train_job()], fail_next={"progress": [503] * 6}, progress_reply=balance)
        worker = self.worker(srv, StubRunner(steps=10, checkpoint_at=None))
        worker.background_report_max_step_s = 0
        worker.run_once()
        recovered = srv.bodies("progress")[6]
        self.assertEqual(recovered["metric"]["tokens"], 100)
        self.assertEqual(recovered["tokens_processed"], 400)
        self.assertEqual([p["metric"]["step"] for p in srv.bodies("progress")[6:]], [1, 2, 3, 4])
        complete, = srv.bodies("complete")
        self.assertEqual(complete["tokens_processed"], 400)
        self.assertEqual(complete["stop_reason"], "insufficient_balance")

    def test_progress_rejection_does_not_block_later_steps(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"progress": [503, 503, 400]})
        result = self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
        self.assertEqual(result["status"], "completed")
        self.assertEqual([p["metric"]["step"] for p in srv.bodies("progress")], [1, 1, 1, 2, 3])

    def test_progress_buffer_is_bounded_and_scoped_to_the_attempt(self) -> None:
        srv = self.server(jobs=[train_job(), train_job(job_id="run_2")])
        worker = self.worker(srv, StubRunner(steps=70, checkpoint_at=None))
        post = worker._post
        reported = []

        def unreachable(state, action, payload, **kwargs):
            if action != "progress":
                return post(state, action, payload, **kwargs)
            if state.job_id == "run_1":
                raise worker_module.ServerUnreachable("offline")
            reported.append(payload["metric"]["step"])
            return {}

        with mock.patch.object(worker, "_post", side_effect=unreachable), contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertEqual(worker.run_once()["status"], "completed")
            self.assertEqual(worker.run_once()["status"], "completed")
        self.assertIn("64 undelivered progress reports", log.getvalue())
        self.assertEqual(reported, list(range(1, 71)))

    def test_progress_recovers_at_exact_buffer_capacity(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv, StubRunner(steps=65, checkpoint_at=None))
        post = worker._post
        accepted = []

        def outage(state, action, payload, **kwargs):
            if action != "progress":
                return post(state, action, payload, **kwargs)
            if state.step <= 64:
                raise worker_module.ServerUnreachable("offline")
            accepted.append(payload["metric"]["step"])
            return {}

        worker.background_report_max_step_s = 0
        with mock.patch.object(worker, "_post", side_effect=outage):
            self.assertEqual(worker.run_once()["status"], "completed")
        self.assertEqual(accepted, list(range(1, 66)))

    def test_stop_during_oom_wins_over_retry_and_failure(self) -> None:
        for reason, status in (
            ("cancelled", "cancelled"),
            ("budget", "stopped_budget"),
            ("insufficient_balance", "stopped_budget"),
            ("reclaimed", "abandoned"),
        ):
            with self.subTest(reason=reason):
                srv = self.server(
                    jobs=[train_job()],
                    progress_reply=lambda n: {"should_stop": reason != "reclaimed", "stop_reason": reason},
                )
                runner = StubRunner(oom_runs=1, checkpoint_at=None)
                worker = self.worker(srv, runner)
                run = runner.run

                def late_oom(*args, **kwargs):
                    callbacks = kwargs["callbacks"]
                    callbacks.on_phase("training", 0)
                    callbacks.on_step({"step": 1, "tokens": 100, "loss": 1.0})
                    if reason == "reclaimed":
                        worker.request_shutdown()
                    return run(*args, **kwargs)

                with mock.patch.object(runner, "run", side_effect=late_oom):
                    worker.run_once()
                self.assertEqual(len(runner.calls), 1)
                complete, = srv.bodies("complete")
                self.assertEqual(complete["status"], status)
                self.assertEqual(complete["tokens_processed"], 100)
                if status == "stopped_budget":
                    self.assertEqual(complete["stop_reason"], reason)
                if status == "abandoned":
                    self.assertEqual(complete["reason"], "compute_reclaimed")
                self.assertNotIn("error", complete)
                self.assertFalse(srv.calls("uploads"))

    def test_stop_during_transient_error_prevents_retry(self) -> None:
        # The first step waits for progress. A fast second step leaves it in flight.
        for step, reason, status in ((1, "cancelled", "cancelled"), (2, "budget", "stopped_budget")):
            with self.subTest(reason=reason):
                srv = self.server(
                    jobs=[train_job()],
                    progress_reply=lambda n: {"should_stop": n == step, "stop_reason": reason},
                )
                runner = StubRunner()

                def interrupted(*args, callbacks, **kwargs):
                    for i in range(1, step + 1):
                        callbacks.on_step({"step": i, "tokens": 100 * i, "loss": 1.0})
                    raise worker_module.ServerUnreachable("evaluation upload interrupted")

                with mock.patch.object(runner, "run", side_effect=interrupted):
                    self.worker(srv, runner).run_once()
                complete, = srv.bodies("complete")
                self.assertEqual(complete["status"], status)
                self.assertEqual(complete["tokens_processed"], 100 * step)
                self.assertNotIn("reason", complete)

    def test_recipe_failures_recheck_worker_credentials(self) -> None:
        for oom, refresh in ((False, True), (False, False), (True, True), (True, False)):
            with self.subTest(oom=oom, refresh=refresh):
                srv = self.server(jobs=[train_job()])
                path = Path(self.tmp.name) / "worker-token"
                path.write_text(KEY)
                runner = StubRunner()
                worker = self.worker(srv, runner, heartbeat_interval_s=60)
                worker.client = ProtocolClient(srv.base_url, FileToken(path))

                def interrupted(*args, callbacks, **kwargs):
                    callbacks.on_step({"step": 1, "tokens": 100, "loss": 1.0})
                    srv.api_key = "rotated"
                    callbacks.on_step({"step": 2, "tokens": 200, "loss": 0.9})
                    # Rotate only after the background report has exhausted its own auth retry.
                    self.assertIsInstance(worker._current.progress.exception(timeout=5), WorkerAuthError)
                    if refresh:
                        path.write_text(srv.api_key)
                    if oom:
                        raise worker_module.GPUOutOfMemoryError("tiny", 1024, "FakeGPU")
                    raise worker_module.ServerUnreachable("evaluation upload interrupted")

                with mock.patch.object(runner, "run", side_effect=interrupted):
                    if not refresh:
                        with self.assertRaises(WorkerAuthError):
                            worker.run_once()
                        continue
                    self.assertEqual(worker.run_once()["status"], "failed" if oom else "abandoned")
                complete, = srv.bodies("complete")
                if oom:
                    self.assertIn("Out of GPU memory", complete["error"])
                else:
                    self.assertEqual(complete["reason"], "worker_error")
                self.assertEqual(complete["tokens_processed"], 200)

    def test_recipe_crash_after_cancellation_preserves_the_error(self) -> None:
        # Cover both the synchronous first step and a later report still in flight.
        for step in (1, 2):
            with self.subTest(step=step):
                srv = self.server(jobs=[train_job()], progress_reply=lambda n: {"should_stop": n == step})
                runner = StubRunner()

                def crash(*args, callbacks, **kwargs):
                    for i in range(1, step + 1):
                        callbacks.on_step({"step": i, "tokens": 100 * i, "loss": 1.0})
                    raise ValueError("recipe cleanup failed")

                with mock.patch.object(runner, "run", side_effect=crash):
                    self.worker(srv, runner).run_once()
                complete, = srv.bodies("complete")
                self.assertEqual(complete["status"], "cancelled")
                self.assertEqual(complete["tokens_processed"], 100 * step)
                self.assertIn("recipe cleanup failed", complete["error"])

    def test_progress_before_oom_is_not_replayed_over_replacement_steps(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"progress": [503, 503]})
        runner = StubRunner(oom_runs=1, steps=2, checkpoint_at=None)
        run = runner.run

        def late_oom(*args, **kwargs):
            if not runner.calls:
                kwargs["callbacks"].on_step({"step": 1, "tokens": 100, "loss": 99.0})
            return run(*args, **kwargs)

        with mock.patch.object(runner, "run", side_effect=late_oom):
            self.assertEqual(self.worker(srv, runner).run_once()["status"], "completed")
        self.assertEqual([p["metric"]["loss"] for p in srv.bodies("progress")], [99.0, 99.0, 1.0, 0.5])

    def test_final_replay_applies_stop_before_completion(self) -> None:
        for reason in ("budget", "insufficient_balance", "cancelled"):
            with self.subTest(reason=reason):
                srv = self.server(
                    jobs=[train_job()],
                    fail_next={"progress": [503] * 6},
                    progress_reply=lambda _: {"should_stop": True, "stop_reason": reason},
                )
                worker = self.worker(srv, StubRunner(steps=3, checkpoint_at=None))
                worker.background_report_max_step_s = 0
                worker.run_once()
                complete, = srv.bodies("complete")
                self.assertEqual(complete["tokens_processed"], 300)
                steps = [p["metric"]["step"] for p in srv.bodies("progress")[6:]]
                self.assertEqual(steps, [1] if reason == "cancelled" else [1, 2, 3])
                if reason == "cancelled":
                    self.assertEqual(complete["status"], "cancelled")
                    self.assertNotIn("upload_id", complete)
                else:
                    self.assertEqual(complete["status"], "stopped_budget")
                    self.assertEqual(complete["stop_reason"], reason)
                    self.assertIn("upload_id", complete)
                self.assertNotIn("examples", complete)

    def test_cancellation_overrides_budget_stop_during_replay(self) -> None:
        # Reconnect on the last training step or during the finishing flush.
        for failures, reason in ((4, "budget"), (6, "insufficient_balance")):
            with self.subTest(failures=failures, reason=reason):
                replies = iter((reason, "cancelled"))
                srv = self.server(
                    jobs=[train_job()],
                    fail_next={"progress": [503] * failures},
                    progress_reply=lambda _: {"should_stop": True, "stop_reason": next(replies, "cancelled")},
                )
                worker = self.worker(srv, StubRunner(steps=3, checkpoint_at=None))
                worker.background_report_max_step_s = 0
                worker.run_once()
                self.assertEqual([p["metric"]["step"] for p in srv.bodies("progress")[failures:]], [1, 2])
                complete, = srv.bodies("complete")
                self.assertEqual(complete["status"], "cancelled")
                self.assertEqual(complete["tokens_processed"], 300)
                self.assertNotIn("upload_id", complete)
                self.assertNotIn("stop_reason", complete)

    def test_final_progress_auth_failure_still_attempts_completion(self) -> None:
        # The token has not rotated yet when replay gets a 401. Completion
        # must authenticate independently, and its own rejection still wins.
        for refreshed in (True, False):
            with self.subTest(refreshed=refreshed):
                srv = self.server(jobs=[train_job()], fail_next={
                    "progress": [503, 503, 401],
                    "complete": [] if refreshed else [401],
                })
                path = Path(self.tmp.name) / "worker-token"
                path.write_text(KEY)
                worker = self.worker(srv, StubRunner(steps=1, checkpoint_at=None))
                worker.client = ProtocolClient(srv.base_url, FileToken(path), retry_base_s=0.01)
                if refreshed:
                    self.assertEqual(worker.run_once()["status"], "completed")
                else:
                    with self.assertRaises(WorkerAuthError):
                        worker.run_once()
                self.assertEqual(len(srv.bodies("progress")), 3)
                self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 100)

    def test_final_progress_conflict_still_fences_a_stale_completion(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"progress": [503, 503, 409], "complete": [409]})
        worker = self.worker(srv, StubRunner(steps=1, checkpoint_at=None))
        self.assertEqual(worker.run_once()["status"], "lease_lost")
        self.assertEqual([p["tokens_processed"] for p in srv.bodies("complete")], [100])

    def test_lost_lease_during_replay_stops_the_attempt(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"progress": [503, 503, 409]})
        worker = self.worker(srv, StubRunner(steps=10, checkpoint_at=None))
        self.assertEqual(worker.run_once()["status"], "lease_lost")
        self.assertEqual([p["metric"]["step"] for p in srv.bodies("progress")], [1, 1, 1])
        self.assertFalse(srv.bodies("complete"))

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

    def test_replay_put_subtracts_upload_time_before_waiting_for_headers(self) -> None:
        from http.client import HTTPConnection

        srv = self.server()
        client = ProtocolClient(srv.base_url, KEY)
        path = Path(self.tmp.name) / "checkpoint"
        path.write_bytes(b"backup")
        request, response = HTTPConnection.request, HTTPConnection.getresponse
        connect = HTTPConnection.connect
        clock = mock.Mock()
        clock.monotonic.return_value = 100

        def open_socket(conn):
            self.assertEqual(conn.timeout, 7)
            connect(conn)

        def send(conn, *args, **kwargs):
            clock.monotonic.return_value = 103  # time elapsed since the opener got the request
            request(conn, *args, **kwargs)
            clock.monotonic.return_value = 108

        def receive(conn):
            self.assertEqual(conn.sock.gettimeout(), 2)
            return response(conn)

        with (
            mock.patch.object(worker_module, "time", clock),
            mock.patch.object(HTTPConnection, "connect", open_socket),
            mock.patch.object(HTTPConnection, "request", send),
            mock.patch.object(HTTPConnection, "getresponse", receive),
        ):
            client.put_file("/blobs/uploads/backup", path, {}, attempts=1, deadline=110)
        self.assertEqual(srv.uploads["backup"], b"backup")

    def test_replay_put_subtracts_elapsed_time_before_each_chunk(self) -> None:
        from http.client import HTTPConnection

        srv = self.server()
        client = ProtocolClient(srv.base_url, KEY)
        path = Path(self.tmp.name) / "checkpoint"
        path.write_bytes(b"x" * (256 * 1024 + 1))
        send = HTTPConnection.send
        clock = mock.Mock()
        clock.monotonic.return_value = 100
        timeouts = []

        def send_chunk(conn, data):
            if data.startswith(b"x"):
                timeouts.append(conn.sock.gettimeout())
                clock.monotonic.return_value = 109
            return send(conn, data)

        with mock.patch.object(worker_module, "time", clock), mock.patch.object(HTTPConnection, "send", send_chunk):
            client.put_file("/blobs/uploads/backup", path, {}, attempts=1, deadline=110)
        self.assertEqual(timeouts, [10, 1])

    def test_progress_deadline_includes_response_body(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class SlowProxy(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                time.sleep(0.35)
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{")
                time.sleep(0.4)
                self.wfile.write(b"}")

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), SlowProxy)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        client = ProtocolClient(f"http://127.0.0.1:{httpd.server_port}", KEY)
        with self.assertRaises(worker_module.ServerUnreachable):
            client.post_json("/progress", {}, deadline=time.monotonic() + 0.55)

    def test_progress_preserves_error_status_when_problem_body_times_out(self) -> None:
        from urllib.error import HTTPError

        worker = self.worker(self.server())
        for status, expected in ((409, worker_module.LeaseLost), (401, WorkerAuthError), (403, WorkerAuthError)):
            with self.subTest(status=status):
                state = worker_module._JobState(job_id="run_1", attempt=1)
                body = mock.Mock(closed=False)
                body.read.side_effect = TimeoutError()
                error = HTTPError(worker.client.base_url, status, "error", {}, body)
                with mock.patch.object(worker.client._opener, "open", side_effect=error) as send:
                    with self.assertRaises(expected):
                        worker._post(state, "progress", {}, deadline=time.monotonic() + 1)
                    send.assert_called_once()
                self.assertEqual(state.lease_lost, status == 409)

    def test_slow_progress_can_still_cancel_training(self) -> None:
        srv = self.server(jobs=[train_job()], progress_reply=lambda _: {"should_stop": True})
        worker = self.worker(srv, StubRunner(checkpoint_at=None))
        worker.background_report_max_step_s = 0
        open_request = worker.client._opener.open

        def slow(request, timeout):
            if request.full_url.endswith("/progress") and timeout < 14:
                raise TimeoutError("response timed out")
            return open_request(request, timeout=timeout)

        with mock.patch.object(worker.client._opener, "open", side_effect=slow):
            worker.run_once()
        complete, = srv.bodies("complete")
        self.assertEqual((complete["status"], complete["tokens_processed"]), ("cancelled", 100))
        self.assertFalse(srv.bodies("uploads"))

    def test_live_progress_shares_time_across_attempts_and_catch_up(self) -> None:
        worker = self.worker(self.server())
        for client_timeout, first_delay, lost_reply, expected in (
            (60, 14, False, [20, 6]),  # a slow reply leaves time for catch-up
            (60, 14, True, [20, 5, 5]),  # backoff takes a second from the retry
            (60, 20, True, [20]),  # a stalled request spends the entire budget
            (3, 3, True, [3, 3, 3]),  # a shorter client timeout still allows a retry
        ):
            state = worker_module._JobState(job_id="run_1", attempt=1)
            state.pending_metrics.extend([{"step": 1}, {"step": 2}])
            worker.client.timeout_s = client_timeout
            timeouts = []
            now = 0.0

            def backoff(delay):
                nonlocal now
                now += delay

            def respond(request, timeout):
                nonlocal now
                timeouts.append(timeout)
                if len(timeouts) == 1:
                    now += min(timeout, first_delay)
                    if lost_reply or timeout <= first_delay:
                        raise TimeoutError("response lost")
                return contextlib.nullcontext(io.BytesIO(b"{}"))

            worker.client.sleep = backoff
            with (
                mock.patch.object(worker.client._opener, "open", side_effect=respond),
                mock.patch.object(worker_module, "backoff_delays", return_value=iter([1.0])),
                mock.patch.object(worker_module, "time") as clock,
            ):
                clock.monotonic.side_effect = lambda: now
                worker._flush_progress(state)
            self.assertEqual(timeouts, expected)
            self.assertEqual(len(state.pending_metrics), 2 if first_delay == 20 else 0)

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

    def test_budget_stop_survives_an_oversized_encrypted_bundle(self) -> None:
        for reason in ("budget", "insufficient_balance"):
            with self.subTest(reason):
                srv = self.server(
                    jobs=[train_job()],
                    progress_reply=lambda n, r=reason: {"should_stop": True, "stop_reason": r},
                    fail_next={"uploads": [422]},
                )
                problem = srv._problem(422, "encrypted_model_too_large")
                with mock.patch.object(srv, "_problem", return_value=problem):
                    self.worker(srv, StubRunner(checkpoint_at=None)).run_once()
                [done] = srv.bodies("complete")
                self.assertEqual(done["status"], "stopped_budget")
                self.assertEqual(done["stop_reason"], reason)
                self.assertNotIn("upload_id", done)
                self.assertFalse(srv.uploads)

    def test_oversized_final_retries_checkpoint_and_honors_buffered_stop(self) -> None:
        for late in (False, True):
            with self.subTest(late=late):
                # Lose the first checkpoint upload. In the late case the budget
                # reply only reaches the worker on the final progress flush.
                srv = self.server(
                    jobs=[train_job()],
                    progress_reply=lambda n: {"should_stop": True, "stop_reason": "budget"},
                    fail_next={"uploads": [503, 503, 503, 422], "progress": [503, 503] if late else []},
                )
                worker = self.worker(srv, StubRunner(steps=1, checkpoint_at=1 if late else "on_stop"))
                problem = srv._problem

                def reject(status, code):
                    return problem(status, "encrypted_model_too_large" if status == 422 else code)

                with mock.patch.object(srv, "_problem", side_effect=reject):
                    worker.run_once()
                self.assertEqual([u["kind"] for u in srv.bodies("uploads")][-2:], ["artifact", "checkpoint"])
                self.assertEqual([c["step"] for c in srv.bodies("checkpoints")], [1])
                warnings = [e["message"] for e in srv.bodies("events") if e["type"] == "warning"]
                self.assertTrue(any("after attempting the final model upload" in w for w in warnings), warnings)
                [done] = srv.bodies("complete")
                self.assertEqual(done["status"], "stopped_budget")
                self.assertEqual(done["stop_reason"], "budget")
                self.assertEqual(done["tokens_processed"], 100)
                self.assertNotIn("upload_id", done)
                self.assertNotIn("error", done)

    def test_checkpoint_counts_the_step_completed_during_a_balance_stop(self) -> None:
        srv = self.server(jobs=[train_job()])

        class StoppingRunner(StubRunner):
            def run(self, *args, **kwargs):
                worker._current.request_stop("insufficient_balance")
                return super().run(*args, **kwargs)

        worker = self.worker(srv, StoppingRunner(checkpoint_at="on_stop"))
        worker.run_once()

        self.assertEqual(srv.bodies("progress"), [])
        self.assertEqual(srv.bodies("checkpoints")[0]["tokens_processed"], 100)
        self.assertEqual(srv.bodies("complete")[0]["tokens_processed"], 100)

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

    def test_lease_lost_during_progress_skips_export(self) -> None:
        release = threading.Event()
        srv = self.server(
            jobs=[train_job()],
            gates={"progress": release},
            heartbeat_reply=lambda _: (409, {}) if srv.calls("progress") else (200, {}),
        )
        runner = StubRunner(steps=1, checkpoint_at=None)
        worker = self.worker(srv, runner)
        worker.background_report_max_step_s = 0.0
        thread, out = self._run_until_progress(worker, srv, 1)
        try:
            thread.join(2)
            self.assertFalse(thread.is_alive(), "lost lease still waiting on /progress")
            self.assertEqual(out["result"], {"job_id": "run_1", "status": "lease_lost"})
            self.assertEqual(runner.exports, 0)
            self.assertEqual(srv.bodies("complete"), [])
        finally:
            release.set()
            thread.join(5)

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
        with contextlib.redirect_stdout(io.StringIO()):
            thread, out = self._run_until_progress(worker, srv, 3)
            worker.request_shutdown()
            worker.request_shutdown()  # a second notice changes nothing
            thread.join(10)
        progress = [b["metric"]["step"] for b in srv.bodies("progress")]
        checkpoint = srv.bodies("checkpoints")
        self.assertEqual([c["step"] for c in checkpoint], [progress[-1]])
        self.assertEqual(progress[-1], progress[0] + len(progress) - 1)
        self.assertEqual(checkpoint_reason(checkpoint[0]["metadata"]), "emergency")
        complete = srv.bodies("complete")[0]
        self.assertEqual((complete["status"], complete["reason"]), ("abandoned", "compute_reclaimed"))
        self.assertEqual(complete["tokens_processed"], 100 * len(progress))
        self.assertEqual(out["result"]["status"], "abandoned")
        events = srv.bodies("events")
        phases = [e["phase"] for e in events if e["type"] == "phase"]
        self.assertEqual(phases, ["loading_model", "training", "checkpointing"])
        logs = [e["message"] for e in events if e["type"] == "log"]
        self.assertTrue(logs[0].startswith("Ready to train in "), logs)
        self.assertIn(f"saving a checkpoint at step {progress[-1]}", logs[1])
        self.assertNotIn("spot", json.dumps(events).lower())
        self.assertNotIn("preempt", json.dumps(events).lower())

    def test_worker_recycle_allows_tracker_to_finish_after_lease_loss(self) -> None:
        from grad_trainer.loggers import KINDS

        logging = threading.Event()
        cleanup_waiting = threading.Event()
        finished = threading.Event()

        class Tracker:
            def log(self, step, metrics):
                logging.set()
                cleanup_waiting.wait(5)

            def finish(self, status):
                finished.set()

        srv = self.server(
            jobs=[{**train_job(), "loggers": [{"kind": "test"}]}],
            heartbeat_reply=lambda _: (409, {}) if logging.is_set() else (200, {}),
        )
        worker = self.worker(srv, max_jobs=1)
        finish_trackers = worker._finish_trackers

        def cleanup(state, trackers):
            wait = state.tracker_logged.wait

            def wait_for_log(timeout):
                if state.lease_lost and not state.tracker_logged.is_set():
                    cleanup_waiting.set()
                return wait(timeout)

            with mock.patch.object(state.tracker_logged, "wait", wait_for_log):
                finish_trackers(state, trackers)

        with mock.patch.dict(KINDS, test=lambda *_: Tracker()), mock.patch.object(worker, "_finish_trackers", cleanup):
            self.assertEqual(worker._serve(), 0)
        self.assertTrue(cleanup_waiting.is_set(), "cleanup never waited for logging after lease loss")
        self.assertTrue(finished.is_set(), "worker exited before its tracker finished")
        self.assertEqual(srv.bodies("progress"), [])
        self.assertEqual(srv.bodies("complete"), [])

    def test_lease_loss_finishes_a_slow_tracker_after_logging_returns(self) -> None:
        worker = self.worker(self.server())
        state = worker_module._JobState(job_id="run_1", attempt=1, lease_lost=True)
        state.progress = Future()
        trackers = mock.Mock()
        worker._finish_trackers(state, trackers)
        trackers.finish.assert_not_called()
        state.tracker_logged.set()
        state.progress.set_exception(worker_module.LeaseLost())
        trackers.finish.assert_called_once()

    def test_tracker_shutdown_respects_remaining_grace_and_never_races_log(self) -> None:
        worker = self.worker(self.server())
        worker.request_shutdown()
        state = worker_module._JobState(job_id="run_1", attempt=1, final_status="abandoned")
        state.progress = Future()
        slow, healthy = mock.Mock(), mock.Mock()
        trackers = worker_module.Loggers([], {}, self.fail)
        trackers.active = [slow, healthy]
        state.reclaim_deadline = time.monotonic()
        worker._finish_trackers(state, trackers)
        slow.finish.assert_not_called()  # log() is still running
        healthy.finish.assert_not_called()

        state.tracker_logged.set()
        release = threading.Event()
        slow.finish.side_effect = lambda _: release.wait(5)
        state.reclaim_deadline = time.monotonic() + 0.2
        try:
            thread = threading.Thread(target=worker._finish_trackers, args=(state, trackers), daemon=True)
            thread.start()
            thread.join(1)
            self.assertFalse(thread.is_alive())
            slow.finish.assert_called_once_with("abandoned")
            healthy.finish.assert_called_once_with("abandoned")
        finally:
            release.set()

    def test_completed_run_keeps_remaining_tracker_grace(self) -> None:
        worker = self.worker(self.server())
        worker._current = state = worker_module._JobState(job_id="run_1", attempt=1, phase="uploading")
        worker.request_shutdown(grace_s=10)
        state.final_status = "completed"
        for progress in (None, Future()):
            state.progress = progress
            state.tracker_logged.set()
            trackers = mock.Mock()
            worker._finish_trackers(state, trackers)
            trackers.finish.assert_called_once_with("completed", deadline=state.reclaim_deadline)

    def test_sigterm_exits_before_a_stalled_progress_reply(self) -> None:
        from test_loggers import FakeTracker, LOOPBACK_ALLOWED, MLFLOW_REPLIES, WANDB_REPLIES

        tracker = FakeTracker({**MLFLOW_REPLIES, **WANDB_REPLIES})
        self.addCleanup(tracker.close)
        job = train_job()
        job["loggers"] = [
            {"kind": "mlflow", "tracking_uri": tracker.url},
            {"kind": "wandb", "host": tracker.url, "project": "test", "api_key": "test"},
        ]
        release = threading.Event()
        srv = self.server(jobs=[job], gates={"progress": release}, fail_next={"progress": [0]})
        # Only a subprocess exercises Python's interpreter shutdown hooks.
        script = """
import sys
sys.path.insert(0, "tests")
from fixtures.stub_runners import StubRunner
from grad_trainer.worker import TrainerWorker

worker = TrainerWorker(server_url=sys.argv[1], workdir=sys.argv[2], api_key=sys.argv[3],
                       recipe_runner_factory=lambda _: StubRunner(checkpoint_at=None),
                       reclaim_grace_s=5, gpu=False)
sys.exit(worker.serve_forever())
"""
        with subprocess.Popen(
            [sys.executable, "-c", script, srv.base_url, self.tmp.name, KEY],
            env={**os.environ, **LOOPBACK_ALLOWED},
            cwd=Path(__file__).resolve().parents[1],
        ) as process:
            try:
                deadline = time.monotonic() + 20
                while not srv.calls("progress"):
                    self.assertIsNone(process.poll(), "worker exited before step one")
                    self.assertLess(time.monotonic(), deadline, "worker never sent step one")
                    time.sleep(0.01)
                process.terminate()
                self.assertEqual(process.wait(timeout=5), 0)
                self.assert_reclaimed(srv, 1)
                updates = tracker.bodies("/api/2.0/mlflow/runs/update")
                self.assertEqual([u["status"] for u in updates], ["KILLED"])
                history, end = tracker.bodies("/files/team/test/")
                self.assertIn("wandb-history.jsonl", history["files"])
                self.assertEqual(end, {"complete": True, "exitcode": 1})
            finally:
                release.set()
                if process.poll() is None:
                    process.kill()

    def test_reclaim_during_step_three_does_not_wait_for_step_two(self) -> None:
        release, third_step = threading.Event(), threading.Event()

        def progress(n):
            if n == 2:
                release.wait(15)
            return {}

        srv = self.server(jobs=[train_job()], progress_reply=progress)
        runner = StubRunner(steps=20, checkpoint_at=None)
        run = runner.run

        def observe(*args, callbacks, **kwargs):
            def on_step(metric):
                if metric["step"] == 3:
                    third_step.set()
                return callbacks.on_step(metric)

            return run(*args, callbacks=replace(callbacks, on_step=on_step), **kwargs)

        runner.run = observe
        worker = self.worker(srv, runner)
        thread, out = self._run_until_progress(worker, srv, 2)
        try:
            self.assertTrue(third_step.wait(5))
            worker.request_shutdown(grace_s=2)
            thread.join(3)
            self.assertFalse(thread.is_alive())
            self.assertEqual(out["result"]["status"], "abandoned")
            self.assert_reclaimed(srv, 3)
        finally:
            release.set()
            thread.join(5)

    def assert_reclaimed(self, srv: FakeProtocolServer, saved: int) -> None:
        checkpoint, = srv.bodies("checkpoints")
        self.assertEqual(checkpoint["step"], saved)
        self.assertEqual(checkpoint_reason(checkpoint["metadata"]), "emergency")
        complete, = srv.bodies("complete")
        self.assertEqual(complete["tokens_processed"], 100 * saved)
        self.assertEqual(complete["reason"], "compute_reclaimed")

    def test_a_periodic_checkpoint_handed_over_after_a_reclaim_stays_periodic(self) -> None:
        # With and without the runner saying which save is which.
        for send_reason in (True, False):
            with self.subTest(send_reason=send_reason):
                srv = self.server(jobs=[train_job()])
                # Every step's checkpoint reaches the worker after the next step's on_step,
                # so the one before the reclaim step is handed over after the notice.
                runner = StubRunner(
                    steps=200,
                    checkpoint_at=tuple(range(1, 201)),
                    step_sleep=0.03,
                    late_writer=True,
                    send_reason=send_reason,
                )
                worker = self.worker(srv, runner)
                with contextlib.redirect_stdout(io.StringIO()):
                    thread, out = self._run_until_progress(worker, srv, 3)
                    worker.request_shutdown()
                    thread.join(10)
                last = srv.bodies("progress")[-1]["metric"]["step"]
                posted = srv.bodies("checkpoints")
                saved = [(c["step"], checkpoint_reason(c["metadata"])) for c in posted]
                self.assertEqual(saved[-2:], [(last - 1, "periodic"), (last, "emergency")])
                # Either way both posted marks say what the worker counted.
                marks = [(c["metadata"].get("reason"), c["metadata"].get("emergency")) for c in posted[-2:]]
                self.assertEqual(marks, [("periodic", None), ("emergency", True)])
                self.assertEqual({reason for _, reason in saved[:-1]}, {"periodic"}, saved)
                self.assertEqual(out["result"]["status"], "abandoned")

    def test_the_worker_and_server_count_a_runners_marks_alike(self) -> None:
        # The save a reclaimed run is handed back on is the emergency one. Both posted marks
        # say what the worker counted, except a reason of the runner's own:
        # (runner's marks, reclaimed, count, posted reason and emergency).
        for marks, reclaimed, reason, posted_marks in (
            ({"emergency": True}, False, "emergency", ("emergency", True)),
            ({"emergency": True, "reason": "periodic"}, False, "emergency", ("emergency", True)),
            ({"emergency": False}, False, "periodic", ("periodic", False)),
            ({"reason": "best"}, False, "periodic", ("best", None)),
            ({}, True, "emergency", ("emergency", True)),
            ({"reason": "best"}, True, "emergency", ("best", True)),
            ({"reason": "periodic"}, True, "emergency", ("emergency", True)),
            ({"emergency": False}, True, "emergency", ("emergency", True)),
            ({"emergency": None}, True, "emergency", ("emergency", True)),
            ({"reason": "best", "emergency": False}, True, "emergency", ("best", True)),
        ):
            with self.subTest(marks=marks, reclaimed=reclaimed):
                srv = self.server(jobs=[train_job()])
                labels = _CheckpointLabels()
                if reclaimed:
                    runner = StubRunner(
                        steps=200, checkpoint_at=None, step_sleep=0.03, send_reason=False,
                        checkpoint_metadata=marks,
                    )
                else:
                    runner = StubRunner(checkpoint_metadata=marks)
                worker = self.worker(srv, runner, telemetry=labels)
                with contextlib.redirect_stdout(io.StringIO()):
                    if reclaimed:
                        thread, out = self._run_until_progress(worker, srv, 3)
                        worker.request_shutdown()
                        thread.join(10)
                        self.assertFalse(thread.is_alive())
                        self.assertEqual(out["result"]["status"], "abandoned")
                    else:
                        self.assertEqual(worker.run_once()["status"], "completed")
                (posted,) = srv.bodies("checkpoints")
                if reclaimed:  # the save at the step the reclaim stopped on
                    self.assertEqual(posted["step"], srv.bodies("progress")[-1]["metric"]["step"])
                metadata = posted["metadata"]
                self.assertEqual((metadata.get("reason"), metadata.get("emergency")), posted_marks)
                self.assertEqual(checkpoint_reason(metadata), reason)
                self.assertEqual(labels.reasons, [reason])

    def test_a_reclaim_noticed_while_a_save_is_sent_hands_back_on_that_save(self) -> None:
        # Noticed during the upload, the save is the emergency one, saved or not. Noticed
        # once its registration was sent, it was taken before the notice and stays periodic.
        # The run is handed back on it either way.
        for held, failing, reason in (
            ("put", {"put_status": 400}, "emergency"),
            ("put", {}, "emergency"),
            ("checkpoints", {"checkpoint_status": 500}, "periodic"),
            ("checkpoints", {}, "periodic"),
        ):
            with self.subTest(held=held, fails=bool(failing)):
                gate, noticed = threading.Event(), threading.Event()
                srv = self.server(jobs=[train_job()], gates={held: gate}, **failing)
                labels = _CheckpointLabels()
                method = "PUT" if held == "put" else "POST"

                def arrived(srv: FakeProtocolServer = srv, method: str = method, held: str = held) -> bool:
                    return any(r.method == method and (method == "PUT" or r.path.endswith(f"/{held}"))
                               for r in list(srv.requests))

                runner = _SavesBeforeItsStep(
                    noticed=noticed, held=arrived, gate=gate, steps=200, checkpoint_at=None, step_sleep=0.05
                )
                worker = self.worker(srv, runner, telemetry=labels)
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    thread, out = self._run_until_progress(worker, srv, 2)
                    worker.request_shutdown()
                    noticed.set()
                    thread.join(15)
                self.assertFalse(thread.is_alive())
                self.assertEqual(out["result"]["status"], "abandoned")
                self.assertEqual(runner.exports, 0)  # handed back on the save, not cancelled
                posted = [
                    (c["step"], c["metadata"]["reason"], c["metadata"].get("emergency"))
                    for c in srv.bodies("checkpoints")
                ]
                if held == "put":
                    self.assertEqual(posted, [] if failing else [(3, "emergency", True)])
                elif failing:  # retried
                    self.assertEqual(set(posted), {(3, "periodic", None)})
                else:
                    self.assertEqual(posted, [(3, "periodic", None)])
                saved, lost = ([], [reason]) if failing else ([reason], [])
                self.assertEqual((labels.reasons, labels.failed), (saved, lost))

    def test_reconnect_retries_only_the_newest_packed_checkpoint(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"uploads": [503] * 6})
        labels = _CheckpointLabels()
        worker = self.worker(srv, StubRunner(checkpoint_at=(1, 3)), telemetry=labels)
        with mock.patch.object(worker_module, "bundle_directory", wraps=bundle_directory) as pack:
            self.assertEqual(worker.run_once()["status"], "completed")
        self.assertEqual(pack.call_count, 3)  # two checkpoints and the final model
        self.assertEqual((labels.reasons, labels.failed), (["periodic"], ["periodic"]))
        self.assertEqual([c["step"] for c in srv.bodies("checkpoints")], [3])
        self.assertEqual([b["kind"] for b in srv.bodies("uploads")][-2:], ["artifact", "checkpoint"])

    def test_new_checkpoint_and_final_model_take_disk_priority_over_pending_backup(self) -> None:
        for target in ("artifact", "checkpoint-3"):
            with self.subTest(target=target):
                srv = self.server(jobs=[train_job()], fail_next={"uploads": [503] * 3})
                attempts = []

                def pack(source, path, **kwargs):
                    if path.name == f"{target}.grad.tar.gz":
                        attempts.append((path.parent / "checkpoint-1.grad.tar.gz").exists())
                        if attempts[-1]:
                            path.write_bytes(b"partial")
                            raise OSError(errno.ENOSPC, "disk full")
                    return bundle_directory(source, path, **kwargs)

                steps = (1,) if target == "artifact" else (1, 3)
                with mock.patch.object(worker_module, "bundle_directory", side_effect=pack):
                    worker = self.worker(srv, StubRunner(checkpoint_at=steps))
                    self.assertEqual(worker.run_once()["status"], "completed")
                self.assertEqual(attempts, [True, False])
                self.assertEqual(srv.bodies("uploads")[-1]["kind"], "artifact")
                self.assertEqual([c["step"] for c in srv.bodies("checkpoints")], list(steps[1:]))

    def test_replay_ticket_conflict_still_reports_final_usage(self) -> None:
        for status in (404, 409):
            srv = self.server(jobs=[train_job()], fail_next={"uploads": [503] * 3 + [None, status]})
            labels = _CheckpointLabels()
            self.worker(srv, telemetry=labels).run_once()
            self.assertEqual((labels.reasons, labels.failed), ([], ["periodic"]))
            self.assertEqual(srv.bodies("uploads")[-1]["kind"], "checkpoint")
            self.assertGreater(srv.bodies("complete")[0]["tokens_processed"], 0)

    def test_replay_registration_conflict_does_not_report_a_lost_save(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"checkpoints": [0, 0, 0, 409]})
        labels = _CheckpointLabels()
        with mock.patch.object(worker_module, "_log") as log:
            self.assertEqual(self.worker(srv, telemetry=labels).run_once()["status"], "completed")
        self.assertEqual(len(srv.calls("checkpoints")), 4)
        self.assertEqual(labels.conflicts, ["periodic"])
        self.assertEqual((labels.reasons, labels.failed), ([], []))
        self.assertFalse(any("was not saved" in call.args[0] for call in log.call_args_list))
        self.assertGreater(srv.bodies("complete")[0]["tokens_processed"], 0)

    def test_explicit_lease_loss_stops_checkpoint_replay(self) -> None:
        srv = self.server()
        worker = self.worker(srv)
        for status, code in ((404, "trainer_job_not_found"), (404, "job_not_found"), (409, "lease_lost")):
            with self.subTest(code=code):
                state = worker_module._JobState(job_id="job", attempt=1)
                with mock.patch.object(srv, "dispatch", return_value=srv._problem(status, code)):
                    with self.assertRaises(worker_module.LeaseLost):
                        worker._post(state, "uploads", {"kind": "checkpoint"}, deadline=time.monotonic() + 10)
                self.assertTrue(state.lease_lost)

    def test_replay_uses_one_bounded_storage_attempt(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"uploads": [503] * 3})
        labels = _CheckpointLabels()
        worker = self.worker(srv, telemetry=labels)
        put = worker.client.put_file

        def unavailable(url, path, headers, **options):
            if path.name.startswith("checkpoint-"):
                srv.put_status = 503
            return put(url, path, headers, **options)

        with mock.patch.object(worker.client, "put_file", side_effect=unavailable) as calls:
            self.assertEqual(worker.run_once()["status"], "completed")
        self.assertEqual((labels.reasons, labels.failed), ([], ["periodic"]))
        self.assertEqual(calls.call_args.kwargs["attempts"], 1)
        self.assertLessEqual(calls.call_args.kwargs["deadline"], time.monotonic() + 10)
        self.assertEqual(sum(r.method == "PUT" for r in srv.requests), 2)

    def test_failed_registration_retries_once_without_failing_the_run(self) -> None:
        srv = self.server(jobs=[train_job()], checkpoint_status=503)
        self.assertEqual(self.worker(srv).run_once()["status"], "completed")
        uploads = srv.bodies("uploads")
        self.assertEqual([u["kind"] for u in uploads], ["checkpoint", "artifact", "checkpoint"])
        self.assertEqual(uploads[0]["sha256"], uploads[2]["sha256"])

    def test_private_worker_resumes_partial_prewarm_only_while_reserved(self) -> None:
        srv = self.server(jobs=[train_job(), train_job()])
        worker = self.worker(srv, gpu={"name": "L40S"}, prewarm_kernels=True)
        worker.prewarm_device = "cuda:0"
        warm = mock.Mock()
        warm.stop.return_value = True
        warm.alive.return_value = False
        with (
            mock.patch.dict(os.environ, GRAD_COMPUTE_LOCK=str(Path(self.tmp.name) / "gpu.lock")),
            mock.patch.object(worker_module, "_triton_entries", return_value=10),
            mock.patch.object(worker_module.prewarm.Prewarm, "start", side_effect=[warm, None]) as start,
        ):
            for _ in range(2):
                self.assertEqual(worker._poll()["status"], "completed")
                self.assertFalse(worker._prewarm_resume)
                self.assertIsNone(worker._compute_fd)
            warm.stop.assert_called_once()
            self.assertEqual(start.call_count, 2)
            for call in start.call_args_list:
                self.assertEqual(call, mock.call("L40S", device="cuda:0", compute_fd=mock.ANY))
                self.assertIsInstance(call.kwargs["compute_fd"], int)

    def test_a_saved_checkpoint_whose_report_fails_is_not_counted_lost(self) -> None:
        # Steps 1 and 3 fail to upload; step 2 registers, then reporting it raises. Step 2
        # ends the streak, so step 3 warns again before its retry succeeds.
        for error in (RuntimeError("telemetry is down"), ServerError(503, "down", "push failed", "push")):
            with self.subTest(error=type(error).__name__):
                srv = self.server(jobs=[train_job()], fail_next={"uploads": [500, 500, 500, None, 500, 500, 500]})
                labels = _ReportFails(error)
                worker = self.worker(srv, StubRunner(checkpoint_at=(1, 2, 3)), telemetry=labels)
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(worker.run_once()["status"], "completed")
                self.assertEqual([c["step"] for c in srv.bodies("checkpoints")], [2, 3])
                self.assertEqual((labels.reasons, labels.failed), (["periodic"] * 2, ["periodic"]))
                warnings = [e["message"] for e in srv.bodies("events") if e["type"] == "warning"]
                retries = [w for w in warnings if "will retry" in w]
                self.assertEqual(len(retries), 2, warnings)
                self.assertIn("step 1", retries[0])
                self.assertIn("step 3", retries[1])
                self.assertFalse(any("was not saved" in w for w in warnings))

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

    def test_shutdown_during_claim_returns_attempt_before_setup(self) -> None:
        artifact = {"id": "imp_1", "attempt": 1, "kind": "import", "artifact_import": {"name": "flowers"}}
        fold = {"id": "dsj_1", "attempt": 3, "kind": "dataset", "dataset_job": {"op": "fold"}}
        for job in (train_job(), artifact, fold):
            with self.subTest(job=job["id"]):
                srv = self.server(jobs=[job])
                runner = StubRunner()
                worker = self.worker(srv, runner)
                claim = worker.claim

                def interrupted():
                    claimed = claim()
                    worker.request_shutdown()
                    return claimed

                with (
                    mock.patch.object(worker, "claim", side_effect=interrupted),
                    mock.patch.object(worker, "_run_artifact_import") as validate,
                ):
                    worker.run_once()
                complete, = srv.bodies("complete")
                self.assertEqual((complete["status"], complete["reason"]), ("abandoned", "compute_reclaimed"))
                self.assertIs(complete["unstarted"], True)
                validate.assert_not_called()
                self.assertFalse(runner.calls)
                self.assertFalse(srv.calls("dataset"))

    def test_shutdown_during_fold_does_not_refund_started_work(self) -> None:
        job = {"id": "dsj_1", "attempt": 3, "kind": "dataset", "dataset_job": {"op": "fold"}}
        srv = self.server(jobs=[job])
        worker = self.worker(srv)

        def folding(*args, **kwargs):
            worker.request_shutdown()
            raise worker_module.LeaseLost()

        with mock.patch.object(worker_module.dataset_jobs, "run_fold", side_effect=folding) as fold:
            worker.run_once()
        fold.assert_called_once()
        complete, = srv.bodies("complete")
        self.assertEqual(complete["reason"], "compute_reclaimed")
        self.assertNotIn("unstarted", complete)

    def test_shutdown_between_claim_check_and_dispatch_keeps_import_untouched(self) -> None:
        job = {"id": "imp_1", "attempt": 1, "kind": "import", "artifact_import": {"name": "flowers"}}
        srv = self.server(jobs=[job])
        worker = self.worker(srv)
        checked = worker._shutdown.is_set
        send = worker._send_hand_back
        # Simulate SIGTERM just after is_set read False. Hold the sender
        # until the claim thread has unwound to its cleanup.
        unwinding = threading.Event()

        def interrupted():
            if worker._current is not None and not checked():
                worker.request_shutdown()
                return False
            return checked()

        def delayed(*args, **kwargs):
            unwinding.wait(5)
            return send(*args, **kwargs)

        with (
            mock.patch.object(worker._shutdown, "is_set", side_effect=interrupted),
            mock.patch.object(worker, "_send_hand_back", side_effect=delayed),
            mock.patch.object(worker_module._Heartbeat, "join", side_effect=lambda **kw: unwinding.set()),
            mock.patch.object(worker, "_run_artifact_import") as validate,
        ):
            worker.run_once()
        complete, = srv.bodies("complete")
        self.assertIs(complete.get("unstarted"), True)
        validate.assert_not_called()

    def test_shutdown_at_import_setup_boundary(self) -> None:
        for started in (False, True):
            with self.subTest(started=started):
                job = {"id": "imp_1", "attempt": 1, "kind": "import", "artifact_import": {"name": "flowers"}}
                srv = self.server(jobs=[job])
                worker = self.worker(srv)
                handler = worker._run_artifact_import

                def enter(*args):
                    if not started:
                        worker.request_shutdown()
                    return handler(*args)

                def validating(*args, **kwargs):
                    worker.request_shutdown()
                    raise worker_module.LeaseLost()

                with (
                    mock.patch.object(worker, "_run_artifact_import", side_effect=enter),
                    mock.patch.object(worker_module.artifact_import, "run", side_effect=validating) as validate,
                ):
                    worker.run_once()
                complete, = srv.bodies("complete")
                self.assertEqual(validate.call_count, int(started))
                self.assertEqual(complete.get("unstarted", False), not started)

    def test_shutdown_while_reading_setup_clock_preserves_import(self) -> None:
        job = {"id": "imp_1", "attempt": 1, "kind": "import", "artifact_import": {"name": "flowers"}}
        srv = self.server(jobs=[job])
        worker = self.worker(srv)
        handler = worker._run_artifact_import

        def enter(*args):
            # Interrupt the setup timestamp read on the dispatch thread, as
            # Python's SIGTERM handler does. Other threads use the real clock.
            with mock.patch.object(worker_module, "time", wraps=time) as clock:
                def interrupt():
                    if threading.current_thread() is threading.main_thread():
                        clock.monotonic.side_effect = time.monotonic
                        worker.request_shutdown()
                    return time.monotonic()

                clock.monotonic.side_effect = interrupt
                return handler(*args)

        with (
            mock.patch.object(worker, "_run_artifact_import", side_effect=enter),
            mock.patch.object(worker_module.artifact_import, "run") as validate,
        ):
            worker.run_once()
        complete, = srv.bodies("complete")
        self.assertIs(complete.get("unstarted"), True)
        validate.assert_not_called()

    def test_shutdown_during_trainer_claim_returns_before_load(self) -> None:
        srv = self.server(jobs=[{"id": "session", "attempt": 1, "kind": "trainer"}])
        worker = self.worker(srv)
        claim = worker.claim

        def interrupted():
            job = claim()
            worker.request_shutdown()
            return job

        with (
            mock.patch.object(worker, "claim", side_effect=interrupted),
            mock.patch("grad_trainer.session.serve") as serve,
        ):
            worker.run_once()
        serve.assert_not_called()
        complete, = srv.bodies("complete")
        self.assertEqual((complete["status"], complete["reason"]), ("abandoned", "compute_reclaimed"))
        self.assertFalse(srv.calls("ready"))

    def test_shutdown_waits_for_the_single_hand_back_sender(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"complete": [503]})
        worker = self.worker(srv, heartbeat_interval_s=60)
        retrying, release = threading.Event(), threading.Event()

        def backoff(delay):
            retrying.set()
            release.wait(5)

        def interrupted(job, state, job_dir):
            worker.request_shutdown(grace_s=0)
            return worker._hand_back(state)

        worker.client.sleep = backoff
        with mock.patch.object(worker, "_run_train", side_effect=interrupted):
            thread = threading.Thread(target=worker.run_once)
            thread.start()
            try:
                self.assertTrue(retrying.wait(5))
                thread.join(0.2)
                self.assertTrue(thread.is_alive(), "worker exited during the hand-back retry")
            finally:
                release.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        first, retry = srv.bodies("complete")
        self.assertEqual(first["reason"], "compute_reclaimed")
        self.assertEqual(first, retry)

    def test_deadline_and_runner_hand_back_once(self) -> None:
        srv = self.server()
        worker = self.worker(srv)
        worker._current = state = worker_module._JobState(job_id="run_1", attempt=1)
        with mock.patch.object(threading, "Timer") as timer:
            worker._arm_deadline(state, 1)
        expire = timer.call_args.args[1]
        expire()
        worker._hand_back(state)
        self.assertEqual(len(srv.bodies("complete")), 1)

    def test_reclaim_before_training_hands_back_and_crash_reports_worker_error(self) -> None:
        srv = self.server(jobs=[train_job()])
        worker = self.worker(srv)
        worker._current = state = worker_module._JobState(job_id="run_1", attempt=1)
        state.phase = "loading_model"
        before = time.monotonic()
        worker.request_shutdown(grace_s=5)
        self.assertIsNotNone(state.reclaim_deadline)
        self.assertGreaterEqual(state.reclaim_deadline, before + 5)
        self.assertLessEqual(state.reclaim_deadline, time.monotonic() + 5)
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

    def test_interactive_worker_dispatches_on_each_accelerator(self) -> None:
        for backend, target in (("mps", "mps"), ("rocm", "cuda:0"), ("xpu", "xpu:0")):
            device = Device(backend, target, "accelerator", 8 * 2**30)
            job = {"id": "trn_1", "kind": "trainer", "attempt": 1}
            srv = self.server(jobs=[job])
            worker = self.worker(srv, kinds=["trainer"])
            serve = mock.Mock(return_value={"status": "completed"})
            with (
                self.subTest(backend=backend),
                mock.patch.dict(os.environ, GRAD_TRAINER_DEVICE=backend),
                mock.patch("grad_trainer.devices.select", return_value=device),
                mock.patch.dict("sys.modules", {"grad_trainer.session": mock.Mock(serve=serve)}),
            ):
                worker_module.configure_device(worker)
                self.assertEqual(worker.run_once(), {"status": "completed"})
                self.assertEqual(serve.call_args.args[:2], (worker, job))
                claim = srv.bodies("claim")[0]
                self.assertEqual(claim["kinds"], ["trainer"])
                self.assertEqual(claim["gpu"], device.gpu())
                self.assertIn(f"backend_{backend}", claim["capabilities"])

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

    def test_checkpoint_conflict_rearms_warning_without_counting_a_save(self) -> None:
        srv = self.server(jobs=[train_job()], fail_next={"checkpoints": [422, 409, 422]})
        labels = _CheckpointLabels()
        runner = StubRunner(steps=4, checkpoint_at=(1, 2, 3))
        self.assertEqual(self.worker(srv, runner, telemetry=labels).run_once()["status"], "completed")
        warnings = [e["message"] for e in srv.bodies("events") if e.get("type") == "warning"]
        self.assertEqual(len(warnings), 2)
        self.assertIn("checkpoint at step 1 was not saved", warnings[0])
        self.assertIn("checkpoint at step 3 was not saved", warnings[1])
        self.assertEqual((labels.reasons, labels.conflicts, labels.failed), ([], ["periodic"], ["periodic"] * 2))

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

    def test_truncated_job_problems_recover_the_lease_code(self) -> None:
        srv = self.server()
        worker = self.worker(srv)
        for suffix, status, code in (
            ("ops/next", 409, "lease_lost"),
            ("ops/1/result", 409, "lease_lost"),
            ("ops/op_1/chunks", 409, "lease_lost"),
            ("samples/claim", 409, "lease_lost"),
            ("samples/x/result", 409, "lease_lost"),
            ("source-records", 404, "trainer_job_not_found"),
            ("source-records", 404, "dataset_version_not_found"),
        ):
            with self.subTest(suffix=suffix, code=code):
                state = worker_module._JobState(job_id="job", attempt=1)
                missing_version = code == "dataset_version_not_found"
                error = ServerError if missing_version else worker_module.LeaseLost
                srv.truncate[f"/v1/trainer-jobs/job/{suffix}"] = 1
                with mock.patch.object(srv, "dispatch", return_value=srv._problem(status, code)) as send:
                    with self.assertRaises(error):
                        worker._post(state, suffix, {})
                self.assertEqual(send.call_count, 2)
                self.assertEqual(state.lease_lost, not missing_version)

    def test_truncated_chunk_conflicts_do_not_block_the_final_result(self) -> None:
        srv = self.server(truncate={"/v1/trainer-jobs/job/ops/op_1/chunks": 1})
        worker = self.worker(srv)
        state = worker_module._JobState(job_id="job", attempt=1, kind="trainer")
        conflict = srv._problem(409, "invalid_chunk_seq")
        accepted = (200, {"accepted": True}, None, None)
        with mock.patch.object(srv, "dispatch", side_effect=[conflict, accepted]) as send:
            with self.assertRaises(worker_module.ServerUnreachable):
                worker._post(state, "ops/op_1/chunks", {"start_seq": 3}, attempts=1)
            self.assertFalse(state.lease_lost)
            self.assertFalse(state.stop.is_set())
            result = worker._post(state, "samples/op_1/result", {"status": "done"})
        self.assertTrue(result["accepted"])
        self.assertEqual(send.call_count, 2)

    def test_persistent_truncation_respects_request_budget(self) -> None:
        srv = self.server()
        worker = self.worker(srv)
        for suffix, status, code in (
            ("ops/next", 409, "lease_lost"),
            ("ops/1/result", 409, "invalid_result"),
            ("samples/claim", 409, "lease_lost"),
            ("source-records", 404, "dataset_version_not_found"),
            ("source-page", 409, "source_removed"),
            ("complete", 409, "source_dataset_version_changed"),
        ):
            with self.subTest(suffix=suffix):
                state = worker_module._JobState(job_id="job", attempt=1)
                srv.truncate[f"/v1/trainer-jobs/job/{suffix}"] = 10
                with mock.patch.object(srv, "dispatch", return_value=srv._problem(status, code)) as send:
                    with self.assertRaises(worker_module.ServerUnreachable):
                        worker._post(state, suffix, {}, attempts=3, provider_sync=suffix == "complete")
                self.assertEqual(send.call_count, 3)
                self.assertFalse(state.lease_lost)
                self.assertFalse(state.stop.is_set())

    def test_truncated_conflict_fences_non_sync_completions_immediately(self) -> None:
        for job in (train_job(), import_job({"kind": "hf"})):
            with self.subTest(kind=job["kind"]):
                srv = self.server(jobs=[job], fail_next={"complete": [409, 409]})
                srv.truncate[f"/v1/trainer-jobs/{job['id']}/complete"] = 1
                result = self.worker(srv, importer=StubImporter(batches=0)).run_once()
                self.assertEqual(result["status"], "lease_lost")
                self.assertEqual(len(srv.calls("complete")), 1)

    def test_import_recovers_after_a_truncated_conflict(self) -> None:
        for code, status in (("source_dataset_version_changed", "abandoned"), ("source_removed", "failed")):
            with self.subTest(code=code):
                srv = self.server(
                    jobs=[import_job({"kind": "provider", "provider": "langfuse"})],
                    fail_next={"complete": [409, 409, 409]},
                )
                srv.truncate["/v1/trainer-jobs/imp_1/complete"] = 2
                problem = srv._problem(409, code)
                with mock.patch.object(srv, "_problem", return_value=problem):
                    worker = self.worker(srv, importer=StubImporter(batches=0))
                    worker.complete_attempts = 2
                    worker.run_once()
                first, replay, retry, recovery = srv.bodies("complete")
                self.assertEqual(first["status"], "completed")
                self.assertEqual(replay, first)
                self.assertEqual(retry, first)
                self.assertEqual(recovery["status"], status)

    def test_source_sync_conflicts_are_not_a_lost_lease(self) -> None:
        class Client:
            def __init__(self, code: str) -> None:
                self.code = code

            def post_json(self, url: str, body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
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
            def post_json(self, url: str, body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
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

    def test_shutdown_logs_signal_after_handler_returns(self) -> None:
        worker = self.worker(self.server())
        for sig in (signal.SIGTERM, signal.SIGINT):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))

        def stop():
            with mock.patch.object(worker_module.logs, "log") as log:
                signal.raise_signal(signal.SIGTERM)
                log.assert_not_called()

        with mock.patch.object(worker, "_poll", side_effect=stop), contextlib.redirect_stdout(io.StringIO()) as events:
            self.assertEqual(worker.serve_forever(), 0)
        self.assertIn("SIGTERM", events.getvalue())

    def test_repeated_sigterm_preserves_the_emergency_checkpoint(self) -> None:
        srv = self.server(jobs=[train_job()])
        runner = StubRunner(checkpoint_at=None)
        run = runner.run

        def interrupted(*args, callbacks, **kwargs):
            def on_phase(phase, step):
                callbacks.on_phase(phase, step)
                # The CLI translates a hangup to TERM. A supervisor may
                # independently send TERM while the worker is saving.
                if phase in ("training", "checkpointing"):
                    # The signal can interrupt logs.log while it holds its
                    # lock. Detect re-entry without hanging the test process.
                    with mock.patch.object(worker_module.logs, "log") as log:
                        signal.raise_signal(signal.SIGTERM)
                        log.assert_not_called()

            return run(*args, callbacks=replace(callbacks, on_phase=on_phase), **kwargs)

        runner.run = interrupted
        worker = self.worker(srv, runner, max_jobs=1)
        for sig in (signal.SIGTERM, signal.SIGINT):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))
        with contextlib.redirect_stdout(io.StringIO()) as events:
            self.assertEqual(worker.serve_forever(), 0)
        self.assertIn("SIGINT", events.getvalue())
        self.assert_reclaimed(srv, 1)
        self.assertEqual(srv.bodies("complete")[0]["status"], "abandoned")
        with self.assertRaises(SystemExit) as forced:
            signal.raise_signal(signal.SIGINT)
        self.assertEqual(forced.exception.code, 130)
        self.assertEqual(len(srv.calls("claim")), 1)

    def test_rejected_private_worker_never_announces_ready(self) -> None:
        srv = self.server()
        srv.api_key = "revoked"
        worker = self.worker(srv)
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.dict(os.environ, {
                "GRAD_DRAIN_PATH": str(Path(root) / "drain"),
                "GRAD_WORKER_START_ID": "generation",
            }):
                self.assertEqual(worker._serve(), 2)
            self.assertFalse((Path(root) / "ready").exists())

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

    def test_worker_respects_no_proxy_networks(self) -> None:
        env = {
            "http_proxy": "http://proxy.invalid:8080",
            "NO_PROXY": "192.0.2.0/24",
            "no_proxy": "invalid/99, 10.0.0.0/8,fd00::/8,.lab.invalid",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            client = ProtocolClient("https://grad.invalid", KEY)
            for host, destination in (
                ("10.1.2.3", ("10.1.2.3", 9000)),
                ("[fd00::1]", ("fd00::1", 9000)),
                ("store.lab.invalid", ("store.lab.invalid", 9000)),
                ("192.0.2.1", ("proxy.invalid", 8080)),
                ("[2001:db8::1]", ("proxy.invalid", 8080)),
            ):
                with self.subTest(host=host), mock.patch("socket.create_connection", side_effect=OSError) as connect:
                    with self.assertRaises(worker_module.ServerUnreachable):
                        client.get_json(f"http://{host}:9000/object")
                    self.assertEqual(connect.call_args.args[0], destination)

    def test_broken_error_body_preserves_status(self) -> None:
        srv = self.server(fail_next={"claim": [403, 409]})
        client = self.worker(srv).client
        srv.truncate["/v1/trainer-jobs/claim"] = 2
        for status, error in ((403, WorkerAuthError), (409, ServerError)):
            with self.assertRaises(error) as caught:
                client.post_json("/v1/trainer-jobs/claim", {}, attempts=2)
            self.assertEqual(caught.exception.status, status)
        self.assertEqual(len(srv.calls("claim")), 2)

    def test_loopback_claim_bypasses_proxy_even_with_cidr_no_proxy(self) -> None:
        srv, proxy = self.server(), self.server()
        env = {"http_proxy": proxy.base_url, "NO_PROXY": "127.0.0.0/8"}
        with mock.patch.dict(os.environ, env, clear=True):
            for host in ("127.0.0.1", "127.1", "2130706433", "0x7f000001"):
                client = ProtocolClient(srv.base_url.replace("127.0.0.1", host), KEY)
                client.post_json("/v1/trainer-jobs/claim", {})
            self.assertEqual(len(srv.calls("claim")), 4)
            self.assertFalse(proxy.requests)

            # A remote object store can still require the proxy.
            with self.assertRaises(ServerError):
                client.get_json("http://storage.invalid/object")
            self.assertEqual(len(proxy.requests), 1)
            self.assertNotIn("authorization", proxy.requests[0].headers)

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

    def test_cpu_warning_emitted_only_for_non_test_models_without_gpu(self) -> None:
        msg = "Running on CPU since no GPU available, training will be slow."

        real_job = train_job()
        real_job["run"]["resolved_config"]["model"] = "qwen/qwen3.5-0.8b"
        srv = self.server(jobs=[real_job])
        self.worker(srv, StubRunner(checkpoint_at=None), gpu=False).run_once()
        warnings = [e["message"] for e in srv.bodies("events") if e.get("type") == "warning"]
        self.assertIn(msg, warnings)

        tiny_job = train_job()
        tiny_job["run"]["resolved_config"]["model"] = "test/tiny-qwen3"
        srv_tiny = self.server(jobs=[tiny_job])
        self.worker(srv_tiny, StubRunner(checkpoint_at=None), gpu=False).run_once()
        warnings_tiny = [e["message"] for e in srv_tiny.bodies("events") if e.get("type") == "warning"]
        self.assertNotIn(msg, warnings_tiny)

        gpu_job = train_job()
        gpu_job["run"]["resolved_config"]["model"] = "qwen/qwen3.5-0.8b"
        srv_gpu = self.server(jobs=[gpu_job])
        self.worker(srv_gpu, StubRunner(checkpoint_at=None), gpu={"name": "H100", "memory_gb": 80}).run_once()
        warnings_gpu = [e["message"] for e in srv_gpu.bodies("events") if e.get("type") == "warning"]
        self.assertNotIn(msg, warnings_gpu)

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

    def test_encrypted_artifact_size_rejection_is_terminal(self) -> None:
        imported = {**import_job({}), "artifact_import": {"format": "peft_lora"}}
        for job in (train_job(), imported):
            with self.subTest(kind=job["kind"]):
                srv = self.server(jobs=[job], fail_next={"uploads": [422]})
                worker = self.worker(srv, StubRunner(checkpoint_at=None))
                problem = srv._problem(422, "encrypted_model_too_large")
                with (
                    mock.patch.object(srv, "_problem", return_value=problem),
                    mock.patch.object(worker_module.artifact_import, "run") as bundle,
                ):
                    bundle.return_value = mock.Mock(sha256="a" * 64, size_bytes=64 * 1024**2 + 1)
                    result = worker.run_once()
                self.assertEqual(result["status"], "failed")
                [done] = srv.bodies("complete")
                self.assertEqual(done["status"], "failed")
                self.assertIn("storage limit", done["error"])
                self.assertEqual(len(srv.bodies("uploads")), 1)
                self.assertFalse(srv.uploads)
                if job["kind"] == "train":
                    self.assertEqual(done["tokens_processed"], 300)
                else:
                    self.assertEqual(done["error_code"], "invalid_artifact")

    def test_other_upload_validation_errors_keep_their_server_error(self) -> None:
        srv = self.server(fail_next={"uploads": [422]})
        worker = self.worker(srv)
        state = worker_module._JobState(job_id="run_1", attempt=1)
        with self.assertRaises(ServerError) as raised:
            worker._upload(state, "artifact", Path(self.tmp.name), "a" * 64, 1)
        self.assertEqual(raised.exception.code, "injected")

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


    def test_first_step_reports_compiling_when_a_warm_cache_grows(self) -> None:
        # The cache already holds other kernels (another model's, a stopped prewarm's): new
        # entries during the first step still mean Triton is compiling.
        counts = iter(range(5, 1000))
        srv = self.server(jobs=[train_job()])
        with (
            mock.patch.object(worker_module, "_triton_installed", return_value=True),
            mock.patch.object(worker_module, "_triton_entries", side_effect=lambda: next(counts)),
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
                self.assertEqual(worker.run_once()["status"], "completed")
        logs = [e["message"] for e in srv.bodies("events") if e.get("type") == "log"]
        self.assertTrue(any("Compiling GPU kernels for the first step" in m for m in logs), logs)
        self.assertFalse(any("Preparing the first training step" in m for m in logs), logs)

    def _first_step_logs_with_a_prewarm_elsewhere(self, counts: list[int | None]) -> list[str]:
        entries = iter(counts)
        srv = self.server(jobs=[train_job()])
        with (
            mock.patch.object(worker_module, "_triton_installed", return_value=True),
            mock.patch.object(worker_module, "_triton_entries", side_effect=lambda: next(entries)),
            # Another worker's prewarm writes for a moment, then finishes.
            mock.patch.object(worker_module.prewarm, "warming", side_effect=[True] + [False] * 1000),
        ):
            worker = self.worker(
                srv,
                StubRunner(steps=1, checkpoint_at=None, step_sleep=0.6),
                gpu={"name": "NVIDIA H200", "memory_gb": 140.0},
                heartbeat_interval_s=60.0,
                setup_notice_s=0.05,
                setup_progress_interval_s=0.1,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(worker.run_once()["status"], "completed")
        return [e["message"] for e in srv.bodies("events") if e.get("type") == "log"]

    def test_first_step_does_not_claim_another_workers_prewarm_writes(self) -> None:
        logs = self._first_step_logs_with_a_prewarm_elsewhere([5] + [50] * 1000)  # it wrote 45
        self.assertFalse(any("Compiling GPU kernels" in m for m in logs), logs)

    def test_first_step_counts_its_own_compiles_again_once_that_prewarm_ends(self) -> None:
        # The cache is unreadable at the first tick after: the old baseline stands until it reads.
        logs = self._first_step_logs_with_a_prewarm_elsewhere([5, None, 50, *range(60, 1000)])  # type: ignore[list-item]
        self.assertTrue(any("ompiling GPU kernels for the first step" in m for m in logs), logs)

    def test_kernel_prewarm_keeps_running_through_a_train_jobs_load(self) -> None:
        srv = self.server(jobs=[train_job()])
        prewarm = mock.Mock()
        worker = self.worker(srv, StubRunner(steps=1), gpu={"name": "NVIDIA H100", "memory_gb": 80.0}, prewarm_kernels=True)
        worker.prewarm_device = "cuda:0"
        phases: list[str | None] = []
        prewarm.stop.side_effect = lambda: phases.append(worker._current.phase if worker._current else None)
        with mock.patch.object(worker_module.prewarm.Prewarm, "start", return_value=prewarm) as start:
            worker._start_prewarm()
        start.assert_called_once_with("NVIDIA H100", device="cuda:0", compute_fd=None)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(worker.run_once()["status"], "completed")
        self.assertEqual(phases, ["loading_model"])  # stopped once, as the job left its load for its first step
        self.assertIsNone(worker._prewarm)

    def test_kernel_prewarm_runs_through_cpu_jobs_and_stops_before_trainer_sessions(self) -> None:
        srv = self.server(jobs=[import_job({"kind": "upload", "upload_id": "upl_x", "format": "jsonl", "download_url": "/blobs/objects?key=raw"})])
        srv.blobs["/blobs/objects?key=raw"] = b'{"messages": [{"role": "user", "content": "hi"}]}\n'
        prewarm = mock.Mock()
        worker = self.worker(srv, gpu={"name": "NVIDIA H100", "memory_gb": 80.0}, prewarm_kernels=True)
        running: list[bool] = []
        prewarm.stop.side_effect = lambda: running.append(worker._current is not None) or True
        worker._prewarm = prewarm
        with contextlib.redirect_stdout(io.StringIO()):
            worker.run_once()
        self.assertEqual(running, [])  # an import runs on the CPU
        self.assertIs(worker._prewarm, prewarm)
        session = {"id": "job_s", "attempt": 1, "kind": "trainer"}
        with (
            mock.patch.object(worker, "claim", return_value=session),
            mock.patch.object(worker, "_run_claimed", return_value={"job_id": "job_s", "status": "completed"}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            worker.run_once()
        self.assertEqual(running, [False])  # before the session started
        self.assertTrue(worker._prewarm_resume)

    def test_kernel_prewarm_stops_once_a_train_jobs_setup_leaves_its_downloads(self) -> None:
        worker = self.worker(self.server(), gpu={"name": "NVIDIA H100", "memory_gb": 80.0}, prewarm_kernels=True)
        prewarm = mock.Mock()
        worker._prewarm = prewarm
        for step in ("dataset", "resume", "base_artifact", "model_download"):
            worker._prewarm_setup_hook(step, False)
            if step != "model_download":
                worker._prewarm_setup_hook(step, True)
        prewarm.stop.assert_not_called()
        worker._prewarm_setup_hook("model_download", True)
        prewarm.stop.assert_called_once()
        for step in ("model_load", "tokenize"):  # anything else stops it as it starts
            worker._prewarm = mock.Mock()
            worker._prewarm_setup_hook(step, False)
            self.assertIsNone(worker._prewarm)

    def test_kernel_prewarm_resumes_when_the_worker_is_idle_again(self) -> None:
        worker = self.worker(self.server(), gpu={"name": "NVIDIA H100", "memory_gb": 80.0}, prewarm_kernels=True, poll_interval_s=0.01)
        worker.prewarm_device = "cuda:0"
        finished = mock.Mock()
        finished.stop.return_value = False  # it had exited (done or failed): never restarted
        worker._prewarm = finished
        worker._stop_prewarm()
        self.assertFalse(worker._prewarm_resume)
        stopped = mock.Mock()
        stopped.stop.return_value = True
        worker._prewarm = stopped
        worker._stop_prewarm()
        self.assertTrue(worker._prewarm_resume)
        stuck = mock.Mock()
        stuck.stop.return_value = True
        stuck.alive.return_value = True  # SIGKILL has not landed yet (stuck in the driver)
        worker._prewarm = stuck
        worker._stop_prewarm()
        with mock.patch.object(worker_module.prewarm.Prewarm, "start") as start:
            worker._start_prewarm()
        start.assert_not_called()  # never two on one GPU
        self.assertTrue(worker._prewarm_resume)  # tried again at a later idle poll
        # Through _serve: still alive at the first idle poll, gone by the second.
        stuck.alive.side_effect = [True, False]
        polls = iter([None, None, None])

        def poll() -> None:
            try:
                return next(polls)
            except StopIteration:
                worker._shutdown.set()
                return None

        with (
            mock.patch.object(worker, "run_once", side_effect=poll),
            mock.patch.object(worker_module.prewarm.Prewarm, "start", return_value=None) as start,
        ):
            self.assertEqual(worker._serve(), 0)
        start.assert_called_once_with("NVIDIA H100", device="cuda:0", compute_fd=None)  # once, at the second idle poll
        self.assertFalse(worker._prewarm_resume)
        self.assertIsNone(worker._prewarm_stuck)

    def test_kernel_prewarm_needs_a_gpu_and_training_kinds(self) -> None:
        srv = self.server()
        with mock.patch.object(worker_module.prewarm.Prewarm, "start") as start:
            self.worker(srv, gpu=None, prewarm_kernels=True)._start_prewarm()
            self.worker(srv, gpu={"name": "NVIDIA H100", "memory_gb": 80.0})._start_prewarm()
            self.worker(srv, gpu={"name": "NVIDIA H100", "memory_gb": 80.0}, prewarm_kernels=True, kinds=["import"])._start_prewarm()
            # A GPU from config with no CUDA device selected: cuda:0 may be another worker's.
            self.worker(srv, gpu={"name": "NVIDIA H100", "memory_gb": 80.0}, prewarm_kernels=True)._start_prewarm()
            start.assert_not_called()
            start.side_effect = OSError("no python")
            worker = self.worker(srv, gpu={"name": "NVIDIA H100", "memory_gb": 80.0}, prewarm_kernels=True)
            worker.prewarm_device = "cuda:0"
            with contextlib.redirect_stdout(io.StringIO()) as out:
                worker._start_prewarm()
        self.assertIn("GPU kernel prewarm did not start (no python)", out.getvalue())
        self.assertIsNone(worker._prewarm)
        self.assertTrue(worker_from_env({"GRAD_SERVER_URL": "http://x"}).prewarm_kernels)
        self.assertFalse(worker_from_env({"GRAD_SERVER_URL": "http://x", "GRAD_KERNEL_PREWARM": "0"}).prewarm_kernels)
        self.assertFalse(worker_from_env({"GRAD_SERVER_URL": "http://x", "GRAD_LOCAL_WORKER_MARKER": "/tmp/m"}).prewarm_kernels)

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

        def slow_log_event(path: str, payload: dict[str, Any], *, attempts: int = 1) -> dict[str, Any]:
            if path.endswith("/events") and payload.get("type") == "log" and "Ready to train" not in str(payload.get("message", "")):
                notice_entered.set()
                release_notice.wait(timeout=5.0)
            return orig_post(path, payload, attempts=attempts)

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

    def test_job_route_follows_the_token_on_each_request(self) -> None:
        base = "https://example.test/grad"
        path = "/v1/trainer-jobs/claim"
        registered = base + "/v1/workers/trainer-jobs/claim"
        client = ProtocolClient(base, FileToken(self.path))
        for token, expected in (("platform", base + path), ("gradwr_fixture", registered), ("platform", base + path)):
            self.path.write_text(token)
            with mock.patch.object(client._opener, "open", return_value=io.BytesIO(b"{}")) as send:
                client.post_json(path, {})
                request = send.call_args.args[0]
                self.assertEqual(request.full_url, expected)
                self.assertEqual(request.get_header("Authorization"), f"Bearer {token}")

        worker = worker_from_env({"GRAD_SERVER_URL": base, "GRAD_WORKER_TOKEN": "gradwr_fixture"})
        with mock.patch.object(worker.client._opener, "open", return_value=io.BytesIO(b'{"job":null}')) as send:
            self.assertIsNone(worker.claim())
            self.assertEqual(send.call_args.args[0].full_url, registered)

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
