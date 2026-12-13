"""The trainer's structured JSON logs: fields, job context, stacks, redaction."""

from __future__ import annotations

import contextlib
import io
import json
import logging
import unittest
import warnings

from grad_trainer import logs


def _lines(out: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]


class LogsTests(unittest.TestCase):
    def test_lines_are_json_with_level_component_and_context(self) -> None:
        logs.set_worker(worker_id="w-1")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with logs.job_context(job_id="run_1", kind="train", attempt=2, run_id="run_1", workspace_id="ws_a"):
                logs.log("info", "claimed", step=None, recipe_kind="sft")
            logs.log("warn", "idle")
        first, second = _lines(out)
        self.assertEqual(first["level"], "info")
        self.assertEqual(first["component"], "trainer")
        self.assertEqual(first["msg"], "claimed")
        self.assertEqual(
            {k: first[k] for k in ("worker_id", "job_id", "kind", "attempt", "run_id", "workspace_id", "recipe_kind")},
            {"worker_id": "w-1", "job_id": "run_1", "kind": "train", "attempt": 2, "run_id": "run_1",
             "workspace_id": "ws_a", "recipe_kind": "sft"},
        )
        self.assertNotIn("step", first)  # None fields are left out
        self.assertTrue(first["time"].endswith("Z"))
        self.assertEqual(second["worker_id"], "w-1")
        self.assertNotIn("job_id", second)  # the job context ended

    def test_exc_adds_the_error_and_its_stack(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                raise ValueError("bad shard")
            except ValueError:
                logs.log("error", "job failed", exc=True)
        (line,) = _lines(out)
        self.assertEqual(line["error"], "bad shard")
        self.assertEqual(line["error_type"], "ValueError")
        self.assertIn("Traceback (most recent call last)", line["stack"])

    def test_credentials_are_masked(self) -> None:
        import base64

        key = "grad_" + "ab" * 24
        basic = base64.b64encode(b"user:secret").decode()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            logs.log(
                "warn",
                f"PUT 'https://s3/x?X-Amz-Signature=deadbeef&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE/1' "
                f"with Bearer {key} Basic {basic} "
                "and gradwt_abcdefghijklmnopqrstuvwxyz0123 and hf_abcdefghijklmnopqrstuvwxyz "
                "and lsv2_pt_abcdefghijklmnopqrstuv and phx_abcdefghijklmnopqrstuv "
                "and postgres://grad:s3cr3tpass@db.internal:5432/grad",
            )
        text = out.getvalue()
        for secret in (
            "deadbeef",
            "AKIAIOSFODNN7EXAMPLE",
            key,
            basic,
            "gradwt_abcdefghij",
            "hf_abcdefghijkl",
            "lsv2_pt_abcdefghij",
            "phx_abcdefghijkl",
            "s3cr3tpass",
        ):
            self.assertNotIn(secret, text)
        self.assertIn("postgres://grad:***@db.internal:5432/grad", text)
        # Metric and table names are not credentials.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            logs.log("info", "grad_job_oldest_queued_age_seconds grad_schema_migrations")
        self.assertIn("grad_job_oldest_queued_age_seconds grad_schema_migrations", out.getvalue())

    def test_worker_and_session_scrub_outbound_errors(self) -> None:
        import base64
        from unittest import mock

        from grad_trainer import session, worker

        basic = base64.b64encode(b"user:secret").decode()
        err_msg = (
            "GET 'https://s3/bucket/x?X-Amz-Signature=supersecret99' failed: "
            f"Authorization Basic {basic} hf_secretvalue1234567890 "
            "postgres://grad:dbpass@pg:5432/grad"
        )
        op_err = session.failed_op("forward", RuntimeError(err_msg), device=mock.Mock(type="cpu"))
        for secret in ("supersecret99", basic, "hf_secretvalue1234567890", "dbpass"):
            self.assertNotIn(secret, op_err["message"])

        posted: list[tuple[str, dict]] = []
        w = worker.TrainerWorker(server_url="http://127.0.0.1:9", api_key="k")
        w._post = lambda st, suffix, payload, **kw: posted.append((suffix, payload)) or {}  # type: ignore[method-assign]
        st = worker._JobState(job_id="j1", kind="train", attempt=1)
        w._note(st, "warning", err_msg)
        w._hand_back(st, error=err_msg)
        with self.assertRaises(worker.LeaseLost):
            w._complete(st, {"status": "failed", "error": err_msg})
        retry = worker._JobState(job_id="j1", kind="train", attempt=2)
        w._complete(retry, {"status": "failed", "error": err_msg})
        self.assertEqual([s for s, _ in posted], ["events", "complete", "complete"])
        for _, body in posted:
            text = str(body.get("message") or body.get("error") or "")
            for secret in ("supersecret99", basic, "hf_secretvalue1234567890", "dbpass"):
                self.assertNotIn(secret, text)

    def test_install_routes_library_logging_and_warnings(self) -> None:
        root = logging.getLogger()
        saved = (list(root.handlers), root.level)
        self.addCleanup(lambda: (root.handlers.clear(), root.handlers.extend(saved[0]), root.setLevel(saved[1])))
        self.addCleanup(logging.captureWarnings, False)
        logs.install()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            logging.getLogger("some_library.loading").warning("weights %s not used", "lm_head")
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                warnings.warn("deprecated knob")
        lines = _lines(out)
        library = next(line for line in lines if line["msg"] == "weights lm_head not used")
        self.assertEqual(library["level"], "warn")
        self.assertEqual(library["logger"], "some_library.loading")
        self.assertTrue(any("deprecated knob" in line["msg"] for line in lines))

    def test_hugging_face_hub_warnings_are_json_only(self) -> None:
        try:
            import huggingface_hub.utils.logging  # noqa: F401
        except ImportError:
            self.skipTest("huggingface_hub is not installed")
        root, hub = logging.getLogger(), logging.getLogger("huggingface_hub")
        saved = (list(root.handlers), root.level, list(hub.handlers))
        self.addCleanup(lambda: (root.handlers.clear(), root.handlers.extend(saved[0]), root.setLevel(saved[1])))
        self.addCleanup(lambda: (hub.handlers.clear(), hub.handlers.extend(saved[2])))
        self.addCleanup(logging.captureWarnings, False)
        logs.install()
        # Its own handler wrote a raw line to the stderr it saw at import.
        self.assertEqual(hub.handlers, [])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            logging.getLogger("huggingface_hub.utils._http").warning("unauthenticated requests to the HF Hub")
        self.assertEqual([line["msg"] for line in _lines(out)], ["unauthenticated requests to the HF Hub"])


if __name__ == "__main__":
    unittest.main()
