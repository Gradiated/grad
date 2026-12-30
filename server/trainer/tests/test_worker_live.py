"""Live protocol test: TrainerWorker against a real grad-server process."""

from __future__ import annotations

import hashlib
import json
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from unittest import mock

from fixtures.live_server import LiveServer, http as _http, http_json, wait_for_import
from fixtures.stub_runners import StubRunner

from grad_trainer.worker import FileToken, ServerUnreachable, TrainerWorker, WorkerAuthError


class LiveWorkerTest(unittest.TestCase):
    def test_worker_trains_and_publishes_artifact_against_live_server(self) -> None:
        server = LiveServer(self)
        base = server.base
        tmp_dir = server.dir
        try:
            records = [
                {
                    "session_id": f"s{i}",
                    "messages": [
                        {"role": "user", "content": f"q{i}"},
                        {"role": "assistant", "content": f"a{i}"},
                    ],
                }
                for i in range(8)
            ]
            _http(f"{base}/v1/datasets/live/records", "POST", {"records": records})
            status, body, _ = _http(
                f"{base}/v1/runs",
                "POST",
                {
                    "dataset": "live",
                    "name": "live-sft",
                    "recipe": {
                        "kind": "sft",
                        "model": "test/tiny-qwen3",
                        "batch_size": 1,
                    },
                },
            )
            self.assertEqual(status, 202)
            run_id = json.loads(body)["id"]

            with self.assertRaises(WorkerAuthError) as rejected:
                TrainerWorker(server_url=base, workdir=tmp_dir / "unauthenticated").claim()
            self.assertEqual(rejected.exception.status, 401)

            runner = StubRunner(steps=3, checkpoint_at=2)
            worker = TrainerWorker(
                server_url=base,
                api_key=server.trainer_key,
                worker_id="live-worker",
                workdir=tmp_dir / "work",
                recipe_runner_factory=lambda _kind: runner,
                recipes=["sft"],
            )
            result = worker.run_once()
            self.assertIsNotNone(result)
            self.assertEqual(len(runner.calls[0]["records"]), 8)

            _, body, _ = _http(f"{base}/v1/runs/{run_id}")
            run = json.loads(body)
            self.assertEqual(run["status"], "completed")
            self.assertGreater(run["cost_usd"], 0)
            artifact_id = run["artifact_id"]

            _, body, _ = _http(
                f"{base}/v1/artifacts/{urllib.request.quote(artifact_id)}"
            )
            artifact = json.loads(body)
            _, blob, headers = _http(
                f"{base}/v1/artifacts/{urllib.request.quote(artifact_id)}/download"
            )
            self.assertEqual(hashlib.sha256(blob).hexdigest(), artifact["sha256"])
            self.assertEqual(
                {k.lower(): v for k, v in headers.items()}.get("x-artifact-sha256"),
                artifact["sha256"],
            )

            _, body, _ = _http(f"{base}/v1/runs/{run_id}/checkpoints")
            self.assertEqual([c["step"] for c in json.loads(body)["data"]], [2])
        except Exception:
            print(server.log_tail())
            raise

    def test_cancel_during_final_replay_preserves_phase_and_usage(self) -> None:
        server = LiveServer(self)
        api = f"{server.base}/v1"
        http_json(f"{api}/datasets/live/records", "POST", {"records": [
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
        ]})
        run = http_json(f"{api}/runs", "POST", {
            "dataset": "live", "name": "replay",
            "recipe": {"kind": "sft", "model": "test/tiny-qwen3", "batch_size": 1},
        })
        url = f"{api}/runs/{run['id']}"
        worker = TrainerWorker(
            server_url=server.base, api_key=server.trainer_key, worker_id="live-worker",
            workdir=server.dir / "work", recipes=["sft"],
            recipe_runner_factory=lambda _: StubRunner(steps=2, checkpoint_at=None),
        )
        post = worker._post
        phases = []

        def outage(state, action, payload, **kwargs):
            if action == "progress":
                if not state.completing:
                    raise ServerUnreachable("offline")
                phases.append(http_json(url)["phase"])
                if payload["metric"]["step"] == 2:
                    http_json(f"{url}/cancel", "POST", {})
            return post(state, action, payload, **kwargs)

        with mock.patch.object(worker, "_post", side_effect=outage):
            result = worker.run_once()
        self.assertEqual(phases, ["completing", "completing"])
        self.assertEqual(result["status"], "cancelled")
        saved = http_json(url)
        self.assertEqual(saved["tokens_processed"], 200)
        self.assertIsNone(saved["artifact_id"])

    def test_import_file_and_push_produce_identical_stored_records_and_render(self) -> None:
        server = LiveServer(self)
        base = server.base
        tmp_dir = server.dir
        try:
            records = [
                {
                    "id": "trace-tool-1",
                    "messages": [
                        {"role": "user", "content": "What is 20 + 13?"},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "calc", "arguments": '{"a": 20, "b": 13}'},
                                }
                            ],
                            "train": False,
                        },
                        {
                            "role": "tool",
                            "tool_call_id": "call_1",
                            "name": "calc",
                            "content": "33",
                        },
                        {
                            "role": "assistant",
                            "content": "<think>The calculator returned 33.</think>33",
                        },
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "calc", "description": "Add two numbers"},
                        }
                    ],
                    "expected_output": "33",
                }
            ]
            status, _, _ = _http(f"{base}/v1/datasets/pushed/records", "POST", {"records": records})
            self.assertEqual(status, 200)

            payload = ("\n".join(json.dumps(r) for r in records) + "\n").encode("utf-8")
            sha256 = hashlib.sha256(payload).hexdigest()
            status, body, _ = _http(
                f"{base}/v1/uploads",
                "POST",
                {
                    "purpose": "dataset_import",
                    "filename": "traces.jsonl",
                    "size_bytes": len(payload),
                    "sha256": sha256,
                },
            )
            self.assertEqual(status, 201)
            ticket = json.loads(body)
            req = urllib.request.Request(
                ticket["url"],
                data=payload,
                method=ticket["method"],
                headers=ticket["headers"],
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                self.assertIn(resp.status, (200, 201, 204))

            status, body, _ = _http(
                f"{base}/v1/datasets/imported/imports",
                "POST",
                {
                    "source": {"kind": "upload", "upload_id": ticket["upload_id"], "format": "jsonl"},
                    "connector": "auto",
                },
            )
            self.assertEqual(status, 202)
            import_id = json.loads(body)["id"]

            worker = TrainerWorker(
                server_url=base,
                api_key=server.trainer_key,
                worker_id="import-worker",
                workdir=tmp_dir / "work-import",
                kinds=["import"],
            )
            self.assertIsNotNone(worker.run_once())

            imported = wait_for_import(f"{base}/v1/imports/{import_id}")
            self.assertEqual(imported["status"], "completed", imported)
            self.assertEqual(imported["dataset_version"], 1)

            _, pushed_body, _ = _http(f"{base}/v1/datasets/pushed/records")
            _, imported_body, _ = _http(f"{base}/v1/datasets/imported/records")
            pushed_records = json.loads(pushed_body)["data"]
            imported_records = json.loads(imported_body)["data"]
            self.assertEqual(imported_records, pushed_records)
            self.assertIs(imported_records[0]["messages"][1]["train"], False)
            self.assertEqual(imported_records[0]["messages"][2]["name"], "calc")

            render_req = {
                "model": "qwen/qwen3.5-9b",
                "train_on": "all_assistant",
                "thinking": "on",
            }
            p_status, p_render, _ = _http(f"{base}/v1/datasets/pushed/render", "POST", render_req)
            i_status, i_render, _ = _http(f"{base}/v1/datasets/imported/render", "POST", render_req)
            self.assertEqual(p_status, 200)
            self.assertEqual(i_status, 200)
            p_ex = json.loads(p_render)["examples"]
            i_ex = json.loads(i_render)["examples"]
            self.assertEqual(i_ex, p_ex)
            trained_text = "".join(s["text"] for s in i_ex[0]["spans"] if s["trained"])
            self.assertIn("The calculator returned 33.", trained_text)
            self.assertIn("33<|im_end|>", trained_text)
        except Exception:
            print(server.log_tail())
            raise


class LiveLeaseTokenTest(unittest.TestCase):
    """GRAD_WORKER_AUTH=lease end to end: the orchestrator mints a token on the internal
    port, a worker trains with it from GRAD_WORKER_TOKEN_FILE, revoking it locks the worker out."""

    def test_mint_train_revoke(self) -> None:
        server = LiveServer(self, auth="api_key")
        base, internal = server.base, server.info["internal_url"]
        admin = {"Authorization": f"Bearer {server.info['api_key']}"}
        orchestrator = {"Authorization": f"Bearer {server.info['orchestrator_key']}"}
        try:
            expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
            status, body, headers = _http(
                f"{internal}/internal/v1/worker-tokens",
                "POST",
                {"host_id": "live-host", "lease_id": "lease-live", "kinds": ["train"], "gpu_memory_gb": 80, "expires_at": expires},
                headers=orchestrator,
            )
            self.assertEqual(status, 201)
            self.assertEqual({k.lower(): v for k, v in headers.items()}.get("cache-control"), "no-store")
            token_file = server.dir / "worker-token"
            token_file.write_text(json.loads(body)["token"] + "\n")

            # The public port has no internal routes, whatever the key.
            with self.assertRaises(urllib.error.HTTPError) as public:
                _http(f"{base}/internal/v1/worker-tokens", "POST", {}, headers=orchestrator)
            self.assertEqual(public.exception.code, 404)

            records = [
                {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}
                for i in range(4)
            ]
            _http(f"{base}/v1/datasets/lease/records", "POST", {"records": records}, headers=admin)
            _, body, _ = _http(
                f"{base}/v1/runs",
                "POST",
                {"dataset": "lease", "name": "lease-sft", "recipe": {"kind": "sft", "model": "test/tiny-qwen3", "batch_size": 1}},
                headers=admin,
            )
            run_id = json.loads(body)["id"]

            worker = TrainerWorker(
                server_url=base,
                api_key=FileToken(token_file),
                worker_id="live-host",
                workdir=server.dir / "work",
                recipe_runner_factory=lambda _kind: StubRunner(steps=2, checkpoint_at=None),
                recipes=["sft"],
                kinds=["train"],
                gpu=None,
            )
            self.assertIsNotNone(worker.run_once())
            _, body, _ = _http(f"{base}/v1/runs/{run_id}", headers=admin)
            self.assertEqual(json.loads(body)["status"], "completed")

            _, body, _ = _http(f"{internal}/internal/v1/worker-tokens/lease-live", "DELETE", headers=orchestrator)
            self.assertEqual(json.loads(body), {"lease_id": "lease-live", "revoked": 1})
            with self.assertRaises(WorkerAuthError) as rejected:
                worker.claim()
            self.assertEqual(rejected.exception.status, 401)
        except Exception:
            print(server.log_tail())
            raise


if __name__ == "__main__":
    unittest.main()
