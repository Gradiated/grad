"""Exercise the CLI runtime protocol with real local state and a deterministic recipe."""

import hashlib
import io
import json
import os
from contextlib import chdir, redirect_stderr
from unittest.mock import patch

from fixtures.stub_runners import StubRunner
from helpers import TempDirCase

from grad_trainer import direct
from grad_trainer.bundles import read_artifact_bundle
from grad_trainer.runner_types import Budget


class ExecutionTests(TempDirCase):
    def setUp(self) -> None:
        self.root = self.tmpdir()
        self.records = self.root / "records.json"
        self.records.write_text('[{"prompt":"q","completion":"a"}]')
        self.config = {"recipe_kind": "sft", "model": "qwen/qwen3-0.6b"}
        self.output = io.StringIO()

    def invoke(self, runner: StubRunner, **args) -> None:
        request = {"records_path": str(self.records), **args}
        with (
            chdir(self.root),
            patch.dict(os.environ, GRAD_TRAINER_DEVICE="cpu"),
            patch("sys.stdin", io.StringIO(json.dumps(request))),
            patch("grad_trainer.recipes.get_recipe_runner", return_value=runner),
            redirect_stderr(io.StringIO()),
        ):
            direct._run(self.output)

    def test_host_workers_default_to_batch_and_interactive_and_honor_explicit_kinds(self):
        for action, expected in (("worker", "train,trainer"), ("local_worker", "train,trainer,import")):
            for override in ("", "trainer"):
                with self.subTest(action=action, override=override), patch.dict(os.environ, GRAD_WORKER_KINDS=override):
                    with patch("grad_trainer.worker.main", side_effect=lambda: self.assertEqual(
                        os.environ["GRAD_WORKER_KINDS"], override or expected
                    )) as main:
                        self.invoke(StubRunner(), action=action, url="http://localhost", key="test", s3_port=8080)
                        main.assert_called_once()

    def test_interrupted_run_resumes_from_last_complete_checkpoint_and_exports(self) -> None:
        args = {"action": "train", "resolved": {"resolved_config": self.config, "warnings": []}, "plan": False}
        with self.assertRaisesRegex(SystemExit, "Training ended with status cancelled"):
            self.invoke(StubRunner(checkpoint_at=(1, 2), status="cancelled"), **args)
        self.assertEqual(self.output.getvalue(), "")
        (previous,) = (self.root / ".grad/runs").iterdir()
        self.assertEqual((previous / "latest").read_text(), "2")
        self.assertFalse((previous / "checkpoint-1").exists())
        self.assertFalse((previous / "artifact.grad.tar.gz").exists())

        runner = StubRunner(checkpoint_at=4)
        self.invoke(runner, **args, resume=str(previous), export="peft_dir")
        self.assertEqual(runner.calls[0]["resume"].step, 2)
        self.assertEqual(runner.calls[0]["resume_files"], ["adapter_config.json", "adapter_model.safetensors"])
        result = json.loads(self.output.getvalue())
        bundle = self.root / result["artifact"]
        self.assertEqual(result["sha256"], hashlib.sha256(bundle.read_bytes()).hexdigest())
        self.assertEqual(result["format"], "peft_lora")
        self.assertTrue((self.root / result["export"] / "adapter_model.safetensors").is_file())
        self.assertFalse((bundle.parent / "latest").exists())
        self.assertFalse((bundle.parent / "checkpoint-4").exists())
        self.assertTrue((previous / "checkpoint-2").exists())

    def test_queued_execution_streams_only_metrics_and_preserves_run_identity(self) -> None:
        self.invoke(
            StubRunner(checkpoint_at=None),
            action="execute",
            config=self.config,
            directory=str(self.root),
            run_id="run_queued",
        )
        lines = self.output.getvalue().splitlines()
        self.assertEqual([json.loads(line)["step"] for line in lines], [1, 2, 3])
        self.assertEqual(lines, (self.root / "metrics.jsonl").read_text().splitlines())
        manifest, _ = read_artifact_bundle(self.root / "artifact.grad.tar.gz")
        self.assertEqual(manifest["provenance"]["run_id"], "run_queued")

    def test_queued_budget_stop_has_a_distinct_exit_and_no_artifact(self) -> None:
        runner = StubRunner(checkpoint_at=None, status="stopped_budget")
        with self.assertRaises(SystemExit) as stopped:
            self.invoke(
                runner,
                action="execute",
                config=self.config,
                directory=str(self.root),
                run_id="run_budget",
                max_cost_usd=1.5,
                price=10,
            )
        self.assertEqual(stopped.exception.code, 42)
        self.assertEqual(runner.calls[0]["budget"], Budget(1.5, 10))
        self.assertFalse((self.root / "artifact.grad.tar.gz").exists())

    def test_plan_rejects_nf4_on_cpu_before_creating_a_run(self) -> None:
        self.config["adapter"] = {"quantization": "nf4"}
        with self.assertRaisesRegex(SystemExit, "QLoRA requires a CUDA device"):
            self.invoke(
                StubRunner(),
                action="train",
                plan=True,
                resolved={"resolved_config": self.config, "warnings": []},
            )
        self.assertFalse((self.root / ".grad").exists())

    def test_direct_training_retries_once_with_halved_micro_batch_on_oom(self) -> None:
        args = {"action": "train", "resolved": {"resolved_config": self.config, "warnings": []}, "plan": False}
        runner = StubRunner(checkpoint_at=None, oom_runs=1)
        with patch("grad_trainer.direct.release_gpu_memory") as release:
            self.invoke(runner, **args)
        release.assert_called_once_with()
        self.assertEqual(len(runner.calls), 2)
        self.assertIsNone(runner.calls[0]["config"].get("micro_batch_tokens"))
        self.assertEqual(runner.calls[1]["config"]["micro_batch_tokens"], 8192)
        result = json.loads(self.output.getvalue())
        self.assertTrue((self.root / result["artifact"]).is_file())

    def test_direct_training_fails_after_second_oom_and_does_not_retry_below_floor_or_queued(self) -> None:
        args = {"action": "train", "resolved": {"resolved_config": self.config, "warnings": []}, "plan": False}
        runner = StubRunner(checkpoint_at=None, oom_runs=2)
        with self.assertRaisesRegex(SystemExit, "already retried with micro_batch_tokens halved"):
            self.invoke(runner, **args)
        self.assertEqual(len(runner.calls), 2)

        low_config = {**self.config, "micro_batch_tokens": 1024}
        low_runner = StubRunner(checkpoint_at=None, oom_runs=1)
        with self.assertRaisesRegex(SystemExit, "micro_batch_tokens=1024"):
            self.invoke(low_runner, action="train", resolved={"resolved_config": low_config, "warnings": []}, plan=False)
        self.assertEqual(len(low_runner.calls), 1)

        queued_runner = StubRunner(checkpoint_at=None, oom_runs=1)
        with self.assertRaisesRegex(SystemExit, "micro_batch_tokens=16384"):
            self.invoke(queued_runner, action="execute", config=self.config, directory=str(self.root), run_id="run_q")
        self.assertEqual(len(queued_runner.calls), 1)
