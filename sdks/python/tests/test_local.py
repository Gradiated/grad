"""Direct Python training uses the installed CLI, with no API client or profile."""

from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import _fakes  # noqa: F401

from grad import GradConfigError, GradError, Plan, Record, adapters, local, splits
from grad.recipes import SFTRecipe

PLAN = {
    "device": {"id": "cuda:1", "name": "Local GPU", "memory_gib": 16.0},
    "resolved_config": {"recipe_kind": "sft", "adapter": {"kind": "lora", "quantization": "nf4"}},
    "estimated_steps": 1,
    "estimated_tokens": 23,
}
BUNDLE = {"artifact": ".grad/runs/a/model.tar.gz", "format": "peft_lora", "sha256": "a" * 64}


def success(data: dict) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess([], 0, stdout=json.dumps({"ok": True, "data": data}).encode())


class LocalTests(unittest.TestCase):
    def test_plan_discards_durations_from_older_cli(self) -> None:
        old = {**PLAN, "estimated_duration_s": 42, "local_plan": {"estimated_seconds": 18, "engine": "mlx"}}
        with patch("grad.local.subprocess.run", return_value=success(old)):
            plan = local.plan("train.jsonl", name="hello", recipe=SFTRecipe())
        self.assertNotIn("Duration", str(plan))
        self.assertEqual(plan.estimated_duration_s, 0)
        self.assertEqual(plan.raw["estimated_duration_s"], 0)
        self.assertEqual(plan.raw["local_plan"], {"estimated_seconds": None, "engine": "mlx"})

    def test_plan_passes_private_records_recipe_and_split(self) -> None:
        recipe = SFTRecipe(adapter=adapters.LoRA(rank=8), split=splits.ByGroup(0.15))
        rows = [Record(prompt="What is π?", completion="3.14"), {"prompt": "More?", "completion": "3.14159"}]
        requests = []

        def fake(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            self.assertEqual(args[:4], ["grad", "train", "--local", "--json"])
            self.assertIn("--plan", args)
            self.assertIn("--device=cuda:1", args)
            self.assertIn("--qlora", args)
            self.assertNotIn("3.14159", " ".join(args))
            self.assertNotIn("shell", kwargs)
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
            request = Path(args[args.index("-f") + 1])
            requests.append(request)
            if os.name == "posix":
                self.assertEqual(request.parent.stat().st_mode & 0o077, 0)
            body = json.loads(request.read_text(encoding="utf-8"))
            self.assertEqual(body["recipe"], recipe.to_spec())
            self.assertEqual(body["split"], {"strategy": "by_group", "eval_fraction": 0.15})
            lines = Path(body["dataset"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(line) for line in lines], [rows[0].to_dict(), rows[1]])
            return success(PLAN)

        with patch("grad.local.subprocess.run", side_effect=fake):
            plan = local.plan(iter(rows), name="hello", recipe=recipe, device="cuda:1", qlora=True)
        self.assertIsInstance(plan, Plan)
        self.assertEqual(plan.device.id, "cuda:1")
        self.assertEqual(plan.estimated_steps, 1)
        self.assertIn("cuda:1 · Local GPU · 16 GiB", str(plan))
        self.assertIn("QLoRA", str(plan))
        queued = Plan.from_api({**PLAN, "warnings": ["Local training on Apple Metal (mps)."]})
        self.assertIn("Apple Metal (mps)", str(queued))
        self.assertNotIn("Automatic", str(queued))
        self.assertFalse(requests[0].parent.exists())

    def test_train_forwards_paths_and_returns_absolute_paths(self) -> None:
        for dataset in (Path("my train.jsonl"), "hf://org/data@main"):
            def fake(args: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
                self.assertNotIn("--plan", args)
                self.assertNotIn("--qlora", args)
                self.assertIn("--export=peft_dir", args)
                self.assertNotIn(str(dataset), args)
                body = json.loads(Path(args[args.index("-f") + 1]).read_text(encoding="utf-8"))
                self.assertEqual(body["dataset"], str(dataset))
                self.assertEqual(body["split"], {"strategy": "random", "seed": 5})
                return success({**BUNDLE, "export": ".grad/runs/a/peft_dir"})

            with self.subTest(dataset=dataset), patch("grad.local.subprocess.run", side_effect=fake):
                run = local.train(dataset, name="hello", recipe={"kind": "sft"}, split=splits.Random(seed=5), export="peft_dir")
            self.assertEqual(run.artifact, Path(BUNDLE["artifact"]).absolute())
            self.assertEqual(run.export, Path(".grad/runs/a/peft_dir").absolute())
            self.assertEqual(run.sha256, BUNDLE["sha256"])
            self.assertEqual(run.raw["artifact"], BUNDLE["artifact"])

    def test_resume_uses_the_same_local_command(self) -> None:
        previous = Path(".grad/runs/run_previous")
        with patch("grad.local.subprocess.run", return_value=success(BUNDLE)) as call:
            run = local.train("train.jsonl", name="hello", recipe=SFTRecipe(), resume=previous)
        args = call.call_args.args[0]
        self.assertIn("--local", args)
        self.assertIn(f"--resume={previous}", args)
        self.assertIsNone(run.export)

    def test_local_failures_never_retry_as_managed_runs(self) -> None:
        requests = []

        def failure(args: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
            requests.append(Path(args[args.index("-f") + 1]))
            error = {"code": "usage_error", "message": "Unsupported model"}
            return subprocess.CompletedProcess([], 2, stdout=json.dumps({"ok": False, "error": error}).encode())

        with patch("grad.local.subprocess.run", side_effect=failure):
            with self.assertRaisesRegex(GradError, "Unsupported model") as ctx:
                local.train([Record(prompt="hello")], name="hello", recipe=SFTRecipe())
        self.assertEqual(ctx.exception.code, "usage_error")
        self.assertEqual(len(requests), 1)
        self.assertFalse(requests[0].parent.exists())

    def test_invalid_inputs_fail_before_invoking_cli(self) -> None:
        with patch("grad.local.subprocess.run") as run:
            with self.assertRaises(TypeError):
                local.train({"prompt": "raw"}, name="hello", recipe=SFTRecipe())
            with self.assertRaises(ValueError):
                local.plan("a.jsonl", name="hello", recipe={"kind": "sft", "typo": 1})
            run.assert_not_called()

    def test_missing_cli_and_invalid_envelopes(self) -> None:
        with patch("grad.local.subprocess.run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(GradConfigError, "PATH"):
                local.plan("a.jsonl", name="hello", recipe=SFTRecipe())
        for result in (success({}), success(BUNDLE), subprocess.CompletedProcess([], 1, stdout=b"raw contents")):
            with self.subTest(result=result), patch("grad.local.subprocess.run", return_value=result):
                with self.assertRaises(GradError) as ctx:
                    local.plan("a.jsonl", name="hello", recipe=SFTRecipe())
                self.assertEqual(ctx.exception.code, "invalid_response")
                self.assertNotIn("raw contents", str(ctx.exception))
