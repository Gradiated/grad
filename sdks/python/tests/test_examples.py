"""Compile, import, --help, and --dry-run smoke tests for all curated cookbook recipes in examples/."""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

import _fakes  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES_DIR = REPO_ROOT / "examples"
SDK_DIR = REPO_ROOT / "sdks" / "python"

RECIPES = [
    "rl_math.py",
    "rl_tools_calculator.py",
    "rl_mcp_agent.py",
    "on_policy_distillation.py",
    "multi_teacher_on_policy_distillation.py",
    "preference_dpo.py",
    "proxy_coding_agent.py",
    "vlm_multimodal.py",
    "rl_numerics_check.py",
    "byo_eval_python.py",
    "gepa_prompt_opt.py",
]


class ExamplesTests(unittest.TestCase):
    def test_readme_and_all_recipes_exist_and_parse(self) -> None:
        readme = EXAMPLES_DIR / "README.md"
        self.assertTrue(readme.is_file(), f"Missing {readme}")
        readme_text = readme.read_text(encoding="utf-8")
        for name in RECIPES:
            path = EXAMPLES_DIR / name
            self.assertTrue(path.is_file(), f"Missing recipe {path}")
            self.assertIn(name, readme_text, f"{name} not listed in examples/README.md")
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            compile(tree, str(path), "exec")

    def test_all_recipes_import_and_dry_run(self) -> None:
        for name in RECIPES:
            path = EXAMPLES_DIR / name
            with self.subTest(recipe=name):
                spec = importlib.util.spec_from_file_location(f"grad_example_{path.stem}", path)
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                self.assertTrue(callable(getattr(mod, "run_dry_run", None)))
                result = mod.run_dry_run()
                self.assertIsInstance(result, dict)
                self.assertTrue(result)

    def test_multi_teacher_routes_student_tokens_and_exports_once(self) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from test_distillation import _FakeTrainer, _Resolved

        with patch.object(sys, "path", [str(EXAMPLES_DIR), *sys.path]):
            import multi_teacher_on_policy_distillation as example

        config = example.load_config(example.EXAMPLE)
        client = Mock()
        student = _FakeTrainer()
        student.wait_ready = Mock()
        student.export = Mock(return_value=_Resolved(SimpleNamespace(ref="generalist@v1")))
        sessions = {"shared-base": student}
        artifacts = {}
        for index, (name, domain) in enumerate(config["domains"].items()):
            ref = domain["teacher"]
            artifact = SimpleNamespace(ref=ref, base_model="shared-base", format="peft_lora")
            artifacts[ref] = artifact
            expert = _FakeTrainer(name)
            expert.wait_ready = Mock()
            expert.teacher_lp_fn = lambda tokens, *_args, lp=-0.1 * (index + 1): [lp] * len(tokens)
            sessions[ref] = expert

        client.artifacts.get.side_effect = artifacts.__getitem__
        client.trainers.create.side_effect = lambda model, **kw: nullcontext(
            sessions[model.ref if kw.get("mode") == "sample" else model]
        )
        result = example.consolidate(
            client, config, output="generalist", epochs=1, batch_size=2, max_tokens=8, session_budget=1,
        )

        self.assertEqual(result, "generalist@v1")
        self.assertEqual(student.step, 2)
        student.export.assert_called_once_with(name="generalist")
        rollouts = [c["prompts"] for c in student.sample_calls if c["temperature"] == 1.0]
        self.assertEqual(len(rollouts), len(config["domains"]))
        for i, domain in enumerate(config["domains"].values()):
            self.assertEqual([p["messages"][0]["content"] for p in rollouts[i]], domain["prompts"])
            expert = sessions[domain["teacher"]]
            self.assertEqual(len(expert.forward_calls), 1)
            call = expert.forward_calls[0]
            self.assertEqual(call["weights"], "current")
            self.assertEqual(expert.optim_calls, [])
            batch = student.fb_calls[i]["data"]
            self.assertEqual([d.tokens for d in call["data"]], [d.tokens for d in batch])
            self.assertAlmostEqual(batch[0].advantages[-1], -0.1 * (i + 1) - (-0.3))

    def test_all_recipes_cli_help(self) -> None:
        env = dict(os.environ)
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{SDK_DIR}{os.pathsep}{existing}" if existing else str(SDK_DIR)
        for name in RECIPES:
            path = EXAMPLES_DIR / name
            with self.subTest(recipe=name):
                proc = subprocess.run(
                    [sys.executable, str(path), "--help"],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"--help failed for {name}: {proc.stderr}")
                self.assertIn("--dry-run", proc.stdout)


if __name__ == "__main__":
    unittest.main()
