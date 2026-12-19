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
    "rl_mcp_http_agent.py",
    "on_policy_distillation.py",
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
