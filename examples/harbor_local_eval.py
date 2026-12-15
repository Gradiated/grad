"""Push, load, verify, and evaluate a Harbor environment locally with Docker.

Prerequisites:
  1. Docker running locally.
  2. For registry push/load/eval (omit --dry-run):
       grad local up -d
       export GRADIATED_PROFILE=local
       export INFERENCE_URL=http://127.0.0.1:8000/v1

CLI equivalent:
  grad envs init fix-greeting
  grad envs verify ./fix-greeting --oracle --check-baseline
  grad envs push ./fix-greeting --name fix-greeting
  grad envs pull fix-greeting@v1 --out ./pulled-fix-greeting
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

from grad import DockerProvider, Grad, HarborEnvironment, policies


def _write_sample_harbor_task(root: Path) -> Path:
    task_dir = root / "fix-greeting"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "solution").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)

    (task_dir / "task.toml").write_text(
        'version = "1.0"\n\n'
        '[metadata]\nname = "fix-greeting"\n\n'
        "[agent]\ntimeout_sec = 300\n\n"
        "[verifier]\ntimeout_sec = 120\n\n"
        '[environment]\ncpus = 1\nmemory_mb = 1024\nallow_internet = false\nworkdir = "/workspace"\n',
        encoding="utf-8",
    )
    (task_dir / "instruction.md").write_text(
        "Update `/workspace/greet.py` so `greet('world')` returns `'hello, world!'`.\n",
        encoding="utf-8",
    )
    (task_dir / "environment" / "Dockerfile").write_text(
        "FROM python:3.12-slim\n"
        "WORKDIR /workspace\n"
        "RUN printf 'def greet(name: str) -> str:\\n    return name\\n' > /workspace/greet.py\n",
        encoding="utf-8",
    )
    solve_sh = task_dir / "solution" / "solve.sh"
    solve_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "printf 'def greet(name: str) -> str:\\n    return f\"hello, {name}!\"\\n' > /workspace/greet.py\n",
        encoding="utf-8",
    )
    os.chmod(solve_sh, 0o755)
    test_sh = task_dir / "tests" / "test.sh"
    test_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "mkdir -p /logs/verifier\n"
        'if python3 -c "import sys; sys.path.insert(0, \'/workspace\'); import greet; assert greet.greet(\'world\') == \'hello, world!\'"; then\n'
        '  printf \'{"reward": 1.0, "scores": {"greet": 1.0}}\\n\' > /logs/verifier/reward.json\n'
        "else\n"
        '  printf \'{"reward": 0.0, "scores": {"greet": 0.0}}\\n\' > /logs/verifier/reward.json\n'
        "  exit 1\n"
        "fi\n",
        encoding="utf-8",
    )
    os.chmod(test_sh, 0o755)
    return task_dir


def run_dry_run() -> dict[str, Any]:
    """Validate Harbor task loading and local DockerProvider wiring offline."""
    with tempfile.TemporaryDirectory() as tmp:
        task_dir = _write_sample_harbor_task(Path(tmp))
        env = HarborEnvironment.from_source(task_dir, provider=DockerProvider())
        return {
            "tasks": sorted(env.harbor_tasks),
            "provider": env.provider.name,
            "max_turns": env.max_turns,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Push a Harbor environment to the registry and evaluate it locally with DockerProvider."
    )
    parser.add_argument("--path", type=Path, default=None, help="Existing Harbor task or suite directory.")
    parser.add_argument("--name", default="harbor-fix-greeting", help="Registered environment name.")
    parser.add_argument("--models", nargs="+", default=["qwen/qwen3-8b"], help="Models to evaluate.")
    parser.add_argument(
        "--inference-url",
        default=os.environ.get("INFERENCE_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI-compatible inference base URL for agent policies.",
    )
    parser.add_argument(
        "--inference-api-key",
        default=os.environ.get("INFERENCE_API_KEY", ""),
        help="Optional API key for the inference endpoint.",
    )
    parser.add_argument("--tools", default="coding", choices=["coding", "bash"])
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--dry-run", action="store_true", help="Validate task loading offline without Docker or server.")
    args = parser.parse_args()

    if args.dry_run:
        info = run_dry_run()
        print("Dry-run OK:", info)
        return

    with Grad() as client, tempfile.TemporaryDirectory() as tmp:
        env_path = args.path if args.path is not None else _write_sample_harbor_task(Path(tmp))
        registered = client.environments.push(env_path, name=args.name)
        print(f"Registered {registered.ref} ({registered.id}, {registered.task_count} task(s))")

        # Load the registered bundle into a local HarborEnvironment backed by DockerProvider.
        loaded = client.environments.load(
            registered.ref,
            provider=DockerProvider(),
            tools=args.tools,
            max_turns=args.max_turns,
        )
        oracle = loaded.verify_oracle(check_baseline=True)
        for res in oracle:
            print(f"Oracle {res.task_name}: passed={res.passed} baseline={res.baseline_reward} reward={res.reward}")

        model_policies = [
            policies.OpenAI(m, base_url=args.inference_url, api_key=args.inference_api_key or None)
            for m in args.models
        ]
        ev = client.evals.create(
            name=f"eval-{registered.name}",
            env=loaded,
            models=model_policies,
        ).wait()
        print(f"Eval {ev.id} finished with status={ev.status}")
        print(ev.summary_table())


if __name__ == "__main__":
    main()
