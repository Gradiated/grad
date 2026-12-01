"""Push a Harbor task bundle and evaluate models remotely on ``grad-sandboxd``.

Prerequisites:
  1. Start grad-server + grad-eval-worker + grad-sandboxd:
       docker compose -f server/docker-compose.yml \\
                      -f deploy/compose/docker-compose.sandboxd.yml up -d
  2. Export GRAD_BASE_URL and GRAD_API_KEY (or run ``grad login``).

CLI equivalent:
  grad envs init fix-bug
  grad envs push ./fix-bug --name fix-bug
  grad evals create --environment fix-bug@v1 --models qwen/qwen3-8b --env-tools coding
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from grad import Grad


def _write_sample_harbor_task(root: Path) -> Path:
    task_dir = root / "fix-greeting"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)

    (task_dir / "task.toml").write_text(
        '[task]\nname = "fix-greeting"\n\n[environment]\ncpus = 1\nmemory_mb = 1024\ntimeout_s = 300\n',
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
    (task_dir / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "mkdir -p /logs/verifier\n"
        'if python3 -c "import greet; assert greet.greet(\'world\') == \'hello, world!\'"; then\n'
        "  echo 1.0 > /logs/verifier/reward.txt\n"
        "else\n"
        "  echo 0.0 > /logs/verifier/reward.txt\n"
        "fi\n",
        encoding="utf-8",
    )
    return task_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Push a Harbor environment and run a remote eval.")
    parser.add_argument("--path", type=Path, default=None, help="Existing Harbor task or suite directory.")
    parser.add_argument("--name", default="harbor-fix-greeting", help="Registered environment name.")
    parser.add_argument("--models", nargs="+", default=["qwen/qwen3-8b"], help="Models to evaluate.")
    parser.add_argument("--driver", default="auto", choices=["auto", "docker", "kubernetes", "firecracker"])
    parser.add_argument("--tools", default="coding", choices=["coding", "bash", "none"])
    parser.add_argument("--max-turns", type=int, default=12)
    args = parser.parse_args()

    with Grad() as client, tempfile.TemporaryDirectory() as tmp:
        env_path = args.path if args.path is not None else _write_sample_harbor_task(Path(tmp))
        env = client.environments.push(env_path, name=args.name)
        print(f"Registered {env.ref} ({env.id}, {env.task_count} task(s), {env.bundle_bytes} bytes)")

        options = {
            "driver": args.driver,
            "tools": args.tools,
            "max_turns": args.max_turns,
        }
        plan = client.evals.plan(models=args.models, environment=env, environment_options=options)
        print(f"Plan: {plan.estimated_tasks} task(s), est. ${plan.estimated_cost_usd:.4f}")

        ev = client.evals.create(
            name=f"eval-{env.name}",
            models=args.models,
            environment=env,
            environment_options=options,
        ).wait()
        print(f"Eval {ev.id} finished with status={ev.status}")
        for row in ev.summary:
            print(f"  {row.model}: overall={row.overall:.3f} (tasks={row.tasks}, errors={row.errors})")


if __name__ == "__main__":
    main()
