"""``python -m grad.cli envs``: scaffold, verify, and import Harbor sandbox environments."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NoReturn

from .cli import EXIT_ERROR, UsageError
from .harbor import HarborEnvironment, init_harbor_task, load_harbor
from .sandboxes.base import SandboxProvider
from .sandboxes.docker import DockerProvider
from .sandboxes.remote import RemoteSandboxProvider

__all__ = ["envs_cmd", "envs_parser"]


class _EnvsParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise UsageError(message)


def envs_parser() -> argparse.ArgumentParser:
    p = _EnvsParser(
        prog="python -m grad.cli envs",
        description="Scaffold, verify, and import Harbor sandbox environments.",
    )
    sub = p.add_subparsers(dest="subcommand", required=True)

    p_init = sub.add_parser("init", help="Scaffold a working Harbor task directory.")
    p_init.add_argument("name", help="Task name (slug)")
    p_init.add_argument("--dir", default=".", help="Parent directory to create the task in (default: .)")
    p_init.add_argument("--compose", action="store_true", help="Include a multi-service docker-compose.yaml stack")
    p_init.add_argument("--json", action="store_true", help="Print JSON output")

    p_verify = sub.add_parser("verify", help="Validate Harbor tasks and optionally run oracle verification.")
    p_verify.add_argument("path", help="Path to a Harbor task directory or multi-task directory")
    p_verify.add_argument("--oracle", action="store_true", help="Execute solution/solve.sh and verify tests/test.sh passes")
    p_verify.add_argument(
        "--check-baseline",
        action="store_true",
        help="Verify reward == 0 on the unpatched environment before running solution/solve.sh",
    )
    p_verify.add_argument("--task", help="Verify only one named task from a multi-task directory")
    p_verify.add_argument(
        "--provider",
        choices=("docker", "remote"),
        default=None,
        help="Sandbox provider (default: remote if --sandbox-url/$GRAD_SANDBOX_URL is set, else docker)",
    )
    p_verify.add_argument("--sandbox-url", help="Remote grad-sandboxd base URL (implies --provider remote)")
    p_verify.add_argument("--sandbox-token", help="Bearer token for remote grad-sandboxd")
    p_verify.add_argument("--json", action="store_true", help="Print JSON output")

    p_imp = sub.add_parser("import-harbor", help="Import Harbor tasks from a local path or Git/GitHub source.")
    p_imp.add_argument("source", help="Local path, Git URL, or github:owner/repo[@ref][:subdir]")
    p_imp.add_argument("--dataset", help="Dataset name (default: derived from source)")
    p_imp.add_argument("--push", action="store_true", help="Push imported task records to Grad as a Dataset")
    p_imp.add_argument("--ref", help="Git branch/tag/commit when importing from a Git repository")
    p_imp.add_argument("--subdir", help="Subdirectory inside the source containing Harbor tasks")
    p_imp.add_argument("--json", action="store_true", help="Print JSON output")

    return p


def _slug_from_source(source: str) -> str:
    tail = source.rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
    tail = tail.removesuffix(".git")
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", tail).strip("-").lower()
    return (slug or "harbor-tasks")[:64]


def _select_provider(args: argparse.Namespace) -> SandboxProvider:
    sandbox_url = args.sandbox_url or os.environ.get("GRAD_SANDBOX_URL")
    choice = args.provider or ("remote" if sandbox_url else "docker")
    if choice == "remote":
        return RemoteSandboxProvider(base_url=sandbox_url, token=args.sandbox_token)
    return DockerProvider(stream_build_progress=not bool(getattr(args, "json", False)))


def _detect_git_context_warnings(tasks: Sequence[Any]) -> list[str]:
    warnings: list[str] = []
    seen: set[Path] = set()
    for t in tasks:
        for candidate in (t.path / ".git", t.path / "environment" / ".git"):
            if candidate.exists() and candidate not in seen:
                seen.add(candidate)
                warnings.append(
                    f"Build context contains {candidate}: `grad envs push` strips .git/ "
                    "(set SETUPTOOLS_SCM_PRETEND_VERSION or avoid git-dependent builds remotely)."
                )
    return warnings


def _cmd_init(args: argparse.Namespace) -> int:
    try:
        task_dir = init_harbor_task(Path(args.dir), args.name, compose=args.compose)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc

    if args.json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "name": args.name,
                    "path": str(task_dir),
                    "compose": bool(args.compose),
                }
            )
        )
    else:
        kind = "Compose" if args.compose else "Dockerfile"
        print(f"Created Harbor task {args.name!r} ({kind}) at {task_dir}")
        print(f"  Verify oracle: python -m grad.cli envs verify {task_dir} --oracle")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    tasks = load_harbor(args.path)
    if args.task and not any(t.name == args.task for t in tasks):
        raise UsageError(f"Task {args.task!r} not found in {args.path}; available: {[t.name for t in tasks]}.")

    selected_tasks = [t for t in tasks if args.task is None or t.name == args.task]
    git_warnings = _detect_git_context_warnings(selected_tasks)
    if not args.json:
        for w in git_warnings:
            print(f"Warning: {w}", file=sys.stderr)

    run_oracle = bool(args.oracle or args.check_baseline)
    if not run_oracle:
        summary = [
            {
                "name": t.name,
                "path": str(t.path),
                "mode": "compose" if t.spec.is_compose else ("dockerfile" if t.spec.dockerfile else "image"),
                "has_tests": t.tests_dir.is_dir(),
                "has_solution": t.solution_script is not None,
            }
            for t in selected_tasks
        ]
        if args.json:
            print(json.dumps({"ok": True, "oracle": False, "warnings": git_warnings, "tasks": summary}))
        else:
            print(f"Validated {len(summary)} Harbor task(s) in {args.path}:")
            for item in summary:
                sol = "yes" if item["has_solution"] else "no"
                tests = "yes" if item["has_tests"] else "no"
                print(f"  - {item['name']} ({item['mode']}, tests={tests}, solution={sol})")
        return 0

    provider = _select_provider(args)
    try:
        env = HarborEnvironment(tasks, provider=provider)
        results = env.verify_oracle(task_name=args.task, check_baseline=bool(args.check_baseline))
    finally:
        provider.close()

    all_passed = all(r.passed for r in results)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": all_passed,
                    "oracle": True,
                    "check_baseline": bool(args.check_baseline),
                    "provider": provider.name,
                    "warnings": git_warnings,
                    "results": [
                        {
                            "task_name": r.task_name,
                            "passed": r.passed,
                            "reward": r.reward,
                            "scores": r.scores,
                            "baseline_reward": r.baseline_reward,
                            "baseline_passed": r.baseline_passed,
                            "solve_exit_code": r.solve_exit_code,
                            "solve_output": r.solve_output,
                            "verifier_exit_code": r.verifier_exit_code,
                            "verifier_output": r.verifier_output,
                            "duration_s": round(r.duration_s, 3),
                            "error": r.error,
                        }
                        for r in results
                    ],
                }
            )
        )
    else:
        for r in results:
            mark = "PASS" if r.passed else "FAIL"
            detail = f" ({r.error})" if r.error else ""
            base_part = f" baseline={r.baseline_reward:.3f}" if r.baseline_reward is not None else ""
            print(f"  [{mark}] {r.task_name}: reward={r.reward:.3f}{base_part} ({r.duration_s:.2f}s){detail}")
            if not r.passed:
                if r.solve_output.strip():
                    print("         --- solve.sh output ---", file=sys.stderr)
                    for line in r.solve_output.strip().splitlines()[-20:]:
                        print(f"         {line}", file=sys.stderr)
                if r.verifier_output.strip():
                    print("         --- test.sh output ---", file=sys.stderr)
                    for line in r.verifier_output.strip().splitlines()[-20:]:
                        print(f"         {line}", file=sys.stderr)
    return 0 if all_passed else EXIT_ERROR


def _cmd_import_harbor(args: argparse.Namespace) -> int:
    harbor_tasks = load_harbor(args.source, ref=args.ref, subdir=args.subdir)
    dataset_name = args.dataset or _slug_from_source(args.source)
    records: list[dict[str, Any]] = []
    for ht in harbor_tasks:
        task = ht.to_task()
        rec = task.to_dict()
        rec["id"] = ht.name
        records.append(rec)

    pushed_info: dict[str, Any] | None = None
    if args.push:
        from .client import Grad

        client = Grad()
        ds = client.datasets.push(dataset_name, records)
        pushed_info = {"name": ds.name, "version": getattr(ds, "version", None), "count": len(records)}

    snippet = (
        "from grad import HarborEnvironment\n"
        f"env = HarborEnvironment.from_source({args.source!r})\n"
        "groups = env.rollout_groups(policy, group_size=4)\n"
    )
    if args.json:
        doc: dict[str, Any] = {
            "ok": True,
            "source": args.source,
            "dataset": dataset_name,
            "count": len(records),
            "tasks": [ht.name for ht in harbor_tasks],
            "records": records,
            "snippet": snippet,
        }
        if pushed_info is not None:
            doc["pushed"] = pushed_info
        print(json.dumps(doc))
    else:
        print(f"Loaded {len(records)} Harbor task(s) from {args.source} (dataset={dataset_name!r})")
        for ht in harbor_tasks[:10]:
            print(f"  - {ht.name}")
        if len(harbor_tasks) > 10:
            print(f"  ... and {len(harbor_tasks) - 10} more")
        if pushed_info is not None:
            print(f"Pushed dataset {pushed_info['name']!r} ({pushed_info['count']} records).")
        print("\nNext step:")
        print(snippet)
    return 0


def envs_cmd(argv: Sequence[str]) -> int:
    """Entry point for ``python -m grad.cli envs ...``."""
    args = envs_parser().parse_args(argv)
    if args.subcommand == "init":
        return _cmd_init(args)
    if args.subcommand == "verify":
        return _cmd_verify(args)
    if args.subcommand == "import-harbor":
        return _cmd_import_harbor(args)
    raise UsageError(f"Unknown envs subcommand: {args.subcommand!r}")
