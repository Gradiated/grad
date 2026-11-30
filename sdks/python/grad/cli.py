"""``python -m grad.cli env-eval``: the agent-eval runner behind ``grad eval --env``.

    grad eval --env agent/env.py:env --dataset agent-evals --models base,calc-agent@3 \\
        --inference-url "$INFERENCE_URL" --inference-key-env INFERENCE_KEY --baseline base --max-drop 0.02 --wait

The Rust ``grad`` CLI execs this module (``${GRAD_PYTHON:-python3} -m grad.cli env-eval ...``)
because the environment is your Python code and runs in this process. Exit codes: 0 passed
(or nothing gated), 8 a model regressed, 9 more rollouts failed than ``--max-error-rate``,
1 an error, 2 a usage error. In GitHub Actions it appends a summary to ``$GITHUB_STEP_SUMMARY``
and uses ``$GITHUB_RUN_ID`` as the idempotency key, so a re-run job resumes the same eval.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NoReturn

from ._env_evals import EXIT_ERROR_RATE, EXIT_REGRESSION, Gate
from ._errors import (
    ArtifactImportFailedError,
    AuthenticationError,
    BadRequestError,
    ConflictError,
    EvalFailedError,
    FeatureUnavailableError,
    GradConfigError,
    GradError,
    ImportFailedError,
    InferenceUnavailableError,
    NotAvailableInV0Error,
    NotFoundError,
    PermissionDeniedError,
    RunFailedError,
    ValidationError,
)

EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_AUTH = 3
EXIT_NOT_FOUND = 4
EXIT_CONFLICT = 5
EXIT_UNAVAILABLE = 6
EXIT_RUN_FAILED = 7


class UsageError(Exception):
    """A bad argument: exit 2."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise UsageError(message)


def load_env(ref: str) -> Any:
    """``module:attr`` or ``path/to/file.py:attr``; ``attr`` is an Environment or a function returning one."""
    from .environments import Environment

    target, sep, attr = ref.rpartition(":")
    if not sep or not target or not attr:
        raise UsageError(f"--env {ref!r}: expected module:attr or path/to/env.py:attr.")
    if target.endswith(".py") or os.sep in target or "/" in target:
        path = Path(target)
        if not path.is_file():
            raise UsageError(f"--env {ref!r}: {path} is not a file.")
        sys.path.insert(0, str(path.resolve().parent))
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise UsageError(f"--env {ref!r}: cannot load {path}.")
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)
    else:
        sys.path.insert(0, os.getcwd())
        module = importlib.import_module(target)
    if not hasattr(module, attr):
        raise UsageError(f"--env {ref!r}: {target} has no attribute {attr!r}.")
    env = getattr(module, attr)
    if not isinstance(env, Environment) and callable(env):
        env = env()
    if not isinstance(env, Environment):
        raise UsageError(f"--env {ref!r} is a {type(env).__name__}, not a grad.Environment.")
    return env


def parser() -> argparse.ArgumentParser:
    p = _Parser(prog="grad eval --env", description="Run an agent eval: rollouts of your environment here, scored and gated by grad.")
    p.add_argument("--env", required=True, help="module:attr or path/to/env.py:attr (an Environment, or a function returning one)")
    p.add_argument("--models", required=True, help="Models to evaluate, comma-separated: names served at --inference-url")
    p.add_argument("--dataset", help="Dataset of tasks (default: the environment's tasks, pushed as <name>-tasks)")
    p.add_argument("--dataset-version", type=int)
    p.add_argument("--inference-url", help="OpenAI-compatible endpoint serving the models (ends in /v1)")
    p.add_argument("--inference-key-env", help="Environment variable holding the endpoint's API key")
    p.add_argument("--name", help="Eval name")
    p.add_argument("--baseline", help="One of --models to compare the others against")
    p.add_argument("--baseline-eval", help="A completed eval to compare against: ID[@MODEL] or name:NAME[@MODEL] (newest completed eval with that name)")
    p.add_argument("--max-drop", type=float, help="Gate: fail (exit 8) when a model drops more than this against the baseline")
    p.add_argument("--gate-rule", choices=("significant", "delta"), default=None, help="significant: the paired 95%% CI's upper bound is below -max-drop (default); delta: the point estimate is")
    p.add_argument("--max-error-rate", type=float, default=0.05, help="Exit 9 when more rollouts than this share fail (environment errors, timeouts, endpoint errors); default 0.05")
    p.add_argument("--samples", type=int)
    p.add_argument("--max-turns", type=int)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--temperature", type=float)
    p.add_argument("--limit", type=int, help="Evaluate the first N tasks")
    p.add_argument("--max-concurrency", type=int, default=16)
    p.add_argument("--timeout-s", type=float, default=600.0, help="Environment time per rollout (waiting for the model does not count)")
    p.add_argument("--seed", type=int)
    p.add_argument("--resume", metavar="EVAL_ID", help="Resume an existing agent eval by id (runs only missing cells)")
    p.add_argument("--idempotency-key", help="Re-running with the same key resumes the same eval (default in GitHub Actions: $GITHUB_RUN_ID)")
    p.add_argument("--wait", action="store_true", help="Accepted for symmetry with grad eval: an agent eval always runs to the end here")
    p.add_argument("--json", action="store_true", help="Print one JSON document")
    return p


def _baseline_eval(client: Any, ref: str, models: Sequence[str]) -> tuple[str, str]:
    if "@" in ref:
        eval_id, _, model = ref.partition("@")
        if not eval_id or not model:
            raise UsageError(f"--baseline-eval {ref!r}: expected ID[@MODEL] or name:NAME[@MODEL].")
        return eval_id, model
    eval_id = ref
    if not eval_id:
        raise UsageError(f"--baseline-eval {ref!r}: expected ID[@MODEL] or name:NAME[@MODEL].")
    from ._env_evals import _baseline_eval as resolve

    found = resolve(client, (eval_id, "-"))
    base = client.evals.get(found["id"])
    if len(base.models) != 1:
        raise UsageError(f"--baseline-eval {ref}: that eval has models {base.models}; say which with {ref}@MODEL.")
    return found["id"], base.models[0]


def _escape_md_inline(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("`", "'")


def _escape_md_cell(text: str) -> str:
    return text.replace("\r", " ").replace("\n", " ").replace("|", r"\|").replace("`", "'")


def step_summary(ev: Any, gate: Any) -> str:
    """Markdown for ``$GITHUB_STEP_SUMMARY``."""
    lines = [f"### Agent eval `{_escape_md_inline(str(ev.name))}` ({_escape_md_inline(str(ev.id))})", ""]
    if gate.passed is None and gate.exit_code == 0:
        lines.append(f"Gate: none (max error rate {gate.max_error_rate:.0%})")
    else:
        verdict = {0: "passed", EXIT_REGRESSION: "**regressed**", EXIT_ERROR_RATE: "**too many failed rollouts**"}[gate.exit_code]
        rule = f"{gate.rule}, max drop {gate.max_drop:g}"
        lines.append(
            f"Gate: {verdict} ({rule}; paired tasks {gate.paired_tasks if gate.paired_tasks is not None else '-'}; "
            f"min detectable drop {f'{gate.min_detectable_drop:.3f}' if gate.min_detectable_drop is not None else '-'})"
        )
    lines += ["", "| model | overall | 95% CI | vs baseline | tasks | error rate |", "| --- | --- | --- | --- | --- | --- |"]
    for s in ev.summary:
        vs = "-" if not s.vs_baseline else f"{s.vs_baseline['delta'] * 100:+.1f}% [{s.vs_baseline['ci_low'] * 100:+.1f}, {s.vs_baseline['ci_high'] * 100:+.1f}]"
        rate = gate.error_rates.get(s.model, 0.0)
        flag = " ⚠" if s.model in gate.errored else (" ✗" if s.model in gate.regressed else "")
        lines.append(f"| {_escape_md_cell(str(s.model))}{flag} | {s.overall * 100:.1f}% | {s.ci_low * 100:.1f}–{s.ci_high * 100:.1f} | {vs} | {s.tasks} | {rate * 100:.1f}% |")
    return "\n".join(lines) + "\n"


def _validate_args(args: argparse.Namespace, models: Sequence[str]) -> Gate | None:
    if not models:
        raise UsageError("--models needs at least one model.")
    if not args.inference_url:
        raise UsageError("--inference-url is required: the CLI evaluates models served at an OpenAI-compatible endpoint (use the Python API for trainers).")
    if args.baseline is not None and args.baseline_eval is not None:
        raise UsageError("Pass either --baseline or --baseline-eval, not both.")
    if args.max_drop is not None and args.baseline is None and args.baseline_eval is None:
        raise UsageError("--max-drop gates against a baseline: pass --baseline MODEL or --baseline-eval ID.")
    if args.gate_rule is not None and args.max_drop is None:
        raise UsageError("--gate-rule requires --max-drop.")
    if args.baseline is not None and args.baseline not in models:
        raise UsageError(f"--baseline {args.baseline} is not one of --models.")
    if args.baseline_eval is not None and "@" in args.baseline_eval:
        ev_part, _, mod_part = args.baseline_eval.partition("@")
        if not ev_part or not mod_part:
            raise UsageError(f"--baseline-eval {args.baseline_eval!r}: expected ID[@MODEL] or name:NAME[@MODEL].")
    for flag, val in (
        ("--max-concurrency", args.max_concurrency),
        ("--max-turns", args.max_turns),
        ("--samples", args.samples),
        ("--max-tokens", args.max_tokens),
        ("--limit", args.limit),
        ("--dataset-version", args.dataset_version),
    ):
        if val is not None and val < 1:
            raise UsageError(f"{flag} must be at least 1, got {val}.")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        raise UsageError(f"--timeout-s must be positive, got {args.timeout_s}.")
    if args.temperature is not None and (not math.isfinite(args.temperature) or not 0.0 <= args.temperature <= 2.0):
        raise UsageError(f"--temperature must be between 0 and 2, got {args.temperature}.")
    try:
        Gate(max_error_rate=args.max_error_rate)
        return Gate(max_drop=args.max_drop, rule=args.gate_rule or "significant", max_error_rate=args.max_error_rate) if args.max_drop is not None else None
    except ValueError as exc:
        raise UsageError(str(exc)) from exc


def env_eval(argv: Sequence[str]) -> int:
    from . import policies
    from .client import Grad

    args = parser().parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    gate = _validate_args(args, models)
    api_key = None
    if args.inference_key_env:
        api_key = os.environ.get(args.inference_key_env)
        if not api_key:
            raise UsageError(f"--inference-key-env {args.inference_key_env}: that environment variable is not set.")
    env = load_env(args.env)
    client = Grad()
    baseline_eval = _baseline_eval(client, args.baseline_eval, models) if args.baseline_eval else None
    key = args.idempotency_key or os.environ.get("GITHUB_RUN_ID")
    pols = [policies.OpenAI(m, base_url=args.inference_url, api_key=api_key) for m in models]

    def progress(done: int, total: int) -> None:
        if not args.json and (done == total or done % 10 == 0):
            print(f"  {done}/{total} rollouts", file=sys.stderr)

    try:
        if args.resume:
            ev = client.evals.resume(
                args.resume,
                env=env,
                models=pols,
                gate=gate,
                max_turns=args.max_turns,
                max_concurrency=args.max_concurrency,
                timeout_s=args.timeout_s,
                seed=args.seed,
            )
        else:
            ev = client.evals.create(
                env=env,
                models=pols,
                dataset=args.dataset,
                dataset_version=args.dataset_version,
                name=args.name,
                baseline=args.baseline,
                baseline_eval=baseline_eval,
                gate=gate,
                samples=args.samples,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                max_turns=args.max_turns,
                limit=args.limit,
                max_concurrency=args.max_concurrency,
                timeout_s=args.timeout_s,
                seed=args.seed,
                idempotency_key=key,
            )
        if not args.json:
            print(f"Eval {ev.id} ({ev.name}): running {len(models)} model(s) here", file=sys.stderr)
        ev.wait(on_progress=progress)
    finally:
        for pol in pols:
            close = getattr(pol, "close", None)
            if callable(close):
                close()
    if ev._gate is None:  # nothing gated: the error rate still counts
        ev._gate = Gate(max_error_rate=args.max_error_rate)
    result = ev.gate
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(step_summary(ev, result))
    if args.json:
        doc: dict[str, Any] = {"eval": ev.raw, "gate": {**result.__dict__, "exit_code": result.exit_code}}
        if result.exit_code == EXIT_REGRESSION:
            doc["error"] = {"code": "eval_regressed", "regressed": result.regressed}
        elif result.exit_code == EXIT_ERROR_RATE:
            doc["error"] = {"code": "eval_error_rate", "errored": result.errored, "error_rates": result.error_rates}
        print(json.dumps(doc, default=str))
    else:
        print(ev.summary_table())
        if result.exit_code == EXIT_REGRESSION:
            print(f"✗ Regressed against the baseline: {', '.join(result.regressed)}", file=sys.stderr)
        elif result.exit_code == EXIT_ERROR_RATE:
            print(f"✗ Too many failed rollouts (over {result.max_error_rate:.0%}): {', '.join(result.errored)}", file=sys.stderr)
        elif gate is not None:
            print("✓ Gate passed", file=sys.stderr)
    return result.exit_code


def _exit_code_for_error(exc: GradError) -> int:
    if isinstance(exc, GradConfigError):
        return EXIT_USAGE
    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        return EXIT_AUTH
    if isinstance(exc, NotFoundError) or exc.code == "baseline_not_found":
        return EXIT_NOT_FOUND
    if isinstance(exc, (ConflictError, ValidationError, BadRequestError)):
        return EXIT_CONFLICT
    if isinstance(exc, (InferenceUnavailableError, FeatureUnavailableError, NotAvailableInV0Error)):
        return EXIT_UNAVAILABLE
    if isinstance(exc, (EvalFailedError, RunFailedError, ImportFailedError, ArtifactImportFailedError)):
        return EXIT_RUN_FAILED
    return EXIT_ERROR


def proxy_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="python -m grad.cli proxy", description="Run a local OpenAI + Anthropic proxy backed by a live grad trainer snapshot.")
    p.add_argument("--trainer", required=True, help="Trainer id (trn_...)")
    p.add_argument("--snapshot", type=int, help="Existing snapshot seq (default: take a new snapshot and release it on exit)")
    p.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=0, help="Bind port (default: 0 for an ephemeral port)")
    p.add_argument("--thinking", choices=("auto", "on", "off"), default="auto", help="Default thinking mode (default: auto)")
    p.add_argument("--preserve-thinking", action="store_true", help="Preserve prior-turn thinking on continue prompts")
    p.add_argument("--default-max-tokens", type=int, default=1024, help="Fallback max_tokens when omitted by a client (default: 1024)")
    p.add_argument("--auth-token", help="Require Authorization: Bearer <token> or x-api-key (default: $GRAD_PROXY_TOKEN)")
    p.add_argument("--json", action="store_true", help="Print startup metadata as one JSON object")
    return p


_PROXY_STOP: threading.Event | None = None


def _wait_forever() -> None:
    (_PROXY_STOP or threading.Event()).wait()


def proxy_cmd(argv: Sequence[str], *, wait: Callable[[], None] | None = None) -> int:
    global _PROXY_STOP
    from .client import Grad
    from .proxy import _is_loopback_host
    from .trainers import Snapshot

    args = proxy_parser().parse_args(argv)
    if args.port < 0 or args.port > 65535:
        raise UsageError(f"--port must be between 0 and 65535, got {args.port}.")
    if args.default_max_tokens < 1:
        raise UsageError(f"--default-max-tokens must be at least 1, got {args.default_max_tokens}.")
    if args.snapshot is not None and args.snapshot < 1:
        raise UsageError(f"--snapshot must be at least 1, got {args.snapshot}.")

    auth_token = args.auth_token if args.auth_token is not None else os.environ.get("GRAD_PROXY_TOKEN")
    if auth_token is not None:
        auth_token = auth_token.strip() or None
        if args.auth_token is not None and auth_token is None:
            raise UsageError("--auth-token must be non-empty.")

    if not _is_loopback_host(args.host) and not auth_token:
        print(
            f"warning: binding grad proxy to non-loopback host {args.host!r} without --auth-token or GRAD_PROXY_TOKEN",
            file=sys.stderr,
            flush=True,
        )

    client = Grad()
    trainer = client.trainers.get(args.trainer)
    snap: Snapshot | None = None
    if args.snapshot is not None:
        infos = trainer.snapshots()
        match = next((s for s in infos if int(s.seq) == args.snapshot), None)
        if match is None:
            raise UsageError(f"Snapshot {args.snapshot} not found on trainer {trainer.id}.")
        snap = Snapshot._from_info(trainer, match)

    stop_event = threading.Event()
    prev_stop = _PROXY_STOP
    _PROXY_STOP = stop_event
    prev_sigterm: Any = None
    installed_sigterm = False
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, lambda _signum, _frame: stop_event.set())
        installed_sigterm = True
    try:
        with trainer.proxy(
            snapshot=snap,
            host=args.host,
            port=args.port,
            thinking=args.thinking,
            preserve_thinking=args.preserve_thinking,
            default_max_tokens=args.default_max_tokens,
            auth_token=auth_token,
        ) as proxy:
            if args.json:
                print(
                    json.dumps(
                        {
                            "trainer_id": trainer.id,
                            "snapshot_seq": proxy.snapshot.seq,
                            "base_url": proxy.base_url,
                            "openai_url": proxy.openai_url,
                            "anthropic_url": proxy.anthropic_url,
                        }
                    ),
                    flush=True,
                )
            else:
                print(f"grad proxy listening for {proxy.snapshot.label}", flush=True)
                print(f"  OPENAI_BASE_URL={proxy.openai_url}", flush=True)
                print(f"  ANTHROPIC_BASE_URL={proxy.anthropic_url}", flush=True)
                print("Press Ctrl-C to stop.", file=sys.stderr, flush=True)
            try:
                if wait is not None:
                    wait()
                else:
                    _wait_forever()
            except KeyboardInterrupt:
                pass
    finally:
        _PROXY_STOP = prev_stop
        if installed_sigterm:
            signal.signal(signal.SIGTERM, prev_sigterm)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("env-eval", "proxy", "envs"):
        print(
            "usage: python -m grad.cli {env-eval|proxy|envs} ...\n"
            "  env-eval --env MODULE:ATTR --models A,B --inference-url URL ...\n"
            "  proxy --trainer TRN_ID [--snapshot SEQ] [--port 0]\n"
            "  envs {init|verify|import-harbor} ...",
            file=sys.stderr,
        )
        return EXIT_USAGE
    cmd = argv[0]
    json_mode = "--json" in argv
    try:
        if cmd == "env-eval":
            return env_eval(argv[1:])
        if cmd == "proxy":
            return proxy_cmd(argv[1:])
        from .cli_envs import envs_cmd

        return envs_cmd(argv[1:])
    except UsageError as exc:
        if json_mode:
            print(json.dumps({"ok": False, "error": {"code": "usage_error", "message": str(exc), "exit_code": EXIT_USAGE}}), file=sys.stderr)
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except GradError as exc:
        rc = _exit_code_for_error(exc)
        if json_mode:
            print(json.dumps({"ok": False, "error": {"code": getattr(exc, "code", None) or "grad_error", "message": str(exc), "exit_code": rc}}), file=sys.stderr)
        else:
            print(f"error: {exc}", file=sys.stderr)
        return rc
    except KeyboardInterrupt:
        if cmd == "env-eval":
            print("interrupted: re-run with the same --idempotency-key to resume", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
