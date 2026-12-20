"""Live CPU E2E tests for Phase 2 RL loops, snapshots, sample lane, continue prompts, and failure modes.

Runs against the real grad-server + Postgres + SeaweedFS + PyTorch CPU trainer worker
(``--worker torch``, ``test/tiny-qwen3``). Needs ``GRAD_TRAINER_PYTHON``.
"""

from __future__ import annotations

import http.server
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import _fakes  # noqa: F401  (puts sdks/python on sys.path)
from test_live import LLM, _LiveCase

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "tests" / "fixtures") not in sys.path:
    sys.path.insert(0, str(REPO / "tests" / "fixtures"))

import calc_env  # noqa: E402
import grad  # noqa: E402
from grad import Action, Environment, Gate, Grad, Judge, Observation, Rubric, Scorer, Task, Trajectory, advantages, environments, losses, optim, policies  # noqa: E402


class _MultiTurnCalcEnv(environments.Tools):
    """Wraps the calculator ToolsEnvironment so even a random tiny CPU model exercises
    a real 2-turn ``continue`` prompt on turn 1 when turn 0 ends on EOS."""

    def __init__(self, *, flaky: bool = False) -> None:
        self._flaky = flaky
        self._flaky_calls: dict[str, int] = {}
        self._lock = threading.Lock()
        super().__init__(
            [calc_env.calculator],
            rubric=Rubric([Scorer("varied", fn=self._score)]),
            max_turns=3,
        )

    @staticmethod
    def _score(traj: Trajectory) -> float:
        # Deterministic non-constant score across samples so PPO groups have non-zero variance
        # on random tiny-model outputs (plumbing test, not learning).
        if calc_env.score_answer(traj) > 0:
            return 1.0
        total_toks = sum(len(s.tokens) for s in traj.segments)
        return 1.0 if (total_toks + (traj.sample_index or 0)) % 2 == 0 else 0.0

    def setup(self, task: Task, rollout_id: str) -> dict[str, Any]:
        return {"task": task, "rollout_id": rollout_id, "turns": 0}

    def step(self, handle: dict[str, Any], action: Action) -> Observation:
        handle["turns"] += 1
        if action.tool_calls:
            return super().step(handle, action)
        if handle["turns"] == 1:
            expr = f"{handle['task'].metadata['a']} * {handle['task'].metadata['b']}"
            if self._flaky:
                with self._lock:
                    n = self._flaky_calls.get(handle["rollout_id"], 0) + 1
                    self._flaky_calls[handle["rollout_id"]] = n
                if n == 1:
                    return Observation(text="Tool error: transient failure, try again.", done=False)
            ans = calc_env.calculator(expr)
            return Observation(text=f"Calculator returned {ans}. State the final number.", done=False)
        return Observation(done=True)


class RLLiveTests(_LiveCase):
    worker = "torch"

    def test_three_step_ppo_and_is_loop_with_snapshots_alignment_and_utilization(self) -> None:
        client = Grad()
        env = _MultiTurnCalcEnv()
        tasks = calc_env.TASKS[:2]

        with client.trainers.create(
            LLM,
            max_cost_usd=1,
            adapter=grad.adapters.LoRA(4, alpha=8),
            max_snapshots=3,
            name="live-rl-ppo",
        ) as trainer:
            # Step 1: on-policy PPO at temperature=1.0 via trainer (takes snapshot, samples, releases)
            groups1 = env.rollout_groups(
                trainer, tasks, group_size=4, max_tokens=12, temperature=1.0, max_concurrency=4, seed=10
            )
            self.assertEqual(len(groups1), 2)
            for g in groups1:
                self.assertEqual(len(g), 4)
                for t in g:
                    self.assertFalse(t.failed, t.error)
                    self.assertGreaterEqual(len(t.segments), 1)
                    for seg in t.segments:
                        self.assertEqual(seg.weights[0], 0.0)
                        self.assertEqual(len(seg.tokens), len(seg.weights))
                        self.assertEqual(len(seg.tokens), len(seg.sampling_logprobs))

            batch1 = grad.with_advantages(groups1, advantages.GroupStd(), skip_zero_var=1e-6)
            self.assertGreater(len(batch1), 0)
            self.assertEqual(batch1.temperature, 1.0)
            fb1 = trainer.forward_backward(batch1, loss=losses.PPO(clip_low=0.2, clip_high=0.28)).result()
            self.assertTrue(math.isfinite(fb1.loss))
            # Staleness 0: kl_sample_train and kl_sample_train_v2 measure pure CPU fp32 numerics.
            self.assertEqual(fb1.metrics.get("staleness_mean"), 0.0)
            self.assertEqual(fb1.metrics.get("staleness_max"), 0.0)
            self.assertLess(abs(float(fb1.metrics["kl_sample_train"])), 1e-4)
            self.assertLess(float(fb1.metrics["kl_sample_train_v2"]), 1e-4)
            step1 = trainer.optim_step(optim.AdamW(lr=5e-3)).result()
            self.assertEqual(step1.step, 1)

            # Step 2: explicit snapshot + 1-step off-policy staleness + recompute_logprobs
            with trainer.snapshot() as snap:
                groups2 = env.rollout_groups(
                    snap, tasks, group_size=4, max_tokens=12, temperature=1.0, max_concurrency=4, seed=20
                )
                batch2 = grad.with_advantages(groups2, advantages.GroupMean(), skip_zero_var=1e-6)
                self.assertGreater(len(batch2), 0)
                # Recompute logprobs against the live snapshot (exercises forward(weights="snapshot:<seq>")).
                recomputed = grad.recompute_logprobs(trainer, batch2)
                self.assertEqual(len(recomputed), len(batch2))
                # Advance the trainer by 1 step before training on snap's batch -> staleness == 1.
                trainer.forward_backward(batch1, loss=losses.PPO()).result()
                step2 = trainer.optim_step(optim.AdamW(lr=5e-3)).result()
                self.assertEqual(step2.step, 2)

                fb2 = trainer.forward_backward(recomputed, loss=losses.PPO(clip_low=0.2, clip_high=0.28)).result()
                self.assertEqual(fb2.metrics.get("staleness_mean"), 1.0)
                self.assertEqual(fb2.metrics.get("staleness_max"), 1.0)
                self.assertIn("clip_fraction", fb2.metrics)
                self.assertIn("ratio_mean", fb2.metrics)
                step3 = trainer.optim_step(optim.AdamW(lr=5e-3)).result()
                self.assertEqual(step3.step, 3)

            # Step 3: ImportanceSampling at temperature=0.7 (verifies sample logprobs match forward(temperature=0.7))
            groups3 = env.rollout_groups(
                trainer, tasks[:1], group_size=4, max_tokens=12, temperature=0.7, max_concurrency=4, seed=30
            )
            batch3 = grad.with_advantages(groups3, advantages.RLOO(), skip_zero_var=1e-6)
            self.assertEqual(batch3.temperature, 0.7)
            fb3 = trainer.forward_backward(batch3, loss=losses.ImportanceSampling()).result()
            self.assertLess(abs(float(fb3.metrics["kl_sample_train"])), 1e-4)
            step4 = trainer.optim_step(optim.AdamW(lr=5e-3)).result()
            self.assertEqual(step4.step, 4)

            refreshed = trainer.refresh()
            util = refreshed.raw.get("utilization") or {}
            self.assertGreater(float(util.get("train_s", 0)), 0.0)
            self.assertGreater(float(util.get("sample_s", 0)), 0.0)
            self.assertGreater(float(util.get("ready_s", 0)), 0.0)

            # Live multi-turn `continue` prompt through the snapshot sample lane.
            base_msgs = [
                {"role": "user", "content": "Compute 12 * 7."},
                {"role": "assistant", "content": "Let me check."},
            ]
            rendered = trainer.render([{"messages": base_msgs}]).result().data[0]
            stop_ids = set(refreshed.raw.get("stop_token_ids") or [])
            raw_toks = list(grad.trainers._values(rendered.tokens))
            last_eot = max(i for i, tid in enumerate(raw_toks) if tid in stop_ids)
            prefix_toks = raw_toks[: last_eot + 1]
            cont_msgs = base_msgs + [{"role": "user", "content": "The calculator says 84."}]
            with trainer.snapshot() as cont_snap:
                cont_out = cont_snap.sample(
                    [{"continue": {"tokens": prefix_toks, "messages": cont_msgs}}],
                    max_tokens=8,
                    temperature=1.0,
                    seed=7,
                ).result()
                row = cont_out.results[0]
                self.assertGreater(len(grad.trainers._values(row.prompt_tokens)), len(prefix_toks))
                self.assertEqual(len(row.samples), 1)
                self.assertIsInstance(row.samples[0].message, dict)

    def test_live_failure_modes_hung_env_flaky_tool_and_concurrency(self) -> None:
        client = Grad()
        tasks = calc_env.TASKS[:3]

        with client.trainers.create(
            LLM,
            max_cost_usd=1,
            adapter=grad.adapters.LoRA(4, alpha=8),
            max_snapshots=2,
            name="live-rl-failures",
        ) as trainer:
            with trainer.snapshot() as snap:
                # 1) Hung environment: timeout_s=0.25 is shorter than real CPU sampling, proving
                #    only env time counts; hung task drops from training and reports in timeout_rate.
                release = threading.Event()
                torn: list[str] = []

                class HangOne(Environment[str]):
                    max_turns = 1

                    def setup(self, task: Task, rollout_id: str) -> str:
                        return str(task.id)

                    def evaluate(self, handle: str, trajectory: Trajectory) -> float:
                        if handle == tasks[1].id:
                            release.wait(10)
                        return 1.0 if (trajectory.sample_index or 0) % 2 == 0 else 0.0

                    def teardown(self, handle: str) -> None:
                        torn.append(handle)

                groups = HangOne().rollout_groups(snap, tasks, group_size=2, max_tokens=6, max_concurrency=4, timeout_s=0.25)
                by_id = {g[0].task_id: g for g in groups}
                self.assertEqual([t.finish_reason for t in by_id[tasks[1].id]], ["timeout", "timeout"])
                self.assertTrue(all(not t.failed for t in by_id[tasks[0].id] + by_id[tasks[2].id]))
                metrics = grad.rollout_metrics(groups)
                self.assertAlmostEqual(metrics["timeout_rate"], 2 / 6)
                batch = grad.with_advantages(groups, advantages.GroupMean(), skip_zero_var=None)
                # Only the 4 non-timed-out rollouts enter the training batch.
                self.assertEqual(len(batch), 4)
                self.assertEqual(sorted(torn), sorted([t.id for t in tasks for _ in range(2)]))
                release.set()

                # 2) Abandoned hung threads count against max_concurrency -> EnvironmentHung.
                release2 = threading.Event()

                class HangAll(Environment[None]):
                    def evaluate(self, handle: None, trajectory: Trajectory) -> float:
                        release2.wait(10)
                        return 1.0

                with self.assertRaises(grad.EnvironmentHung):
                    list(HangAll().iter_rollout_groups(snap, tasks, group_size=2, max_tokens=4, max_concurrency=2, timeout_s=0.15))
                release2.set()

                # 3) Flaky tool recovers cleanly through ToolsEnvironment on live snapshot turns.
                calls = {"n": 0}
                call_lock = threading.Lock()

                def flaky_calc(expr: str) -> str:
                    """Calc."""
                    with call_lock:
                        calls["n"] += 1
                        first = calls["n"] == 1
                    if first:
                        raise ConnectionError("reset")
                    return calc_env.calculator(expr)

                class LiveToolAdapter:
                    label = snap.label

                    def turn(self, req: grad.policies.TurnRequest) -> grad.policies.TurnResult:
                        # Exercise the real live snapshot on every turn, then steer tool calls so
                        # the tiny random model deterministically exercises ToolsEnvironment's flaky retry.
                        real = snap.turn(grad.policies.TurnRequest(messages=req.messages, tools=req.tools, max_tokens=4, temperature=1.0))
                        last = req.messages[-1]
                        if last["role"] == "user" or "ConnectionError" in str(last.get("content", "")):
                            msg: dict[str, Any] = {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "c0", "type": "function", "function": {"name": "flaky_calc", "arguments": '{"expr": "11*7"}'}}
                                ],
                            }
                        else:
                            msg = {"role": "assistant", "content": str(last["content"])}
                        return grad.policies.TurnResult(
                            message=msg,
                            text=str(msg["content"]),
                            finish_reason="stop",
                            parsed=True,
                            usage=real.usage,
                        )

                flaky_env = environments.Tools(
                    [flaky_calc],
                    rubric=Rubric([Scorer("correct", fn=calc_env.score_answer)]),
                    max_turns=4,
                )
                fg = flaky_env.rollout_groups(
                    LiveToolAdapter(), [Task(id="f0", prompt="11*7?", expected_output="77")], group_size=1, max_tokens=4, max_concurrency=1
                )
                t0 = fg[0][0]
                self.assertEqual((t0.finish_reason, t0.turns, t0.reward), ("done", 3, 1.0), f"error={t0.error!r} msgs={t0.messages!r}")
                self.assertTrue(any("ConnectionError: reset" in str(m.get("content", "")) for m in t0.messages))

                # 4) Concurrency limit strictly enforced under 4x load.
                lock = threading.Lock()
                counts = {"live": 0, "peak": 0}

                class Bounded(Environment[None]):
                    def setup(self, task: Task, rollout_id: str) -> None:
                        with lock:
                            counts["live"] += 1
                            counts["peak"] = max(counts["peak"], counts["live"])

                    def evaluate(self, handle: None, trajectory: Trajectory) -> float:
                        time.sleep(0.02)
                        return 1.0

                    def teardown(self, handle: None) -> None:
                        with lock:
                            counts["live"] -= 1

                bg = Bounded().rollout_groups(snap, tasks, group_size=4, max_tokens=4, max_concurrency=3)
                self.assertEqual(sum(len(g) for g in bg), 12)
                self.assertLessEqual(counts["peak"], 3)
                self.assertEqual(counts["live"], 0)

    def test_live_agent_eval_judge_ci_gate_and_crash_resume(self) -> None:
        client = Grad()
        records = [
            {"id": t.id, "prompt": t.prompt, "expected_output": t.expected_output, "metadata": t.metadata}
            for t in calc_env.TASKS
        ]
        client.datasets.push("calc-live-32", records)

        # Tiny local OpenAI-compatible server serving two deterministic agent policies:
        # `calc-good` calls the calculator tool then answers with its result; `calc-bad` answers "0".
        expr_re = re.compile(r"Compute\s+(\d+\s*\*\s*\d+)")
        calls_by_model: dict[str, int] = {}
        calls_lock = threading.Lock()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                model = str(body["model"])
                with calls_lock:
                    calls_by_model[model] = calls_by_model.get(model, 0) + 1
                msgs = body["messages"]
                last = msgs[-1]
                if model == "calc-bad":
                    msg: dict[str, Any] = {"role": "assistant", "content": "0"}
                elif last["role"] == "tool":
                    msg = {"role": "assistant", "content": f"The answer is {last['content']}"}
                else:
                    m = expr_re.search(str(last.get("content", "")))
                    expr = m.group(1) if m else "1 * 1"
                    msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": json.dumps({"expression": expr})}}
                        ],
                    }
                payload = json.dumps(
                    {
                        "id": "cmpl_test",
                        "object": "chat.completion",
                        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        local_inf_url = f"http://127.0.0.1:{port}/v1"

        try:
            # 1) Python agent eval with two policies (trainer snapshot + OpenAI policy) AND a server-side Judge.
            judge_env = environments.Tools(
                [calc_env.calculator],
                rubric=Rubric(
                    [
                        Scorer("correct", fn=calc_env.score_answer, weight=1.0),
                        Judge(model="anthropic/claude-sonnet-5-5", prompt="Is the answer correct?", weight=1.0),
                    ]
                ),
                max_turns=4,
                version="judge-v1",
            )
            with client.trainers.create(LLM, max_cost_usd=1, adapter=grad.adapters.LoRA(4, alpha=8), name="live-eval-snap") as trainer:
                with trainer.snapshot() as snap:
                    pol_openai = policies.OpenAI("calc-good", base_url=local_inf_url)
                    try:
                        ev_judge = client.evals.create(
                            env=judge_env,
                            dataset="calc-live-32",
                            models=[snap, pol_openai],
                            limit=2,
                            samples=1,
                            max_tokens=8,
                            # Unseeded tiny-model output can contain NUL, which PostgreSQL JSONB rejects.
                            seed=42,
                            max_concurrency=2,
                        ).wait(timeout=180)
                    finally:
                        pol_openai.close()
            self.assertEqual(ev_judge.status, "completed")
            self.assertEqual(ev_judge.raw.get("mode"), "env")
            self.assertEqual(len(ev_judge.summary), 2)
            # Judge calls were executed and billed by the eval worker.
            self.assertGreater(ev_judge.total_cost_usd, 0.0)
            by_model = {s.model: s for s in ev_judge.summary}
            # calc-good scored 1.0 locally + 0.9 from fake judge -> 0.95 combined.
            self.assertAlmostEqual(by_model["calc-good"].overall, 0.95, places=3)

            # 2) Simulated CI runs with `grad eval --env` (or python -m grad.cli env-eval):
            #    baseline on main -> PR pass (exit 0) -> PR regression (exit 8) -> error rate (exit 9).
            cargo_target = os.environ.get("CARGO_TARGET_DIR")
            grad_bin = Path(cargo_target) / "debug" / "grad" if cargo_target else REPO / "target" / "debug" / "grad"
            use_rust_cli = grad_bin.is_file()

            def run_ci_eval(cli_args: list[str], extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
                env_map = dict(os.environ)
                env_map["GRADIATED_BASE_URL"] = self.stack.base_url
                env_map["GRADIATED_API_KEY"] = self.stack.api_key
                env_map["GRAD_PYTHON"] = sys.executable
                env_map["PYTHONPATH"] = f"{REPO / 'sdks' / 'python'}:{env_map.get('PYTHONPATH', '')}".rstrip(":")
                env_map.update(extra_env)
                cmd = [str(grad_bin), "eval", *cli_args] if use_rust_cli else [sys.executable, "-m", "grad.cli", "env-eval", *cli_args]
                return subprocess.run(cmd, cwd=REPO, env=env_map, capture_output=True, text=True, timeout=180)

            with tempfile.TemporaryDirectory() as tmp:
                # 2a) Record main baseline (32 tasks so the >=30 paired-task gate applies).
                r_main = run_ci_eval(
                    [
                        "--name", "calc-main",
                        "--env", "tests/fixtures/calc_env.py:env",
                        "--dataset", "calc-live-32",
                        "--models", "calc-good",
                        "--inference-url", local_inf_url,
                        "--samples", "1",
                        "--max-concurrency", "8",
                        "--wait",
                        "--json",
                    ],
                    {},
                )
                self.assertEqual(r_main.returncode, 0, f"stdout={r_main.stdout}\nstderr={r_main.stderr}")

                # 2b) PR gate PASS (exit 0) + $GITHUB_STEP_SUMMARY.
                pass_md = Path(tmp) / "pass.md"
                r_pass = run_ci_eval(
                    [
                        "--env", "tests/fixtures/calc_env.py:env",
                        "--dataset", "calc-live-32",
                        "--models", "calc-good",
                        "--inference-url", local_inf_url,
                        "--baseline-eval", "name:calc-main",
                        "--max-drop", "0.02",
                        "--samples", "1",
                        "--max-concurrency", "8",
                        "--wait",
                        "--json",
                    ],
                    {"GITHUB_RUN_ID": "ci-pass-101", "GITHUB_STEP_SUMMARY": str(pass_md)},
                )
                self.assertEqual(r_pass.returncode, 0, f"stdout={r_pass.stdout}\nstderr={r_pass.stderr}")
                pass_doc = json.loads(r_pass.stdout)
                self.assertIs(pass_doc["gate"]["passed"], True)
                self.assertEqual(pass_doc["gate"]["paired_tasks"], 32)
                self.assertIn("Gate: passed", pass_md.read_text(encoding="utf-8"))

                # 2c) PR gate REGRESSION (exit 8) + $GITHUB_STEP_SUMMARY.
                fail_md = Path(tmp) / "fail.md"
                r_fail = run_ci_eval(
                    [
                        "--env", "tests/fixtures/calc_env.py:env",
                        "--dataset", "calc-live-32",
                        "--models", "calc-bad",
                        "--inference-url", local_inf_url,
                        "--baseline-eval", "name:calc-main",
                        "--max-drop", "0.02",
                        "--samples", "1",
                        "--max-concurrency", "8",
                        "--wait",
                        "--json",
                    ],
                    {"GITHUB_RUN_ID": "ci-fail-102", "GITHUB_STEP_SUMMARY": str(fail_md)},
                )
                self.assertEqual(r_fail.returncode, 8, f"stdout={r_fail.stdout}\nstderr={r_fail.stderr}")
                fail_doc = json.loads(r_fail.stdout)
                self.assertEqual(fail_doc["error"]["code"], "eval_regressed")
                self.assertEqual(fail_doc["error"]["regressed"], ["calc-bad"])
                fail_summary = fail_md.read_text(encoding="utf-8")
                self.assertIn("**regressed**", fail_summary)
                self.assertIn("calc-bad ✗", fail_summary)

                # 2d) Error rate over --max-error-rate exits 9 (not 8).
                broken_env_file = Path(tmp) / "broken_env.py"
                broken_env_file.write_text(
                    "import grad\n"
                    "class FlakyEnv(grad.Environment):\n"
                    "    def step(self, handle, action):\n"
                    "        raise RuntimeError('sandbox crashed')\n"
                    "    def evaluate(self, handle, traj):\n"
                    "        return {'ok': 1.0}\n"
                    "env = FlakyEnv(rubric=grad.Rubric([grad.Scorer('ok', fn=lambda _t: 1.0)]))\n",
                    encoding="utf-8",
                )
                err_md = Path(tmp) / "err.md"
                r_err = run_ci_eval(
                    [
                        "--env", f"{broken_env_file}:env",
                        "--dataset", "calc-live-32",
                        "--models", "calc-bad",
                        "--inference-url", local_inf_url,
                        "--limit", "4",
                        "--samples", "1",
                        "--max-error-rate", "0.05",
                        "--wait",
                        "--json",
                    ],
                    {"GITHUB_RUN_ID": "ci-err-103", "GITHUB_STEP_SUMMARY": str(err_md)},
                )
                self.assertEqual(r_err.returncode, 9, f"stdout={r_err.stdout}\nstderr={r_err.stderr}")
                err_doc = json.loads(r_err.stdout)
                self.assertEqual(err_doc["error"]["code"], "eval_error_rate")
                self.assertIn("**too many failed rollouts**", err_md.read_text(encoding="utf-8"))

            # 3) Crashed client mid-eval followed by Idempotency-Key resume on the live server.
            pol_crash = policies.OpenAI("calc-good", base_url=local_inf_url)
            try:
                ev1 = client.evals.create(
                    env=calc_env.env,
                    dataset="calc-live-32",
                    models=[pol_crash],
                    limit=6,
                    samples=1,
                    idempotency_key="live-crash-resume-77",
                )
                self.assertEqual(ev1.status, "awaiting_outputs")
                # Simulate half the cells posted before client died (no complete_eval call).
                partial = [
                    {
                        "model": "calc-good",
                        "thinking": "auto",
                        "preserve_thinking": False,
                        "task_index": i,
                        "task_id": records[i]["id"],
                        "sample_index": 0,
                        "record": records[i],
                        "input": [{"role": "user", "content": records[i]["prompt"]}],
                        "output": str(records[i]["expected_output"]),
                        "expected_output": records[i]["expected_output"],
                        "scores": {"correct": 1.0},
                        "error": None,
                        "trajectory": {
                            "messages": [
                                {"role": "user", "content": records[i]["prompt"]},
                                {"role": "assistant", "content": str(records[i]["expected_output"])},
                            ],
                            "turns": 1,
                            "finish_reason": "done",
                            "error": None,
                        },
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cost_usd": 0.0},
                    }
                    for i in range(3)
                ]
                client.wire.post_eval_outputs(ev1.id, {"outputs": partial})

                with calls_lock:
                    before_resume = calls_by_model.get("calc-good", 0)
                ev2 = client.evals.create(
                    env=calc_env.env,
                    dataset="calc-live-32",
                    models=[pol_crash],
                    limit=6,
                    samples=1,
                    idempotency_key="live-crash-resume-77",
                ).wait(timeout=120)
                with calls_lock:
                    after_resume = calls_by_model.get("calc-good", 0)
            finally:
                pol_crash.close()

            self.assertEqual(ev2.id, ev1.id)
            self.assertEqual(ev2.status, "completed")
            # 3 remaining tasks * 2 turns (tool call + answer) = 6 calls; tasks 0..2 were NOT re-run.
            self.assertEqual(after_resume - before_resume, 6)
            self.assertAlmostEqual(ev2.summary[0].overall, 1.0)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
