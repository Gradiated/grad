"""Live CPU E2E tests for Phase 2 RL loops, snapshots, sample lane, continue prompts, and failure modes.

Runs against the real grad-server + Postgres + SeaweedFS + PyTorch CPU trainer worker
(``--worker torch``, ``test/tiny-qwen3``). Needs ``GRAD_TRAINER_PYTHON``.
"""

from __future__ import annotations

import math
import sys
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
from grad import Action, Environment, Grad, Observation, Rubric, Scorer, Task, Trajectory, advantages, environments, losses, optim  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
