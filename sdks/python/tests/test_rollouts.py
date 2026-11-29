"""The rollout runner with fake policies: segments, outcomes, timeouts, teardown, concurrency,
async environments, and with_advantages in closed form. No server: test_live_rl.py runs the
same loop on the CPU trainer worker."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import unittest
from typing import Any
from unittest import mock

import _fakes  # noqa: F401  (puts the SDK on sys.path)

import grad
from grad import Environment, Observation, Rubric, Scorer, Task, TrainerOpError, Trajectory, advantages, environments
from grad import _rollouts
from grad.policies import PolicyError, TurnRequest, TurnResult

EOT = 999


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression."""
    return str(eval(expression, {"__builtins__": {}}))  # noqa: S307 - test fixture


def correct(t: Trajectory) -> bool:
    return t.text.rsplit(" ", 1)[-1] == t.expected_output


TASKS = [Task(prompt=f"What is {a} * {b}?", expected_output=str(a * b), id=f"t{i}", metadata={"expr": f"{a} * {b}"}) for i, (a, b) in enumerate([(12, 7), (31, 3), (5, 5)])]


def calc_env(**kw: Any) -> grad.ToolsEnvironment:
    return environments.Tools([calculator], rubric=Rubric([Scorer("correct", fn=correct)]), max_turns=4, **kw)


class CalcPolicy:
    """A token policy shaped like a trainer snapshot: turn 0 renders the chat, later turns
    extend the trajectory's tokens by a delta; the 'model' calls the calculator once, then
    answers with what it returned (or ``wrong`` on the given sample indexes)."""

    label = "fake@0"

    def __init__(self, *, wrong: set[str] | None = None, delay: float = 0.0, reset_on: int | None = None, unparsed: bool = False) -> None:
        self.wrong = wrong or set()
        self.delay = delay
        self.reset_on = reset_on
        self.unparsed = unparsed
        self.calls = 0
        self.lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        return {"label": self.label, "trainer_id": "trn_fake", "snapshot_seq": 3, "step": 0}

    def turn(self, req: TurnRequest) -> TurnResult:
        with self.lock:
            self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        turn = sum(1 for m in req.messages if m["role"] == "assistant")
        if req.tokens is None:
            prompt = [100 + i for i in range(3 * len(req.messages))]
        elif self.reset_on == turn:
            prompt = [400 + i for i in range(3 * len(req.messages))]
        else:
            prompt = list(req.tokens) + [200] * 3
        last = req.messages[-1]
        if self.unparsed:
            msg = {"role": "assistant", "content": "<tool_call>{bad"}
            return TurnResult(message=msg, text="<tool_call>{bad", parsed=False, prompt_tokens=prompt, tokens=[7, 8, EOT], logprobs=[-0.5, -0.5, -0.1])
        if last["role"] == "user" or "error" in str(last["content"]):  # a tool error: call again
            expr = next(m for m in req.messages if m["role"] == "user")["content"].removeprefix("What is ").removesuffix("?")
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calculator", "arguments": json.dumps({"expression": expr})}}]}
            tokens = [10, 11, 12, EOT]
        else:
            result = "0" if req.seed is not None and req.seed // 1000 % 2 == 0 and self.wrong else last["content"]
            msg = {"role": "assistant", "content": f"The answer is {result}"}
            tokens = [20, 21, EOT]
        return TurnResult(message=msg, text=str(msg["content"]), prompt_tokens=prompt, tokens=tokens, logprobs=[-0.25] * len(tokens), reset=self.reset_on == turn and req.tokens is not None, usage={"prompt_tokens": len(prompt), "completion_tokens": len(tokens), "cost_usd": 0.001})


class Runner(unittest.TestCase):
    def test_tool_rollouts_build_exact_segments_scores_and_groups_in_task_order(self) -> None:
        env = calc_env(tasks=TASKS)
        groups = env.rollout_groups(CalcPolicy(), group_size=2, max_tokens=64)
        self.assertEqual([g[0].task_id for g in groups], ["t0", "t1", "t2"])
        t = groups[0][0]
        self.assertEqual((t.finish_reason, t.turns, t.reward, t.scores), ("done", 2, 1.0, {"correct": 1.0}))
        self.assertEqual([m["role"] for m in t.messages], ["user", "assistant", "tool", "assistant"])
        self.assertEqual(t.messages[2]["content"], "84")
        self.assertEqual(len(t.segments), 1)
        seg = t.segments[0]
        # turn 0: 3 prompt tokens + 4 sampled; turn 1: 3 delta tokens + 3 sampled
        self.assertEqual(seg.tokens, [100, 101, 102, 10, 11, 12, EOT, 200, 200, 200, 20, 21, EOT])
        self.assertEqual(seg.weights, [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1])
        self.assertEqual(seg.turn_ids, [-1, -1, -1, 0, 0, 0, 0, -1, -1, -1, 1, 1, 1])
        self.assertEqual(seg.sampling_logprobs[:4], [0.0, 0.0, 0.0, -0.25])
        self.assertTrue(all(len(x) == len(seg.tokens) for x in (seg.weights, seg.sampling_logprobs, seg.turn_ids)))
        self.assertEqual(t.usage["completion_tokens"], 7)
        self.assertAlmostEqual(t.usage["cost_usd"], 0.002)
        self.assertEqual(t.policy["snapshot_seq"], 3)
        self.assertEqual(t.sampling, {"temperature": 1.0, "top_p": 1.0, "max_tokens": 64})
        self.assertEqual((t.task_index, t.sample_index), (0, 0))
        self.assertNotIn("segments", t.to_record())
        self.assertNotIn("reward", t.to_record())
        m = grad.rollout_metrics(groups)
        self.assertEqual((m["rollouts"], m["mean_reward"], m["error_rate"], m["timeout_rate"], m["mean_turns"]), (6.0, 1.0, 0.0, 0.0, 2.0))

    def test_iter_rollout_groups_streams_groups_as_they_finish(self) -> None:
        class SlowFirst(CalcPolicy):
            def turn(self, req: TurnRequest) -> TurnResult:
                if "12 * 7" in req.messages[0]["content"]:
                    time.sleep(0.3)
                return super().turn(req)

        env = calc_env()
        order = [g[0].task_id for g in env.iter_rollout_groups(SlowFirst(), TASKS, group_size=2)]
        self.assertEqual(order[-1], "t0")
        self.assertEqual(sorted(order), ["t0", "t1", "t2"])

    def test_a_reset_opens_a_new_segment(self) -> None:
        groups = calc_env().rollout_groups(CalcPolicy(reset_on=1), TASKS[:1], group_size=1)
        t = groups[0][0]
        self.assertEqual(len(t.segments), 2)
        self.assertEqual(t.segments[1].tokens[:3], [400, 401, 402])
        self.assertEqual(t.segments[1].weights[0], 0.0)
        self.assertEqual(t.metrics["resets"], 1.0)
        self.assertEqual(grad.rollout_metrics(groups)["reset_rate"], 1.0)
        self.assertEqual(len(grad.Datum.from_trajectory(t, 0.5)), 2)

    def test_prompt_tokens_that_do_not_extend_the_trajectory_are_an_error(self) -> None:
        class Broken(CalcPolicy):
            def turn(self, req: TurnRequest) -> TurnResult:
                out = super().turn(req)
                if req.tokens is not None:
                    out.prompt_tokens = [1] + list(out.prompt_tokens or [])[1:]
                return out

        t = calc_env().rollout_groups(Broken(), TASKS[:1], group_size=1)[0][0]
        self.assertEqual(t.finish_reason, "error")
        self.assertIn("do not extend", t.error or "")

    def test_an_unparsed_reply_goes_to_the_environment_as_text_and_ends_the_rollout(self) -> None:
        groups = calc_env().rollout_groups(CalcPolicy(unparsed=True), TASKS[:1], group_size=2)
        t = groups[0][0]
        self.assertEqual((t.finish_reason, t.turns, t.reward), ("done", 1, 0.0))
        self.assertEqual(t.messages[-1], {"role": "assistant", "content": "<tool_call>{bad"})
        self.assertEqual(t.segments[0].weights[-3:], [1.0, 1.0, 1.0])  # trained on: the policy's mistake
        self.assertEqual(grad.rollout_metrics(groups)["parse_fail_rate"], 1.0)

    def test_length_and_context_full_end_the_rollout_and_are_trained_on(self) -> None:
        class Truncated(CalcPolicy):
            def turn(self, req: TurnRequest) -> TurnResult:
                out = super().turn(req)
                out.finish_reason = "length"
                return out

        t = calc_env().rollout_groups(Truncated(), TASKS[:1], group_size=1)[0][0]
        self.assertEqual((t.finish_reason, t.turns, t.failed), ("length", 1, False))
        self.assertEqual(grad.rollout_metrics([[t]])["truncation_rate"], 1.0)

    def test_max_turns_and_observation_rewards(self) -> None:
        class Loop(Environment[None]):
            def step(self, handle: None, action: grad.Action) -> Observation:
                return Observation(text="again", reward=0.25)

            def evaluate(self, handle: None, trajectory: Trajectory) -> float:
                return 0.5

        t = Loop(max_turns=2).rollout_groups(CalcPolicy(), TASKS[:1], group_size=1)[0][0]
        self.assertEqual((t.finish_reason, t.turns), ("max_turns", 2))
        self.assertEqual(t.scores, {"reward": 0.5, "step_reward": 0.5})
        self.assertEqual(t.reward, 0.5)  # no rubric: the scores weighted equally
        self.assertEqual(t.messages[2], {"role": "user", "content": "again", "train": False})

    def test_an_invalid_continuation_ends_the_rollout_like_a_truncation(self) -> None:
        class NoContinue(CalcPolicy):
            def turn(self, req: TurnRequest) -> TurnResult:
                if req.tokens is not None:
                    raise grad.GradAPIError(status=422, code="invalid_continuation", title="x", detail="the last turn did not end with the end-of-turn token", request_id=None, method="POST", url="u")
                return super().turn(req)

        t = calc_env().rollout_groups(NoContinue(), TASKS[:1], group_size=1)[0][0]
        self.assertEqual((t.finish_reason, t.turns), ("length", 1))


class Failures(unittest.TestCase):
    def test_a_hung_environment_times_out_tears_down_and_the_others_finish(self) -> None:
        release = threading.Event()
        torn: list[Any] = []

        class Hangs(Environment[dict[str, Any]]):
            def setup(self, task: Task, rollout_id: str) -> dict[str, Any]:
                return {"task": task.id}

            def step(self, handle: dict[str, Any], action: grad.Action) -> Observation:
                if handle["task"] == "t1":
                    release.wait(10)
                return Observation(done=True)

            def evaluate(self, handle: dict[str, Any], trajectory: Trajectory) -> float:
                return 1.0

            def teardown(self, handle: dict[str, Any]) -> None:
                torn.append(handle["task"])

        start = time.monotonic()
        groups = Hangs().rollout_groups(CalcPolicy(), TASKS, group_size=2, max_concurrency=3, timeout_s=0.3)
        self.assertLess(time.monotonic() - start, 5)
        by_task = {g[0].task_id: g for g in groups}
        self.assertEqual([t.finish_reason for t in by_task["t1"]], ["timeout", "timeout"])
        self.assertTrue(all(t.failed and t.reward is None for t in by_task["t1"]))
        self.assertIn("timeout_s=0.3", by_task["t1"][0].error or "")
        self.assertEqual([t.finish_reason for t in by_task["t0"] + by_task["t2"]], ["done"] * 4)
        self.assertEqual(sorted(torn), ["t0", "t0", "t1", "t1", "t2", "t2"])  # teardown ran for the hung ones too
        self.assertEqual(grad.rollout_metrics(groups)["timeout_rate"], 2 / 6)
        release.set()

    def test_waiting_for_the_policy_does_not_count_against_timeout_s(self) -> None:
        t = calc_env().rollout_groups(CalcPolicy(delay=0.15), TASKS[:1], group_size=1, timeout_s=0.1)[0][0]
        self.assertEqual(t.finish_reason, "done")
        self.assertLess(t.metrics["env_seconds"], 0.1)

    def test_when_every_slot_is_held_by_a_hung_call_it_raises_environment_hung(self) -> None:
        release = threading.Event()

        class AllHang(Environment[None]):
            def step(self, handle: None, action: grad.Action) -> Observation:
                release.wait(10)
                return Observation(done=True)

        with self.assertRaises(grad.EnvironmentHung):
            list(AllHang().iter_rollout_groups(CalcPolicy(), TASKS, group_size=2, max_concurrency=2, timeout_s=0.1))
        release.set()

    def test_an_async_environment_runs_on_the_shared_loop_and_a_hung_call_is_cancelled(self) -> None:
        cancelled: list[str] = []
        loops: set[int] = set()

        class AsyncEnv(Environment[str]):
            async def setup(self, task: Task, rollout_id: str) -> str:
                loops.add(id(asyncio.get_running_loop()))
                return str(task.id)

            async def step(self, handle: str, action: grad.Action) -> Observation:
                if handle == "t2":
                    try:
                        await asyncio.sleep(10)
                    except asyncio.CancelledError:
                        cancelled.append(handle)
                        raise
                await asyncio.sleep(0.01)
                return Observation(done=True)

            async def evaluate(self, handle: str, trajectory: Trajectory) -> dict[str, float]:
                return {"ok": 1.0}

        groups = AsyncEnv().rollout_groups(CalcPolicy(), TASKS, group_size=2, timeout_s=0.3)
        reasons = {g[0].task_id: [t.finish_reason for t in g] for g in groups}
        self.assertEqual(reasons, {"t0": ["done", "done"], "t1": ["done", "done"], "t2": ["timeout", "timeout"]})
        self.assertEqual(len(loops), 1)
        for _ in range(50):
            if len(cancelled) == 2:
                break
            time.sleep(0.02)
        self.assertEqual(cancelled, ["t2", "t2"])

    def test_a_flaky_tool_is_returned_to_the_model_as_a_tool_error(self) -> None:
        calls = {"n": 0}

        def flaky(expression: str) -> str:
            """Evaluate, failing every other call."""
            calls["n"] += 1
            if calls["n"] % 2:
                raise ConnectionError("upstream reset")
            return calculator(expression)

        env = environments.Tools([flaky], rubric=Rubric([Scorer("correct", fn=correct)]), max_turns=4)
        env.functions = {"calculator": flaky}  # the policy calls it "calculator"
        t = env.rollout_groups(CalcPolicy(), TASKS[:1], group_size=1, max_concurrency=1)[0][0]
        self.assertIn("ConnectionError: upstream reset", t.messages[2]["content"])
        self.assertEqual([m["role"] for m in t.messages], ["user", "assistant", "tool", "assistant", "tool", "assistant"])
        self.assertEqual((t.finish_reason, t.turns, t.reward), ("done", 3, 1.0))

    def test_setup_is_retried_once_and_step_and_evaluate_errors_are_typed(self) -> None:
        attempts: dict[str, int] = {}

        class Flaky(Environment[str]):
            def setup(self, task: Task, rollout_id: str) -> str:
                attempts[rollout_id] = attempts.get(rollout_id, 0) + 1
                if task.id == "t0" and attempts[rollout_id] == 1:
                    raise OSError("first setup fails")
                if task.id == "t1":
                    raise OSError("setup always fails")
                return str(task.id)

            def step(self, handle: str, action: grad.Action) -> Observation:
                if handle == "t2":
                    raise ValueError("step broke")
                return Observation(done=True)

            def evaluate(self, handle: str, trajectory: Trajectory) -> float:
                return 1.0

        groups = {g[0].task_id: g[0] for g in Flaky().rollout_groups(CalcPolicy(), TASKS, group_size=1)}
        self.assertEqual(groups["t0"].finish_reason, "done")
        self.assertEqual((groups["t1"].finish_reason, groups["t1"].error), ("error", "OSError: setup always fails"))
        self.assertEqual((groups["t2"].finish_reason, groups["t2"].error), ("error", "ValueError: step broke"))
        self.assertEqual(sorted(attempts.values()), [1, 2, 2])

    def test_evaluate_must_return_scores_in_range(self) -> None:
        class Bad(Environment[None]):
            def evaluate(self, handle: None, trajectory: Trajectory) -> float:
                return 3.0

        t = Bad().rollout_groups(CalcPolicy(), TASKS[:1], group_size=1)[0][0]
        self.assertEqual(t.finish_reason, "error")
        self.assertIn("[0, 1]", t.error or "")

    def test_a_policy_error_fails_the_rollout_and_a_fatal_one_stops_everything_once(self) -> None:
        class Flaky(CalcPolicy):
            def turn(self, req: TurnRequest) -> TurnResult:
                if "31 * 3" in req.messages[0]["content"]:
                    raise PolicyError("endpoint answered 503")
                return super().turn(req)

        groups = {g[0].task_id: g[0] for g in calc_env().rollout_groups(Flaky(), TASKS, group_size=1)}
        self.assertEqual(groups["t1"].finish_reason, "error")
        self.assertIn("policy: PolicyError", groups["t1"].error or "")

        torn: list[str] = []

        class Torn(Environment[str]):
            def setup(self, task: Task, rollout_id: str) -> str:
                return str(task.id)

            def teardown(self, handle: str) -> None:
                torn.append(handle)

        class Broke(CalcPolicy):
            def turn(self, req: TurnRequest) -> TurnResult:
                time.sleep(0.05)
                raise TrainerOpError({"id": "op_1", "type": "sample", "seq": None, "error": {"code": "budget_exceeded", "message": "cap"}})

        with self.assertRaises(TrainerOpError) as ctx:
            Torn().rollout_groups(Broke(), TASKS * 4, group_size=2, max_concurrency=4)
        self.assertEqual(ctx.exception.code, "budget_exceeded")
        self.assertEqual(len(torn), 4)  # only the live ones were set up, and all were torn down

    def test_a_bug_in_a_policy_is_raised(self) -> None:
        class Bug(CalcPolicy):
            def turn(self, req: TurnRequest) -> TurnResult:
                raise KeyError("oops")

        with self.assertRaises(KeyError):
            calc_env().rollout_groups(Bug(), TASKS, group_size=1)

    def test_live_handles_never_exceed_max_concurrency(self) -> None:
        lock = threading.Lock()
        state = {"live": 0, "peak": 0}

        class Counted(Environment[None]):
            def setup(self, task: Task, rollout_id: str) -> None:
                with lock:
                    state["live"] += 1
                    state["peak"] = max(state["peak"], state["live"])

            def step(self, handle: None, action: grad.Action) -> Observation:
                time.sleep(0.005)
                return Observation(done=True)

            def evaluate(self, handle: None, trajectory: Trajectory) -> float:
                return 0.0

            def teardown(self, handle: None) -> None:
                with lock:
                    state["live"] -= 1

        groups = Counted().rollout_groups(CalcPolicy(), TASKS * 8, group_size=4, max_concurrency=6)  # 96 rollouts, 16x the limit
        self.assertEqual(sum(len(g) for g in groups), 96)
        self.assertLessEqual(state["peak"], 6)
        self.assertEqual(state["live"], 0)

    def test_leaving_the_iterator_early_stops_and_tears_down(self) -> None:
        torn: list[str] = []

        class Slow(Environment[str]):
            def setup(self, task: Task, rollout_id: str) -> str:
                return str(task.id)

            def step(self, handle: str, action: grad.Action) -> Observation:
                if handle != "t0":
                    time.sleep(0.2)
                return Observation(done=True)

            def evaluate(self, handle: str, trajectory: Trajectory) -> float:
                return 1.0

            def teardown(self, handle: str) -> None:
                torn.append(handle)

        it = Slow().iter_rollout_groups(CalcPolicy(), TASKS, group_size=1)
        first = next(it)
        it.close()
        self.assertEqual(first[0].task_id, "t0")
        self.assertEqual(sorted(torn), ["t0", "t1", "t2"])

    def test_a_judge_is_refused_in_training_rollouts(self) -> None:
        env = environments.Tools([calculator], rubric=Rubric([grad.Judge(model="qwen/qwen3-32b")]))
        with self.assertRaisesRegex(ValueError, "Judge items"):
            env.rollout_groups(CalcPolicy(), TASKS)

    def test_bad_arguments(self) -> None:
        env = calc_env()
        with self.assertRaises(ValueError):
            env.rollout_groups(CalcPolicy(), [])
        with self.assertRaises(ValueError):
            env.rollout_groups(CalcPolicy(), None)
        with self.assertRaises(ValueError):
            env.rollout_groups(CalcPolicy(), TASKS, group_size=0)
        with self.assertRaises(ValueError):
            env.rollout_groups(CalcPolicy(), TASKS, timeout_s=0)
        with self.assertRaises(ValueError):
            env.rollout_groups(CalcPolicy(), TASKS, max_turns=0)
        with self.assertRaises(TypeError):
            env.rollout_groups(object(), TASKS)
        with self.assertRaises(TypeError):
            env.rollout_groups(CalcPolicy(), [3])
        records = [{"prompt": "What is 2 * 3?", "expected_output": "6", "id": "r1"}]
        self.assertEqual(env.rollout_groups(CalcPolicy(), records, group_size=1)[0][0].reward, 1.0)

    def test_async_tool_in_tools_environment_is_cancelled_on_timeout(self) -> None:
        cancelled: list[str] = []

        async def slow_calc(expression: str) -> str:
            """Evaluate arithmetic slowly on 12 * 7."""
            if "12 * 7" in expression:
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    cancelled.append(expression)
                    raise
            return calculator(expression)

        env = environments.Tools([slow_calc], rubric=Rubric([Scorer("correct", fn=correct)]), max_turns=4)
        env.functions = {"calculator": slow_calc}
        # max_concurrency=1: if the hung async tool wasn't cancelled, task 1 would hit EnvironmentHung!
        groups = env.rollout_groups(CalcPolicy(), TASKS[:2], group_size=1, max_concurrency=1, timeout_s=0.15)
        self.assertEqual([g[0].finish_reason for g in groups], ["timeout", "done"])
        self.assertEqual(len(cancelled), 1)

    def test_fatal_error_does_not_hang_on_blocked_sibling_policy_call_and_runs_teardown(self) -> None:
        release = threading.Event()
        torn: list[str] = []

        class Tracked(Environment[str]):
            def setup(self, task: Task, rollout_id: str) -> str:
                return str(task.id)

            def teardown(self, handle: str) -> None:
                torn.append(handle)

        class FatalAndBlocked(CalcPolicy):
            def turn(self, req: TurnRequest) -> TurnResult:
                if "12 * 7" in req.messages[0]["content"]:
                    time.sleep(0.05)
                    raise TrainerOpError({"id": "op_1", "type": "sample", "seq": None, "error": {"code": "budget_exceeded", "message": "cap"}})
                release.wait(10)
                return super().turn(req)

        with mock.patch.object(_rollouts, "TEARDOWN_S", 0.3):
            start = time.monotonic()
            with self.assertRaises(TrainerOpError) as ctx:
                Tracked().rollout_groups(FatalAndBlocked(), TASKS[:2], group_size=1, max_concurrency=2)
            elapsed = time.monotonic() - start
        release.set()
        self.assertEqual(ctx.exception.code, "budget_exceeded")
        self.assertLess(elapsed, 2.0)
        self.assertEqual(sorted(torn), ["t0", "t1"])

    def test_empty_observation_with_done_false_fails_with_clear_error(self) -> None:
        class EmptyObs(Environment[None]):
            def step(self, handle: None, action: grad.Action) -> Observation:
                return Observation(done=False)

            def evaluate(self, handle: None, trajectory: Trajectory) -> float:
                return 0.0

        t = EmptyObs(max_turns=3).rollout_groups(CalcPolicy(), TASKS[:1], group_size=1)[0][0]
        self.assertEqual(t.finish_reason, "error")
        self.assertIn("done=False", t.error or "")

    def test_reset_rate_ignores_zero_turn_failed_rollouts(self) -> None:
        failed = [Trajectory(turns=0, finish_reason="error") for _ in range(3)]
        ok = Trajectory(turns=3, finish_reason="done", metrics={"resets": 2.0})
        m = grad.rollout_metrics([failed + [ok]])
        self.assertEqual(m["reset_rate"], 1.0)


def traj(reward: float | None, *, reason: str = "done", top_p: float = 1.0, temperature: float = 1.0, tokens: bool = True) -> Trajectory:
    t = Trajectory(reward=reward, finish_reason=reason, sampling={"temperature": temperature, "top_p": top_p}, policy={"trainer_id": "trn_x", "snapshot_seq": 5})
    if tokens:
        seg = grad.TokenSegment()
        seg.add([1, 2])
        seg.add([3, 4], 0, [-0.5, -0.25])
        t.segments.append(seg)
    return t


class Advantages(unittest.TestCase):
    def test_estimators_in_closed_form(self) -> None:
        r = [1.0, 0.0, 0.0, 1.0]
        self.assertEqual(advantages.GroupMean()(r), [0.5, -0.5, -0.5, 0.5])
        self.assertEqual(advantages.GroupStd()(r), [1.0, -1.0, -1.0, 1.0])  # std 0.5
        for got, want in zip(advantages.RLOO()(r), [2 / 3, -2 / 3, -2 / 3, 2 / 3]):
            self.assertAlmostEqual(got, want, places=12)
        self.assertAlmostEqual(advantages.GroupStd(min_std=1.0)([0.6, 0.4])[0], 0.1)  # std 0.1 < min_std: divided by 1
        self.assertAlmostEqual(advantages.GroupStd()([0.6, 0.4])[0], 1.0)
        self.assertEqual(advantages.GroupStd()([1.0, 1.0]), [0.0, 0.0])  # constant: 0, not NaN
        with self.assertRaises(ValueError):
            advantages.RLOO()([1.0])
        with self.assertRaises(ValueError):
            advantages.GroupStd(min_std=0)
        with self.assertRaises(ValueError):
            advantages.GroupStd(min_std=float("inf"))
        with self.assertRaises(ValueError):
            advantages.GroupStd(min_std=True)  # type: ignore[arg-type]

    def test_with_advantages_skip_zero_var_bool_and_non_finite_checks(self) -> None:
        # skip_zero_var=True must use the default 1e-6 threshold, NOT numeric 1 (which would drop all [0, 1] rewards!).
        batch = grad.with_advantages([[traj(1.0), traj(0.0)], [traj(0.5), traj(0.5)]], skip_zero_var=True)
        self.assertEqual(len(batch), 2)
        self.assertEqual((batch.metrics["groups_used"], batch.metrics["groups_skipped"]), (1.0, 1.0))
        kept = grad.with_advantages([[traj(0.5), traj(0.5)]], skip_zero_var=False)
        self.assertEqual(len(kept), 2)
        with self.assertRaises(ValueError):
            grad.with_advantages([[traj(1.0), traj(0.0)]], skip_zero_var=-0.1)
        with self.assertRaises(ValueError):
            grad.with_advantages([[traj(float("nan")), traj(1.0)]])
        with self.assertRaises(ValueError):
            grad.with_advantages([[traj(1.0), traj(0.0)]], lambda _r: [1.0])
        with self.assertRaises(ValueError):
            grad.with_advantages([[traj(1.0), traj(0.0)]], lambda _r: [float("nan"), 0.0])

    def test_with_advantages_builds_datums_and_drops_what_it_should(self) -> None:
        groups = [
            [traj(1.0), traj(0.0), traj(None, reason="timeout")],  # the timeout is dropped
            [traj(0.5), traj(0.5)],  # zero variance: skipped
            [traj(1.0), traj(None, reason="error")],  # one left: skipped
        ]
        batch = grad.with_advantages(groups, advantages.GroupMean())
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch.temperature, 1.0)
        self.assertEqual(batch[0].advantages, [0.0, 0.0, 0.5, 0.5])
        self.assertEqual(batch[1].advantages, [0.0, 0.0, -0.5, -0.5])
        self.assertEqual(batch[0].sampling_logprobs, [0.0, 0.0, -0.5, -0.25])
        self.assertEqual(batch[0].weights, [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(batch.sources, [("trn_x", 5), ("trn_x", 5)])
        self.assertEqual((batch.metrics["groups_used"], batch.metrics["groups_skipped"], batch.metrics["datums"]), (1.0, 2.0, 2.0))
        self.assertEqual(batch.metrics["timeout_rate"], 1 / 7)
        kept = grad.with_advantages([[traj(0.5), traj(0.5)]], skip_zero_var=None)
        self.assertEqual([d.advantages for d in kept], [[0.0] * 4, [0.0] * 4])
        self.assertEqual(grad.mean_reward(groups), (1 + 0 + 0.5 + 0.5 + 1) / 5)

    def test_with_advantages_refuses_what_cannot_train(self) -> None:
        with self.assertRaisesRegex(ValueError, "top_p=0.9"):
            grad.with_advantages([[traj(1.0, top_p=0.9), traj(0.0)]])
        with self.assertRaisesRegex(ValueError, "temperature=0.0"):
            grad.with_advantages([[traj(1.0, temperature=0.0), traj(0.0, temperature=0.0)]])
        with self.assertRaisesRegex(ValueError, "different temperatures"):
            grad.with_advantages([[traj(1.0), traj(0.0)], [traj(1.0, temperature=0.7), traj(0.0, temperature=0.7)]])
        with self.assertRaisesRegex(ValueError, "no tokens"):
            grad.with_advantages([[traj(1.0, tokens=False), traj(0.0)]])
        with self.assertRaisesRegex(ValueError, "no tokens"):
            grad.Datum.from_trajectory(traj(1.0, tokens=False))
        self.assertEqual(grad.with_advantages([]).metrics, {"groups": 0.0, "groups_used": 0.0, "groups_skipped": 0.0, "datums": 0.0})

    def test_rollout_tokens_round_trip_to_with_advantages(self) -> None:
        groups = calc_env().rollout_groups(CalcPolicy(wrong={"x"}), TASKS[:2], group_size=4, seed=1)
        batch = grad.with_advantages(groups)
        for d in batch:
            self.assertEqual(d.tokens[0], 100)
            self.assertEqual({a for a, w in zip(d.advantages, d.weights) if not w}, {0.0})

    def test_thinking_and_preserve_thinking_forwarded_to_policy(self) -> None:
        seen: list[tuple[str | None, bool | None]] = []

        class RecordingPolicy(CalcPolicy):
            def turn(self, request: TurnRequest) -> TurnResult:
                seen.append((request.thinking, request.preserve_thinking))
                return super().turn(request)

        groups = calc_env().rollout_groups(
            RecordingPolicy(), TASKS[:1], group_size=1, thinking=False, preserve_thinking=True
        )
        self.assertEqual(len(groups), 1)
        self.assertGreaterEqual(len(seen), 2)
        self.assertTrue(all(item == ("off", True) for item in seen))
        with self.assertRaises(ValueError):
            calc_env().rollout_groups(RecordingPolicy(), TASKS[:1], group_size=1, thinking="bogus")
        with self.assertRaises(ValueError):
            calc_env().rollout_groups(RecordingPolicy(), TASKS[:1], group_size=1, preserve_thinking="yes")  # type: ignore[arg-type]

    def test_kl_exports_and_validation(self) -> None:
        from grad import KL, _rl

        self.assertIs(grad.KL, _rl.KL)
        self.assertIs(grad.KL, advantages.KL)

        class FakeTrainer:
            def forward(self, data: Any, weights: Any = "current", *, temperature: float | None = None) -> Any:
                raise AssertionError("should not be called")

        t: Any = FakeTrainer()
        kl = KL(trainer=t, coef=0.05)
        self.assertEqual((kl.coef, kl.weights, kl.discount), (0.05, "base", 0.0))
        self.assertEqual(KL(t, 0.1, weights="initial", discount=0.9).weights, "initial")
        self.assertEqual(KL(t, 0.1, weights="snapshot:12").weights, "snapshot:12")

        # Snapshot object normalized to "snapshot:<seq>".
        snap = grad.Snapshot(t, mock.Mock(seq=7, _done=False, _error=None))
        self.assertEqual(KL(t, 0.1, weights=snap).weights, "snapshot:7")

        with self.assertRaises(TypeError):
            KL(trainer=object(), coef=0.1)  # type: ignore[arg-type]
        for bad_coef in (-0.01, float("nan"), float("inf"), True, "0.1"):
            with self.subTest(bad_coef=bad_coef), self.assertRaises(ValueError):
                KL(trainer=t, coef=bad_coef)  # type: ignore[arg-type]
        for bad_discount in (-0.1, 1.0, 1.5, float("nan"), float("inf"), False):
            with self.subTest(bad_discount=bad_discount), self.assertRaises(ValueError):
                KL(trainer=t, coef=0.1, discount=bad_discount)  # type: ignore[arg-type]
        for bad_weights in ("", "   ", "bogus", "snapshot:0", "snapshot:-1", "snapshot:abc"):
            with self.subTest(bad_weights=bad_weights), self.assertRaises(ValueError):
                KL(trainer=t, coef=0.1, weights=bad_weights)
        with self.assertRaises(TypeError):
            KL(trainer=t, coef=0.1, weights=123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            grad.with_advantages([[traj(1.0), traj(0.0)]], kl="bad")  # type: ignore[arg-type]

    def test_kl_exact_math_discount_zero_and_nonzero_and_edge_cases(self) -> None:
        from grad import KL

        class RecordingTrainer:
            def __init__(self, ref_logprobs: list[list[float]]) -> None:
                self.ref_logprobs = ref_logprobs
                self.calls: list[dict[str, Any]] = []

            def forward(self, data: Any, weights: Any = "current", *, temperature: float | None = None) -> Any:
                self.calls.append({"data": list(data), "weights": weights, "temperature": temperature})
                out = mock.Mock(logprobs=self.ref_logprobs)
                return mock.Mock(result=lambda: out)

        def make_traj(reward: float, segs: list[tuple[list[int], list[float], list[float]]], *, temperature: float = 0.7) -> Trajectory:
            t = Trajectory(reward=reward, finish_reason="done", sampling={"temperature": temperature, "top_p": 1.0}, policy={"trainer_id": "trn_1", "snapshot_seq": 3})
            for toks, ws, slps in segs:
                t.segments.append(grad.TokenSegment(tokens=list(toks), weights=list(ws), sampling_logprobs=list(slps), turn_ids=[-1 if w == 0 else 0 for w in ws]))
            return t

        # 1. Exact math for discount=0.0, temperature forwarding, weights="initial", no input mutation.
        t0 = make_traj(1.0, [([10, 11, 12, 13], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, -1.0, -2.0])])
        t1 = make_traj(0.0, [([10, 11, 14, 15], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, -0.5, -1.5])])
        orig_seg0 = list(t0.segments[0].sampling_logprobs)
        ref = [[0.0, 0.0, -1.5, -1.0], [0.0, 0.0, -2.0, -1.5]]
        trainer: Any = RecordingTrainer(ref)
        batch = grad.with_advantages([[t0, t1]], advantages.GroupMean(), kl=KL(trainer, coef=0.2, weights="initial", discount=0.0))
        self.assertEqual(len(trainer.calls), 1)
        self.assertEqual(trainer.calls[0]["weights"], "initial")
        self.assertEqual(trainer.calls[0]["temperature"], 0.7)
        # diffs: [0.5, -1.0, 1.5, 0.0] -> avg_diff = 0.25, kl_v2 = 0.5 * (0.25 + 1.0 + 2.25 + 0) / 4 = 0.4375
        self.assertAlmostEqual(batch.metrics["kl_policy_ref"], 0.25, places=12)
        self.assertAlmostEqual(batch.metrics["kl_policy_ref_v2"], 0.4375, places=12)
        for got, want in zip(batch[0].advantages, [0.0, 0.0, 0.5 + 0.2 * (0.25 - 0.5), 0.5 + 0.2 * (0.25 - (-1.0))]):
            self.assertAlmostEqual(got, want, places=12)
        for got, want in zip(batch[1].advantages, [0.0, 0.0, -0.5 + 0.2 * (0.25 - 1.5), -0.5 + 0.2 * (0.25 - 0.0)]):
            self.assertAlmostEqual(got, want, places=12)
        self.assertEqual(t0.segments[0].sampling_logprobs, orig_seg0)

        # 2. Exact math for discount=0.9 over multi-turn action positions (obs tokens stay 0.0 and don't decay).
        tm0 = make_traj(1.0, [([10, 11, 12, 13, 14, 15, 16], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0], [0.0, 0.0, -1.0, -2.0, 0.0, 0.0, -0.5])])
        tm1 = make_traj(0.0, [([10, 11, 17], [0.0, 0.0, 1.0], [0.0, 0.0, -1.5])])
        ref_disc = [[0.0, 0.0, -1.5, -1.0, 0.0, 0.0, -2.0], [0.0, 0.0, -1.5]]
        trainer_disc: Any = RecordingTrainer(ref_disc)
        batch_disc = grad.with_advantages([[tm0, tm1]], advantages.GroupMean(), kl=KL(trainer_disc, coef=0.2, weights="snapshot:9", discount=0.9))
        self.assertEqual(trainer_disc.calls[0]["weights"], "snapshot:9")
        self.assertAlmostEqual(batch_disc.metrics["kl_policy_ref"], 0.25, places=12)
        # datum 0 raw pens at action pos (2, 3, 6): (-0.05, +0.25, -0.25)
        # discounted reverse cumsum: g6 = -0.25, g3 = 0.25 + 0.9*(-0.25) = 0.025, g2 = -0.05 + 0.9*0.025 = -0.0275
        want0 = [0.0, 0.0, 0.5 - 0.0275, 0.5 + 0.025, 0.0, 0.0, 0.5 - 0.25]
        for got, want in zip(batch_disc[0].advantages, want0):
            self.assertAlmostEqual(got, want, places=12)
        # datum 1 raw pen at pos 2: +0.05
        for got, want in zip(batch_disc[1].advantages, [0.0, 0.0, -0.5 + 0.05]):
            self.assertAlmostEqual(got, want, places=12)

        # 3. Multi-segment trajectory (2 segments on t_multi -> 3 datums total in 1 forward call).
        t_multi = make_traj(
            1.0,
            [
                ([1, 2, 3], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]),
                ([4, 5, 6], [0.0, 0.0, 1.0], [0.0, 0.0, -2.0]),
            ],
        )
        t_other = make_traj(0.0, [([7, 8, 9], [0.0, 0.0, 1.0], [0.0, 0.0, -1.5])])
        trainer_multi: Any = RecordingTrainer([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.5]])
        batch_multi = grad.with_advantages([[t_multi, t_other]], advantages.GroupMean(), kl=KL(trainer_multi, coef=0.3, weights="base"))
        self.assertEqual(len(trainer_multi.calls), 1)
        self.assertEqual(len(trainer_multi.calls[0]["data"]), 3)
        self.assertEqual(len(batch_multi), 3)
        # diffs: [0.0, -1.0, 0.0] -> avg_diff = -1/3
        self.assertAlmostEqual(batch_multi.metrics["kl_policy_ref"], -1.0 / 3.0, places=12)
        self.assertAlmostEqual(batch_multi[0].advantages[2], 0.5 + 0.3 * (-1.0 / 3.0 - 0.0), places=12)
        self.assertAlmostEqual(batch_multi[1].advantages[2], 0.5 + 0.3 * (-1.0 / 3.0 - (-1.0)), places=12)
        self.assertAlmostEqual(batch_multi[2].advantages[2], -0.5 + 0.3 * (-1.0 / 3.0 - 0.0), places=12)

        # 4. coef=0.0 and empty batch: zero RPC calls, kl_policy_ref omitted.
        noop_trainer: Any = RecordingTrainer([])
        b_zero = grad.with_advantages([[t0, t1]], advantages.GroupMean(), kl=KL(noop_trainer, coef=0.0))
        self.assertEqual(noop_trainer.calls, [])
        self.assertNotIn("kl_policy_ref", b_zero.metrics)
        self.assertEqual(b_zero[0].advantages, [0.0, 0.0, 0.5, 0.5])

        b_empty = grad.with_advantages([], kl=KL(noop_trainer, coef=0.1))
        self.assertEqual(noop_trainer.calls, [])
        self.assertNotIn("kl_policy_ref", b_empty.metrics)

        # 5. All zero-weight datums: zero RPC calls, kl_policy_ref=0.0; mixed zero-weight datum stays 0.0.
        tz0 = make_traj(1.0, [([1, 2, 3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])])
        tz1 = make_traj(0.0, [([1, 2, 3], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])])
        b_all_zero = grad.with_advantages([[tz0, tz1]], advantages.GroupMean(), kl=KL(noop_trainer, coef=0.1))
        self.assertEqual(noop_trainer.calls, [])
        self.assertEqual(b_all_zero.metrics["kl_policy_ref"], 0.0)
        self.assertEqual(b_all_zero.metrics["kl_policy_ref_v2"], 0.0)

        trainer_mixed: Any = RecordingTrainer([[0.0, 0.0, 0.0], [0.0, 0.0, -2.0, -1.5]])
        b_mixed = grad.with_advantages([[tz0, t1]], advantages.GroupMean(), kl=KL(trainer_mixed, coef=0.1))
        self.assertEqual(b_mixed[0].advantages, [0.0, 0.0, 0.0])
        self.assertAlmostEqual(b_mixed.metrics["kl_policy_ref"], 0.75, places=12)

        # 6. NaN/Inf and shape mismatch guards.
        bad_nan: Any = RecordingTrainer([[0.0, 0.0, float("nan"), -1.0], [0.0, 0.0, -2.0, -1.5]])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            grad.with_advantages([[t0, t1]], advantages.GroupMean(), kl=KL(bad_nan, coef=0.1))

        bad_rows: Any = RecordingTrainer([[0.0, 0.0, -1.5, -1.0]])
        with self.assertRaisesRegex(ValueError, "returned 1 logprob rows"):
            grad.with_advantages([[t0, t1]], advantages.GroupMean(), kl=KL(bad_rows, coef=0.1))

        bad_len: Any = RecordingTrainer([[0.0, 0.0, -1.5], [0.0, 0.0, -2.0, -1.5]])
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            grad.with_advantages([[t0, t1]], advantages.GroupMean(), kl=KL(bad_len, coef=0.1))

    def test_kl_snapshot_trainer_mismatch_and_top_k_refused(self) -> None:
        from grad import KL
        from grad.trainers import Future, Snapshot, SnapshotInfo, Trainer

        t_a = Trainer(id="trn_a", name="a", model="qwen/qwen3-8b")
        t_b = Trainer(id="trn_b", name="b", model="qwen/qwen3-8b")
        fut_b: Future[SnapshotInfo] = Future(t_b, 3, "snapshot", lambda x: x)
        snap_b = Snapshot(t_b, fut_b)

        with self.assertRaisesRegex(ValueError, "trn_b"):
            KL(t_a, coef=0.1, weights=snap_b)

        d = grad.Datum(tokens=[1, 2, 3], weights=[0.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "trn_b"):
            t_a.forward([d], weights=snap_b)

        # with_advantages refuses rollouts sampled with top_k set
        seg = grad.TokenSegment([1, 2, 3], [0.0, 1.0, 1.0], [0.0, -0.5, -0.5], [-1, 0, 0])
        t_topk0 = Trajectory(segments=[seg], reward=1.0, finish_reason="done", sampling={"temperature": 1.0, "top_p": 1.0, "top_k": 40})
        t_topk1 = Trajectory(segments=[seg], reward=0.0, finish_reason="done", sampling={"temperature": 1.0, "top_p": 1.0, "top_k": 40})
        with self.assertRaisesRegex(ValueError, "top_k"):
            grad.with_advantages([[t_topk0, t_topk1]])

    def test_group_scorer_in_rollout_groups_and_failures(self) -> None:
        # 1. Weighted combination of per-trajectory Scorer + sync & async GroupScorer (1-arg and 2-arg).
        seen_tasks: list[tuple[str | None, int]] = []

        def unique_answer(trajs: list[Trajectory]) -> list[float]:
            texts = [t.text for t in trajs]
            return [1.0 / texts.count(t.text) for t in trajs]

        async def task_bonus(task: Any, trajs: list[Trajectory]) -> list[float | None]:
            seen_tasks.append((task["id"], len(trajs)))
            return [1.0 if i == 0 else None for i in range(len(trajs))]

        rubric = Rubric(
            [
                Scorer("correct", fn=correct, weight=2.0),
                grad.GroupScorer(unique_answer, weight=1.0),
                grad.GroupScorer(task_bonus, weight=1.0),
            ]
        )
        env = environments.Tools([calculator], rubric=rubric, max_turns=4)
        groups = env.rollout_groups(CalcPolicy(wrong={"x"}), TASKS[:2], group_size=2, seed=1)
        self.assertEqual(len(groups), 2)
        self.assertEqual(sorted(seen_tasks), [("t0", 2), ("t1", 2)])
        for g in groups:
            # With wrong={"x"} and seed=1, sample 0 answers "0" and sample 1 answers the real result -> distinct texts -> unique_answer=1.0 each.
            self.assertEqual(g[0].scores, {"correct": 0.0, "unique_answer": 1.0, "task_bonus": 1.0})
            self.assertEqual(g[0].reward, grad.combine(rubric, g[0].scores))
            self.assertEqual(g[1].scores, {"correct": 1.0, "unique_answer": 1.0})
            self.assertEqual(g[1].reward, grad.combine(rubric, g[1].scores))
        # Identical answers (no wrong) get unique_answer = 0.5 each, and GroupScorer rewards feed straight into with_advantages.
        same_groups = env.rollout_groups(CalcPolicy(), TASKS[:1], group_size=2, seed=1)
        self.assertEqual(same_groups[0][0].scores["unique_answer"], 0.5)
        self.assertEqual(same_groups[0][1].scores["unique_answer"], 0.5)
        batch = grad.with_advantages(same_groups, advantages.GroupMean())
        self.assertEqual(len(batch), 2)

        # 2. Partial error/timeout trajectories excluded from GroupScorer; all-failed group skips GroupScorer.
        group_calls: list[int] = []

        def record_group(trajs: list[Trajectory]) -> list[float]:
            group_calls.append(len(trajs))
            return [0.8 for _ in trajs]

        class FlakyEnv(Environment[str]):
            def __init__(self) -> None:
                super().__init__(rubric=Rubric([Scorer("base", fn=lambda t: 0.4, weight=1.0), grad.GroupScorer(record_group, weight=1.0)]))
                self._n = 0
                self._lock = threading.Lock()

            def setup(self, task: Task, rollout_id: str) -> str:
                return str(task.id)

            def step(self, handle: str, action: grad.Action) -> Observation:
                if handle == "t1":
                    raise RuntimeError("all fail on t1")
                with self._lock:
                    idx = self._n
                    self._n += 1
                if idx == 0:
                    raise RuntimeError("one fails on t0")
                return Observation(done=True)

        partial_groups = FlakyEnv().rollout_groups(CalcPolicy(), TASKS[:2], group_size=3, max_concurrency=3)
        # t0 had 2 ok + 1 error -> GroupScorer called once with len 2; t1 had 0 ok -> skipped!
        self.assertEqual(group_calls, [2])
        ok_t0 = [t for t in partial_groups[0] if not t.failed]
        err_t0 = [t for t in partial_groups[0] if t.failed]
        self.assertEqual(len(ok_t0), 2)
        self.assertEqual(len(err_t0), 1)
        for t in ok_t0:
            self.assertEqual(t.scores, {"base": 0.4, "record_group": 0.8})
            self.assertEqual(t.reward, 0.6)
        self.assertEqual(err_t0[0].scores, {})
        self.assertIsNone(err_t0[0].reward)
        self.assertTrue(all(t.failed and t.reward is None for t in partial_groups[1]))

        # 3. GroupScorer exception raises ScorerError and tears down all in-flight handles cleanly.
        torn: list[str] = []
        torn_lock = threading.Lock()

        def failing_group(trajs: list[Trajectory]) -> list[float]:
            raise ValueError("bad group")

        class SlowTeardownEnv(Environment[str]):
            def __init__(self) -> None:
                super().__init__(rubric=Rubric([grad.GroupScorer(failing_group)]))

            def setup(self, task: Task, rollout_id: str) -> str:
                return f"{task.id}:{rollout_id}"

            def step(self, handle: str, action: grad.Action) -> Observation:
                if not handle.startswith("t0:"):
                    time.sleep(0.15)
                return Observation(done=True)

            def teardown(self, handle: str) -> None:
                with torn_lock:
                    torn.append(handle)

        with self.assertRaisesRegex(grad.ScorerError, "ValueError: bad group"):
            SlowTeardownEnv().rollout_groups(CalcPolicy(), TASKS[:2], group_size=1, max_concurrency=2)
        self.assertEqual(len(torn), 2)

        # 4. Judge is still refused in rollout_groups even when paired with GroupScorer.
        env_judge = environments.Tools([calculator], rubric=Rubric([grad.GroupScorer(unique_answer), grad.Judge(model="qwen/qwen3-32b")]))
        with self.assertRaisesRegex(ValueError, "Judge items"):
            env_judge.rollout_groups(CalcPolicy(), TASKS[:1], group_size=2)


class Patches(unittest.TestCase):
    def test_teardown_timeout_constant_bounds_the_stop(self) -> None:
        release = threading.Event()

        class Stuck(Environment[None]):
            def teardown(self, handle: None) -> None:
                release.wait(10)

        with mock.patch.object(_rollouts, "TEARDOWN_S", 0.2):
            start = time.monotonic()
            it = Stuck().iter_rollout_groups(CalcPolicy(delay=0.5), TASKS, group_size=1)
            with self.assertRaises(KeyboardInterrupt):
                with mock.patch.object(_rollouts.queue.Queue, "get", side_effect=KeyboardInterrupt):
                    next(it)
            self.assertLess(time.monotonic() - start, 3)
        release.set()


if __name__ == "__main__":
    unittest.main()
