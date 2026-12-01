"""Dedicated unit tests for grad.integrations.verifiers (Phase 11 Wave 1A).

Covers:
1. Forward-compatible structural ``verifiers.v1`` version guard (0.3.x rejected, 0.4.x clean,
   0.5.0 with compatible ``verifiers.v1`` warns & works, 0.5.0 without/incompatible raises).
2. Group-level rubric support (``score_group`` and group-scoped plural ``funcs`` -> ``GroupScorer``
   in ``env.rollout_groups``, ``client.evals.create(env=...)``, and ``grad.with_advantages``).
3. Proxy runner (``run_verifiers_via_proxy``, ``VerifiersProxyRunner``, ``env.run_via_proxy``)
   driving custom sync/async ``vf_env.rollout()`` / ``a_rollout()`` loops over a live loopback
   ``SnapshotProxy`` with automatic ``continue`` token alignment and end-to-end PPO ``forward_backward``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import types
import unittest
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from unittest import mock

import _fakes  # noqa: F401
from _fakes import make_client
from test_env_evals import FakeEnvEvalServer
from test_trainer_endpoint import FakeEndpointSnapshot
from test_rollouts import CalcPolicy
from test_trainers import FakeTrainerServer, f32, i32

import grad
from grad import GroupScorer, ScorerError, Task, Trajectory, losses
from grad.integrations import (
    VerifiersEnvironment,
    VerifiersProxyRunner,
    from_verifiers,
    run_verifiers_via_proxy,
)
from grad.trainers import Sample, SampledPrompt, SampleResult


@contextlib.contextmanager
def stub_verifiers_pkg(
    *,
    version: str | None = "0.4.2",
    include_v1: bool = True,
    v1_attrs: dict[str, Any] | None = None,
) -> Iterator[types.ModuleType | None]:
    pkg = types.ModuleType("verifiers")
    if version is not None:
        setattr(pkg, "__version__", version)
    v1_mod: types.ModuleType | None = None
    saved = {k: sys.modules.get(k) for k in ("verifiers", "verifiers.v1")}
    sys.modules["verifiers"] = pkg
    if include_v1:
        v1_mod = types.ModuleType("verifiers.v1")
        for attr_name, attr_val in (v1_attrs or {}).items():
            setattr(v1_mod, attr_name, attr_val)
        setattr(pkg, "v1", v1_mod)
        sys.modules["verifiers.v1"] = v1_mod
    else:
        sys.modules.pop("verifiers.v1", None)
    try:
        yield v1_mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class _DummyBaseRubric:
    """Simulates Prime ``verifiers.v1.Rubric`` base class with a default ``score_group``."""

    def score_group(self, states: list[dict[str, Any]]) -> None:  # pragma: no cover - never called when unmodified
        for st in states:
            st["reward"] = 0.0


class VerifiersVersionGuardTests(unittest.TestCase):
    def test_structural_version_guard_matrix(self) -> None:
        dummy = mock.Mock()

        # Missing verifiers -> ImportError
        with mock.patch.dict(sys.modules, {"verifiers": None, "verifiers.v1": None}):
            with self.assertRaises(ImportError) as exc_missing:
                from_verifiers(dummy)
            self.assertIn("grad-sdk[verifiers]", str(exc_missing.exception))

        # Legacy 0.3.x and 0.4.0 pre-releases -> hard RuntimeError
        for legacy in ("0.3.0", "0.3.9", "0.4.0a1", "0.4.0rc1"):
            with self.subTest(legacy=legacy), stub_verifiers_pkg(version=legacy, include_v1=False):
                with self.assertRaises(RuntimeError) as exc_v0:
                    from_verifiers(dummy)
                self.assertIn(legacy, str(exc_v0.exception))
                self.assertIn("verifiers.v1", str(exc_v0.exception))

        # Supported 0.4.x with verifiers.v1 -> clean, zero warnings
        with stub_verifiers_pkg(version="0.4.4", include_v1=True, v1_attrs={"Rubric": _DummyBaseRubric}):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                env = from_verifiers(dummy)
            self.assertIsInstance(env, VerifiersEnvironment)
            self.assertEqual(caught, [])

        # 0.5.0 with compatible verifiers.v1 -> warns once & works
        with stub_verifiers_pkg(version="0.5.0", include_v1=True, v1_attrs={"Rubric": _DummyBaseRubric}):
            with self.assertWarns(UserWarning) as warn_ctx:
                env_05 = from_verifiers(dummy)
            self.assertIsInstance(env_05, VerifiersEnvironment)
            self.assertIn("0.5.0", str(warn_ctx.warning))
            self.assertIn("verifiers.v1", str(warn_ctx.warning))

        # 0.5.0 without verifiers.v1 -> RuntimeError mentioning 0.5.0 and verifiers.v1
        with stub_verifiers_pkg(version="0.5.0", include_v1=False):
            with self.assertRaises(RuntimeError) as exc_05_missing:
                from_verifiers(dummy)
            self.assertIn("0.5.0", str(exc_05_missing.exception))
            self.assertIn("verifiers.v1", str(exc_05_missing.exception))

        # 0.5.0 with structurally incompatible verifiers.v1 (public symbols without expected v1 API) -> RuntimeError
        with stub_verifiers_pkg(version="0.5.0", include_v1=True, v1_attrs={"UnrelatedSymbol": object()}):
            with self.assertRaises(RuntimeError) as exc_incompat:
                from_verifiers(dummy)
            self.assertIn("interface", str(exc_incompat.exception))

        # Fallback to importlib.metadata when __version__ is missing
        with stub_verifiers_pkg(version=None, include_v1=True, v1_attrs={"Env": object}):
            with mock.patch("importlib.metadata.version", return_value="0.4.5"):
                self.assertIsInstance(from_verifiers(dummy), VerifiersEnvironment)


class GroupVFEnvMixin:
    def env_response(self, messages: list[dict[str, Any]], state: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        last = messages[-1]
        out: list[dict[str, Any]] = []
        for tc in last.get("tool_calls") or []:
            args = json.loads(tc["function"]["arguments"])
            val = str(eval(args["expression"], {"__builtins__": {}}))  # noqa: S307 - test fixture
            out.append({"role": "tool", "tool_call_id": tc["id"], "content": val})
        return out, state


class VerifiersGroupRubricTests(unittest.TestCase):
    def test_score_group_exposed_as_group_scorer_in_rollouts_and_evals(self) -> None:
        observed_calls: list[dict[str, Any]] = []

        class RankingRubric:
            def score_group(
                self,
                completions: list[list[dict[str, Any]]],
                states: list[dict[str, Any]],
                answers: list[Any],
                infos: list[dict[str, Any]],
            ) -> list[float]:
                observed_calls.append(
                    {"n": len(completions), "states": [s.get("tag") for s in states], "answers": answers, "infos": infos}
                )
                # Score uniquely longer/correct completions higher relative to the group.
                texts = [str(c[-1].get("content", "")) if c else "" for c in completions]
                counts = {t: texts.count(t) for t in texts}
                out: list[float] = []
                for text, ans in zip(texts, answers):
                    base = 0.8 if text.endswith(str(ans)) else 0.2
                    diversity = 0.2 if counts[text] == 1 else 0.0
                    out.append(round(base + diversity, 4))
                return out

        class GroupVFEnv(GroupVFEnvMixin):
            name = "vf-rank"
            max_turns = 2
            dataset = [{"id": "g0", "prompt": "What is 6 * 7?", "answer": "42", "info": {"topic": "mul"}}]
            rubric = RankingRubric()

            def setup_state(self, state: dict[str, Any]) -> dict[str, Any]:
                state["tag"] = "seeded"
                return state

        with stub_verifiers_pkg(version="0.4.2", v1_attrs={"Rubric": _DummyBaseRubric}):
            env = from_verifiers(GroupVFEnv(), version="1")
            gs = env.group_scorer()
            self.assertIsInstance(gs, GroupScorer)
            self.assertIsNotNone(env.rubric)
            assert env.rubric is not None
            self.assertEqual(len(env.rubric.group_scorers), 1)
            self.assertEqual(env.rubric.group_scorers[0].name, "reward")

            # Run rollout_groups with CalcPolicy where sample 0 is wrong and sample 1 is right
            groups = env.rollout_groups(CalcPolicy(wrong={"0"}), group_size=2, max_tokens=64, seed=1)
            self.assertEqual(len(groups), 1)
            self.assertEqual(len(observed_calls), 1)
            self.assertEqual(observed_calls[0]["n"], 2)
            self.assertEqual(observed_calls[0]["states"], ["seeded", "seeded"])
            self.assertEqual(observed_calls[0]["answers"], ["42", "42"])
            self.assertEqual({t.reward for t in groups[0]}, {0.4, 1.0})

            # Group-scored trajectories feed straight into grad.with_advantages!
            batch = grad.with_advantages(groups)
            self.assertGreater(len(batch), 0)

            # And client.evals.create(env=...) runs the GroupScorer natively across samples!
            srv = FakeEnvEvalServer(datasets={"rank-ds": [{"id": "g0", "prompt": "What is 6 * 7?", "expected_output": "42"}]})
            client, _, _ = make_client(handler=srv.handle)
            ev = client.evals.create(env=env, dataset="rank-ds", models=[CalcPolicy(wrong={"0"})], samples=2, seed=1, name="vf-group-eval").wait()
            self.assertEqual(ev.status, "completed")
            self.assertAlmostEqual(ev.summary[0].overall, 0.7, places=3)

    def test_async_inplace_score_group_and_mixed_funcs(self) -> None:
        def exact_match(completion: list[dict[str, Any]], answer: str) -> float:
            text = str(completion[-1].get("content", "")) if completion else ""
            return 1.0 if text.endswith(answer) else 0.0

        async def unique_bonus(completions: list[list[dict[str, Any]]]) -> list[float]:
            await asyncio.sleep(0)
            texts = [str(c[-1].get("content", "")) if c else "" for c in completions]
            return [1.0 if texts.count(t) == 1 else 0.0 for t in texts]

        class MixedRubric(_DummyBaseRubric):
            funcs = [exact_match, unique_bonus]
            weights = [1.0, 1.0]

        class MixedEnv(GroupVFEnvMixin):
            name = "vf-mixed"
            max_turns = 2
            dataset = [{"id": "m0", "prompt": "What is 4 * 5?", "answer": "20"}]
            rubric = MixedRubric()

        class InPlaceAsyncRubric(_DummyBaseRubric):
            async def score_group(self, states: list[dict[str, Any]]) -> None:
                await asyncio.sleep(0)
                for idx, st in enumerate(states):
                    st["reward"] = 0.25 if idx == 0 else 0.75

        class InPlaceEnv:
            name = "vf-inplace"
            dataset = [{"id": "ip0", "prompt": "What is 2 * 3?", "answer": "6"}]
            rubric = InPlaceAsyncRubric()

        # Plain base vf.Rubric with ONLY per-rollout funcs must NOT gain a GroupScorer (100% backward compat)
        class PerRolloutOnlyRubric(_DummyBaseRubric):
            funcs = [exact_match]
            weights = [1.0]

        class PerRolloutOnlyEnv:
            name = "vf-single"
            dataset = [{"id": "s0", "prompt": "What is 2 * 3?", "answer": "6"}]
            rubric = PerRolloutOnlyRubric()

        with stub_verifiers_pkg(version="0.4.2", v1_attrs={"Rubric": _DummyBaseRubric}):
            mixed_env = from_verifiers(MixedEnv())
            self.assertIsNotNone(mixed_env.group_scorer())
            self.assertEqual([i.name for i in mixed_env.rubric.items], ["exact_match", "unique_bonus"])  # type: ignore[union-attr]
            mixed_groups = mixed_env.rollout_groups(CalcPolicy(wrong={"0"}), group_size=2, max_tokens=64, seed=1)
            # Sample 0: wrong (0.0) + unique (1.0) -> 0.5; Sample 1: right (1.0) + unique (1.0) -> 1.0
            self.assertEqual(sorted(t.reward or 0.0 for t in mixed_groups[0]), [0.5, 1.0])

            inplace_env = from_verifiers(InPlaceEnv())
            self.assertIsNotNone(inplace_env.group_scorer())
            ip_groups = inplace_env.rollout_groups(CalcPolicy(), group_size=2, max_tokens=64)
            self.assertEqual(sorted(t.reward or 0.0 for t in ip_groups[0]), [0.25, 0.75])

            single_env = from_verifiers(PerRolloutOnlyEnv())
            self.assertIsNone(single_env.group_scorer())

    def test_custom_score_group_with_declared_funcs_runs_once_per_group_and_return_shapes(self) -> None:
        calls = 0

        def m1(completion: Any) -> float:
            return 0.0

        def m2(completion: Any) -> float:
            return 0.0

        class MultiMetricGroupRubric:
            funcs = [m1, m2]
            weights = [1.0, 3.0]

            def score_group(self, states: list[dict[str, Any]]) -> dict[str, list[float]]:
                nonlocal calls
                calls += 1
                return {"m1": [0.0, 1.0], "m2": [0.4, 0.8]}

        class MultiMetricEnv:
            dataset = [{"id": "mm0", "prompt": "What is 3 * 3?", "answer": "9"}]
            rubric = MultiMetricGroupRubric()

        @dataclass
        class RolloutScoreObj:
            reward: float
            metrics: dict[str, float]

        @dataclass
        class GroupScoreObj:
            rewards: list[float]
            metrics: dict[str, list[float]]

        class NumpyLike:
            def __init__(self, data: list[float]) -> None:
                self._data = data

            def tolist(self) -> list[float]:
                return list(self._data)

        class BothRolloutAndGroupRubric:
            def score_rollout(self, **kwargs: Any) -> float:
                return 0.5

            def score_group(self, group: list[dict[str, Any]]) -> GroupScoreObj:
                return GroupScoreObj(rewards=[0.1, 0.9], metrics={})

        class ListRolloutScoreRubric:
            def score_group(self, states: list[dict[str, Any]]) -> list[Any]:
                return [RolloutScoreObj(reward=0.2, metrics={}), {"reward": 0.8}]

        class NumpyGroupRubric:
            def score_group(self, states: list[dict[str, Any]]) -> NumpyLike:
                return NumpyLike([0.3, 0.7])

        class BadLenRubric:
            def score_group(self, states: list[dict[str, Any]]) -> list[float]:
                return [1.0]  # mismatch for group_size=2

        with stub_verifiers_pkg(version="0.4.2"):
            env_mm = from_verifiers(MultiMetricEnv())
            groups = env_mm.rollout_groups(CalcPolicy(), group_size=2, max_tokens=64)
            # score_group must be invoked ONCE for the group even though there are 2 GroupScorer items!
            self.assertEqual(calls, 1)
            # Weighted means: (0.0*1 + 0.4*3)/4 = 0.3, (1.0*1 + 0.8*3)/4 = 0.85
            self.assertEqual(sorted(t.reward or 0.0 for t in groups[0]), [0.3, 0.85])

            # Resume-like fallback: score_group called on trajectories without cached handles
            fresh_trajs = [
                Trajectory(messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], rollout_id="r_a"),
                Trajectory(messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "b"}], rollout_id="r_b"),
            ]
            assert env_mm.rubric is not None
            env_mm.rubric.score_group(fresh_trajs, task={"id": "t_res", "prompt": "q", "expected_output": "a"})
            self.assertEqual(calls, 2)
            self.assertAlmostEqual(fresh_trajs[0].reward or 0.0, 0.3, places=4)
            self.assertAlmostEqual(fresh_trajs[1].reward or 0.0, 0.85, places=4)

            env_both = from_verifiers(type("E", (), {"rubric": BothRolloutAndGroupRubric()})())
            g_both = env_both.rollout_groups(CalcPolicy(), tasks=[Task(prompt="What is 1 * 1?", expected_output="1")], group_size=2)
            # (0.5 + 0.1)/2 = 0.3 and (0.5 + 0.9)/2 = 0.7
            self.assertEqual(sorted(t.reward or 0.0 for t in g_both[0]), [0.3, 0.7])

            env_list = from_verifiers(type("E2", (), {"rubric": ListRolloutScoreRubric()})())
            g_list = env_list.rollout_groups(CalcPolicy(), tasks=[Task(prompt="What is 1 * 1?", expected_output="1")], group_size=2)
            self.assertEqual(sorted(t.reward or 0.0 for t in g_list[0]), [0.2, 0.8])

            env_np = from_verifiers(type("E3", (), {"rubric": NumpyGroupRubric()})())
            g_np = env_np.rollout_groups(CalcPolicy(), tasks=[Task(prompt="What is 1 * 1?", expected_output="1")], group_size=2)
            self.assertEqual(sorted(t.reward or 0.0 for t in g_np[0]), [0.3, 0.7])

            env_bad = from_verifiers(type("E4", (), {"rubric": BadLenRubric()})())
            with self.assertRaises(ScorerError):
                env_bad.rollout_groups(CalcPolicy(), tasks=[Task(prompt="What is 1 * 1?", expected_output="1")], group_size=2)


class VerifiersProxyRunnerTests(unittest.TestCase):
    def test_sync_custom_rollout_multiturn_continue_and_with_advantages(self) -> None:
        snap = FakeEndpointSnapshot(model="qwen/qwen3-8b", seq=9)
        # Script 2 rollouts (group_size=2), each doing 2 turns (tool call -> final answer):
        # Rollout 0 gets wrong final answer ("80"), Rollout 1 gets right final answer ("84").
        def _tool_reply(call_id: str, expr: str) -> SampleResult:
            return SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[100, 101, 102],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[10, 11, 12],
                                logprobs=[-0.3, -0.2, -0.1],
                                text="",
                                finish_reason="stop",
                                message={
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": call_id,
                                            "type": "function",
                                            "function": {"name": "calc", "arguments": json.dumps({"expr": expr})},
                                        }
                                    ],
                                },
                                parsed=True,
                            )
                        ],
                    )
                ]
            )

        def _final_reply(ans: str) -> SampleResult:
            return SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[100, 101, 102, 10, 11, 12, 200, 201],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[20, 21, 999],
                                logprobs=[-0.25, -0.15, -0.05],
                                text=f"The answer is {ans}",
                                finish_reason="stop",
                                message={"role": "assistant", "content": f"The answer is {ans}"},
                                parsed=True,
                            )
                        ],
                    )
                ]
            )

        snap.replies = [
            _tool_reply("call_1", "12*7"),
            _final_reply("80"),
            _tool_reply("call_2", "12*7"),
            _final_reply("84"),
        ]

        class _SyncRubric:
            def score_rollout(self, completion: list[dict[str, Any]], answer: str, state: dict[str, Any]) -> float:
                text = str(completion[-1].get("content", "")) if completion else ""
                return 1.0 if text.endswith(answer) and state.get("tool_used") else 0.0

        class CustomSyncToolVFEnv:
            name = "vf-custom-sync"
            dataset = [{"id": "p0", "prompt": "What is 12 * 7?", "answer": "84"}]
            rubric = _SyncRubric()

            def rollout(
                self,
                client: Any,
                model: str,
                prompt: list[dict[str, Any]],
                answer: str,
                state: dict[str, Any],
                sampling_args: dict[str, Any],
            ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                messages = list(prompt)
                completion: list[dict[str, Any]] = []
                # Turn 1
                resp1 = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    extra_body={"temperature": sampling_args["temperature"]},
                    max_completion_tokens=sampling_args["max_tokens"],
                )
                msg1 = resp1.choices[0].message
                self.assert_msg_shape(msg1)
                dumped1 = msg1.model_dump(exclude_none=True)
                messages.append(dumped1)
                completion.append(dumped1)
                if msg1.tool_calls:
                    tc = msg1.tool_calls[0]
                    args = json.loads(tc.function.arguments)
                    val = str(eval(args["expr"], {"__builtins__": {}}))  # noqa: S307 - test fixture
                    state["tool_used"] = True
                    tool_msg = {"role": "tool", "tool_call_id": tc.id, "content": val}
                    messages.append(tool_msg)
                    completion.append(tool_msg)
                # Turn 2 (must trigger SnapshotProxy continue alignment!)
                resp2 = client.chat.completions.create(model=model, messages=messages, **sampling_args)
                msg2 = resp2.choices[0].message
                assert msg2.tool_calls is None  # optional field returns None instead of AttributeError
                dumped2 = msg2.to_dict()
                completion.append(dumped2)
                return completion, state

            @staticmethod
            def assert_msg_shape(msg: Any) -> None:
                assert msg.role == "assistant"
                assert msg.tool_calls is not None and len(msg.tool_calls) == 1

        with stub_verifiers_pkg(version="0.4.2"), mock.patch.dict(sys.modules, {"openai": None}):
            groups = run_verifiers_via_proxy(
                CustomSyncToolVFEnv(),
                snap,
                group_size=2,
                max_tokens=128,
                max_concurrency=1,
            )

        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 2)
        # Verify both 2-turn rollouts recorded 4 endpoint calls and merged into 1 aligned segment!
        self.assertEqual(len(snap.calls), 4)
        for traj in groups[0]:
            self.assertEqual(traj.turns, 2)
            self.assertEqual(len(traj.segments), 1)
            self.assertEqual(len(traj.segments[0].tokens), 11)
            self.assertEqual(sum(1 for w in traj.segments[0].weights if w > 0), 6)
        self.assertEqual([t.reward for t in groups[0]], [0.0, 1.0])

        # Feeds directly into grad.with_advantages with zero errors!
        batch = grad.with_advantages(groups)
        self.assertEqual(len(batch), 2)
        self.assertAlmostEqual(batch.metrics["mean_reward"], 0.5, places=4)

    def test_async_custom_rollout_with_group_scorer_concurrency_and_trainer_ppo(self) -> None:
        # Backed by a real Trainer via FakeTrainerServer + loopback FakeEndpointSnapshot so
        # trainer.endpoint() and trainer.forward_backward(batch, loss=losses.PPO()) run end-to-end!
        client, sender, clock = make_client()
        srv = FakeTrainerServer(clock)
        sender.handler = srv
        trainer = client.trainers.create("qwen/qwen3-8b", max_cost_usd=10)
        counter = {"n": 0}

        def _ep_reply(_msgs: list[dict[str, Any]], _body: dict[str, Any]) -> SampleResult:
            idx = counter["n"]
            counter["n"] += 1
            text = f"candidate-{idx}"
            return SampleResult(
                results=[
                    SampledPrompt(
                        prompt_tokens=[10, 11, 12],
                        reset=False,
                        samples=[
                            Sample(
                                tokens=[30 + idx, 31 + idx],
                                logprobs=[-0.2, -0.3],
                                text=text,
                                finish_reason="stop",
                                message={"role": "assistant", "content": text},
                                parsed=True,
                            )
                        ],
                    )
                ]
            )

        ep_snap = FakeEndpointSnapshot(model="qwen/qwen3-8b", seq=1, trainer_id=trainer.id, reply_fn=_ep_reply)
        trainer.endpoint = ep_snap.endpoint  # type: ignore[method-assign]

        class _AsyncGroupRubric:
            async def score_group(self, completions: list[list[dict[str, Any]]], states: list[dict[str, Any]]) -> list[float]:
                await asyncio.sleep(0)
                # Deterministic relative ranking across the group
                n = len(completions)
                return [round(i / max(1, n - 1), 4) for i in range(n)]

        class GroupRankingAsyncVFEnv:
            name = "vf-async-proxy"
            dataset = [
                {"id": "t0", "prompt": "Write a haiku.", "info": {"style": "haiku"}},
                {"id": "t1", "prompt": "Write a limerick.", "info": {"style": "limerick"}},
            ]
            rubric = _AsyncGroupRubric()

            async def a_rollout(
                self,
                input: dict[str, Any],
                client: Any,
                model: str,
                sampling_args: dict[str, Any],
            ) -> dict[str, Any]:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=input["prompt"],
                    **sampling_args,
                )
                msg = resp.choices[0].message.model_dump(exclude_none=True)
                return {"completion": [msg], "custom_flag": True}

        with stub_verifiers_pkg(version="0.4.3"), mock.patch.dict(sys.modules, {"openai": None}):
            env = from_verifiers(GroupRankingAsyncVFEnv())
            groups = env.run_via_proxy(trainer, group_size=3, max_tokens=64, max_concurrency=4)

        self.assertEqual(len(groups), 2)
        for t_idx, grp in enumerate(groups):
            self.assertEqual(len(grp), 3)
            self.assertEqual([t.task_index for t in grp], [t_idx, t_idx, t_idx])
            self.assertEqual([t.sample_index for t in grp], [0, 1, 2])
            self.assertEqual([t.reward for t in grp], [0.0, 0.5, 1.0])
            for t in grp:
                self.assertEqual(len(t.segments), 1)
                self.assertEqual(t.turns, 1)

        batch = grad.with_advantages(groups)
        self.assertEqual(len(batch), 6)
        fb = trainer.forward_backward(batch, loss=losses.PPO()).result()
        self.assertIsNotNone(fb.loss)
        self.assertIn("staleness_mean", fb.metrics)

    def test_openai_sdk_branch_client_factory_errors_and_validation(self) -> None:
        snap = FakeEndpointSnapshot(model="qwen/qwen3-8b", seq=2)
        created_clients: list[dict[str, Any]] = []

        class StubAsyncOpenAI:
            def __init__(self, *, base_url: str, api_key: str, default_headers: dict[str, str]) -> None:
                self.base_url = base_url
                self.api_key = api_key
                self.default_headers = default_headers
                self.closed = False
                created_clients.append({"base_url": base_url, "api_key": api_key, "headers": default_headers, "inst": self})

            async def close(self) -> None:
                self.closed = True

        openai_stub = types.ModuleType("openai")
        setattr(openai_stub, "AsyncOpenAI", StubAsyncOpenAI)

        class StubClientEnv:
            dataset = [{"id": "o0", "prompt": "ping"}]

            async def rollout(self, client: Any, base_url: str, api_key: str, headers: dict[str, str]) -> dict[str, Any]:
                import httpx

                async with httpx.AsyncClient(headers=headers) as hc:
                    r = await hc.post(f"{base_url}/chat/completions", json={"model": "qwen/qwen3-8b", "messages": [{"role": "user", "content": "ping"}]})
                    r.raise_for_status()
                return {"reward": 0.9}

        with stub_verifiers_pkg(version="0.4.2"), mock.patch.dict(sys.modules, {"openai": openai_stub}):
            groups = run_verifiers_via_proxy(StubClientEnv(), snap, group_size=1)

        self.assertEqual(len(created_clients), 1)
        self.assertTrue(created_clients[0]["base_url"].endswith("/v1"))
        self.assertIn("X-Grad-Session", created_clients[0]["headers"])
        self.assertTrue(created_clients[0]["inst"].closed)
        self.assertEqual(groups[0][0].reward, 0.9)

        # Partial failure inside one rollout + zero-call rollout + client_factory
        attempt = {"n": 0}

        class _FlakyRubric:
            def score_group(self, states: list[dict[str, Any]]) -> list[float]:
                return [1.0 for _ in states]

        class FlakyRolloutEnv:
            rubric = _FlakyRubric()

            def rollout(self, client: Any, model: str, prompt: list[dict[str, Any]]) -> list[dict[str, Any]]:
                i = attempt["n"]
                attempt["n"] += 1
                if i == 0:
                    raise RuntimeError("sandbox crashed")
                if i == 1:
                    return []  # made zero proxy requests -> error
                resp = client.chat.completions.create(model=model, messages=prompt)
                return [resp.choices[0].message.model_dump()]

        factory_seen: list[str] = []

        def my_factory(base_url: str, api_key: str, headers: dict[str, str]) -> Any:
            factory_seen.append(base_url)
            from grad.integrations.verifiers import _ProxyOpenAIClient

            return _ProxyOpenAIClient(base_url, api_key=api_key, default_headers=headers)

        with stub_verifiers_pkg(version="0.4.2"):
            groups_flaky = run_verifiers_via_proxy(
                FlakyRolloutEnv(),
                snap,
                tasks=[Task(prompt="test")],
                group_size=3,
                max_concurrency=1,
                client_factory=my_factory,
            )

        self.assertEqual(len(factory_seen), 3)
        self.assertEqual(groups_flaky[0][0].finish_reason, "error")
        self.assertIn("sandbox crashed", groups_flaky[0][0].error or "")
        self.assertEqual(groups_flaky[0][1].finish_reason, "error")
        self.assertIn("no endpoint requests", groups_flaky[0][1].error or "")
        self.assertFalse(groups_flaky[0][2].failed)
        self.assertEqual(groups_flaky[0][2].reward, 1.0)

        # Validation errors & missing rollout method
        with stub_verifiers_pkg(version="0.4.2"):
            with self.assertRaises(ValueError):
                VerifiersProxyRunner(FlakyRolloutEnv(), max_tokens=0)
            with self.assertRaises(ValueError):
                VerifiersProxyRunner(FlakyRolloutEnv(), max_concurrency=0)
            with self.assertRaises(ValueError):
                run_verifiers_via_proxy(FlakyRolloutEnv(), snap, tasks=[Task(prompt="x")], group_size=0)
            with self.assertRaises(ValueError):
                run_verifiers_via_proxy(FlakyRolloutEnv(), snap, tasks=[])
            with self.assertRaises(NotImplementedError):
                run_verifiers_via_proxy(object(), snap, tasks=[Task(prompt="x")], group_size=1)

    def test_group_and_proxy_edge_cases(self) -> None:
        from grad.integrations.verifiers import _coerce_group_scores, _extract_element_score, _invoke_group_fn

        # _invoke_group_fn with **kwargs and 0-arg callable
        self.assertEqual(_invoke_group_fn(lambda **kw: len(kw["states"]), {"states": [1, 2]}), 2)
        self.assertEqual(_invoke_group_fn(lambda: [0.5], {"states": [1]}), [0.5])

        # _extract_element_score & _coerce_group_scores edge cases
        self.assertIsNone(_extract_element_score(None, "m", "m"))
        self.assertEqual(_extract_element_score({"a": 0.2, "b": 0.8}, "x", "x"), 0.5)
        self.assertEqual(_extract_element_score({}, "x", "x"), 0.0)
        with self.assertRaises(ValueError):
            _extract_element_score(object(), "x", "x")

        # In-place state["metrics"] lookup
        states = [{"metrics": {"m1": 0.2}}, {"metrics": {"m1": 0.8}}]
        self.assertEqual(_coerce_group_scores(None, states, 2, item_name="m1", raw_name="m1"), [0.2, 0.8])
        # Mapping mean fallback + mapping error
        self.assertEqual(_coerce_group_scores({"a": [0.2, 0.4], "b": [0.8, 0.6]}, states, 2, item_name="x", raw_name="x"), [0.5, 0.5])
        with self.assertRaises(ValueError):
            _coerce_group_scores({"a": [0.2]}, states, 2, item_name="x", raw_name="x")
        # GroupScore object with .metrics matching item_name, and unsupported type
        gobj = type("GS", (), {"metrics": {"m1": [0.1, 0.9]}})()
        self.assertEqual(_coerce_group_scores(gobj, states, 2, item_name="m1", raw_name="m1"), [0.1, 0.9])
        with self.assertRaises(ValueError):
            _coerce_group_scores("not-valid", states, 2, item_name="m1", raw_name="m1")

        # Custom score_group alongside per-rollout funcs + score_rollout
        def acc(completion: Any) -> float:
            return 1.0

        class CombinedRubric:
            funcs = [acc]
            weights = [1.0]

            def score_rollout(self, **kwargs: Any) -> float:
                return 1.0

            def score_group(self, **kwargs: Any) -> list[float]:
                return [0.0, 1.0]

        @dataclass
        class RolloutObjResult:
            completion: list[dict[str, Any]]
            state: dict[str, Any]

        class ObjResultEnv:
            rubric = CombinedRubric()

            def rollout(self, client: Any, model: str, prompt: list[dict[str, Any]]) -> RolloutObjResult:
                resp = client.chat.completions.create(
                    model=model,
                    messages=prompt,
                    extra_headers={"X-Custom-Test": "1"},
                    timeout=30.0,
                )
                return RolloutObjResult(
                    completion=[resp.choices[0].message.model_dump()],
                    state={"done": True},
                )

        snap = FakeEndpointSnapshot(model="qwen/qwen3-8b", seq=3)
        with stub_verifiers_pkg(version="0.4.2"), mock.patch.dict(sys.modules, {"openai": None}):
            env = from_verifiers(ObjResultEnv())
            assert env.rubric is not None
            self.assertEqual([i.name for i in env.rubric.items], ["acc", "group_reward"])
            groups = env.run_via_proxy(
                snap,
                tasks=[{"messages": [{"role": "user", "content": "hi"}], "seed": {"k": 1}}],
                group_size=2,
                max_concurrency=1,
            )
            # acc=1.0, group_reward=0.0/1.0 -> rewards 0.5 and 1.0
            self.assertEqual(sorted(t.reward or 0.0 for t in groups[0]), [0.5, 1.0])

    def test_p11_r1_regressions_streaming_shim_group_only_rubric_cache_and_interrupt(self) -> None:
        # 1. Zero-dep sync & async OpenAI proxy shim supports stream=True (with trainer endpoint SSE)
        snap = FakeEndpointSnapshot(model="qwen/qwen3-8b", seq=4)

        class SyncStreamEnv:
            dataset = [{"id": "st0", "prompt": "Say hello"}]

            def rollout(self, client: Any, model: str, prompt: list[dict[str, Any]]) -> dict[str, Any]:
                chunks: list[str] = []
                with client.chat.completions.create(model=model, messages=prompt, stream=True, timeout=15.0) as stream:
                    for ch in stream:
                        delta = ch.choices[0].delta
                        # Optional streaming fields must not raise AttributeError when omitted
                        self.assertIsNone(delta.tool_calls)
                        if delta.content:
                            chunks.append(str(delta.content))
                return {"completion": [{"role": "assistant", "content": "".join(chunks)}], "reward": 1.0}

            assertIsNone = self.assertIsNone

        class AsyncStreamEnv:
            dataset = [{"id": "st1", "prompt": "Say hello async"}]

            async def a_rollout(self, client: Any, model: str, prompt: list[dict[str, Any]]) -> dict[str, Any]:
                chunks: list[str] = []
                stream = await client.chat.completions.create(model=model, messages=prompt, stream=True, timeout=15.0)
                async with stream:
                    async for ch in stream:
                        delta = ch.choices[0].delta
                        if delta.content:
                            chunks.append(str(delta.content))
                return {"completion": [{"role": "assistant", "content": "".join(chunks)}], "reward": 0.75}

        with stub_verifiers_pkg(version="0.4.4", v1_attrs={"Rubric": _DummyBaseRubric}), mock.patch.dict(sys.modules, {"openai": None}):
            g_sync = run_verifiers_via_proxy(SyncStreamEnv(), snap, group_size=1, max_concurrency=1)
            g_async = run_verifiers_via_proxy(AsyncStreamEnv(), snap, group_size=1, max_concurrency=1)
        self.assertFalse(g_sync[0][0].failed)
        self.assertEqual(g_sync[0][0].reward, 1.0)
        self.assertEqual(len(g_sync[0][0].segments), 1)
        self.assertFalse(g_async[0][0].failed)
        self.assertEqual(g_async[0][0].reward, 0.75)

        # 2. Group-only vf.Rubric with inherited score_rollout must NOT call score_rollout per rollout
        rollout_scorer_called = {"n": 0}

        class BaseRubricWithRollout(_DummyBaseRubric):
            def score_rollout(self, **kwargs: Any) -> float:
                rollout_scorer_called["n"] += 1
                raise AssertionError("score_rollout must not be called for group-only funcs")

        def group_diversity(completions: list[list[dict[str, Any]]]) -> list[float]:
            return [1.0 for _ in completions]

        class GroupOnlyRubric(BaseRubricWithRollout):
            funcs = [group_diversity]
            weights = [1.0]

        class GroupOnlyEnv:
            dataset = [{"id": "go0", "prompt": "hi"}]
            rubric = GroupOnlyRubric()

            def rollout(self, client: Any, model: str, prompt: list[dict[str, Any]]) -> list[dict[str, Any]]:
                resp = client.chat.completions.create(model=model, messages=prompt)
                return [resp.choices[0].message.model_dump()]

        with stub_verifiers_pkg(version="0.4.4", v1_attrs={"Rubric": BaseRubricWithRollout}), mock.patch.dict(sys.modules, {"openai": None}):
            env_go = from_verifiers(GroupOnlyEnv())
            self.assertFalse(env_go._has_per_rollout_scoring)
            g_go = env_go.run_via_proxy(snap, group_size=2, max_concurrency=1)
        self.assertEqual(rollout_scorer_called["n"], 0)
        self.assertEqual([t.scores for t in g_go[0]], [{"group_diversity": 1.0}, {"group_diversity": 1.0}])

        # 3. Re-scoring the same group through score_group must NOT return stale cached values
        sg_calls = {"n": 0}

        class MultiMetricGroupRubric:
            funcs = [lambda completion: 0.0, lambda completion: 0.0]
            funcs[0].__name__ = "m1"
            funcs[1].__name__ = "m2"
            weights = [1.0, 1.0]

            def score_group(self, states: list[dict[str, Any]]) -> dict[str, list[float]]:
                sg_calls["n"] += 1
                v = 0.25 if sg_calls["n"] == 1 else 0.75
                return {"m1": [v for _ in states], "m2": [v for _ in states]}

        class MultiMetricEnv:
            rubric = MultiMetricGroupRubric()

        with stub_verifiers_pkg(version="0.4.4", v1_attrs={"Rubric": _DummyBaseRubric}):
            env_mm = from_verifiers(MultiMetricEnv())
            assert env_mm.rubric is not None
            trajs = [Trajectory(messages=[{"role": "assistant", "content": "a"}], rollout_id="r1")]
            env_mm.rubric.score_group(trajs)
            self.assertEqual(sg_calls["n"], 1)  # 2 items, 1 score_group call
            self.assertEqual(trajs[0].scores, {"m1": 0.25, "m2": 0.25})
            env_mm.rubric.score_group(trajs)
            self.assertEqual(sg_calls["n"], 2)  # re-scoring refreshes instead of serving stale cache
            self.assertEqual(trajs[0].scores, {"m1": 0.75, "m2": 0.75})

        # 4. KeyboardInterrupt inside concurrent proxy runner cancels pool & closes proxy cleanly
        class InterruptEnv:
            dataset = [{"id": "ki0", "prompt": "hi"}]

            def rollout(self, **kwargs: Any) -> Any:
                raise KeyboardInterrupt("stop")

        with stub_verifiers_pkg(version="0.4.4", v1_attrs={"Rubric": _DummyBaseRubric}):
            with self.assertRaises(KeyboardInterrupt):
                run_verifiers_via_proxy(InterruptEnv(), snap, group_size=2, max_concurrency=2)


if __name__ == "__main__":
    unittest.main()
