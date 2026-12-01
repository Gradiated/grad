"""Tests for grad.integrations.inspect_ai and grad.integrations.verifiers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import types
import unittest
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any
from unittest import mock

import httpx

import _fakes  # noqa: F401
from _fakes import json_reply, make_client
from test_env_evals import FakeEnvEvalServer
from test_trainer_endpoint import FakeEndpointSnapshot
from test_rollouts import CalcPolicy
from test_trainers import FakeTrainerServer, f32, i32

import grad
from grad import Task, policies
from grad.integrations import GradInspectModel, VerifiersEnvironment, from_verifiers, grad_model, register_inspect_modelapi
from grad.trainers import Sample, SampledPrompt, SampleResult, Snapshot, Trainer


# ----------------------------------------------------------------- inspect-ai stubs


@contextlib.contextmanager
def stub_inspect_ai() -> Iterator[dict[str, Any]]:
    """Install a realistic stub of ``inspect_ai.model`` and ``inspect_ai.tool`` into ``sys.modules``."""
    registry: dict[str, Any] = {}

    @dataclass
    class GenerateConfig:
        max_tokens: int | None = None
        temperature: float | None = None
        top_p: float | None = None
        stop_seqs: list[str] | None = None
        seed: int | None = None
        num_choices: int | None = None

    @dataclass
    class ContentText:
        text: str
        type: str = "text"

    @dataclass
    class ContentReasoning:
        reasoning: str
        type: str = "reasoning"

    @dataclass
    class ToolCall:
        id: str
        function: str
        arguments: dict[str, Any]
        type: str = "function"

    @dataclass
    class ToolError:
        type: str
        message: str

    @dataclass
    class ChatMessageSystem:
        content: Any
        role: str = "system"

    @dataclass
    class ChatMessageUser:
        content: Any
        role: str = "user"

    @dataclass
    class ChatMessageAssistant:
        content: Any
        tool_calls: list[ToolCall] | None = None
        model: str | None = None
        role: str = "assistant"

        @property
        def text(self) -> str:
            if isinstance(self.content, str):
                return self.content
            return "".join(p.text for p in self.content if getattr(p, "type", None) == "text")

    @dataclass
    class ChatMessageTool:
        content: Any
        tool_call_id: str | None = None
        error: ToolError | None = None
        role: str = "tool"

    @dataclass
    class ToolParams:
        type: str = "object"
        properties: dict[str, Any] = field(default_factory=dict)
        required: list[str] = field(default_factory=list)

        def model_dump(self, *, exclude_none: bool = True) -> dict[str, Any]:
            return {"type": self.type, "properties": self.properties, "required": self.required}

    @dataclass
    class ToolInfo:
        name: str
        description: str = ""
        parameters: ToolParams = field(default_factory=ToolParams)

    @dataclass
    class ChatCompletionChoice:
        message: ChatMessageAssistant
        stop_reason: str = "stop"

    @dataclass
    class ModelUsage:
        input_tokens: int = 0
        output_tokens: int = 0
        total_tokens: int = 0

    @dataclass
    class ModelOutput:
        model: str
        choices: list[ChatCompletionChoice]
        usage: ModelUsage | None = None

        @property
        def completion(self) -> str:
            return self.choices[0].message.text if self.choices else ""

    class ModelAPI:
        def __init__(
            self,
            model_name: str,
            base_url: str | None = None,
            api_key: str | None = None,
            api_key_vars: list[str] | None = None,
            config: GenerateConfig | None = None,
        ) -> None:
            self.model_name = model_name
            self.base_url = base_url
            self.api_key = api_key
            self.api_key_vars = list(api_key_vars or [])
            self.config = config or GenerateConfig()

    @dataclass
    class Model:
        api: Any
        config: GenerateConfig

    def modelapi(name: str) -> Any:
        def _dec(fn: Any) -> Any:
            registry[name] = fn
            return fn

        return _dec

    pkg = types.ModuleType("inspect_ai")
    model_mod = types.ModuleType("inspect_ai.model")
    tool_mod = types.ModuleType("inspect_ai.tool")

    for name, obj in {
        "GenerateConfig": GenerateConfig,
        "ContentText": ContentText,
        "ContentReasoning": ContentReasoning,
        "ToolCall": ToolCall,
        "ToolError": ToolError,
        "ChatMessageSystem": ChatMessageSystem,
        "ChatMessageUser": ChatMessageUser,
        "ChatMessageAssistant": ChatMessageAssistant,
        "ChatMessageTool": ChatMessageTool,
        "ChatCompletionChoice": ChatCompletionChoice,
        "ModelUsage": ModelUsage,
        "ModelOutput": ModelOutput,
        "ModelAPI": ModelAPI,
        "Model": Model,
        "modelapi": modelapi,
    }.items():
        setattr(model_mod, name, obj)

    for name, obj in {"ToolInfo": ToolInfo, "ToolParams": ToolParams, "ToolCall": ToolCall}.items():
        setattr(tool_mod, name, obj)

    setattr(pkg, "model", model_mod)
    setattr(pkg, "tool", tool_mod)

    saved = {k: sys.modules.get(k) for k in ("inspect_ai", "inspect_ai.model", "inspect_ai.tool")}
    sys.modules["inspect_ai"] = pkg
    sys.modules["inspect_ai.model"] = model_mod
    sys.modules["inspect_ai.tool"] = tool_mod
    try:
        yield {
            "registry": registry,
            "model": model_mod,
            "tool": tool_mod,
        }
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ------------------------------------------------------------------ verifiers stubs


@contextlib.contextmanager
def stub_verifiers(*, version: str = "0.4.2", include_v1: bool = True) -> Iterator[types.ModuleType | None]:
    pkg = types.ModuleType("verifiers")
    setattr(pkg, "__version__", version)
    v1_mod: types.ModuleType | None = None
    saved = {k: sys.modules.get(k) for k in ("verifiers", "verifiers.v1")}
    sys.modules["verifiers"] = pkg
    if include_v1:
        v1_mod = types.ModuleType("verifiers.v1")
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


# ----------------------------------------------------------------- inspect-ai tests


class InspectAIIntegrationTests(unittest.TestCase):
    def test_missing_inspect_ai_raises_helpful_import_error(self) -> None:
        with mock.patch.dict(sys.modules, {"inspect_ai": None, "inspect_ai.model": None}):
            with self.assertRaises(ImportError) as ctx:
                grad_model("qwen/qwen3-8b", base_url="http://localhost:8000/v1")
            self.assertIn("grad-sdk[inspect]", str(ctx.exception))

    def test_snapshot_text_reasoning_tools_and_stop_reasons(self) -> None:
        with stub_inspect_ai() as stub:
            m = stub["model"]
            t = stub["tool"]

            register_inspect_modelapi()
            self.assertIn("grad", stub["registry"])
            self.assertIs(stub["registry"]["grad"](), GradInspectModel)

            # Use a real Snapshot backed by FakeTrainerServer
            client, sender, clock = make_client()
            srv = FakeTrainerServer(clock)
            srv.results["sample"] = {
                "type": "sample",
                "results": [
                    {
                        "prompt_tokens": i32([1, 2, 3, 4]),
                        "reset": False,
                        "samples": [
                            {
                                "tokens": i32([10, 11, 12]),
                                "logprobs": f32([-0.1, -0.2, -0.3]),
                                "text": "calling tool",
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "calling tool",
                                    "reasoning_content": "step by step",
                                    "tool_calls": [
                                        {
                                            "id": "call_abc",
                                            "type": "function",
                                            "function": {"name": "calc", "arguments": '{"x": 5}'},
                                        }
                                    ],
                                },
                                "parsed": True,
                            },
                            {
                                "tokens": i32([13, 14]),
                                "logprobs": f32([-0.2, -0.2]),
                                "text": "cut off",
                                "finish_reason": "length",
                                "message": {"role": "assistant", "content": "cut off"},
                                "parsed": True,
                            },
                        ],
                    }
                ],
            }
            srv.lane_result = lambda _op: srv.results["sample"]  # type: ignore[method-assign]
            sender.handler = srv
            trainer = client.trainers.create("qwen/qwen3-8b", max_cost_usd=5)
            snap = trainer.snapshot()
            snap.step

            model = grad_model(snap, thinking="on")
            self.assertEqual(model.api.max_connections(), 32)
            messages = [
                m.ChatMessageSystem(content="You are helpful."),
                m.ChatMessageUser(content=[m.ContentText(text="Compute 5.")]),
                m.ChatMessageAssistant(
                    content=[m.ContentReasoning(reasoning="earlier"), m.ContentText(text="checking")],
                    tool_calls=[t.ToolCall(id="old_1", function="calc", arguments={"x": 1})],
                ),
                m.ChatMessageTool(content="", tool_call_id="old_1", error=m.ToolError(type="runtime", message="div0")),
            ]
            tools = [
                t.ToolInfo(
                    name="calc",
                    description="Compute x",
                    parameters=t.ToolParams(properties={"x": {"type": "integer"}}, required=["x"]),
                )
            ]
            cfg = m.GenerateConfig(max_tokens=128, temperature=0.7, top_p=0.95, stop_seqs=["DONE"], seed=7, num_choices=2)
            out = asyncio.run(model.api.generate(messages, tools, "auto", cfg))

            self.assertEqual(out.model, snap.label)
            self.assertEqual(len(out.choices), 2)
            self.assertEqual(out.choices[0].stop_reason, "tool_calls")
            self.assertEqual(out.choices[0].message.tool_calls[0].function, "calc")
            self.assertEqual(out.choices[0].message.tool_calls[0].arguments, {"x": 5})
            self.assertEqual(out.completion, "calling tool")
            self.assertEqual(out.choices[1].stop_reason, "max_tokens")
            self.assertEqual((out.usage.input_tokens, out.usage.output_tokens, out.usage.total_tokens), (4, 5, 9))

            # Verify translated tool error message + thinking reached the trainer sample op.
            lane_body = next(iter(srv.lane_bodies.values()))
            sent_prompt = lane_body["prompts"][0]
            self.assertEqual(sent_prompt["thinking"], "on")
            self.assertEqual(sent_prompt["messages"][3]["content"], "Error: div0")
            self.assertEqual(sent_prompt["tools"][0]["function"]["name"], "calc")
            self.assertEqual(lane_body["stop"], ["DONE"])
            self.assertEqual(lane_body["seed"], 7)

            # Trainer target + context_full -> model_length
            srv.results["sample"] = {
                "type": "sample",
                "results": [
                    {
                        "prompt_tokens": i32([1, 2]),
                        "samples": [
                            {
                                "tokens": i32([3]),
                                "logprobs": f32([-0.1]),
                                "text": "done",
                                "finish_reason": "context_full",
                                "message": {"role": "assistant", "content": "done"},
                                "parsed": True,
                            }
                        ],
                    }
                ],
            }
            tr_model = grad_model(trainer)
            out2 = asyncio.run(tr_model.api.generate([m.ChatMessageUser(content="hi")], tools, "none", m.GenerateConfig()))
            self.assertEqual(out2.choices[0].stop_reason, "model_length")
            self.assertEqual(out2.completion, "done")

            # Trainer id string resolves via client.trainers.get(...)
            id_model = grad_model(trainer.id, client=client)
            out3 = asyncio.run(id_model.api.generate([m.ChatMessageUser(content="hi")], [], "auto", m.GenerateConfig()))
            self.assertEqual(out3.completion, "done")

    def test_openai_policy_and_base_url_backends(self) -> None:
        with stub_inspect_ai() as stub:
            m = stub["model"]

            def handler(req: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"role": "assistant", "content": "from-openai"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                    },
                )

            pol = policies.OpenAI("my-lora@latest", base_url="http://infer.test/v1", transport=httpx.MockTransport(handler))
            model = grad_model(pol)
            out = asyncio.run(model.api.generate([m.ChatMessageUser(content="ping")], [], "auto", m.GenerateConfig(max_tokens=32)))
            self.assertEqual(out.completion, "from-openai")
            self.assertEqual(out.choices[0].stop_reason, "stop")
            self.assertEqual((out.usage.input_tokens, out.usage.output_tokens, out.usage.total_tokens), (5, 2, 7))
            pol.close()

            # Direct base_url creates an owned policies.OpenAI and closes cleanly.
            model2 = grad_model("my-lora@latest", base_url="http://infer.test/v1", api_key="k")
            asyncio.run(model2.api.aclose())

            # Validation errors
            with self.assertRaises(TypeError):
                grad_model(12345)
            with self.assertRaises(ValueError):
                grad_model()
            with self.assertRaises(ValueError):
                grad_model("plain-model-without-url")

            # Dict-shaped messages/tools, unparsed sample, and unknown finish_reason
            snap = FakeEndpointSnapshot()
            snap.replies = [
                SampleResult(
                    results=[
                        SampledPrompt(
                            prompt_tokens=[1],
                            samples=[
                                Sample(
                                    tokens=[2],
                                    logprobs=[-0.1],
                                    text="raw",
                                    finish_reason="weird_reason",
                                    message={"role": "assistant", "content": "ignored"},
                                    parsed=False,
                                )
                            ],
                        )
                    ]
                )
            ]
            api = GradInspectModel(model_name="fake", snapshot=snap)  # type: ignore[arg-type]
            out_raw = asyncio.run(
                api.generate(
                    [
                        {"role": "user", "content": ["hello ", {"type": "text", "text": "world"}]},
                        {
                            "role": "assistant",
                            "content": [{"type": "reasoning", "reasoning": "r"}, {"type": "text", "text": "a"}],
                            "tool_calls": [{"id": "c1", "function": "f", "arguments": {"k": 1}}],
                        },
                        {"role": "tool", "tool_call_id": "c1", "content": "", "error": {"message": "fail"}},
                    ],
                    [{"name": "f", "description": "desc", "parameters": {"properties": {"k": {"type": "integer"}}}}],
                    "auto",
                    m.GenerateConfig(max_tokens=16),
                )
            )
            self.assertEqual(out_raw.completion, "raw")
            self.assertEqual(out_raw.choices[0].stop_reason, "unknown")


# ------------------------------------------------------------------ verifiers tests


class VerifiersIntegrationTests(unittest.TestCase):
    def test_version_guards_reject_missing_and_v0_and_v05(self) -> None:
        dummy = mock.Mock()
        # Missing verifiers -> ImportError
        with mock.patch.dict(sys.modules, {"verifiers": None, "verifiers.v1": None}):
            with self.assertRaises(ImportError) as ctx:
                from_verifiers(dummy)
            self.assertIn("grad-sdk[verifiers]", str(ctx.exception))

        # Old v0.3.x -> RuntimeError
        with stub_verifiers(version="0.3.9", include_v1=False):
            with self.assertRaises(RuntimeError) as ctx2:
                from_verifiers(dummy)
            self.assertIn("0.3.9", str(ctx2.exception))
            self.assertIn("verifiers.v1", str(ctx2.exception))

        # Future 0.5.0 with verifiers.v1 warns & works; without verifiers.v1 -> RuntimeError
        with stub_verifiers(version="0.5.0", include_v1=True):
            with self.assertWarns(UserWarning) as warn_ctx:
                env05 = from_verifiers(dummy)
            self.assertIsInstance(env05, VerifiersEnvironment)
            self.assertIn("0.5.0", str(warn_ctx.warning))
        with stub_verifiers(version="0.5.0", include_v1=False):
            with self.assertRaises(RuntimeError) as ctx3:
                from_verifiers(dummy)
            self.assertIn("0.5.0", str(ctx3.exception))

        # Version 0.4.x but missing verifiers.v1 -> RuntimeError
        with stub_verifiers(version="0.4.0", include_v1=False):
            with self.assertRaises(RuntimeError) as ctx4:
                from_verifiers(dummy)
            self.assertIn("verifiers.v1", str(ctx4.exception))

    def test_sync_multiturn_tool_env_rollout_groups_and_with_advantages(self) -> None:
        def calculator(expression: str) -> str:
            """Evaluate arithmetic."""
            return str(eval(expression, {"__builtins__": {}}))  # noqa: S307 - test fixture

        def exact_match(completion: list[dict[str, Any]], answer: str) -> float:
            text = str(completion[-1].get("content", "")) if completion else ""
            return 1.0 if text.endswith(answer) else 0.0

        def ignored_metric(completion: list[dict[str, Any]]) -> float:
            return 0.0

        class SyncToolVFEnv:
            name = "vf-calc"
            max_turns = 4
            tools = [calculator]
            dataset = [
                {"id": "q0", "prompt": "What is 12 * 7?", "answer": "84", "info": {"difficulty": "easy"}},
                {"id": "q1", "prompt": "What is 31 * 3?", "answer": "93"},
            ]

            class rubric:
                funcs = [exact_match, ignored_metric]
                weights = [1.0, 0.0]

            def setup_state(self, state: dict[str, Any]) -> dict[str, Any]:
                state["calls"] = 0
                return state

            def is_completed(self, messages: list[dict[str, Any]], state: dict[str, Any]) -> bool:
                return bool(messages and messages[-1].get("role") == "assistant" and not messages[-1].get("tool_calls"))

            def env_response(self, messages: list[dict[str, Any]], state: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                last = messages[-1]
                tool_msgs = []
                for tc in last.get("tool_calls") or []:
                    args = json.loads(tc["function"]["arguments"])
                    val = calculator(args["expression"])
                    state["calls"] += 1
                    tool_msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": val})
                return tool_msgs, state

        with stub_verifiers(version="0.4.2"):
            env = from_verifiers(SyncToolVFEnv())
            self.assertIsInstance(env, VerifiersEnvironment)
            self.assertEqual(env.name, "vf-calc")
            self.assertEqual(len(env.tools() or []), 1)
            self.assertEqual(env.rubric.items[0].name, "exact_match")  # type: ignore[union-attr]

            # Run full rollout_groups + with_advantages!
            policy = CalcPolicy(wrong={"0"})
            groups = env.rollout_groups(policy, group_size=2, max_tokens=64, seed=1)
            self.assertEqual(len(groups), 2)
            self.assertEqual(groups[0][0].turns, 2)
            self.assertEqual({t.scores["exact_match"] for t in groups[0]}, {0.0, 1.0})
            batch = grad.with_advantages(groups)
            self.assertGreater(len(batch), 0)

    def test_async_verifiers_env_and_agent_eval_create(self) -> None:
        torn_down: list[str] = []

        @dataclass
        class ScoreResult:
            reward: float
            metrics: dict[str, float]

        class AsyncRubric:
            async def score_rollout(self, completion: list[dict[str, Any]], answer: str, state: dict[str, Any]) -> ScoreResult:
                await asyncio.sleep(0)
                text = str(completion[-1].get("content", "")) if completion else ""
                ok = 1.0 if text.endswith(answer) else 0.0
                return ScoreResult(reward=ok, metrics={"reward": ok})

        class AsyncVFEnv:
            name = "vf-async"
            max_turns = 3
            system_prompt = "Solve step by step."
            oai_tools = [
                {
                    "type": "function",
                    "function": {"name": "calculator", "description": "calc", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}}},
                }
            ]
            dataset = [{"id": "a0", "prompt": "What is 5 * 5?", "answer": "25"}]
            rubric = AsyncRubric()

            async def setup_state(self, state: dict[str, Any]) -> dict[str, Any]:
                await asyncio.sleep(0)
                state["ready"] = True
                return state

            async def is_completed(self, state: dict[str, Any]) -> bool:
                await asyncio.sleep(0)
                comp = state.get("completion") or []
                return bool(comp and comp[-1].get("role") == "assistant" and not comp[-1].get("tool_calls"))

            async def env_response(self, messages: list[dict[str, Any]], state: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                await asyncio.sleep(0)
                last = messages[-1]
                out = []
                for tc in last.get("tool_calls") or []:
                    out.append({"role": "tool", "tool_call_id": tc["id"], "content": "25"})
                return out, state

            async def teardown_state(self, state: dict[str, Any]) -> None:
                await asyncio.sleep(0)
                torn_down.append(str(state.get("rollout_id")))

        with stub_verifiers(version="0.4.1"):
            env = from_verifiers(AsyncVFEnv(), version="1")
            groups = env.rollout_groups(CalcPolicy(), group_size=2, max_tokens=64)
            self.assertEqual(groups[0][0].reward, 1.0)
            self.assertEqual(len(torn_down), 2)

            # Also verify seamless compatibility with client.evals.create(env=...)!
            srv = FakeEnvEvalServer(datasets={"vf-ds": [{"id": "a0", "prompt": "What is 5 * 5?", "expected_output": "25"}]})
            client, _, _ = make_client(handler=srv.handle)
            ev = client.evals.create(env=env, dataset="vf-ds", models=[CalcPolicy()], samples=1, name="vf-eval").wait()
            self.assertEqual(ev.status, "completed")
            self.assertAlmostEqual(ev.summary[0].overall, 1.0)

    def test_single_turn_evaluate_fallback(self) -> None:
        class MinimalVFEnv:
            def evaluate(self, completion: list[dict[str, Any]], answer: str) -> float:
                return 1.0 if completion and answer in str(completion[-1].get("content", "")) else 0.0

        with stub_verifiers(version="0.4.0"):
            env = from_verifiers(MinimalVFEnv(), name="minimal", max_turns=1)
            self.assertEqual(env.max_turns, 1)
            groups = env.rollout_groups(
                CalcPolicy(),
                tasks=[Task(prompt="What is 2 * 3?", expected_output="6")],
                group_size=1,
            )
            self.assertEqual(groups[0][0].turns, 1)
            self.assertIsNotNone(groups[0][0].reward)

    def test_verifiers_edge_cases_dict_tools_duplicate_metrics_and_no_scorer(self) -> None:
        def f1(completion: Any) -> bool:
            return True

        def dup(completion: Any) -> float:
            return 0.5

        dup.__name__ = "f1"

        class DictToolsEnv:
            def tools(self) -> dict[str, Any]:
                return {"t1": {"type": "function", "function": {"name": "t1", "description": "d", "parameters": {"type": "object"}}}}

            dataset = [
                Task(prompt="What is 2 * 2?", expected_output="4", id="t_task"),
                {"messages": [{"role": "user", "content": "What is 3 * 3?"}], "answer": "9", "task": "math"},
            ]

            class _Rubric:
                reward_funcs = [f1, dup]
                reward_weights = [1.0, 1.0]

            rubric = _Rubric()

            def env_response(self, state: dict[str, Any]) -> str:
                return ""  # empty response ends rollout

        class NoScorerEnv:
            pass

        class FloatScoreRolloutRubric:
            def score_rollout(self, **kwargs: Any) -> float:
                return 0.75

        class FloatScoreEnv:
            rubric = FloatScoreRolloutRubric()

        class DictScoreRolloutRubric:
            def score_rollout(self, state: dict[str, Any]) -> dict[str, float]:
                return {"reward": 0.8}

        class DictScoreEnv:
            rubric = DictScoreRolloutRubric()

        with stub_verifiers(version="0.4.3"):
            env = from_verifiers(DictToolsEnv())
            self.assertEqual([i.name for i in env.rubric.items], ["f1", "f1_2"])  # type: ignore[union-attr]
            self.assertEqual(len(env.tools() or []), 1)
            groups = env.rollout_groups(CalcPolicy(), group_size=1)
            self.assertEqual(groups[0][0].scores, {"f1": 1.0, "f1_2": 0.5})

            env_float = from_verifiers(FloatScoreEnv())
            g_f = env_float.rollout_groups(CalcPolicy(), tasks=[Task(prompt="What is 1 * 1?", expected_output="1")], group_size=1)
            self.assertEqual(g_f[0][0].reward, 0.75)

            env_dict = from_verifiers(DictScoreEnv())
            g_d = env_dict.rollout_groups(CalcPolicy(), tasks=[Task(prompt="What is 1 * 1?", expected_output="1")], group_size=1)
            self.assertEqual(g_d[0][0].reward, 0.8)

            env_none = from_verifiers(NoScorerEnv())
            handle = env_none.setup(Task(prompt="hi"), "ro_1")
            with self.assertRaises(NotImplementedError):
                env_none.evaluate(handle, grad.Trajectory())

    def test_inspect_ai_awaits_future_forwards_top_k_tool_choice_and_unparsed_policy(self) -> None:
        from dataclasses import dataclass

        @dataclass
        class ToolFunction:
            name: str

        class AwaitOnlyFuture:
            def __init__(self, result: Any) -> None:
                self._result = result
                self.awaited = False

            def result(self, timeout: float | None = None) -> Any:
                raise AssertionError("GradInspectModel must await grad.Future, not block in fut.result()")

            def __await__(self) -> Any:
                async def _go() -> Any:
                    await asyncio.sleep(0)
                    self.awaited = True
                    return self._result

                return _go().__await__()

        with stub_inspect_ai() as stub:
            m = stub["model"]
            t = stub["tool"]
            seen_calls: list[dict[str, Any]] = []
            fut_holder: list[AwaitOnlyFuture] = []

            from grad.trainers import Sample, SampledPrompt, SampleResult

            class FakeSnap:
                label = "trn_1@0"

                def sample(self, prompt: Any, **kwargs: Any) -> Any:
                    seen_calls.append({"prompt": prompt, **kwargs})
                    res = SampleResult(
                        results=[
                            SampledPrompt(
                                prompt_tokens=[1, 2],
                                reset=False,
                                samples=[
                                    Sample(
                                        tokens=[3],
                                        logprobs=[-0.1],
                                        text="ok",
                                        finish_reason="stop",
                                        message={"role": "assistant", "content": "ok"},
                                        parsed=True,
                                    )
                                ],
                            )
                        ]
                    )
                    fut = AwaitOnlyFuture(res)
                    fut_holder.append(fut)
                    return fut

            api = GradInspectModel(model_name="trn_1@0", snapshot=FakeSnap())  # type: ignore[arg-type]
            tools = [
                t.ToolInfo(name="calc", description="calc", parameters=t.ToolParams()),
                t.ToolInfo(name="search", description="search", parameters=t.ToolParams()),
            ]
            cfg = m.GenerateConfig(max_tokens=64, temperature=0.5, top_p=0.9)
            cfg.top_k = 32
            out = asyncio.run(api.generate([m.ChatMessageUser(content="hi")], tools, ToolFunction(name="calc"), cfg))
            self.assertTrue(fut_holder[0].awaited)
            self.assertEqual(seen_calls[0]["top_k"], 32)
            self.assertEqual([x["function"]["name"] for x in seen_calls[0]["prompt"]["tools"]], ["calc"])
            self.assertEqual(out.completion, "ok")

            # Policy returning parsed=False must use raw text as content
            from grad.policies import TurnResult

            class UnparsedPolicy:
                label = "unparsed"

                def turn(self, req: Any) -> TurnResult:
                    return TurnResult(
                        message={"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "bad", "arguments": "{"}}]},
                        finish_reason="stop",
                        parsed=False,
                        text="raw malformed text",
                    )

            api_pol = GradInspectModel(model_name="unparsed", policy=UnparsedPolicy())
            out_pol = asyncio.run(api_pol.generate([m.ChatMessageUser(content="hi")], [], "auto", m.GenerateConfig()))
            self.assertEqual(out_pol.completion, "raw malformed text")
            self.assertFalse(out_pol.choices[0].message.tool_calls)

    def test_verifiers_prerelease_guard_and_rubric_score_alignment(self) -> None:
        class DummyEnv:
            pass

        # Prereleases of 0.4.0 (< 0.4.0) and unparseable versions must be rejected; 0.5.0 prereleases with v1 warn & work.
        for bad_ver in ("0.4.0a1", "0.4.0rc1", "0.4.0.dev0", "not-a-version"):
            with self.subTest(bad_ver=bad_ver), stub_verifiers(version=bad_ver):
                with self.assertRaises(RuntimeError):
                    from_verifiers(DummyEnv())
        for newer_ver in ("0.5.0a1", "0.5.0.dev0"):
            with self.subTest(newer_ver=newer_ver), stub_verifiers(version=newer_ver):
                with self.assertWarns(UserWarning):
                    self.assertIsInstance(from_verifiers(DummyEnv()), VerifiersEnvironment)

        # Post/prereleases strictly inside >=0.4.0,<0.5.0 are accepted.
        for ok_ver in ("0.4.0", "0.4.1rc1", "0.4.2.dev0", "0.4.1.post1"):
            with self.subTest(ok_ver=ok_ver), stub_verifiers(version=ok_ver):
                env = from_verifiers(DummyEnv())
                self.assertIsInstance(env, VerifiersEnvironment)

        # Custom score_rollout returning a dict without "reward" key and no .funcs must NOT zero out reward!
        class CustomDictRubric:
            def score_rollout(self, **kwargs: Any) -> dict[str, float]:
                return {"accuracy": 1.0, "format": 0.5}

        class CustomDictEnv:
            rubric = CustomDictRubric()

            def env_response(self, msgs: Any, st: Any, extra: int = 1) -> str:
                return ""

        # Rubric with funcs where score_rollout returns a bare float, and weights shorter than funcs.
        def m1(completion: Any) -> float:
            return 1.0

        def m2(completion: Any) -> float:
            return 0.5

        class ScalarWithFuncsRubric:
            funcs = [m1, m2]
            weights = [2.0]  # shorter than funcs: m2 should default to 1.0, not be dropped!

            def score_rollout(self, **kwargs: Any) -> float:
                return 0.6

        class ScalarWithFuncsEnv:
            rubric = ScalarWithFuncsRubric()

        with stub_verifiers(version="0.4.2"):
            env_custom = from_verifiers(CustomDictEnv())
            g1 = env_custom.rollout_groups(CalcPolicy(), tasks=[Task(prompt="What is 1 * 1?", expected_output="1")], group_size=1)
            self.assertAlmostEqual(g1[0][0].reward or 0.0, 0.75, places=4)

            env_scalar = from_verifiers(ScalarWithFuncsEnv())
            self.assertEqual([i.name for i in env_scalar.rubric.items], ["m1", "m2"])  # type: ignore[union-attr]
            g2 = env_scalar.rollout_groups(CalcPolicy(), tasks=[Task(prompt="What is 1 * 1?", expected_output="1")], group_size=1)
            self.assertAlmostEqual(g2[0][0].reward or 0.0, 0.6, places=4)

            # RolloutScore object with empty metrics={} or unrelated auxiliary metrics must fall through to .reward
            class RolloutScoreObj:
                def __init__(self, reward: float, metrics: dict[str, float]) -> None:
                    self.reward = reward
                    self.metrics = metrics

            class EmptyMetricsRubric:
                funcs = [m1, m2]

                def score_rollout(self, **kwargs: Any) -> RolloutScoreObj:
                    return RolloutScoreObj(reward=0.85, metrics={})

            class AuxMetricsRubric:
                funcs = [m1, m2]

                def score_rollout(self, **kwargs: Any) -> RolloutScoreObj:
                    return RolloutScoreObj(reward=0.9, metrics={"num_turns": 4.0})

            env_empty = from_verifiers(type("E1", (), {"rubric": EmptyMetricsRubric()})())
            g3 = env_empty.rollout_groups(CalcPolicy(), tasks=[Task(prompt="What is 1 * 1?", expected_output="1")], group_size=1)
            self.assertAlmostEqual(g3[0][0].reward or 0.0, 0.85, places=4)

            env_aux = from_verifiers(type("E2", (), {"rubric": AuxMetricsRubric()})())
            g4 = env_aux.rollout_groups(CalcPolicy(), tasks=[Task(prompt="What is 1 * 1?", expected_output="1")], group_size=1)
            self.assertAlmostEqual(g4[0][0].reward or 0.0, 0.9, places=4)


if __name__ == "__main__":
    unittest.main()
