"""policies.OpenAI against a fake OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import unittest
from typing import Any
from unittest import mock

import _fakes  # noqa: F401  (puts the SDK on sys.path)
import httpx

import grad
from grad import policies
from grad.policies import PolicyError, TurnRequest


def endpoint(replies: list[Any]) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        reply = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply)

    return httpx.MockTransport(handle), seen


def completion(message: dict[str, Any], finish_reason: str = "stop", **usage: Any) -> dict[str, Any]:
    return {"choices": [{"message": message, "finish_reason": finish_reason}], "usage": {"prompt_tokens": 10, "completion_tokens": 3, **usage}}


class OpenAIPolicy(unittest.TestCase):
    def test_strip_prior_reasoning_only_when_requested(self) -> None:
        call = {"id": "c1", "type": "function", "function": {"name": "calculator", "arguments": "{}"}}
        history = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "result", "reasoning_content": "earlier"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "tool_calls": [call], "reasoning_content": "current"},
            {"role": "tool", "content": "2", "tool_call_id": "c1"},
        ]
        reply = completion({"role": "assistant", "content": "done"}, "stop")
        transport, seen = endpoint([reply, reply, reply])
        with policies.OpenAI("m", base_url="http://inference.test/v1", transport=transport) as policy:
            for preserve in (False, None, True):
                policy.turn(TurnRequest(messages=history, preserve_thinking=preserve))
                sent = json.loads(seen[-1].content)["messages"]
                self.assertEqual(sent[1].get("reasoning_content"), None if preserve is False else "earlier")
                self.assertEqual(sent[3]["reasoning_content"], "current")
                self.assertEqual(history[1]["reasoning_content"], "earlier")

    def test_a_turn_sends_the_chat_and_parses_the_reply(self) -> None:
        call = {"id": "c1", "type": "function", "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'}}
        transport, seen = endpoint([completion({"role": "assistant", "content": None, "tool_calls": [call], "refusal": None}, "tool_calls", cost=0.0004)])
        p = policies.OpenAI("qwen/qwen3-8b", base_url="http://inference.test/v1/", api_key="sk-test", headers={"X-Extra": "1"}, transport=transport)
        self.assertEqual((p.label, repr(p)), ("qwen/qwen3-8b", "policies.OpenAI('qwen/qwen3-8b', base_url='http://inference.test/v1')"))
        history = [
            {"role": "user", "content": "q", "train": False},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "function": {"name": "calculator", "arguments": {"expression": "2"}}}]},
            {"role": "tool", "content": "2", "tool_call_id": "c0", "train": False},
        ]
        out = p.turn(TurnRequest(messages=history, tools=[{"type": "function", "function": {"name": "calculator"}}], max_tokens=32, temperature=0.5, seed=7, metadata={"eval_id": "eval_1", "workspace_id": "ws_1"}))
        req = seen[0]
        body = json.loads(req.content)
        self.assertEqual(str(req.url), "http://inference.test/v1/chat/completions")
        self.assertEqual((req.headers["authorization"], req.headers["x-extra"], req.headers["x-grad-eval"], req.headers["x-grad-workspace"]), ("Bearer sk-test", "1", "eval_1", "ws_1"))
        self.assertEqual(body["messages"][0], {"role": "user", "content": "q"})  # local keys stay local
        self.assertEqual(body["messages"][1]["tool_calls"][0]["function"]["arguments"], '{"expression": "2"}')  # JSON string on the wire
        self.assertEqual(body["messages"][1]["tool_calls"][0]["type"], "function")
        self.assertEqual((body["max_tokens"], body["temperature"], body["top_p"], body["seed"], body["model"]), (32, 0.5, 1.0, 7, "qwen/qwen3-8b"))
        self.assertEqual(out.message, {"role": "assistant", "content": "", "tool_calls": [call]})
        self.assertEqual((out.finish_reason, out.parsed, out.tokens, out.prompt_tokens), ("stop", True, None, None))
        self.assertEqual(out.usage, {"prompt_tokens": 10, "completion_tokens": 3, "cost_usd": 0.0004})
        self.assertEqual(p.info(), {"label": "qwen/qwen3-8b", "model": "qwen/qwen3-8b", "base_url": "http://inference.test/v1"})
        p.close()

    def test_length_reasoning_and_no_seed(self) -> None:
        transport, seen = endpoint([completion({"role": "assistant", "content": "partial", "reasoning_content": "hmm"}, "length")])
        p = policies.OpenAI("m", base_url="http://x/v1", label="base", transport=transport)
        out = p.turn(TurnRequest(messages=[{"role": "user", "content": "q"}]))
        self.assertEqual((out.finish_reason, out.text, out.message["reasoning_content"]), ("length", "partial", "hmm"))
        body = json.loads(seen[0].content)
        self.assertNotIn("seed", body)
        self.assertNotIn("tools", body)
        self.assertNotIn("authorization", seen[0].headers)
        self.assertEqual(grad.policies.label_of(p), "base")

    def test_transient_failures_are_retried_then_raise_policy_error(self) -> None:
        ok = completion({"role": "assistant", "content": "hi"})
        transport, seen = endpoint([httpx.ConnectError("refused"), httpx.Response(503, text="busy"), ok])
        p = policies.OpenAI("m", base_url="http://x/v1", transport=transport)
        with mock.patch("grad.policies.time.sleep") as sleep:
            self.assertEqual(p.turn(TurnRequest(messages=[{"role": "user", "content": "q"}])).text, "hi")
        self.assertEqual((len(seen), sleep.call_count), (3, 2))
        for replies, match in (
            ([httpx.Response(400, text="bad request")], "400"),
            ([httpx.Response(503, text="busy")], "503"),
            ([httpx.ConnectError("refused")], "ConnectError"),
            ([httpx.Response(200, text="not json")], "not JSON"),
            ([httpx.Response(200, json=[1])], "JSON list"),
            ([{"choices": []}], "choices"),
        ):
            transport, _ = endpoint(replies)
            p = policies.OpenAI("m", base_url="http://x/v1", retries=1, transport=transport)
            with mock.patch("grad.policies.time.sleep"), self.assertRaisesRegex(PolicyError, match):
                p.turn(TurnRequest(messages=[{"role": "user", "content": "q"}]))

    def test_constructor_checks_and_policy_checks(self) -> None:
        with self.assertRaises(ValueError):
            policies.OpenAI("", base_url="http://x")
        with self.assertRaises(ValueError):
            policies.OpenAI("m", base_url="")
        with self.assertRaises(ValueError):
            policies.OpenAI("m", base_url="http://x", retries=-1)
        with self.assertRaises(ValueError):
            policies.OpenAI("m", base_url="http://x", timeout_s=0)
        with policies.OpenAI("m", base_url="http://x", transport=endpoint([completion({"role": "assistant", "content": "ok"})])[0]) as p:
            self.assertEqual(p.turn(TurnRequest(messages=[{"role": "user", "content": "q"}])).text, "ok")
        with self.assertRaises(TypeError):
            policies.check_policies([object()])
        self.assertEqual(policies.info_of(object()), {"label": "object"})

    def test_message_level_rollouts_evaluate_but_do_not_train(self) -> None:
        transport, _ = endpoint([completion({"role": "assistant", "content": "The answer is 4"})])
        env = grad.environments.Tools([], rubric=grad.Rubric([grad.Scorer("four", fn=lambda t: "4" in t.text)]))
        groups = env.rollout_groups(policies.OpenAI("m", base_url="http://x/v1", transport=transport), [grad.Task(prompt="2+2?")], group_size=2)
        self.assertEqual([t.reward for t in groups[0]], [1.0, 1.0])
        self.assertEqual(groups[0][0].segments, [])
        self.assertEqual(groups[0][0].usage["completion_tokens"], 3)
        with self.assertRaisesRegex(ValueError, "no tokens"):
            grad.with_advantages([[groups[0][0], groups[0][1]]], skip_zero_var=None)

    def test_reasoning_effort_is_opt_in(self) -> None:
        for enabled, override, expected in [(False, None, None), (True, None, "low"), (True, "high", "high")]:
            transport, seen = endpoint([completion({"role": "assistant", "content": "ok"})])
            extra = {"reasoning_effort": override} if override else {}
            with policies.OpenAI("m", base_url="http://x/v1", forward_reasoning_effort=enabled, extra_body=extra, transport=transport) as p:
                p.turn(TurnRequest(messages=[], reasoning_effort="low"))
            self.assertEqual(json.loads(seen[0].content).get("reasoning_effort"), expected)

    def test_extra_body_merged_without_overwriting_core_fields(self) -> None:
        transport, seen = endpoint([completion({"role": "assistant", "content": "ok"})])
        p = policies.OpenAI(
            "qwen/qwen3-1.7b",
            base_url="http://x/v1",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}, "model": "ignored"},
            transport=transport,
        )
        p.turn(TurnRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=16))
        body = json.loads(seen[0].content)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["model"], "qwen/qwen3-1.7b")
        p.close()


if __name__ == "__main__":
    unittest.main()
