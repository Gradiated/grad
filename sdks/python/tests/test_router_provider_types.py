"""Optional compatibility checks against provider SDK types using the router request fixture."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from test_routing import client, cloud

FIXTURE = json.loads((Path(__file__).resolve().parents[3] / "spec/fixtures/router_inputs.json").read_text())


class ProviderSDKTypes(unittest.TestCase):
    def setUp(self) -> None:
        grad, self.seen = client(cloud, systemone_only=True)
        self.router = grad.router("acme/support-router", fallback="openai/gpt-5.5", candidates=["openai/gpt-5-mini", "openai/gpt-5.5"])

    def assert_state(self) -> None:
        self.assertEqual(json.loads(self.seen[-1].content)["state"], FIXTURE["state"])

    def test_openai_chat_params(self) -> None:
        try:
            from openai.types.chat import ChatCompletionMessageParam
            from openai.types.chat.completion_create_params import CompletionCreateParamsNonStreaming
        except ModuleNotFoundError as error:
            if error.name not in {"openai"}:
                raise
            self.skipTest("Install openai to test native Chat Completions types")
        messages: list[ChatCompletionMessageParam] = FIXTURE["openai_chat"]["messages"]
        request: CompletionCreateParamsNonStreaming = {"model": "gpt-4o", "messages": messages}
        self.assertFalse(self.router.select(request, strict=True).fallback)
        self.assert_state()

    def test_openai_responses_params_and_output_models(self) -> None:
        try:
            from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText
            from openai.types.responses.response_create_params import ResponseCreateParamsNonStreaming
        except ModuleNotFoundError as error:
            if error.name not in {"openai"}:
                raise
            self.skipTest("Install openai to test native Responses types")
        request = ResponseCreateParamsNonStreaming(model="gpt-4o", **FIXTURE["openai_responses"])
        history = list(request["input"])
        assistant = ResponseOutputMessage(
            id="msg_search", role="assistant", type="message", status="completed",
            content=[ResponseOutputText(type="output_text", text="I will search.", annotations=[])],
        )
        call = ResponseFunctionToolCall(type="function_call", id="fc_item", call_id="call_search", name="search", arguments='{"limit":2,"query":"books"}')
        history[1:3] = [assistant, call]
        self.assertFalse(self.router.select(input=history, instructions=request["instructions"], strict=True).fallback)
        self.assert_state()

    def test_anthropic_message_params_and_content_model(self) -> None:
        try:
            from anthropic.types import MessageParam, TextBlockParam, ToolUseBlock
            from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        except ModuleNotFoundError as error:
            if error.name not in {"anthropic"}:
                raise
            self.skipTest("Install anthropic to test native Messages types")
        fixture = FIXTURE["anthropic"]
        messages: list[MessageParam] = fixture["messages"]
        system: list[TextBlockParam] = fixture["system"]
        request: MessageCreateParamsNonStreaming = {"model": "claude-sonnet-4-6", "max_tokens": 1024, "messages": messages, "system": system}
        self.assertFalse(self.router.select(request, strict=True).fallback)
        self.assert_state()
        history = list(request["messages"])
        prior = history[1]["content"]
        history[1] = {"role": "assistant", "content": [prior[0], ToolUseBlock.model_validate(prior[1])]}  # type: ignore[index, list-item]
        self.assertFalse(self.router.select(history, system=request["system"], strict=True).fallback)
        self.assert_state()

    def test_gemini_real_contents_and_generation_config(self) -> None:
        try:
            from google.genai import types
        except ModuleNotFoundError as error:
            if error.name not in {"google", "google.genai"}:
                raise
            self.skipTest("Install google-genai to test native Gemini types")
        request = FIXTURE["gemini"]
        contents = [types.Content.model_validate(content) for content in request["contents"]]
        config = types.GenerateContentConfig(system_instruction=types.Part.from_text(text="Be concise."))
        self.assertFalse(self.router.select(contents=contents, config=config, strict=True).fallback)
        self.assert_state()


if __name__ == "__main__":
    unittest.main()
