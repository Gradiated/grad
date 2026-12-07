import { readFileSync } from "node:fs";

import type { MessageCreateParams } from "@anthropic-ai/sdk/resources/messages";
import type { Content, GenerateContentParameters } from "@google/genai";
import type { ChatCompletionCreateParams } from "openai/resources/chat/completions";
import type { ResponseCreateParams, ResponseInput } from "openai/resources/responses/responses";
import { expect, expectTypeOf, it } from "vitest";

import { RouterInputError, type RouterInput, type RouterInputFormat, type RouterSelection } from "../src/index.js";
import { FakeServer, json, makeGrad } from "./helpers.js";

const ROUTER_PATH = "/v1/systemone";
const MODEL = "openai/gpt-5.5";
const FORMATS = ["openai_chat", "openai_responses", "anthropic", "gemini"] as const;
const fixture: Record<RouterInputFormat, RouterInput> & { state: unknown } = JSON.parse(readFileSync(new URL("../../../spec/fixtures/router_inputs.json", import.meta.url), "utf8"));

const setup = () => {
  const server = new FakeServer().on("POST", ROUTER_PATH, json({
    model: "acme/support-router/v1",
    answers: { model: { choice: MODEL, confidence: 0.97, probabilities: { [MODEL]: 0.97 } } },
  }, 200, { "x-gradiated-generation-id": "generation" }));
  const { grad } = makeGrad(server);
  return {
    router: grad.router("acme/support-router/v1", { fallback: MODEL }),
    server,
    options: { candidates: [MODEL], strict: true },
    state: () => server.lastBody("POST", ROUTER_PATH).state,
  };
};

it.each(FORMATS)("routes %s to the shared text and tool-history state", async (format) => {
  const { router, state, options, server } = setup();
  const input = fixture[format];
  const snapshot = JSON.stringify(input);
  const decision = await router.select(input, options);
  expect(state()).toEqual(fixture.state);
  expect(JSON.stringify(input)).toBe(snapshot);
  expect(server.lastBody("POST", ROUTER_PATH).questions).toEqual({ model: { type: "choice", criteria: [MODEL] } });
  expect(decision).toMatchObject({ model: MODEL, decisionId: "generation", routerVersion: "acme/support-router/v1", fallback: false });
});

it("accepts native provider request and item types directly", async () => {
  const prompt = "Find books.";
  const instruction = "Be concise.";
  const chat: ChatCompletionCreateParams = {
    model: "gpt-5.5",
    messages: [{ role: "system", content: instruction }, { role: "user", content: prompt }],
  };
  const items: ResponseInput = [{ role: "user", content: [{ type: "input_text", text: prompt }] }];
  const responses: ResponseCreateParams = { model: "gpt-5.5", input: items, instructions: instruction };
  const responseString: ResponseCreateParams = { model: "gpt-5.5", input: prompt, instructions: instruction };
  const anthropic: MessageCreateParams = {
    model: "claude-sonnet-5-5",
    max_tokens: 100,
    system: [{ type: "text", text: instruction, cache_control: { type: "ephemeral" } }],
    messages: [{ role: "user", content: [{ type: "text", text: prompt }] }],
  };
  const contents: Content[] = [{ role: "user", parts: [{ text: prompt }] }];
  const gemini: GenerateContentParameters = { model: "gemini-test", contents, config: { systemInstruction: instruction, temperature: 0.1 } };
  const { router, state, options } = setup();
  const expected = chat.messages;
  expectTypeOf(await router.select(chat, options)).toEqualTypeOf<RouterSelection>();
  expect(state()).toEqual(expected);
  await router.select(chat.messages, options);
  expect(state()).toEqual(expected);
  await router.select(responses, options);
  expect(state()).toEqual(expected);
  await router.select(responseString, options);
  expect(state()).toEqual(expected);
  await router.select(anthropic, options);
  expect(state()).toEqual(expected);
  await router.select(gemini, options);
  expect(state()).toEqual(expected);
  await router.select(contents[0]!, { ...options, format: "gemini" });
  expect(state()).toEqual([{ role: "user", content: prompt }]);
  await router.select(items, { ...options, format: "openai_responses" });
  expect(state()).toEqual([{ role: "user", content: prompt }]);
  await router.select(anthropic.messages, { ...options, format: "anthropic" });
  expect(state()).toEqual([{ role: "user", content: prompt }]);
  await router.select(prompt, options);
  expect(state()).toEqual([{ role: "user", content: prompt }]);
});

it("accepts native Gemini tool-role responses and standalone function parts", async () => {
  const { router, state, options } = setup();
  const request: GenerateContentParameters = {
    model: "gemini-test",
    contents: [
      { role: "user", parts: [{ text: "Find books." }] },
      { role: "model", parts: [{ functionCall: { name: "search", args: {} } }] },
      { role: "tool", parts: [{ functionResponse: { name: "search", response: { found: 2 } } }] },
    ],
  };
  await router.select(request, options);
  expect(state()).toEqual([
    { role: "user", content: "Find books." },
    { role: "assistant", content: null, tool_calls: [{ id: "gemini_call_1", type: "function", function: { name: "search", arguments: "{}" } }] },
    { role: "tool", tool_call_id: "gemini_call_1", content: '{"found":2}' },
  ]);
  await router.select({ contents: [{ functionCall: { name: "search" } }, { functionResponse: { name: "search", response: { found: 2 } } }] }, options);
  expect(state()).toHaveLength(2);
});

it("preserves text around Anthropic tool calls and marks error results", async () => {
  const { router, state, options } = setup();
  const messages: MessageCreateParams["messages"] = [
    { role: "assistant", content: [
      { type: "text", text: "Before" },
      { type: "tool_use", id: "call_1", name: "search", input: {} },
      { type: "text", text: "After" },
    ] },
    { role: "user", content: [
      { type: "tool_result", tool_use_id: "call_1", content: "unavailable", is_error: true },
    ] },
  ];
  const expected = [
    { role: "assistant", content: "Before", tool_calls: [{ id: "call_1", type: "function", function: { name: "search", arguments: "{}" } }] },
    { role: "assistant", content: "After" },
    { role: "tool", tool_call_id: "call_1", content: "Tool error: unavailable" },
  ];
  await router.select({ messages }, options);
  expect(state()).toEqual(expected);
  await router.select(messages, options);
  expect(state()).toEqual(expected);
});

it("keeps inline Anthropic system messages at their original position", async () => {
  const { router, state, options } = setup();
  await router.select({
    system: "Be concise.",
    messages: [
      { role: "user", content: "First turn." },
      { role: "system", content: [{ type: "text", text: "Use a list." }] },
      { role: "user", content: "Second turn." },
    ],
  }, options);
  expect(state()).toEqual([
    { role: "system", content: "Be concise." },
    { role: "user", content: "First turn." },
    { role: "system", content: "Use a list." },
    { role: "user", content: "Second turn." },
  ]);
});

it("assigns Gemini call IDs and links unordered tool results by unique pending names", async () => {
  const { router, state, options } = setup();
  const request: GenerateContentParameters = {
    model: "gemini-test",
    contents: [
      { role: "model", parts: [{ functionCall: { name: "search" } }, { functionCall: { name: "answer", args: {} } }] },
      { role: "user", parts: [{ functionResponse: { name: "answer", response: { ok: true, count: 2 } } }, { functionResponse: { name: "search", response: {} } }] },
    ],
  };
  await router.select(request, options);
  expect(state()).toEqual([
    { role: "assistant", content: null, tool_calls: [
      { id: "gemini_call_1", type: "function", function: { name: "search", arguments: "{}" } },
      { id: "gemini_call_2", type: "function", function: { name: "answer", arguments: "{}" } },
    ] },
    { role: "tool", tool_call_id: "gemini_call_2", content: '{"count":2,"ok":true}' },
    { role: "tool", tool_call_id: "gemini_call_1", content: "{}" },
  ]);
});

it("keeps Responses call IDs distinct from item IDs and accepts text tool output blocks", async () => {
  const { router, state, options } = setup();
  const request: ResponseCreateParams = {
    model: "gpt-5.5",
    input: [
      { type: "function_call", id: "fc_item", call_id: "call_search", name: "search", arguments: '{ "n": 2 }' },
      { type: "function_call_output", call_id: "call_search", output: [{ type: "input_text", text: "Found" }, { type: "input_text", text: " two." }] },
    ],
  };
  await router.select(request, options);
  expect(state()).toEqual([
    { role: "assistant", content: null, tool_calls: [{ id: "call_search", type: "function", function: { name: "search", arguments: '{ "n": 2 }' } }] },
    { role: "tool", tool_call_id: "call_search", content: [{ type: "text", text: "Found" }, { type: "text", text: " two." }] },
  ]);
});

it("handles Gemini shorthand content and separate structured system instructions", async () => {
  const { router, state, options } = setup();
  const request: GenerateContentParameters = {
    model: "gemini-test",
    contents: ["Find", { text: " books." }],
    config: { systemInstruction: { role: "user", parts: [{ text: "Be concise." }] } },
  };
  await router.select(request, options);
  expect(state()).toEqual([
    { role: "system", content: "Be concise." },
    { role: "user", content: [{ type: "text", text: "Find" }, { type: "text", text: " books." }] },
  ]);
});

it("rejects unsupported media, opaque state and ambiguous requests before using the fallback or sending HTTP", async () => {
  const { router, server, options } = setup();
  const invalid = [
    [{ messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "https://example.test/a" } }] }] }, "messages[0].content[0]"],
    [{ messages: [{ role: "user", content: [{ type: "image", source: {} }] }], system: "Be brief" }, "messages[0].content[0]"],
    [{ input: [{ type: "item_reference", id: "msg_1" }] }, "input[0]"],
    [{ input: "Hello", previous_response_id: "resp_1" }, "previous responses"],
    [{ input: "Hello", messages: [{ role: "user", content: "Hi" }] }, "explicit format"],
    [{ contents: [{ inlineData: { data: "image-content" } }] }, "unsupported Gemini media"],
    [{ contents: "Hello", config: { cachedContent: "cachedContents/1" } }, "cached content"],
    [{ input: [{ type: "function_call", id: "wrong_id", name: "run", arguments: "{}" }] }, "call_id"],
  ] as const;
  for (const [request, error] of invalid) {
    await expect(router.select(request)).rejects.toThrow(RouterInputError);
    await expect(router.select(request)).rejects.toThrow(error);
  }
  await router.select(invalid[4][0], { ...options, format: "openai_responses" });
  expect(server.calls).toHaveLength(1);
});

it("rejects ambiguous Gemini function responses and non-JSON tool objects", async () => {
  const { router, server } = setup();
  await expect(router.select({ contents: [
    { role: "model", parts: [{ functionCall: { name: "search" } }, { functionCall: { name: "search" } }] },
    { role: "user", parts: [{ functionResponse: { name: "search", response: {} } }] },
  ] })).rejects.toThrow("no unique matching call");
  const cycle: Record<string, unknown> = {};
  cycle.nested = cycle;
  await expect(router.select({ messages: [
    { role: "assistant", content: [{ type: "tool_use", id: "call", name: "search", input: cycle }] },
  ] }, { format: "anthropic" })).rejects.toThrow("expected a JSON value");
  expect(server.calls).toHaveLength(0);
});
