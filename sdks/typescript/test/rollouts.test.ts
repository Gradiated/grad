import fs from "node:fs/promises";
import http from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  createRolloutProxy,
  fromBraintrustScorer,
  fromLangSmithFeedback,
  runByoEval,
  startRollout,
  toDpoPairs,
  toSftRecords,
} from "../src/index.js";

interface ReceivedCall {
  path: string;
  headers: http.IncomingHttpHeaders;
  body: Record<string, unknown>;
}

interface MockUpstream {
  url: string;
  received: ReceivedCall[];
  close: () => Promise<void>;
}

const startMockUpstream = async (): Promise<MockUpstream> => {
  const received: ReceivedCall[] = [];

  const server = http.createServer(async (req, res) => {
    const chunks: Buffer[] = [];
    for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
    const raw = Buffer.concat(chunks).toString("utf8");
    const body = (raw ? JSON.parse(raw) : {}) as Record<string, unknown>;
    received.push({ path: req.url ?? "/", headers: req.headers, body });

    if (body.forceError) {
      const payload = JSON.stringify({ error: { message: `bad auth ${String(req.headers.authorization ?? "")}` } });
      res.writeHead(401, { "content-type": "application/json" });
      res.end(payload);
      return;
    }

    const model = typeof body.model === "string" ? body.model : "mock-model";
    const stream = body.stream === true;

    if ((req.url ?? "").endsWith("/messages")) {
      const sys = typeof body.system === "string" ? body.system : "";
      const reply = `anth:${sys}|ok`;
      if (stream) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        const events = [
          { type: "message_start", message: { id: "msg_1", model, usage: { input_tokens: 11, output_tokens: 0 } } },
          { type: "content_block_start", index: 0, content_block: { type: "thinking", thinking: "" } },
          { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: "plan" } },
          { type: "content_block_start", index: 1, content_block: { type: "text", text: "" } },
          { type: "content_block_delta", index: 1, delta: { type: "text_delta", text: reply } },
          { type: "content_block_start", index: 2, content_block: { type: "tool_use", id: "toolu_1", name: "lookup", input: {} } },
          { type: "content_block_delta", index: 2, delta: { type: "input_json_delta", partial_json: '{"q":"grad"}' } },
          { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 7 } },
          { type: "message_stop" },
        ];
        for (const ev of events) {
          res.write(`event: ${ev.type}\ndata: ${JSON.stringify(ev)}\n\n`);
        }
        res.end();
        return;
      }

      const payload = JSON.stringify({
        id: "msg_1",
        type: "message",
        role: "assistant",
        model,
        content: [
          { type: "thinking", thinking: "think" },
          { type: "text", text: reply },
          { type: "tool_use", id: "toolu_2", name: "calc", input: { x: 1 } },
        ],
        stop_reason: "tool_use",
        usage: { input_tokens: 12, output_tokens: 8 },
      });
      res.writeHead(200, { "content-type": "application/json" });
      res.end(payload);
      return;
    }

    if ((req.url ?? "").endsWith("/responses")) {
      const inst = typeof body.instructions === "string" ? body.instructions : "";
      const reply = `resp:${inst}|done`;
      if (stream) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.write(`data: ${JSON.stringify({ type: "response.output_text.delta", delta: "resp:" })}\n\n`);
        res.write(`data: ${JSON.stringify({ type: "response.output_text.delta", delta: `${inst}|done` })}\n\n`);
        res.write(
          `data: ${JSON.stringify({
            type: "response.completed",
            response: {
              id: "resp_1",
              model,
              status: "completed",
              output_text: reply,
              usage: { input_tokens: 15, output_tokens: 9 },
            },
          })}\n\n`,
        );
        res.end();
        return;
      }

      const payload = JSON.stringify({
        id: "resp_1",
        model,
        status: "completed",
        output_text: reply,
        output: [
          { type: "message", content: [{ type: "output_text", text: reply }] },
          { type: "function_call", call_id: "call_r1", name: "ping", arguments: "{}" },
        ],
        usage: { input_tokens: 14, output_tokens: 6 },
      });
      res.writeHead(200, { "content-type": "application/json" });
      res.end(payload);
      return;
    }

    const msgs = Array.isArray(body.messages) ? (body.messages as Array<Record<string, unknown>>) : [];
    const sysMsg = msgs.find((m) => m.role === "system" || m.role === "developer");
    const sys = typeof sysMsg?.content === "string" ? sysMsg.content : "";
    const reply = `sys=${sys}|model=${model}`;

    if (stream) {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write(
        `data: ${JSON.stringify({
          id: "c1",
          model,
          choices: [{ index: 0, delta: { role: "assistant", reasoning_content: "r1", content: reply.slice(0, 5) }, finish_reason: null }],
        })}\n\n`,
      );
      res.write(
        `data: ${JSON.stringify({
          id: "c1",
          model,
          choices: [
            {
              index: 0,
              delta: {
                content: reply.slice(5),
                tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "search", arguments: '{"q":' } }],
              },
              finish_reason: null,
            },
          ],
        })}\n\n`,
      );
      res.write(
        `data: ${JSON.stringify({
          id: "c1",
          model,
          choices: [
            {
              index: 0,
              delta: { tool_calls: [{ index: 0, function: { arguments: '"grad"}' } }] },
              finish_reason: "tool_calls",
            },
          ],
          usage: { prompt_tokens: 20, completion_tokens: 10 },
        })}\n\n`,
      );
      res.write("data: [DONE]\n\n");
      res.end();
      return;
    }

    const payload = JSON.stringify({
      id: "c1",
      model,
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content: reply,
            reasoning_content: "thought",
            tool_calls: [{ id: "call_0", type: "function", function: { name: "echo", arguments: '{"k":"v"}' } }],
          },
          finish_reason: "stop",
        },
      ],
      usage: { prompt_tokens: 10, completion_tokens: 5 },
    });
    res.writeHead(200, { "content-type": "application/json" });
    res.end(payload);
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${addr.port}`,
    received,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
};

describe("RolloutProxy & BYO evals", () => {
  let openaiUp: MockUpstream;
  let anthUp: MockUpstream;
  let gradUp: MockUpstream;
  let customUp: MockUpstream;

  beforeEach(async () => {
    openaiUp = await startMockUpstream();
    anthUp = await startMockUpstream();
    gradUp = await startMockUpstream();
    customUp = await startMockUpstream();
  });

  afterEach(async () => {
    await Promise.all([openaiUp.close(), anthUp.close(), gradUp.close(), customUp.close()]);
  });

  it("proxies OpenAI chat, Responses, Anthropic messages (JSON + SSE), promptOverrides, and redacts keys", async () => {
    const proxy = await createRolloutProxy({
      openaiUpstream: openaiUp.url,
      anthropicUpstream: anthUp.url,
      gradiatedBaseUrl: gradUp.url,
      gradiatedApiKey: "grad_secret_server_key_9999",
      gradiatedModels: ["qwen/qwen3-8b"],
      routes: { "custom/": customUp.url },
    });

    try {
      const health = await fetch(`${proxy.url}/health`);
      expect(health.status).toBe(200);

      const modelsRes = await fetch(`${proxy.openaiUrl}/models`);
      expect(modelsRes.status).toBe(200);
      const modelsJson = (await modelsRes.json()) as { data: Array<{ id: string }> };
      expect(modelsJson.data.map((m) => m.id)).toContain("qwen/qwen3-8b");

      // 1. OpenAI chat BYOK non-streaming + prompt override
      const s1 = proxy.session({ taskId: "t1", systemPrompt: "OVERRIDE_SYS" });
      expect(s1.env().OPENAI_BASE_URL).toBe(s1.openaiUrl);
      expect(s1.env().ANTHROPIC_BASE_URL).toBe(s1.anthropicUrl);
      const r1 = await fetch(`${s1.openaiUrl}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer sk-user-secret-123456" },
        body: JSON.stringify({
          model: "gpt-4o-mini",
          messages: [
            { role: "system", content: "OLD_SYS" },
            { role: "user", content: "hello" },
          ],
        }),
      });
      expect(r1.status).toBe(200);
      const r1Json = (await r1.json()) as { choices: Array<{ message: { content: string } }> };
      expect(r1Json.choices[0]?.message.content).toContain("sys=OVERRIDE_SYS");
      expect(openaiUp.received[0]?.headers.authorization).toBe("Bearer sk-user-secret-123456");

      const t1 = s1.finish({ reward: 0.9, scores: { accuracy: 0.9 }, feedback: "solid Bearer sk-user-secret-123456" });
      s1.close();
      expect(t1.schema).toBe("grad.trajectory/1");
      expect(t1.metrics.input_tokens).toBe(10);
      expect(t1.metadata.prompt_override_hash).toBeTruthy();
      expect(JSON.stringify(t1)).not.toContain("sk-user-secret-123456");

      // 2. OpenAI chat streaming SSE + tool call reconstruction
      proxy.setPromptOverride("s-stream", "STREAM_SYS");
      const rStream = await fetch(`${proxy.sessionOpenaiUrl("s-stream")}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer sk-stream-999999" },
        body: JSON.stringify({ model: "gpt-4o", stream: true, messages: [{ role: "user", content: "find" }] }),
      });
      expect(rStream.status).toBe(200);
      expect(await rStream.text()).toContain("[DONE]");
      const streamTrajs = proxy.trajectories("s-stream");
      expect(streamTrajs).toHaveLength(1);
      const lastStreamMsg = streamTrajs[0]?.messages?.at(-1);
      expect(lastStreamMsg?.content).toContain("sys=STREAM_SYS");
      expect(lastStreamMsg?.reasoning_content).toBe("r1");
      expect(streamTrajs[0]?.metrics.input_tokens).toBe(20);
      proxy.clearPromptOverride("s-stream");

      // 3. OpenAI /v1/responses non-streaming + streaming
      const sResp = proxy.session({ taskId: "t-resp", systemPrompt: "RESP_SYS" });
      const rr1 = await fetch(`${sResp.openaiUrl}/responses`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: "gpt-4.1", input: "hi" }),
      });
      expect(rr1.status).toBe(200);
      const rr2 = await fetch(`${sResp.openaiUrl}/responses`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "gpt-4.1",
          stream: true,
          input: [
            { role: "user", content: "hi" },
            { type: "function_call_output", call_id: "c1", output: "pong" },
          ],
        }),
      });
      expect(rr2.status).toBe(200);
      await rr2.text();
      const tResp = sResp.finish({ reward: 1.0 });
      sResp.close();
      expect(tResp.metrics.turns).toBe(2);
      expect(tResp.metrics.input_tokens).toBe(29);

      // 4. Anthropic /v1/messages non-streaming + streaming
      const sAnth = proxy.session({ taskId: "t-anth", systemPrompt: "ANTH_SYS" });
      const ra1 = await fetch(`${sAnth.anthropicUrl}/v1/messages`, {
        method: "POST",
        headers: { "content-type": "application/json", "x-api-key": "sk-ant-secret-abcdef", "anthropic-version": "2023-06-01" },
        body: JSON.stringify({
          model: "claude-sonnet-4-5",
          max_tokens: 64,
          messages: [
            { role: "user", content: [{ type: "text", text: "hi" }, { type: "tool_result", tool_use_id: "t1", content: "ok" }] },
          ],
        }),
      });
      expect(ra1.status).toBe(200);
      expect(anthUp.received[0]?.headers["x-api-key"]).toBe("sk-ant-secret-abcdef");

      const ra2 = await fetch(`${sAnth.anthropicUrl}/v1/messages`, {
        method: "POST",
        headers: { "content-type": "application/json", "x-api-key": "sk-ant-secret-abcdef", "anthropic-version": "2023-06-01" },
        body: JSON.stringify({ model: "claude-sonnet-4-5", max_tokens: 64, stream: true, messages: [{ role: "user", content: "stream" }] }),
      });
      expect(ra2.status).toBe(200);
      await ra2.text();
      const tAnth = sAnth.finish({ reward: 0.8 });
      sAnth.close();
      expect(tAnth.metrics.turns).toBe(2);
      expect(JSON.stringify(tAnth)).not.toContain("sk-ant-secret-abcdef");

      // 5. Gradiated inference + custom route + reset
      const rg = await fetch(`${proxy.openaiUrl}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer grad-local", "x-grad-session": "s-grad" },
        body: JSON.stringify({ model: "qwen/qwen3-8b", messages: [{ role: "user", content: "hi" }] }),
      });
      expect(rg.status).toBe(200);
      expect(gradUp.received[0]?.headers.authorization).toBe("Bearer grad_secret_server_key_9999");

      const rc = await fetch(`${proxy.openaiUrl}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", "x-session-id": "s-custom" },
        body: JSON.stringify({ model: "custom/v1", messages: [{ role: "user", content: "hi" }] }),
      });
      expect(rc.status).toBe(200);
      expect(customUp.received).toHaveLength(1);

      expect(proxy.trajectories().length).toBeGreaterThanOrEqual(5);
      proxy.resetTrajectories("s-custom");
      expect(proxy.trajectories("s-custom")).toHaveLength(0);
      proxy.resetTrajectories();
      expect(proxy.trajectories()).toHaveLength(0);
    } finally {
      await proxy.close();
    }
  });

  it("handles proxy error paths and redacts secrets", async () => {
    const proxy = await createRolloutProxy({
      openaiUpstream: "http://127.0.0.1:1",
      maxBodyBytes: 64,
    });
    try {
      expect((await fetch(`${proxy.url}/unknown`)).status).toBe(404);
      expect((await fetch(`${proxy.url}/v1/unknown`, { method: "POST", body: "{}" })).status).toBe(404);
      expect((await fetch(`${proxy.url}/v1/models`, { method: "DELETE" })).status).toBe(405);
      expect((await fetch(`${proxy.url}/s/`)).status).toBe(400);
      expect((await fetch(`${proxy.openaiUrl}/chat/completions`, { method: "POST", body: "not-json" })).status).toBe(400);
      expect((await fetch(`${proxy.openaiUrl}/chat/completions`, { method: "POST", body: "[1,2]" })).status).toBe(400);
      expect((await fetch(`${proxy.openaiUrl}/chat/completions`, { method: "POST", body: "x".repeat(100) })).status).toBe(413);

      const errRes = await fetch(`${proxy.openaiUrl}/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", authorization: "Bearer sk-secret-fail-123456" },
        body: JSON.stringify({ model: "gpt-4o", messages: [{ role: "user", content: "hi" }] }),
      });
      expect(errRes.status).toBe(502);
      expect(await errRes.text()).not.toContain("sk-secret-fail-123456");
    } finally {
      await proxy.close();
    }
  });

  it("supports proxy-optional rollouts, runByoEval, Braintrust/LangSmith adapters, JSONL, upload, and SFT/DPO converters", async () => {
    const manual = startRollout({ taskId: "cli-1", model: "claude-code-sub" });
    expect(manual.openaiUrl).toBeUndefined();
    expect(manual.env()).toEqual({ GRAD_SESSION_ID: manual.sessionId });
    manual.addMessage({ role: "user", content: "Fix bug" });

    const bt = fromBraintrustScorer({ name: "exact", score: 0.75, metadata: { rationale: "close" } });
    expect(bt).toEqual({ reward: 0.75, scores: { exact: 0.75 }, feedback: "close" });
    expect(fromBraintrustScorer({ score: 0.5, metadata: "plain" }).feedback).toBe("plain");
    expect(fromBraintrustScorer({ score: 0.5, metadata: { k: 1 } }).feedback).toBe('{"k":1}');

    const ls = fromLangSmithFeedback([
      { key: "correct", score: 1, comment: "green" },
      { key: "clean", score: true, comment: "tidy" },
    ]);
    expect(ls.reward).toBe(1);
    expect(ls.scores).toEqual({ correct: 1, clean: 1 });
    expect(ls.feedback).toContain("green");
    expect(fromLangSmithFeedback({ key: "ok", score: false, comment: "nope" }).reward).toBe(0);

    const manualTraj = manual.finish({
      reward: ls.reward,
      scores: ls.scores,
      ...(ls.feedback !== undefined ? { feedback: ls.feedback } : {}),
      transcript: [
        { role: "user", content: "Fix bug" },
        { role: "assistant", content: "Done." },
      ],
    });
    expect(manualTraj.schema).toBe("grad.trajectory/1");
    expect(() => startRollout().finish({ reward: Number.NaN })).toThrow();

    const pushed: Array<{ name: string; count: number }> = [];
    const fakeClient = {
      datasets: {
        push: async (name: string, records: readonly unknown[]) => {
          pushed.push({ name, count: records.length });
        },
      },
    };

    const report = await runByoEval({
      tasks: [
        { id: "q1", prompt: "2+2" },
        { id: "q2", prompt: "3+3" },
        { id: "q3", prompt: "boom" },
      ],
      models: ["strong", "weak"],
      concurrency: 2,
      retries: 1,
      uploadDataset: "ts-byo-ds",
      client: fakeClient,
      fn: async (task, rollout) => {
        if (task.id === "q3" && rollout.model === "weak") {
          throw new Error("boom Bearer sk-ts-secret-999999");
        }
        const good = rollout.model === "strong";
        return rollout.finish({
          reward: good ? 1 : 0.2,
          scores: { accuracy: good ? 1 : 0.2 },
          feedback: good ? "ok" : "wrong",
          messages: [
            { role: "user", content: task.prompt },
            { role: "assistant", content: good ? "4" : "99" },
          ],
        });
      },
    });

    expect(report.trajectories).toHaveLength(6);
    expect(report.models.strong?.passRate).toBe(1);
    expect(report.models.weak?.errors).toBe(1);
    const errTraj = report.trajectories.find((t) => t.metadata.finish_reason === "error");
    expect(String(errTraj?.metadata.error)).not.toContain("sk-ts-secret-999999");
    expect(pushed).toEqual([{ name: "ts-byo-ds", count: 6 }]);

    const table = report.formatTable();
    expect(table).toContain("strong");
    expect(table).toContain("Metrics:");

    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "grad-ts-byo-"));
    const jsonlPath = path.join(tmpDir, "eval.jsonl");
    await report.saveJsonl(jsonlPath);
    const rawLines = (await fs.readFile(jsonlPath, "utf8")).trim().split("\n");
    expect(rawLines).toHaveLength(6);
    for (const line of rawLines) {
      expect((JSON.parse(line) as { schema: string }).schema).toBe("grad.trajectory/1");
    }
    await fs.rm(tmpDir, { recursive: true, force: true });

    const sft = toSftRecords(report.trajectories, { minReward: 0.8 });
    expect(sft).toHaveLength(3);

    const dpo = toDpoPairs(report.trajectories, { minMargin: 0.2 });
    expect(dpo).toHaveLength(2);
    expect(dpo[0]?.chosen).toEqual([{ role: "assistant", content: "4" }]);
    expect(dpo[0]?.rejected).toEqual([{ role: "assistant", content: "99" }]);

    // Timeout and coercion paths
    const edgeReport = await runByoEval({
      tasks: [{ id: "slow" }, { id: "num" }, { id: "obj" }, { id: "void" }],
      concurrency: 1,
      timeoutMs: 40,
      fn: async (task) => {
        if (task.id === "slow") {
          await new Promise((r) => setTimeout(r, 150));
          return 1;
        }
        if (task.id === "num") return 0.9;
        if (task.id === "obj") return { reward: 0.7, scores: { fmt: 1 } };
        return undefined;
      },
    });
    expect(edgeReport.trajectories[0]?.metadata.finish_reason).toBe("timeout");
    expect(edgeReport.trajectories[1]?.scores.reward).toBe(0.9);
    expect(edgeReport.trajectories[2]?.scores.fmt).toBe(1);
    expect(edgeReport.trajectories[3]?.metadata.finish_reason).toBe("error");
  });

  it("RolloutSession.finish accepts arbitrary numeric metrics, groupId, and metadata.model", () => {
    const session = startRollout({ taskId: "task-default", model: "qwen/qwen3-8b" });
    session.addMessage({ role: "user", content: "What is 2+2?" });
    session.addMessage({ role: "assistant", content: "4" });
    const traj = session.finish({
      reward: 1,
      scores: { resolved: 1 },
      metrics: { cost_usd: 0.0042, latency_ms: 95.5 },
      groupId: "prompt-group-42",
      metadata: { model: "qwen/qwen3-1.7b", tier: "fast" },
    });
    expect(traj.groupId).toBe("prompt-group-42");
    expect(traj.metadata.model).toBe("qwen/qwen3-1.7b");
    expect(traj.metadata.tier).toBe("fast");
    expect(traj.metrics.cost_usd).toBeCloseTo(0.0042);
    expect(traj.metrics.latency_ms).toBeCloseTo(95.5);
    expect(traj.scores.resolved).toBe(1);

    expect(() =>
      startRollout().finish({ reward: 1, metrics: { cost_usd: Number.NaN } }),
    ).toThrow(/finite number/);
  });
});
