import {
  createServer,
  type IncomingMessage,
  type ServerResponse,
} from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, describe, expect, it } from "vitest";

import { packTarGz, parseTarGz } from "../src/services/environment-archive.js";
import { truncateToolOutput } from "../src/worker/remote-env-runner.js";
import { createOpenAICompatibleClient } from "../src/services/evals/inference.js";
import { createRegexEvaluator } from "../src/services/evals/regex.js";
import { createWorkerClient } from "../src/worker/client.js";
import { createEvalWorker } from "../src/worker/eval-worker.js";
import { makeTestApp, TRAINER_KEY } from "./fixtures/app.js";

const readBody = (req: IncomingMessage): Promise<Buffer> =>
  new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", reject);
  });

interface MockServer {
  url: string;
  close: () => Promise<void>;
}

const startHttpServer = async (
  handler: (req: IncomingMessage, res: ServerResponse) => Promise<void> | void,
): Promise<MockServer> => {
  const server = createServer((req, res) => {
    void Promise.resolve(handler(req, res)).catch((err: unknown) => {
      res.statusCode = 500;
      res.end(String(err));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;

  return {
    url: `http://127.0.0.1:${port}`,
    close: () =>
      new Promise<void>((resolve, reject) =>
        server.close((err) => (err ? reject(err) : resolve())),
      ),
  };
};

describe("remote-env eval worker end-to-end", () => {
  const closers: Array<() => Promise<void>> = [];

  afterEach(async () => {
    while (closers.length > 0) {
      const fn = closers.pop();
      if (fn) await fn();
    }
  });

  it("enforces strict tests/ holdback, executes multi-turn coding tools, parses reward.json, and deletes sandbox", async () => {
    const events: string[] = [];
    const files = new Map<string, Buffer>();
    const deletedSandboxes: string[] = [];
    const workspaceHeaders: Array<string | undefined> = [];
    let createPayload = null as Record<string, unknown> | null;
    let createAuthHeader: string | undefined;
    let uploadedTestsFiles: string[] = [];

    const sandboxd = await startHttpServer(async (req, res) => {
      const url = new URL(req.url ?? "/", "http://127.0.0.1");
      const raw = await readBody(req);
      workspaceHeaders.push(
        typeof req.headers["x-grad-workspace"] === "string"
          ? req.headers["x-grad-workspace"]
          : undefined,
      );

      if (req.method === "POST" && url.pathname === "/v1/sandboxes") {
        createAuthHeader = req.headers.authorization;
        createPayload = JSON.parse(raw.toString("utf8")) as Record<
          string,
          unknown
        >;
        events.push("sandbox:create");
        res.statusCode = 201;
        res.setHeader("Content-Type", "application/json");
        res.end(
          JSON.stringify({
            id: "sbx_test0001",
            driver: "docker",
            status: "running",
            created_at: new Date().toISOString(),
            expires_at: new Date(Date.now() + 600_000).toISOString(),
          }),
        );
        return;
      }

      if (
        req.method === "PUT" &&
        url.pathname === "/v1/sandboxes/sbx_test0001/files"
      ) {
        const p = url.searchParams.get("path") ?? "";
        files.set(p, raw);
        events.push(`sandbox:write:${p}`);
        res.statusCode = 204;
        res.end();
        return;
      }

      if (
        req.method === "GET" &&
        url.pathname === "/v1/sandboxes/sbx_test0001/files"
      ) {
        const p = url.searchParams.get("path") ?? "";
        const data = files.get(p);
        if (!data) {
          res.statusCode = 404;
          res.end("not found");
          return;
        }
        res.statusCode = 200;
        res.end(data);
        return;
      }

      if (
        req.method === "POST" &&
        url.pathname === "/v1/sandboxes/sbx_test0001/archive/upload"
      ) {
        const dest = url.searchParams.get("dest") ?? "";
        const parsed = await parseTarGz(raw);
        uploadedTestsFiles = [...parsed.keys()];
        events.push(`sandbox:upload:${dest}`);
        res.statusCode = 204;
        res.end();
        return;
      }

      if (
        req.method === "POST" &&
        url.pathname === "/v1/sandboxes/sbx_test0001/exec"
      ) {
        const body = JSON.parse(raw.toString("utf8")) as { command: string };
        events.push(`sandbox:exec:${body.command}`);
        if (body.command.includes("/tests/test.sh")) {
          // Verifier writes strict reward.json with overall reward + scores + metrics.
          files.set(
            "/logs/verifier/reward.json",
            Buffer.from(
              JSON.stringify({
                reward: 0.85,
                scores: { unit_tests: 1.0, lint: 0.7 },
                metrics: { tests_passed: 4, tests_failed: 1, tests_total: 5 },
              }),
            ),
          );
          res.setHeader("Content-Type", "application/json");
          res.end(
            JSON.stringify({
              exit_code: 0,
              stdout: "all tests passed\n",
              stderr: "",
              duration_s: 0.2,
              timed_out: false,
            }),
          );
          return;
        }
        res.setHeader("Content-Type", "application/json");
        res.end(
          JSON.stringify({
            exit_code: 0,
            stdout: "fix.py written ok\n",
            stderr: "",
            duration_s: 0.05,
            timed_out: false,
          }),
        );
        return;
      }

      if (
        req.method === "DELETE" &&
        url.pathname === "/v1/sandboxes/sbx_test0001"
      ) {
        deletedSandboxes.push("sbx_test0001");
        events.push("sandbox:delete");
        res.statusCode = 204;
        res.end();
        return;
      }

      res.statusCode = 404;
      res.end();
    });
    closers.push(sandboxd.close);

    let llmCalls = 0;
    const inferenceServer = await startHttpServer(async (req, res) => {
      const raw = await readBody(req);
      const body = JSON.parse(raw.toString("utf8")) as {
        messages: Array<{ role: string; content?: string }>;
        tools?: unknown[];
      };
      llmCalls += 1;
      events.push(`llm:turn_${llmCalls}`);

      res.setHeader("Content-Type", "application/json");
      if (llmCalls === 1) {
        expect(body.tools).toHaveLength(6);
        res.end(
          JSON.stringify({
            choices: [
              {
                message: {
                  role: "assistant",
                  content: "I will write the fix and verify it.",
                  tool_calls: [
                    {
                      id: "call_1",
                      type: "function",
                      function: {
                        name: "write_file",
                        arguments: JSON.stringify({
                          path: "fix.py",
                          content: "def answer():\n    return 42\n",
                        }),
                      },
                    },
                    {
                      id: "call_2",
                      type: "function",
                      function: {
                        name: "bash",
                        arguments: JSON.stringify({ command: "ls -la" }),
                      },
                    },
                  ],
                },
              },
            ],
            usage: { prompt_tokens: 120, completion_tokens: 40 },
          }),
        );
        return;
      }

      // Turn 2: model sees tool results and finishes.
      expect(body.messages.some((m) => m.role === "tool")).toBe(true);
      res.end(
        JSON.stringify({
          choices: [
            {
              message: {
                role: "assistant",
                content: "Fixed the bug in fix.py.",
              },
            },
          ],
          usage: { prompt_tokens: 180, completion_tokens: 20 },
        }),
      );
    });
    closers.push(inferenceServer.close);

    const t = await makeTestApp({
      inferenceConfigured: true,
      sandboxConfigured: true,
    });
    closers.push(t.close);

    const bundleMap = new Map<string, Uint8Array>([
      [
        "task.toml",
        Buffer.from(
          '[metadata]\nname = "fix-answer"\n[environment]\ncpus = 2\nmemory_mb = 1024\n',
        ),
      ],
      [
        "instruction.md",
        Buffer.from("Implement answer() returning 42 in fix.py."),
      ],
      [
        "environment/Dockerfile",
        Buffer.from("FROM python:3.12-slim\nWORKDIR /workspace\n"),
      ],
      [
        "tests/test.sh",
        Buffer.from(
          "#!/bin/bash\npython3 -c 'import fix; assert fix.answer() == 42'\n",
        ),
      ],
      ["solution/solve.sh", Buffer.from("#!/bin/bash\necho SECRET_ORACLE\n")],
    ]);
    const envRes = await t.json<{ id: string }>("/v1/environments", {
      body: {
        name: "fix-suite",
        bundle_tar_gz_b64: (await packTarGz(bundleMap)).toString("base64"),
      },
    });
    expect(envRes.status).toBe(201);

    const evalRes = await t.json<{ id: string; mode: string; status: string }>(
      "/v1/evals",
      {
        body: {
          name: "remote-check",
          models: ["qwen/qwen3-8b"],
          environment: "fix-suite@latest",
          environment_options: {
            driver: "docker",
            max_turns: 5,
            tools: "coding",
          },
        },
      },
    );
    expect(evalRes.status).toBe(202);
    expect(evalRes.body.mode).toBe("remote_env");
    expect(evalRes.body.status).toBe("queued");

    const regex = createRegexEvaluator();
    closers.push(() => regex.close());
    const modelClient = createOpenAICompatibleClient({
      baseUrl: `${inferenceServer.url}/v1`,
    });
    const worker = createEvalWorker({
      client: createWorkerClient({
        serverUrl: "http://local.test",
        apiKey: TRAINER_KEY,
        workerId: "remote-env-worker",
        fetch: (input, init) => {
          const u = new URL(
            typeof input === "string"
              ? input
              : input instanceof URL
                ? input.toString()
                : input.url,
          );
          return Promise.resolve(
            t.app.request(`${u.pathname}${u.search}`, init),
          );
        },
      }),
      inference: { models: modelClient, judge: modelClient },
      regex,
      concurrency: 1,
      sandboxd: {
        baseUrl: sandboxd.url,
        token: "sbx-secret-token",
      },
    });
    closers.push(() => worker.stop());

    const ran = await worker.drain();
    expect(ran).toBe(1);

    // 1. Auth token + X-Grad-Workspace scoping + strict environment-only build context (NO tests/, NO solution/)
    expect(createAuthHeader).toBe("Bearer sbx-secret-token");
    expect(workspaceHeaders.length).toBeGreaterThan(0);
    expect(
      workspaceHeaders.every((w) => typeof w === "string" && w.length > 0),
    ).toBe(true);
    expect(createPayload).not.toBeNull();
    expect(createPayload?.driver).toBe("docker");
    const spec = createPayload?.spec as Record<string, unknown>;
    const ctxBytes = Buffer.from(String(spec.dockerfile_tar_b64), "base64");
    const ctxEntries = [...(await parseTarGz(ctxBytes)).keys()];
    expect(ctxEntries).toEqual(["Dockerfile"]);
    expect(
      ctxEntries.some((p) => p.includes("test") || p.includes("solve")),
    ).toBe(false);

    // 2. Strict anti-cheating holdback order: rollout completes BEFORE tests/ upload & verifier exec
    const lastLlmIdx = events.lastIndexOf("llm:turn_2");
    const uploadTestsIdx = events.indexOf("sandbox:upload:/tests");
    const verifyExecIdx = events.findIndex((e) => e.includes("/tests/test.sh"));
    const deleteIdx = events.indexOf("sandbox:delete");
    expect(lastLlmIdx).toBeGreaterThan(-1);
    expect(uploadTestsIdx).toBeGreaterThan(lastLlmIdx);
    expect(verifyExecIdx).toBeGreaterThan(uploadTestsIdx);
    expect(deleteIdx).toBeGreaterThan(verifyExecIdx);
    expect(uploadedTestsFiles).toEqual(["test.sh"]);
    expect(deletedSandboxes).toEqual(["sbx_test0001"]);

    // 3. Eval completed with reward + sub-scores + trajectory
    const done = await t.json<{
      status: string;
      summary: Array<{ model: string; overall: number; tasks: number }>;
      task_source: { kind: string; environment_id?: string };
    }>(`/v1/evals/${evalRes.body.id}`);
    expect(done.status).toBe(200);
    expect(done.body.status).toBe("completed");
    expect(done.body.task_source.kind).toBe("environment");
    expect(done.body.task_source.environment_id).toBe(envRes.body.id);
    expect(done.body.summary[0]?.overall).toBe(0.85);
    expect(done.body.summary[0]?.tasks).toBe(1);

    const outs = await t.json<{
      data: Array<{
        output: string;
        scores: Record<string, number>;
        trajectory?: {
          turns: number;
          finish_reason: string;
          messages: unknown[];
        };
      }>;
    }>(`/v1/evals/${evalRes.body.id}/outputs`);
    expect(outs.status).toBe(200);
    expect(outs.body.data).toHaveLength(1);
    expect(outs.body.data[0]?.output).toBe("Fixed the bug in fix.py.");
    expect(outs.body.data[0]?.scores).toEqual({
      reward: 0.85,
      unit_tests: 1,
      lint: 0.7,
    });
    expect(outs.body.data[0]?.trajectory?.turns).toBe(2);
    expect(outs.body.data[0]?.trajectory?.finish_reason).toBe("stop");
  });

  it("always deletes the sandbox in finally even when inference or verifier errors", async () => {
    const deleted: string[] = [];
    const sandboxd = await startHttpServer(async (req, res) => {
      const url = new URL(req.url ?? "/", "http://127.0.0.1");
      await readBody(req);
      if (req.method === "POST" && url.pathname === "/v1/sandboxes") {
        res.statusCode = 201;
        res.setHeader("Content-Type", "application/json");
        res.end(
          JSON.stringify({
            id: "sbx_err0001",
            driver: "docker",
            status: "running",
            created_at: new Date().toISOString(),
            expires_at: new Date(Date.now() + 600_000).toISOString(),
          }),
        );
        return;
      }
      if (
        req.method === "DELETE" &&
        url.pathname === "/v1/sandboxes/sbx_err0001"
      ) {
        deleted.push("sbx_err0001");
        res.statusCode = 204;
        res.end();
        return;
      }
      res.statusCode = 500;
      res.end("boom");
    });
    closers.push(sandboxd.close);

    // Inference endpoint returns 400 non-retryable rejection.
    const badInference = await startHttpServer(async (_req, res) => {
      res.statusCode = 400;
      res.end("invalid model");
    });
    closers.push(badInference.close);

    const t = await makeTestApp({
      inferenceConfigured: true,
      sandboxConfigured: true,
    });
    closers.push(t.close);

    const bundle = await packTarGz(
      new Map<string, Uint8Array>([
        ["Dockerfile", Buffer.from("FROM alpine:3.20\n")],
      ]),
    );
    await t.json("/v1/environments", {
      body: { name: "err-env", bundle_tar_gz_b64: bundle.toString("base64") },
    });
    const ev = await t.json<{ id: string }>("/v1/evals", {
      body: { models: ["qwen/qwen3-8b"], environment: "err-env@v1" },
    });
    expect(ev.status).toBe(202);

    const regex = createRegexEvaluator();
    closers.push(() => regex.close());
    const modelClient = createOpenAICompatibleClient({
      baseUrl: `${badInference.url}/v1`,
      maxAttempts: 1,
    });
    const worker = createEvalWorker({
      client: createWorkerClient({
        serverUrl: "http://local.test",
        apiKey: TRAINER_KEY,
        workerId: "err-worker",
        fetch: (input, init) => {
          const u = new URL(
            typeof input === "string"
              ? input
              : input instanceof URL
                ? input.toString()
                : input.url,
          );
          return Promise.resolve(
            t.app.request(`${u.pathname}${u.search}`, init),
          );
        },
      }),
      inference: { models: modelClient, judge: modelClient },
      regex,
      concurrency: 1,
      sandboxd: { baseUrl: sandboxd.url },
    });
    closers.push(() => worker.stop());

    await worker.drain();
    expect(deleted).toEqual(["sbx_err0001"]);
  });

  it("handles edit_file $& literals, rejects empty/ambiguous old_string, and wires inference proxy for harness_cmd", async () => {
    const files = new Map<string, Buffer>([
      [
        "/workspace/app.js",
        Buffer.from(
          "const a = 'dup';\nconst b = 'dup';\nconst price = 'OLD';\n",
        ),
      ],
    ]);
    let proxyReqBody = null as Record<string, unknown> | null;
    let proxyWorkspaceHeader: string | undefined;
    let harnessEnv = null as Record<string, string> | null;
    const toolResults: Array<{ name?: string; content?: string }> = [];

    const sandboxd = await startHttpServer(async (req, res) => {
      const url = new URL(req.url ?? "/", "http://127.0.0.1");
      const raw = await readBody(req);
      if (req.method === "POST" && url.pathname === "/v1/sandboxes") {
        res.statusCode = 201;
        res.setHeader("Content-Type", "application/json");
        res.end(
          JSON.stringify({
            id: "sbx_edit0001",
            driver: "docker",
            status: "running",
            created_at: new Date().toISOString(),
            expires_at: new Date(Date.now() + 600_000).toISOString(),
          }),
        );
        return;
      }
      if (req.method === "GET" && url.pathname.endsWith("/files")) {
        const p = url.searchParams.get("path") ?? "";
        const data = files.get(p);
        if (!data) {
          res.statusCode = 404;
          res.end();
          return;
        }
        res.statusCode = 200;
        res.end(data);
        return;
      }
      if (req.method === "PUT" && url.pathname.endsWith("/files")) {
        const p = url.searchParams.get("path") ?? "";
        files.set(p, raw);
        res.statusCode = 204;
        res.end();
        return;
      }
      if (req.method === "POST" && url.pathname.endsWith("/proxy")) {
        proxyWorkspaceHeader =
          typeof req.headers["x-grad-workspace"] === "string"
            ? req.headers["x-grad-workspace"]
            : undefined;
        proxyReqBody = JSON.parse(raw.toString("utf8")) as Record<
          string,
          unknown
        >;
        res.setHeader("Content-Type", "application/json");
        res.end(
          JSON.stringify({
            sandbox_url: "http://host.docker.internal:8791/p/secret123",
          }),
        );
        return;
      }
      if (req.method === "POST" && url.pathname.endsWith("/archive/upload")) {
        res.statusCode = 204;
        res.end();
        return;
      }
      if (req.method === "POST" && url.pathname.endsWith("/exec")) {
        const body = JSON.parse(raw.toString("utf8")) as {
          command: string;
          env?: Record<string, string>;
        };
        if (body.command === "run-harness") {
          harnessEnv = body.env ?? {};
        }
        res.setHeader("Content-Type", "application/json");
        res.end(
          JSON.stringify({
            exit_code: 0,
            stdout: "ok",
            stderr: "",
            duration_s: 0.01,
            timed_out: false,
          }),
        );
        return;
      }
      if (req.method === "DELETE") {
        res.statusCode = 204;
        res.end();
        return;
      }
      res.statusCode = 404;
      res.end();
    });
    closers.push(sandboxd.close);

    let turn = 0;
    const inferenceServer = await startHttpServer(async (req, res) => {
      const raw = await readBody(req);
      const body = JSON.parse(raw.toString("utf8")) as {
        messages: Array<{ role: string; name?: string; content?: string }>;
      };
      turn += 1;
      res.setHeader("Content-Type", "application/json");
      if (turn === 1) {
        res.end(
          JSON.stringify({
            choices: [
              {
                message: {
                  role: "assistant",
                  content: "",
                  tool_calls: [
                    {
                      id: "c1",
                      type: "function",
                      function: {
                        name: "edit_file",
                        arguments: JSON.stringify({
                          path: "app.js",
                          old_string: "",
                          new_string: "x",
                        }),
                      },
                    },
                    {
                      id: "c2",
                      type: "function",
                      function: {
                        name: "edit_file",
                        arguments: JSON.stringify({
                          path: "app.js",
                          old_string: "dup",
                          new_string: "unique",
                        }),
                      },
                    },
                    {
                      id: "c3",
                      type: "function",
                      function: {
                        name: "edit_file",
                        arguments: JSON.stringify({
                          path: "app.js",
                          old_string: "'OLD'",
                          new_string: "'$& $1 $$'",
                        }),
                      },
                    },
                  ],
                },
              },
            ],
            usage: { prompt_tokens: 10, completion_tokens: 10 },
          }),
        );
        return;
      }
      for (const m of body.messages) {
        if (m.role === "tool") {
          toolResults.push({
            ...(m.name ? { name: m.name } : {}),
            ...(m.content ? { content: m.content } : {}),
          });
        }
      }
      res.end(
        JSON.stringify({
          choices: [{ message: { role: "assistant", content: "done" } }],
          usage: { prompt_tokens: 10, completion_tokens: 5 },
        }),
      );
    });
    closers.push(inferenceServer.close);

    const t = await makeTestApp({
      inferenceConfigured: true,
      sandboxConfigured: true,
    });
    closers.push(t.close);

    const bundle = await packTarGz(
      new Map<string, Uint8Array>([
        ["Dockerfile", Buffer.from("FROM alpine:3.20\n")],
      ]),
    );
    await t.json("/v1/environments", {
      body: { name: "edit-env", bundle_tar_gz_b64: bundle.toString("base64") },
    });

    // 1. Run coding tools eval to verify edit_file edge cases
    const ev1 = await t.json<{ id: string }>("/v1/evals", {
      body: {
        models: ["qwen/qwen3-8b"],
        environment: "edit-env@v1",
        environment_options: {
          driver: "docker",
          tools: "coding",
          max_turns: 3,
        },
      },
    });
    expect(ev1.status).toBe(202);

    // 2. Run harness_cmd eval to verify proxy creation and env injection
    const ev2 = await t.json<{ id: string }>("/v1/evals", {
      body: {
        models: ["qwen/qwen3-8b"],
        environment: "edit-env@v1",
        environment_options: { driver: "docker", harness_cmd: "run-harness" },
      },
    });
    expect(ev2.status).toBe(202);

    const regex = createRegexEvaluator();
    closers.push(() => regex.close());
    const modelClient = createOpenAICompatibleClient({
      baseUrl: `${inferenceServer.url}/v1`,
      apiKey: "inf-api-key",
    });
    const worker = createEvalWorker({
      client: createWorkerClient({
        serverUrl: "http://local.test",
        apiKey: TRAINER_KEY,
        workerId: "edit-harness-worker",
        fetch: (input, init) => {
          const u = new URL(
            typeof input === "string"
              ? input
              : input instanceof URL
                ? input.toString()
                : input.url,
          );
          return Promise.resolve(
            t.app.request(`${u.pathname}${u.search}`, init),
          );
        },
      }),
      inference: { models: modelClient, judge: modelClient },
      regex,
      concurrency: 1,
      sandboxd: { baseUrl: sandboxd.url },
    });
    closers.push(() => worker.stop());

    expect(await worker.drain()).toBe(2);

    expect(toolResults[0]?.content).toContain("old_string must be non-empty");
    expect(toolResults[1]?.content).toContain("matched 2 times");
    expect(toolResults[2]?.content).toContain("Updated /workspace/app.js");
    // $& must NOT expand to 'OLD'
    expect(files.get("/workspace/app.js")?.toString("utf8")).toBe(
      "const a = 'dup';\nconst b = 'dup';\nconst price = '$& $1 $$';\n",
    );

    // Harness proxy was wired with inference baseUrl + apiKey and workspace header
    expect(proxyWorkspaceHeader).toBeTruthy();
    expect(proxyReqBody).toEqual({
      target_url: `${inferenceServer.url}/v1`,
      token: "inf-api-key",
    });
    expect(harnessEnv).toMatchObject({
      OPENAI_BASE_URL: "http://host.docker.internal:8791/p/secret123",
      ANTHROPIC_BASE_URL: "http://host.docker.internal:8791/p/secret123",
      OPENAI_API_KEY: "grad-proxy",
      ANTHROPIC_API_KEY: "grad-proxy",
    });
  });

  it("supports read_file offset/limit with numbered lines, unified head+tail truncation, and dedicated sandboxConcurrency", async () => {
    const truncated = truncateToolOutput("a".repeat(500), 200);
    expect(truncated).toContain("characters omitted");
    expect(truncated.startsWith("a".repeat(64))).toBe(true);
    expect(truncated.endsWith("a".repeat(64))).toBe(true);

    let inFlight = 0;
    let peakInFlight = 0;
    let nextSbx = 0;
    const readToolOutputs: string[] = [];

    const sandboxd = await startHttpServer(async (req, res) => {
      await readBody(req);
      const url = new URL(req.url ?? "/", "http://127.0.0.1");
      if (req.method === "POST" && url.pathname === "/v1/sandboxes") {
        inFlight += 1;
        peakInFlight = Math.max(peakInFlight, inFlight);
        nextSbx += 1;
        await new Promise((r) => setTimeout(r, 40));
        res.statusCode = 201;
        res.setHeader("Content-Type", "application/json");
        res.end(
          JSON.stringify({
            id: `sbx_conc_${nextSbx}`,
            driver: "docker",
            status: "running",
          }),
        );
        return;
      }
      if (
        req.method === "DELETE" &&
        url.pathname.startsWith("/v1/sandboxes/")
      ) {
        inFlight = Math.max(0, inFlight - 1);
        res.statusCode = 204;
        res.end();
        return;
      }
      if (req.method === "GET" && url.pathname.endsWith("/files")) {
        const p = url.searchParams.get("path") ?? "";
        if (p === "/workspace/lines.txt") {
          res.statusCode = 200;
          res.end("alpha\nbeta\ngamma\ndelta\nepsilon\n");
          return;
        }
        res.statusCode = 404;
        res.end();
        return;
      }
      if (req.method === "POST" && url.pathname.endsWith("/exec")) {
        res.setHeader("Content-Type", "application/json");
        res.end(
          JSON.stringify({
            exit_code: 0,
            stdout: "ok",
            stderr: "",
            duration_s: 0.01,
            timed_out: false,
          }),
        );
        return;
      }
      res.statusCode = 404;
      res.end();
    });
    closers.push(sandboxd.close);

    const inferenceServer = await startHttpServer(async (req, res) => {
      const raw = await readBody(req);
      const body = JSON.parse(raw.toString("utf8")) as {
        messages: Array<{ role: string; content?: string }>;
      };
      const toolMsgs = body.messages.filter((m) => m.role === "tool");
      res.setHeader("Content-Type", "application/json");
      if (toolMsgs.length === 0) {
        res.end(
          JSON.stringify({
            choices: [
              {
                message: {
                  role: "assistant",
                  content: "",
                  tool_calls: [
                    {
                      id: "r1",
                      type: "function",
                      function: {
                        name: "read_file",
                        arguments: JSON.stringify({
                          path: "lines.txt",
                          offset: 2,
                          limit: 2,
                        }),
                      },
                    },
                  ],
                },
              },
            ],
            usage: { prompt_tokens: 5, completion_tokens: 5 },
          }),
        );
        return;
      }
      for (const m of toolMsgs) {
        if (m.content) readToolOutputs.push(m.content);
      }
      res.end(
        JSON.stringify({
          choices: [{ message: { role: "assistant", content: "done" } }],
          usage: { prompt_tokens: 5, completion_tokens: 5 },
        }),
      );
    });
    closers.push(inferenceServer.close);

    const t = await makeTestApp({
      inferenceConfigured: true,
      sandboxConfigured: true,
    });
    closers.push(t.close);

    const bundle = await packTarGz(
      new Map<string, Uint8Array>([
        ["Dockerfile", Buffer.from("FROM alpine:3.20\n")],
      ]),
    );
    await t.json("/v1/environments", {
      body: { name: "conc-env", bundle_tar_gz_b64: bundle.toString("base64") },
    });
    const ev = await t.json<{ id: string }>("/v1/evals", {
      body: {
        models: ["qwen/qwen3-8b"],
        environment: "conc-env@v1",
        samples: 6,
      },
    });
    expect(ev.status).toBe(202);

    const regex = createRegexEvaluator();
    closers.push(() => regex.close());
    const modelClient = createOpenAICompatibleClient({
      baseUrl: `${inferenceServer.url}/v1`,
    });
    const worker = createEvalWorker({
      client: createWorkerClient({
        serverUrl: "http://local.test",
        apiKey: TRAINER_KEY,
        workerId: "conc-worker",
        fetch: (input, init) => {
          const u = new URL(
            typeof input === "string"
              ? input
              : input instanceof URL
                ? input.toString()
                : input.url,
          );
          return Promise.resolve(
            t.app.request(`${u.pathname}${u.search}`, init),
          );
        },
      }),
      inference: { models: modelClient, judge: modelClient },
      regex,
      concurrency: 8,
      sandboxConcurrency: 2,
      sandboxd: { baseUrl: sandboxd.url },
    });
    closers.push(() => worker.stop());

    expect(await worker.drain()).toBe(1);
    expect(peakInFlight).toBeLessThanOrEqual(2);
    expect(peakInFlight).toBeGreaterThanOrEqual(1);
    expect(readToolOutputs.length).toBeGreaterThan(0);
    expect(readToolOutputs[0]).toBe(
      "2: beta\n3: gamma\n... (2 more lines; total 5 lines)",
    );
  });

  it("enforces strict reward.json parity without flattening or clamping metrics/counters", async () => {
    const { parseRewardJson } = await import(
      "../src/worker/remote-env-runner.js"
    );

    expect(
      parseRewardJson({
        reward: 0.8,
        tests_passed: 4,
        tests_failed: 1,
        tests_total: 5,
      }),
    ).toEqual({ reward: 0.8, scores: { reward: 0.8 } });

    expect(
      parseRewardJson({
        reward: 0.6,
        scores: { unit: 1.0, lint: 0.2, invalid_count: 4 },
        metrics: { tests_passed: 4, tests_failed: 1 },
        metadata: { duration_s: 1.0 },
      }),
    ).toEqual({
      reward: 0.6,
      scores: { unit: 1.0, lint: 0.2, reward: 0.6 },
    });

    expect(parseRewardJson({ scores: { a: 1.0, b: 0.5 } })).toEqual({
      reward: 0.75,
      scores: { a: 1.0, b: 0.5, reward: 0.75 },
    });

    expect(parseRewardJson({ tests_passed: 4, tests_failed: 1 })).toBeNull();
    expect(parseRewardJson(0.75)).toEqual({
      reward: 0.75,
      scores: { reward: 0.75 },
    });
    expect(parseRewardJson(4)).toBeNull();
  });
});
