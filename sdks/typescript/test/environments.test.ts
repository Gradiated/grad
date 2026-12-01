import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { Grad, GradUsageError } from "../src/index.js";

const envFixture = (overrides: Record<string, unknown> = {}) => ({
  id: "env_0123456789abcdef01234567",
  workspace_id: "ws_1",
  name: "coding-bench",
  version: "v1",
  format: "harbor",
  bundle_sha256: "a".repeat(64),
  bundle_bytes: 512,
  task_count: 2,
  tasks_meta: [
    {
      name: "task-1",
      instruction_summary: "Fix bug",
      timeout_s: 600,
      cpus: 2,
      memory_mb: 2048,
      requires_compose: false,
    },
  ],
  default_spec: {},
  requires_compose: false,
  created_at: "2026-01-01T00:00:00Z",
  ...overrides,
});

describe("environments resource and remote-env evals", () => {
  it("creates, lists, fetches, refreshes, deletes environments and plans/creates remote env evals", async () => {
    const calls: Array<{ method: string; path: string; body?: unknown }> = [];
    const fetchMock: typeof fetch = async (input, init) => {
      const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url);
      const method = init?.method ?? "GET";
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;
      calls.push({ method, path: `${url.pathname}${url.search}`, body });

      if (method === "POST" && url.pathname === "/v1/environments") {
        return new Response(JSON.stringify(envFixture()), { status: 201 });
      }
      if (method === "GET" && url.pathname === "/v1/environments") {
        return new Response(JSON.stringify({ data: [envFixture()], next_cursor: null }), { status: 200 });
      }
      if (method === "GET" && url.pathname.startsWith("/v1/environments/")) {
        const includeUrl = url.searchParams.get("include_bundle_url") === "true";
        return new Response(
          JSON.stringify(envFixture(includeUrl ? { bundle_url: "https://s3.example/bundle.tar.gz" } : {})),
          { status: 200 },
        );
      }
      if (method === "DELETE" && url.pathname.startsWith("/v1/environments/")) {
        return new Response(JSON.stringify({ id: "env_0123456789abcdef01234567", deleted: true }), { status: 200 });
      }
      if (method === "POST" && url.pathname === "/v1/evals/plan") {
        return new Response(
          JSON.stringify({
            task_source_kind: "environment",
            dataset_version: 0,
            environment_id: "env_0123456789abcdef01234567",
            environment_ref: "coding-bench@v1",
            estimated_tasks: 2,
            estimated_model_calls: 2,
            estimated_judge_calls: 0,
            estimated_cost_usd: 0.01,
            judge_models: [],
            local_scorers: [],
            pass_threshold: 0.5,
            warnings: [],
          }),
          { status: 200 },
        );
      }
      if (method === "POST" && url.pathname === "/v1/evals") {
        return new Response(
          JSON.stringify({
            id: "eval_0123456789abcdef01234567",
            workspace_id: "ws_1",
            name: "env-eval",
            status: "queued",
            mode: "remote_env",
            models: ["qwen/qwen3-8b"],
            baseline: null,
            baseline_eval: null,
            env: null,
            environment_id: "env_0123456789abcdef01234567",
            environment_ref: "coding-bench@v1",
            environment_options: body?.environment_options ?? null,
            gate: null,
            task_source: {
              kind: "environment",
              dataset: "coding-bench@v1",
              version: 0,
              environment_id: "env_0123456789abcdef01234567",
              environment_ref: "coding-bench@v1",
            },
            rubric: [{ name: "reward", kind: "code", weight: 1 }],
            samples: 1,
            temperature: 0.7,
            max_tokens: 1024,
            pass_threshold: 0.5,
            judge_models: [],
            local_scorers: [],
            progress: { total_outputs: 2, generated: 0, pending_local_scores: 0 },
            summary: [],
            total_cost_usd: 0,
            scored_dataset_version: null,
            error: null,
            waiting_reason: null,
            last_output_at: null,
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
            completed_at: null,
          }),
          { status: 202 },
        );
      }

      return new Response("not found", { status: 404 });
    };

    const client = new Grad({ apiKey: "grad_test", baseURL: "http://127.0.0.1:8787", fetch: fetchMock });

    const created = await client.environments.create({
      name: "coding-bench",
      bundleTarGzB64: "H4sIAAAAAAAA/w==",
    });
    expect(created.id).toBe("env_0123456789abcdef01234567");
    expect(created.ref).toBe("coding-bench@v1");

    const listed = await client.environments.list({ name: "coding-bench", q: "coding", limit: 10 }).all();
    expect(listed).toHaveLength(1);

    const got = await client.environments.get(created, { includeBundleUrl: true });
    expect(got.bundleUrl).toBe("https://s3.example/bundle.tar.gz");
    await got.refresh({ includeBundleUrl: true });
    await client.environments.get({ id: created.id });

    const plan = await client.evals.plan({
      models: ["qwen/qwen3-8b"],
      environment: created,
      environmentOptions: { driver: "docker", maxTurns: 10, tools: "coding" },
    });
    expect(plan.taskSourceKind).toBe("environment");

    const ev = await client.evals.create({
      models: ["qwen/qwen3-8b"],
      environment: "coding-bench@v1",
      environmentOptions: { driver: "docker", tools: "bash" },
    });
    expect(ev.mode).toBe("remote_env");

    await expect(client.evals.plan({ models: ["qwen/qwen3-8b"] })).rejects.toThrow(GradUsageError);
    await expect(
      client.evals.plan({ models: ["qwen/qwen3-8b"], dataset: "ds", environment: "coding-bench@v1" }),
    ).rejects.toThrow(GradUsageError);

    const del1 = await got.delete();
    expect(del1.deleted).toBe(true);
    const del2 = await client.environments.delete("coding-bench@v1");
    expect(del2.deleted).toBe(true);
  });

  it("pushes an environment directory via presigned upload ticket (purpose=environment_bundle)", async () => {
    const dir = await mkdtemp(path.join(tmpdir(), "grad-ts-env-"));
    try {
      await writeFile(path.join(dir, "Dockerfile"), "FROM alpine:3.20\n", "utf8");

      const calls: Array<{ method: string; path: string; body?: unknown }> = [];
      let uploadedLen = 0;

      const fetchMock: typeof fetch = async (input, init) => {
        const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url);
        const method = init?.method ?? "GET";
        if (method === "PUT" && url.pathname.startsWith("/upload-blob/")) {
          const stream = init?.body as ReadableStream<Uint8Array>;
          const reader = stream.getReader();
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            uploadedLen += value.byteLength;
          }
          calls.push({ method, path: url.pathname });
          return new Response(null, { status: 200 });
        }
        const body = init?.body ? JSON.parse(String(init.body)) : undefined;
        calls.push({ method, path: url.pathname, body });

        if (method === "POST" && url.pathname === "/v1/uploads") {
          expect(body.purpose).toBe("environment_bundle");
          return new Response(
            JSON.stringify({
              upload_id: body.sha256,
              method: "PUT",
              url: `http://127.0.0.1:8787/upload-blob/${body.sha256}`,
              headers: { "x-amz-checksum-sha256": body.sha256 },
              expires_at: "2026-01-02T00:00:00Z",
            }),
            { status: 201 },
          );
        }
        if (method === "POST" && url.pathname === "/v1/environments") {
          expect(body.upload_id).toMatch(/^[0-9a-f]{64}$/);
          expect(body.bundle_tar_gz_b64).toBeUndefined();
          return new Response(JSON.stringify(envFixture({ name: body.name })), { status: 201 });
        }

        return new Response("not found", { status: 404 });
      };

      const client = new Grad({ apiKey: "grad_test", baseURL: "http://127.0.0.1:8787", fetch: fetchMock });
      const pushed = await client.environments.push(dir, { name: "ts-bench", format: "sandbox" });
      expect(pushed.name).toBe("ts-bench");
      expect(uploadedLen).toBeGreaterThan(0);
      expect(calls.map((c) => `${c.method} ${c.path}`)).toEqual([
        "POST /v1/uploads",
        expect.stringMatching(/^PUT \/upload-blob\/[0-9a-f]{64}$/),
        "POST /v1/environments",
      ]);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
