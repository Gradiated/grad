import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { packTarGz } from "../src/services/environment-archive.js";
import { makeTestApp, type TestApp } from "./fixtures/app.js";

type Json = Record<string, unknown> & {
  id?: string;
  code?: string;
  detail?: string;
  name?: string;
  version?: string;
  format?: string;
  task_count?: number;
  requires_compose?: boolean;
  bundle_sha256?: string;
  bundle_bytes?: number;
  bundle_url?: string | null;
  tasks_meta?: Array<Record<string, unknown>>;
  data?: Array<Record<string, unknown>>;
  next_cursor?: string | null;
};

const utf8 = (text: string): Uint8Array => Buffer.from(text, "utf8");

const makeBundleBytes = async (
  files: Record<string, string>,
): Promise<Buffer> => {
  const map = new Map<string, Uint8Array>();
  for (const [k, v] of Object.entries(files)) {
    map.set(k, utf8(v));
  }

  return packTarGz(map);
};

const makeBundleB64 = async (files: Record<string, string>): Promise<string> =>
  (await makeBundleBytes(files)).toString("base64");

const makeRawTarGz = (
  entries: Array<{
    name: string;
    typeFlag?: string;
    linkName?: string;
    content?: Uint8Array;
  }>,
): Buffer => {
  const chunks: Buffer[] = [];
  const writeOctal = (buf: Buffer, off: number, len: number, val: number) => {
    buf.write(
      val
        .toString(8)
        .padStart(len - 1, "0")
        .slice(-(len - 1)),
      off,
      len - 1,
      "ascii",
    );
    buf[off + len - 1] = 0;
  };
  for (const e of entries) {
    const content = e.content ?? Buffer.alloc(0);
    const header = Buffer.alloc(512, 0);
    header.write(e.name, 0, 100, "utf8");
    writeOctal(header, 100, 8, 0o644);
    writeOctal(header, 124, 12, content.byteLength);
    header.fill(0x20, 148, 156);
    header.write(e.typeFlag ?? "0", 156, 1, "ascii");
    if (e.linkName) header.write(e.linkName, 157, 100, "utf8");
    header.write("ustar", 257, 5, "ascii");
    header.write("00", 263, 2, "ascii");
    let sum = 0;
    for (let i = 0; i < 512; i += 1) sum += header[i] ?? 0;
    header.write(sum.toString(8).padStart(6, "0"), 148, 6, "ascii");
    header[154] = 0;
    header[155] = 0x20;
    chunks.push(header);
    if (content.byteLength > 0) {
      chunks.push(Buffer.from(content));
      const pad = (512 - (content.byteLength % 512)) % 512;
      if (pad > 0) chunks.push(Buffer.alloc(pad, 0));
    }
  }
  chunks.push(Buffer.alloc(1024, 0));

  return gzipSync(Buffer.concat(chunks));
};

const HARBOR_SINGLE_FILES: Record<string, string> = {
  "task.toml": `[metadata]
name = "fix-parser"

[agent]
timeout_sec = 420

[verifier]
timeout_sec = 120

[environment]
cpus = 4
memory_mb = "4G"
`,
  "instruction.md":
    "Fix the JSON parser bug in /workspace/parser.py so nested arrays work.",
  "environment/Dockerfile": "FROM python:3.12-slim\nWORKDIR /app\n",
  "tests/test.sh":
    "#!/bin/bash\n# SECRET_TEST_PAYLOAD_DO_NOT_LEAK\necho 1 > /logs/verifier/reward.txt\n",
  "solution/solve.sh":
    "#!/bin/bash\n# SECRET_SOLUTION_DO_NOT_LEAK\necho solved\n",
};

describe("environments registry and remote-env eval gating", () => {
  let t: TestApp;

  beforeEach(async () => {
    t = await makeTestApp({
      inferenceConfigured: true,
      sandboxConfigured: false,
    });
  });

  afterEach(async () => {
    await t.close();
  });

  it("creates, versions, lists, fetches by id/ref/latest, presigns bundle_url, and soft-deletes", async () => {
    const bundleB64 = await makeBundleB64(HARBOR_SINGLE_FILES);
    const rawBytes = Buffer.from(bundleB64, "base64");
    const expectedSha = createHash("sha256").update(rawBytes).digest("hex");

    const c1 = await t.json<Json>("/v1/environments", {
      body: {
        name: "coding-bench",
        bundle_tar_gz_b64: bundleB64,
        default_spec: { network: "none" },
      },
    });
    expect(c1.status).toBe(201);
    expect(c1.body.id).toMatch(/^env_[0-9a-f]{24}$/);
    expect(c1.body.version).toBe("v1");
    expect(c1.body.format).toBe("harbor");
    expect(c1.body.task_count).toBe(1);
    expect(c1.body.requires_compose).toBe(false);
    expect(c1.body.bundle_sha256).toBe(expectedSha);
    expect(c1.body.bundle_bytes).toBe(rawBytes.byteLength);
    expect(c1.body.tasks_meta).toEqual([
      {
        name: "fix-parser",
        instruction_summary:
          "Fix the JSON parser bug in /workspace/parser.py so nested arrays work.",
        timeout_s: 420,
        cpus: 4,
        memory_mb: 4096,
        requires_compose: false,
      },
    ]);
    // Verify tests/ and solution/ secrets never appear anywhere in metadata.
    const serialized = JSON.stringify(c1.body);
    expect(serialized).not.toContain("SECRET_TEST_PAYLOAD");
    expect(serialized).not.toContain("SECRET_SOLUTION");

    // Auto-increment version to v2
    t.clock.advance(1000);
    const c2 = await t.json<Json>("/v1/environments", {
      body: { name: "coding-bench", bundle_tar_gz_b64: bundleB64 },
    });
    expect(c2.status).toBe(201);
    expect(c2.body.version).toBe("v2");

    // Explicit duplicate version conflicts with 409
    const dup = await t.json<Json>("/v1/environments", {
      body: {
        name: "coding-bench",
        version: "v2",
        bundle_tar_gz_b64: bundleB64,
      },
    });
    expect(dup.status).toBe(409);
    expect(dup.body.code).toBe("environment_version_exists");

    // Resolve by env_... id, name@version, and name@latest
    const byId = await t.json<Json>(`/v1/environments/${c1.body.id}`);
    expect(byId.status).toBe(200);
    expect(byId.body.version).toBe("v1");
    expect(byId.body.bundle_url).toBeUndefined();

    const byRef = await t.json<Json>("/v1/environments/coding-bench%40v1");
    expect(byRef.status).toBe(200);
    expect(byRef.body.id).toBe(c1.body.id);

    const byLatest = await t.json<Json>(
      "/v1/environments/coding-bench@latest?include_bundle_url=true",
    );
    expect(byLatest.status).toBe(200);
    expect(byLatest.body.id).toBe(c2.body.id);
    expect(typeof byLatest.body.bundle_url).toBe("string");

    const downloaded = await fetch(String(byLatest.body.bundle_url));
    expect(downloaded.status).toBe(200);
    const dlBytes = Buffer.from(await downloaded.arrayBuffer());
    expect(createHash("sha256").update(dlBytes).digest("hex")).toBe(
      expectedSha,
    );

    // Pagination + name & q filters
    const page1 = await t.json<Json>(
      "/v1/environments?limit=1&name=coding-bench",
    );
    expect(page1.status).toBe(200);
    expect(page1.body.data).toHaveLength(1);
    expect(page1.body.data?.[0]?.version).toBe("v2");
    expect(page1.body.next_cursor).toBeTruthy();

    const page2 = await t.json<Json>(
      `/v1/environments?limit=1&name=coding-bench&cursor=${encodeURIComponent(String(page1.body.next_cursor))}`,
    );
    expect(page2.status).toBe(200);
    expect(page2.body.data).toHaveLength(1);
    expect(page2.body.data?.[0]?.version).toBe("v1");

    const search = await t.json<Json>("/v1/environments?q=CODING");
    expect(search.status).toBe(200);
    expect(search.body.data).toHaveLength(2);

    // Soft-delete v2 -> latest falls back to v1
    const del = await t.json<Json>(`/v1/environments/${c2.body.id}`, {
      method: "DELETE",
    });
    expect(del.status).toBe(200);
    expect(del.body).toEqual({ id: c2.body.id, deleted: true });

    const missing = await t.json<Json>(`/v1/environments/${c2.body.id}`);
    expect(missing.status).toBe(404);

    const afterLatest = await t.json<Json>(
      "/v1/environments/coding-bench@latest",
    );
    expect(afterLatest.status).toBe(200);
    expect(afterLatest.body.id).toBe(c1.body.id);
  });

  it("parses multi-task Harbor suites with Compose and generic sandbox bundles", async () => {
    const multiB64 = await makeBundleB64({
      "suite/task-a/task.toml": "[environment]\ncpus = 2\nmemory_mb = 1024\n",
      "suite/task-a/instruction.md": "Solve task A.",
      "suite/task-a/environment/Dockerfile": "FROM python:3.12-slim\n",
      "suite/task-b/task.toml": "[environment]\ncpus = 4\nmemory_mb = 4096\n",
      "suite/task-b/instruction.md": "Solve task B with postgres.",
      "suite/task-b/environment/docker-compose.yaml":
        "services:\n  app:\n    image: python:3.12-slim\n  db:\n    image: postgres:16\n",
    });

    const multi = await t.json<Json>("/v1/environments", {
      body: { name: "multi-suite", bundle_tar_gz_b64: multiB64 },
    });
    expect(multi.status).toBe(201);
    expect(multi.body.format).toBe("harbor");
    expect(multi.body.task_count).toBe(2);
    expect(multi.body.requires_compose).toBe(true);
    expect(multi.body.tasks_meta?.map((x) => x.name)).toEqual([
      "task-a",
      "task-b",
    ]);
    expect(multi.body.tasks_meta?.[1]?.requires_compose).toBe(true);

    const sandboxB64 = await makeBundleB64({
      Dockerfile: "FROM alpine:3.20\nWORKDIR /work\n",
      "README.md": "Generic sandbox workspace",
    });
    const sbx = await t.json<Json>("/v1/environments", {
      body: { name: "plain-sandbox", bundle_tar_gz_b64: sandboxB64 },
    });
    expect(sbx.status).toBe(201);
    expect(sbx.body.format).toBe("sandbox");
    expect(sbx.body.task_count).toBe(1);
    expect(sbx.body.requires_compose).toBe(false);
  });

  it("rejects path traversal, leading slash, escaping symlinks, and malformed bundles", async () => {
    const cases: Array<[string, Buffer]> = [
      [
        "dotdot traversal",
        makeRawTarGz([{ name: "../etc/passwd", content: utf8("root") }]),
      ],
      [
        "absolute path",
        makeRawTarGz([{ name: "/etc/passwd", content: utf8("root") }]),
      ],
      [
        "escaping symlink",
        makeRawTarGz([
          { name: "link", typeFlag: "2", linkName: "../../etc/shadow" },
        ]),
      ],
      [
        "absolute hardlink",
        makeRawTarGz([{ name: "hard", typeFlag: "1", linkName: "/etc/hosts" }]),
      ],
      ["not gzip", Buffer.from("definitely not a gzip stream")],
    ];

    for (const [label, buf] of cases) {
      const res = await t.json<Json>("/v1/environments", {
        body: {
          name: "bad-bundle",
          bundle_tar_gz_b64: buf.toString("base64"),
        },
      });
      expect(res.status, label).toBe(422);
      expect(res.body.code, label).toBe("invalid_environment_bundle");
    }
  });

  it("plans remote env evals cleanly, returns 501 sandbox_unavailable when GRAD_SANDBOX_URL is unset, and validates dataset vs environment", async () => {
    const createdEnv = await t.json<Json>("/v1/environments", {
      body: {
        name: "swe-mini",
        bundle_tar_gz_b64: await makeBundleB64(HARBOR_SINGLE_FILES),
      },
    });
    expect(createdEnv.status).toBe(201);

    // Neither dataset nor environment -> 422
    const neither = await t.json<Json>("/v1/evals/plan", {
      body: { models: ["qwen/qwen3-8b"] },
    });
    expect(neither.status).toBe(422);

    // Both dataset and environment -> 422
    const both = await t.json<Json>("/v1/evals/plan", {
      body: {
        models: ["qwen/qwen3-8b"],
        dataset: "qa",
        environment: "swe-mini@latest",
      },
    });
    expect(both.status).toBe(422);

    // Plan succeeds even when GRAD_SANDBOX_URL is unset (with warning)
    const plan = await t.json<Json>("/v1/evals/plan", {
      body: {
        models: ["qwen/qwen3-8b"],
        environment: "swe-mini@latest",
        samples: 2,
      },
    });
    expect(plan.status).toBe(200);
    expect(plan.body.task_source_kind).toBe("environment");
    expect(plan.body.environment_id).toBe(createdEnv.body.id);
    expect(plan.body.environment_ref).toBe("swe-mini@v1");
    expect(plan.body.estimated_tasks).toBe(1);
    expect(plan.body.estimated_model_calls).toBe(2);
    expect(
      (plan.body.warnings as string[]).some((w) =>
        w.includes("GRAD_SANDBOX_URL"),
      ),
    ).toBe(true);

    // Create returns 501 sandbox_unavailable when GRAD_SANDBOX_URL is unset
    const createRes = await t.json<Json>("/v1/evals", {
      body: {
        models: ["qwen/qwen3-8b"],
        environment: "swe-mini@latest",
      },
    });
    expect(createRes.status).toBe(501);
    expect(createRes.body.code).toBe("sandbox_unavailable");
    expect(createRes.body.detail).toContain("GRAD_SANDBOX_URL");
    expect(createRes.body.detail).toContain("grad-sandboxd");
  });

  it("supports presigned S3 upload flow (POST /v1/uploads purpose=environment_bundle -> PUT -> upload_id) and enforces inline/exclusivity limits", async () => {
    const rawBytes = await makeBundleBytes(HARBOR_SINGLE_FILES);
    const sha256 = createHash("sha256").update(rawBytes).digest("hex");

    const ticket = await t.json<{
      upload_id: string;
      method: string;
      url: string;
      headers: Record<string, string>;
    }>("/v1/uploads", {
      body: {
        purpose: "environment_bundle",
        filename: "coding-bench.tar.gz",
        size_bytes: rawBytes.byteLength,
        sha256,
      },
    });
    expect(ticket.status).toBe(201);
    expect(ticket.body.upload_id).toBe(sha256);

    const putRes = await fetch(ticket.body.url, {
      method: ticket.body.method,
      headers: ticket.body.headers,
      body: new Uint8Array(rawBytes),
    });
    expect(putRes.ok).toBe(true);

    const created = await t.json<Json>("/v1/environments", {
      body: {
        name: "presigned-bench",
        upload_id: ticket.body.upload_id,
      },
    });
    expect(created.status).toBe(201);
    expect(created.body.version).toBe("v1");
    expect(created.body.format).toBe("harbor");
    expect(created.body.bundle_sha256).toBe(sha256);
    expect(created.body.bundle_bytes).toBe(rawBytes.byteLength);
    expect(created.body.task_count).toBe(1);

    // Verify presigned download returns exact uploaded bytes
    const fetched = await t.json<Json>(
      "/v1/environments/presigned-bench@latest?include_bundle_url=true",
    );
    expect(fetched.status).toBe(200);
    const dl = await fetch(String(fetched.body.bundle_url));
    expect(dl.status).toBe(200);
    const dlBuf = Buffer.from(await dl.arrayBuffer());
    expect(createHash("sha256").update(dlBuf).digest("hex")).toBe(sha256);

    // Rejects both upload_id and bundle_tar_gz_b64
    const both = await t.json<Json>("/v1/environments", {
      body: {
        name: "presigned-bench",
        upload_id: ticket.body.upload_id,
        bundle_tar_gz_b64: rawBytes.toString("base64"),
      },
    });
    expect(both.status).toBe(422);

    // Rejects neither upload_id nor bundle_tar_gz_b64
    const neither = await t.json<Json>("/v1/environments", {
      body: { name: "presigned-bench" },
    });
    expect(neither.status).toBe(422);

    // Rejects inline bundle_tar_gz_b64 exceeding 2 MiB decoded
    const oversizedInline = Buffer.alloc(2 * 1024 * 1024 + 64, 0x41);
    const tooBig = await t.json<Json>("/v1/environments", {
      body: {
        name: "oversized-inline",
        bundle_tar_gz_b64: oversizedInline.toString("base64"),
      },
    });
    expect(tooBig.status).toBe(422);
    expect(tooBig.body.code).toBe("invalid_environment_bundle");

    // Rejects uncommitted upload_id with 409 upload_incomplete
    const missingUpload = await t.json<Json>("/v1/environments", {
      body: {
        name: "missing-upload",
        upload_id: "0".repeat(64),
      },
    });
    expect(missingUpload.status).toBe(409);
    expect(missingUpload.body.code).toBe("upload_incomplete");
  });
});
