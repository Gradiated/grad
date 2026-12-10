import { randomBytes } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { UploadTicket } from "../src/contracts.js";
import { createSecretsCipher } from "../src/secrets.js";
import { stagingKey } from "../src/services/uploads.js";
import { makeTestApp, WORKSPACE_A, type TestApp } from "./fixtures/app.js";
import { sql } from "./fixtures/postgres.js";
import { FakeWorker, sha256Hex } from "./fixtures/worker.js";

const manifestKey = "test-prefix/proj/manifests/2026-11-27T13-00-00.json";
const observationsKey =
  "test-prefix/proj/observations_v2/2026-11-27T13-00-00.jsonl";

const stage = async (t: TestApp, body: string, token?: string) => {
  const { status, body: ticket } = await t.json<UploadTicket>("/v1/uploads", {
    ...(token ? { token } : {}),
    body: {
      purpose: "dataset_import",
      filename: "export",
      size_bytes: Buffer.byteLength(body),
      sha256: sha256Hex(body),
    },
  });
  expect(status).toBe(201);
  const uploaded = await fetch(ticket.url, {
    method: ticket.method,
    headers: ticket.headers,
    body: new Uint8Array(Buffer.from(body)),
    signal: AbortSignal.timeout(6000),
  });
  expect(uploaded.ok).toBe(true);
  return ticket.upload_id;
};

describe("staged Langfuse source manifests", () => {
  let t: TestApp;
  let sourceId: string;

  beforeEach(async () => {
    t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
    });
    const integration = await t.json("/v1/integrations", {
      body: {
        name: "langfuse-manifest-fixture",
        provider: "langfuse",
        credentials: { public_key: "pk-lf-test", secret_key: "sk-lf-test" },
      },
    });
    expect(integration.status).toBe(201);
    const source = await t.json<{ id: string }>(
      "/v1/datasets/export-sources/sources",
      {
        body: {
          provider: { integration: "langfuse-manifest-fixture" },
        },
      },
    );
    expect(source.status).toBe(201);
    sourceId = source.body.id;
  });
  afterEach(async () => t.close());

  it("signs uploaded files for the worker and keeps presigns and credentials out of the import response", async () => {
    const bytes = '{"trace_id":"trace-1"}\n';
    const manifest = {
      key: manifestKey,
      upload_id: await stage(t, '{"version":1}'),
      files: [{ key: observationsKey, upload_id: await stage(t, bytes) }],
    };
    const invalid = await t.json(`/v1/sources/${sourceId}/sync`, {
      body: { full: true, manifest },
    });
    expect(invalid.body.code).toBe("invalid_sync_mode");
    const queued = await t.json(`/v1/sources/${sourceId}/sync`, {
      body: { manifest },
    });
    expect(queued.status).toBe(202);
    expect(JSON.stringify(queued.body)).not.toContain("download_url");
    expect(JSON.stringify(queued.body)).not.toContain("sk-lf-test");

    const claim = await new FakeWorker(t).claim({ kinds: ["import"] });
    expect(claim?.import?.source).toMatchObject({
      provider: "langfuse",
      secret: null,
    });
    const staged = claim!.import!.source.manifest as {
      key: string;
      download_url: string;
      files: Array<{ key: string; download_url: string; size_bytes: number }>;
    };
    expect(staged.key).toBe(manifestKey);
    expect(staged.files[0]).toMatchObject({
      key: observationsKey,
      size_bytes: Buffer.byteLength(bytes),
    });
    expect(
      await (
        await fetch(staged.download_url, { signal: AbortSignal.timeout(6000) })
      ).text(),
    ).toBe('{"version":1}');
    expect(
      await (
        await fetch(staged.files[0]!.download_url, {
          signal: AbortSignal.timeout(6000),
        })
      ).text(),
    ).toBe(bytes);
  });

  it("hashes a staged file once: a continuation trusts its unchanged ETag", async () => {
    const manifest = {
      key: manifestKey,
      upload_id: await stage(t, '{"version":1}'),
      files: [{ key: observationsKey, upload_id: await stage(t, "{}\n") }],
    };
    // A backend that keeps no checksum: the claim hashes the bytes itself.
    const storage = t.deps.storage;
    const { head, getStream } = storage;
    let streamed = 0;
    storage.head = async (key) => {
      const found = await head(key);
      return found && { ...found, sha256: null };
    };
    storage.getStream = (key) => {
      streamed += 1;
      return getStream(key);
    };
    try {
      expect(
        (await t.json(`/v1/sources/${sourceId}/sync`, { body: { manifest } }))
          .status,
      ).toBe(202);
      const worker = new FakeWorker(t);
      const job = await worker.claim({ kinds: ["import"] });
      expect(streamed).toBe(2);
      const done = await worker.complete(job!, {
        status: "completed",
        import_summary: {
          dataset_version: job!.import!.source.dataset_version,
          sync: {
            fetched_traces: 0,
            fetched_scores: 0,
            new_rows: 0,
            updated_rows: 0,
            deferred_rows: 0,
            filtered_rows: 0,
            sampled_out_rows: 0,
            capped_rows: 0,
            error_count: 0,
            from: null,
            to: null,
            reconciled_from: null,
            checkpoint: {},
            has_more: true,
          },
        },
      });
      expect(done.status).toBe(200);
      // The continuation copies the manifest and what was verified.
      const next = await worker.claim({ kinds: ["import"] });
      expect(next?.id).not.toBe(job!.id);
      expect(next?.import?.source.manifest).toMatchObject({
        key: manifestKey,
      });
      expect(next?.import?.source.manifest).not.toHaveProperty("verified");
      expect(streamed).toBe(2);
    } finally {
      storage.head = head;
      storage.getStream = getStream;
    }
  });

  it("keys a manifest by its integration's host like an API sync, or fails when the integration is gone", async () => {
    const queue = async () => {
      const manifest = {
        key: manifestKey,
        upload_id: await stage(t, '{"version":1}'),
        files: [{ key: observationsKey, upload_id: await stage(t, "{}\n") }],
      };
      const queued = await t.json<{ id: string }>(
        `/v1/sources/${sourceId}/sync`,
        { body: { manifest } },
      );
      expect(queued.status).toBe(202);
      return queued.body.id;
    };
    // Resolved by id: the host never falls back to the default cloud host
    // (which would key every record differently).
    await sql("UPDATE grad_sources SET integration_name = NULL WHERE id = $1", [
      sourceId,
    ]);
    await queue();
    const worker = new FakeWorker(t);
    const claim = await worker.claim({ kinds: ["import"] });
    expect(claim?.import?.source).toMatchObject({
      host: "https://cloud.langfuse.com",
      secret: null,
    });
    await worker.complete(claim!, { status: "failed", error: "stop" });

    // Gone before the request: refused, never queued.
    t.clock.advanceSeconds(61);
    const queuedLater = await queue();
    await sql(
      "DELETE FROM grad_integrations WHERE name = 'langfuse-manifest-fixture'",
    );
    const refused = await t.json(`/v1/sources/${sourceId}/sync`, {
      body: {
        manifest: {
          key: manifestKey,
          upload_id: await stage(t, '{"version":2}'),
          files: [],
        },
      },
    });
    expect([refused.status, refused.body.code]).toEqual([
      409,
      "integration_deleted",
    ]);
    // Gone after it was queued: the sync fails at claim.
    const id = queuedLater;
    expect(await worker.claim({ kinds: ["import"] })).toBeNull();
    const job = await t.json<{ status: string; error: string }>(
      `/v1/imports/${id}`,
    );
    expect(job.body.status).toBe("failed");
    expect(job.body.error).toContain("was deleted");
  });

  it("refuses to resolve a manifest file staged in another workspace", async () => {
    const other = await t.mintKey("ws_b", ["datasets:write"]);
    const manifest = {
      key: manifestKey,
      upload_id: await stage(t, '{"version":1}'),
      files: [
        {
          key: observationsKey,
          upload_id: await stage(t, '{"private":"other-workspace"}\n', other),
        },
      ],
    };
    const refused = await t.json(`/v1/sources/${sourceId}/sync`, {
      body: { manifest },
    });
    // Refused before it is queued, so it never counts against the source.
    expect([refused.status, refused.body.code]).toEqual([
      409,
      "upload_incomplete",
    ]);
    const oversized = await t.json(`/v1/sources/${sourceId}/sync`, {
      body: {
        manifest: {
          ...manifest,
          upload_id: await stage(
            t,
            JSON.stringify({ pad: "x".repeat(70_000) }),
          ),
          files: [],
        },
      },
    });
    expect([oversized.status, oversized.body.code]).toEqual([
      422,
      "invalid_source_manifest",
    ]);
    expect(await new FakeWorker(t).claim({ kinds: ["import"] })).toBeNull();
  });

  it("doesn't count a manifest the worker can't read against the source", async () => {
    const queue = async () => {
      const manifest = {
        key: manifestKey,
        upload_id: await stage(t, "not json"),
        files: [],
      };
      const queued = await t.json(`/v1/sources/${sourceId}/sync`, {
        body: { manifest },
      });
      expect(queued.status).toBe(202);
    };
    const worker = new FakeWorker(t);
    await queue();
    const job = await worker.claim({ kinds: ["import"] });
    const failed = await worker.complete(job!, {
      status: "failed",
      error: "The staged Langfuse manifest is not valid JSON",
      error_code: "invalid_source_manifest",
    });
    expect(failed.status).toBe(200);
    expect((await t.json(`/v1/sources/${sourceId}`)).body).toMatchObject({
      status: "active",
      consecutive_failures: 0,
      last_error: "The staged Langfuse manifest is not valid JSON",
    });

    // Any other failure of the sync counts.
    t.clock.advanceSeconds(61);
    await queue();
    const next = await worker.claim({ kinds: ["import"] });
    await worker.complete(next!, { status: "failed", error: "boom" });
    expect((await t.json(`/v1/sources/${sourceId}`)).body).toMatchObject({
      consecutive_failures: 1,
    });
  });

  it("fails a sync whose staged file vanished before its claim without counting it against the source", async () => {
    const body = '{"trace_id":"trace-1"}\n';
    const manifest = {
      key: manifestKey,
      upload_id: await stage(t, '{"version":1}'),
      files: [{ key: observationsKey, upload_id: await stage(t, body) }],
    };
    const queued = await t.json<{ id: string }>(
      `/v1/sources/${sourceId}/sync`,
      { body: { manifest } },
    );
    expect(queued.status).toBe(202);
    await t.deps.storage.delete(stagingKey(WORKSPACE_A, sha256Hex(body)));

    expect(await new FakeWorker(t).claim({ kinds: ["import"] })).toBeNull();
    const job = await t.json<{ status: string; error: string }>(
      `/v1/imports/${queued.body.id}`,
    );
    expect(job.body.status).toBe("failed");
    expect(job.body.error).toContain("has not been received");
    const source = await t.json(`/v1/sources/${sourceId}`);
    expect(source.body).toMatchObject({
      status: "active",
      consecutive_failures: 0,
    });
    expect(source.body.last_error).toContain("has not been received");
  });
});
