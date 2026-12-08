import { randomBytes } from "node:crypto";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { UploadTicket } from "../src/contracts.js";
import { createSecretsCipher } from "../src/secrets.js";
import { makeTestApp, type TestApp } from "./fixtures/app.js";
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
    const queued = await t.json(`/v1/sources/${sourceId}/sync`, {
      body: { manifest },
    });
    expect(queued.status).toBe(202);
    expect(await new FakeWorker(t).claim({ kinds: ["import"] })).toBeNull();
    const job = await t.json(`/v1/imports/${String(queued.body.id)}`);
    expect(job.body.status).toBe("failed");
    expect(job.body.error).toContain("has not been received");
  });
});
