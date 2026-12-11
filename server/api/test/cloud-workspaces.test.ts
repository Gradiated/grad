import { createHash, randomBytes, randomUUID } from "node:crypto";

import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";

import { accessVerifier, legacyVerifier } from "./fixtures/cloud-verifier.js";
import { createInternalApp } from "../src/routes/internal.js";
import { SUSPENDED_STOPPED } from "../src/services/runs.js";
import { createSecretsCipher } from "../src/secrets.js";
import { makeTestApp, WORKSPACE_A, type TestApp } from "./fixtures/app.js";
import { ManualClock } from "./fixtures/clock.js";
import {
  FAKE_ORG_ID,
  startFakeCloudApi,
  type FakeCloudApi,
} from "./fixtures/fake-cloud-api.js";
import { createSftRun, FakeWorker } from "./fixtures/worker.js";
import { createEval, qaRecords, seedDataset } from "./fixtures/evals.js";
import { PlanEvalRequestSchema } from "../src/contracts.js";
import { ledgerOf, sql } from "./fixtures/postgres.js";

const LANGFUSE = { kind: "langfuse", integration: "langfuse-prod" };

describe("Cloud workspace lifecycle on the internal listener", () => {
  let cloud: FakeCloudApi;
  let clock: ManualClock;
  let t: TestApp;
  let internal: ReturnType<typeof createInternalApp>;

  beforeAll(async () => {
    clock = new ManualClock(new Date());
    cloud = await startFakeCloudApi({ clock });
  });
  afterAll(() => cloud.close());
  afterEach(() => t.close());

  const setup = async () => {
    t = await makeTestApp({
      clock,
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
      settings: {
        maxAttempts: 3,
        workspacePurgeDelaySeconds: 0,
      },
    });
    internal = createInternalApp({
      tokens: t.deps.store.workerTokens,
      clock,
      orchestratorKeys: [],
      cloud: {
        jwt: accessVerifier({
          jwksUrl: cloud.jwksUrl,
          issuer: cloud.issuer,
          clock,
        }),
        legacyJwt: legacyVerifier({
          jwksUrl: cloud.jwksUrl,
          issuer: cloud.issuer,
          clock,
        }),
        deps: t.deps,
        services: t.services,
      },
    });
  };

  it("accepts only service JWTs for the path's workspace with artifacts:read or artifacts:pin; workspace state push routes are removed", async () => {
    await setup();
    const resolve = (token?: string, ws = WORKSPACE_A) =>
      internal.request(`/internal/v1/workspaces/${ws}/artifacts/missing%401`, {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
      });
    expect((await resolve()).status).toBe(401);
    // A user's access token, today's console token, a refresh token: 401.
    const user = { sub: randomUUID(), ws: WORKSPACE_A, org: FAKE_ORG_ID };
    expect((await resolve(cloud.accessToken(user))).status).toBe(401);
    expect(
      (await resolve(cloud.signJwt({ ...user, sub: `user:${user.sub}` })))
        .status,
    ).toBe(401);
    expect(
      (await resolve("gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK")).status,
    ).toBe(401);
    // A client-credentials access token: the path names the workspace.
    expect(
      (await resolve(cloud.serviceAccessToken(["artifacts:read"]))).status,
    ).toBe(404);
    expect(
      (await resolve(cloud.serviceAccessToken(["artifacts:pin"]))).status,
    ).toBe(404);
    expect(
      (await resolve(cloud.serviceAccessToken(["workspaces:admin"]))).status,
    ).toBe(403);
    // One that names another workspace, a delegation, another audience, a bare one.
    expect(
      (
        await resolve(
          cloud.serviceAccessToken(["artifacts:read"], { ws: randomUUID() }),
        )
      ).status,
    ).toBe(401);
    expect(
      (
        await resolve(
          cloud.serviceAccessToken(["artifacts:read"], {
            act: { sub: "service:grad" },
          }),
        )
      ).status,
    ).toBe(401);
    expect(
      (
        await resolve(
          cloud.serviceAccessToken(["artifacts:read"], {
            aud: `${cloud.issuer}/inference`,
          }),
        )
      ).status,
    ).toBe(401);
    expect(
      (
        await resolve(
          cloud.serviceAccessToken(["artifacts:read"]).slice("grada_".length),
        )
      ).status,
    ).toBe(401);
    expect(
      (await resolve(cloud.serviceJwt("ws_other", ["artifacts:read"]))).status,
    ).toBe(403);
    expect(
      (await resolve(cloud.serviceJwt(WORKSPACE_A, ["workspaces:admin"])))
        .status,
    ).toBe(403);
    expect(
      (await resolve(cloud.serviceJwt(WORKSPACE_A, ["artifacts:read"]), "bad!"))
        .status,
    ).toBe(422);
    // Authorized calls reach the handler (404 because missing@1 does not exist).
    expect(
      (await resolve(cloud.serviceJwt(WORKSPACE_A, ["artifacts:read"]))).status,
    ).toBe(404);
    expect(
      (await resolve(cloud.serviceJwt(WORKSPACE_A, ["artifacts:pin"]))).status,
    ).toBe(404);

    // Workspace state push endpoints were removed.
    const adminJwt = cloud.serviceJwt(WORKSPACE_A, ["workspaces:admin"]);
    expect(
      (
        await internal.request(`/internal/v1/workspaces/${WORKSPACE_A}/state`, {
          headers: { Authorization: `Bearer ${adminJwt}` },
        })
      ).status,
    ).toBe(404);
    expect(
      (
        await internal.request(`/internal/v1/workspaces/${WORKSPACE_A}/state`, {
          method: "PUT",
          headers: {
            Authorization: `Bearer ${adminJwt}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ state: "suspended" }),
        })
      ).status,
    ).toBe(404);

    // No lease auth configured: the lease-token routes are not mounted.
    const mint = await internal.request("/internal/v1/worker-tokens", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${adminJwt}`,
      },
    });
    expect(mint.status).toBe(404);
    expect(await mint.json()).toMatchObject({ code: "route_not_found" });
  });

  it("suspend stops runs resumable and refuses new jobs; reinstating resumes sources", async () => {
    await setup();
    await t.json("/v1/integrations", {
      body: {
        provider: "langfuse",
        name: "langfuse-prod",
        credentials: { public_key: "pk", secret_key: "sk" },
      },
    });
    const source = await t.json<{ id: string }>(
      "/v1/datasets/support-prod/sources",
      { body: { provider: LANGFUSE } },
    );
    expect(source.status).toBe(201);
    const running = await createSftRun(t, { name: "running" });
    const worker = new FakeWorker(t);
    const job = (await worker.claim())!;
    expect(job.id).toBe(running.id);
    const queued = await createSftRun(t, { name: "queued" });

    expect(await t.services.workspaces.get(WORKSPACE_A)).toMatchObject({
      workspace_id: WORKSPACE_A,
      state: "active",
    });
    const suspended = await t.services.workspaces.set(WORKSPACE_A, "suspended");
    expect(suspended).toMatchObject({ state: "suspended" });
    // Idempotent.
    expect(
      await t.services.workspaces.set(WORKSPACE_A, "suspended"),
    ).toMatchObject({ state: "suspended" });

    expect((await t.json(`/v1/runs/${queued.id}`)).body).toMatchObject({
      status: "stopped_balance",
      error: SUSPENDED_STOPPED,
    });
    expect((await worker.heartbeat(job)).body).toMatchObject({
      should_stop: true,
      stop_reason: "insufficient_balance",
    });
    const done = await worker.complete(
      job,
      {
        status: "stopped_budget",
        stop_reason: "insufficient_balance",
        tokens_processed: 100,
      },
      "partial",
    );
    expect(done.body.run).toMatchObject({
      status: "stopped_balance",
      error: SUSPENDED_STOPPED,
    });
    const refused = await createSftRun(t, { name: "new" }).catch(
      (e: unknown) => e,
    );
    expect(String(refused)).toMatch(/workspace_suspended|403/);
    const resume = await t.json(`/v1/runs/${queued.id}/resume`, { body: {} });
    expect(resume.status).toBe(403);
    expect(resume.body).toMatchObject({ code: "workspace_suspended" });
    expect((await t.json(`/v1/sources/${source.body.id}`)).body).toMatchObject({
      status: "paused",
      paused_reason: "workspace_suspended",
    });

    expect(
      await t.services.workspaces.set(WORKSPACE_A, "active"),
    ).toMatchObject({ state: "active" });
    expect((await t.json(`/v1/sources/${source.body.id}`)).body).toMatchObject({
      status: "active",
    });
    expect(
      (await t.json(`/v1/runs/${queued.id}/resume`, { body: {} })).status,
    ).toBe(200);
  });

  it("delete cancels work, then purges rows and objects in passes; the usage ledger stays", async () => {
    await setup();
    await t.json("/v1/integrations", {
      body: {
        provider: "langfuse",
        name: "langfuse-prod",
        credentials: { public_key: "pk", secret_key: "sk" },
      },
    });
    const run = await createSftRun(t);
    const worker = new FakeWorker(t);
    const job = (await worker.claim())!;
    await worker.complete(
      job,
      { status: "completed", tokens_processed: 500 },
      "bundle",
    );
    const finished = await t.json<{ artifact_id: string }>(
      `/v1/runs/${run.id}`,
    );
    expect(finished.body.artifact_id).toBeTruthy();
    const queued = await createSftRun(t, { name: "second" });
    await t.deps.storage.put(
      `ws/${WORKSPACE_A}/stray/object`,
      Buffer.from("x"),
    );

    expect(
      await t.services.workspaces.set(WORKSPACE_A, "deleted"),
    ).toMatchObject({ state: "deleted" });
    expect((await t.json(`/v1/runs/${queued.id}`)).body).toMatchObject({
      status: "cancelled",
    });
    expect(
      await t.services.workspaces.set(WORKSPACE_A, "active"),
    ).toMatchObject({ state: "deleted" });

    const ticks = [];
    for (let i = 0; i < 5; i += 1) {
      ticks.push((await t.services.maintenance.tick()).purgedWorkspaces);
    }
    expect(ticks[0]).toBe(1);
    const state = await t.deps.store.workspaces.get(WORKSPACE_A);
    expect(state?.purged_at).not.toBeNull();
    expect((await t.json("/v1/runs")).body).toMatchObject({ data: [] });
    expect((await t.json("/v1/datasets")).body).toMatchObject({ data: [] });
    expect((await t.json("/v1/integrations")).body).toMatchObject({
      data: [],
    });
    expect(
      await sql("SELECT id FROM grad_secrets WHERE workspace_id = $1", [
        WORKSPACE_A,
      ]),
    ).toEqual([]);
    for (const prefix of ["ws", "artifacts"]) {
      const keys = await t.deps.storage.listOlder(
        `${prefix}/${WORKSPACE_A}`,
        new Date(Date.now() + 86_400_000),
        10,
      );
      expect(
        keys.filter((k) => k.startsWith(`${prefix}/${WORKSPACE_A}/`)),
      ).toEqual([]);
    }
    expect((await ledgerOf(run.id)).length).toBe(1);
  });

  it("resolves artifacts for serving with artifacts:read or legacy artifacts:pin, and workspace delete purges artifacts cleanly", async () => {
    await setup();
    const sha = createHash("sha256").update("bundle").digest("hex");
    const key = `artifacts/${WORKSPACE_A}/${sha}`;
    await t.deps.storage.put(key, Buffer.from("bundle"));
    const release = (name: string, format: "peft_lora" | "reference") =>
      t.deps.store.artifacts.createRelease({
        workspaceId: WORKSPACE_A,
        name,
        runId: null,
        sourceId: null,
        baseModel: "test/tiny-qwen3",
        recipeKind: "sft",
        format,
        storageKey: key,
        sha256: sha,
        sizeBytes: 6,
        manifest: { format: "peft_lora", lora: { rank: 32 } },
        evalReport: null,
      });
    const artifact = await release("support-sft", "peft_lora");
    const reference = await release("support-ref", "reference");
    const readToken = cloud.serviceJwt(WORKSPACE_A, ["artifacts:read"]);
    const legacyPinToken = cloud.serviceJwt(WORKSPACE_A, ["artifacts:pin"]);
    const call = (
      method: string,
      path: string,
      body?: unknown,
      bearer = readToken,
    ) =>
      internal.request(
        `/internal/v1/workspaces/${WORKSPACE_A}/artifacts/${encodeURIComponent(path)}`,
        {
          method,
          headers: {
            Authorization: `Bearer ${bearer}`,
            "Content-Type": "application/json",
          },
          ...(body === undefined ? {} : { body: JSON.stringify(body) }),
        },
      );

    // Both artifacts:read and legacy artifacts:pin resolve cleanly.
    const resolved = await call("GET", artifact.id, undefined, readToken);
    expect(resolved.status).toBe(200);
    const body = (await resolved.json()) as {
      artifact: { id: string; sha256: string; manifest: unknown };
      object: Record<string, unknown>;
      download_url: string;
    };
    expect(body.artifact).toMatchObject({ id: artifact.id, sha256: sha });
    expect(body.artifact).not.toHaveProperty("pins");
    // The stored object's full-object checksum is the recorded sha256.
    expect(body.object).toEqual({
      key,
      sha256: sha,
      checksum_sha256: Buffer.from(sha, "hex").toString("base64"),
      checksum_type: "FULL_OBJECT",
      size_bytes: 6,
    });
    expect(body.artifact).not.toHaveProperty("storage_key");
    expect(await (await fetch(body.download_url)).text()).toBe("bundle");

    const resolvedLegacy = await call(
      "GET",
      artifact.id,
      undefined,
      legacyPinToken,
    );
    expect(resolvedLegacy.status).toBe(200);

    expect((await call("GET", "missing@1")).status).toBe(404);
    // A bundle whose stored checksum isn't the recorded sha256 is never handed out.
    const tampered = await t.deps.store.artifacts.createRelease({
      workspaceId: WORKSPACE_A,
      name: "support-tampered",
      runId: null,
      sourceId: null,
      baseModel: "test/tiny-qwen3",
      recipeKind: "sft",
      format: "peft_lora",
      storageKey: key,
      sha256: "ab".repeat(32),
      sizeBytes: 6,
      manifest: {},
      evalReport: null,
    });
    const refused = await call("GET", tampered.id);
    expect(refused.status).toBe(409);
    expect(((await refused.json()) as { code: string }).code).toBe(
      "artifact_checksum_mismatch",
    );
    expect((await call("GET", reference.id)).status).toBe(409);
    expect(
      (
        await call(
          "GET",
          artifact.id,
          undefined,
          cloud.serviceJwt(WORKSPACE_A, ["workspaces:admin"]),
        )
      ).status,
    ).toBe(403);

    // Internal pin endpoints and public artifact delete are gone.
    const pinPath = `/internal/v1/workspaces/${WORKSPACE_A}/artifacts/${encodeURIComponent(artifact.id)}/pins/inference%3Aversion%3A7b1c`;
    expect(
      (
        await internal.request(pinPath, {
          method: "PUT",
          headers: { Authorization: `Bearer ${legacyPinToken}` },
        })
      ).status,
    ).toBe(404);
    expect(
      (
        await internal.request(pinPath, {
          method: "DELETE",
          headers: { Authorization: `Bearer ${legacyPinToken}` },
        })
      ).status,
    ).toBe(404);
    expect(
      (await t.json(`/v1/artifacts/${artifact.id}`, { method: "DELETE" }))
        .status,
    ).toBe(404);

    // Legacy pin rows in grad_artifact_pins and uploaded media blobs do not block or leak on workspace purge.
    const pngBytes = Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
      "base64",
    );
    const uploadedMedia = await t.json<{ id: string; sha256: string }>(
      "/v1/media",
      {
        method: "POST",
        body: {
          kind: "image",
          mime: "image/png",
          data: pngBytes.toString("base64"),
        },
      },
    );
    expect(uploadedMedia.status).toBe(201);
    const mediaKey = `media/${encodeURIComponent(WORKSPACE_A)}/${uploadedMedia.body.sha256}`;
    expect(await t.deps.storage.head(mediaKey)).not.toBeNull();

    await sql(
      `INSERT INTO grad_artifact_pins (workspace_id, artifact_id, holder, reason, created_at)
       VALUES ($1, $2, 'inference:version:legacy', 'pre-upgrade pin', now())`,
      [WORKSPACE_A, artifact.id],
    );
    expect(
      await t.services.workspaces.set(WORKSPACE_A, "deleted"),
    ).toMatchObject({ state: "deleted" });
    await t.services.maintenance.tick();
    await t.services.maintenance.tick();
    expect(
      (await t.deps.store.workspaces.get(WORKSPACE_A))?.purged_at,
    ).not.toBeNull();
    expect(await t.deps.storage.head(key)).toBeNull();
    expect(await t.deps.storage.head(mediaKey)).toBeNull();
  });
});

describe("workspace purge passes", () => {
  it("a dataset only evals use is purged once its evals are, never failing a pass", async () => {
    const t = await makeTestApp({ inferenceConfigured: true });
    try {
      await seedDataset(t, "qa", qaRecords(3));
      for (let i = 0; i < 3; i += 1) {
        await createEval(
          t.services.evals,
          WORKSPACE_A,
          PlanEvalRequestSchema.parse({
            name: `e${i}`,
            models: ["qwen/qwen3.5-9b"],
            dataset: "qa",
          }),
        );
      }
      // One row per table per pass: the evals outlive the first passes, so
      // their dataset must wait for them (grad_evals.dataset_id has no cascade).
      for (let pass = 0; pass < 10; pass += 1) {
        const { remainingRows } = await t.deps.store.workspaces.purgeRows(
          WORKSPACE_A,
          1,
        );
        if (remainingRows === 0) break;
      }
      expect((await t.json("/v1/evals")).body).toMatchObject({ data: [] });
      expect((await t.json("/v1/datasets")).body).toMatchObject({ data: [] });
    } finally {
      await t.close();
    }
  });
});
