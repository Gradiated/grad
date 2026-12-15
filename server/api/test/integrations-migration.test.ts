import { randomBytes } from "node:crypto";
import { copyFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { systemClock } from "../src/clock.js";
import { createLocalIntegrations } from "../src/integrations/adapter.js";
import { createSecretsCipher, type SecretsCipher } from "../src/secrets.js";
import { createSecretService } from "../src/services/secrets.js";
import type { AppDependencies } from "../src/deps.js";
import {
  defaultMigrationsDir,
  loadMigrations,
  migrate,
} from "../src/store/migrate.js";
import { createPostgresStore } from "../src/store/postgres/index.js";
import type { Store } from "../src/store/types.js";
import {
  dropSchema,
  freshSchemaName,
  postgresUrl,
} from "./fixtures/postgres.js";

/**
 * 0026: workspace secrets that sources, HF imports and run loggers reference
 * become integrations, and the references point at them.
 */
describe("migrations 0026 and 0027: workspace secrets become integrations", () => {
  const schema = freshSchemaName();
  const url = postgresUrl();
  const cipher = createSecretsCipher({
    key: randomBytes(32).toString("base64"),
  }) as SecretsCipher;
  const notices: string[] = [];
  let client: pg.Client;
  let store: Store;
  let dir: string;

  const q = async <R extends pg.QueryResultRow = Record<string, unknown>>(
    sql: string,
    params: unknown[] = [],
  ) => (await client.query<R>(sql, params)).rows;

  const now = "2026-12-01T00:00:00Z";

  // What a secret set without --allowed-host got: the providers' public hosts.
  const publicHosts = [
    "cloud.langfuse.com",
    "us.cloud.langfuse.com",
    "api.smith.langchain.com",
    "api.braintrust.dev",
    "us.posthog.com",
    "huggingface.co",
    "api.wandb.ai",
  ];

  const secret = async (
    ws: string,
    name: string,
    value: string,
    allowedHosts: string[] = publicHosts,
  ) => {
    const sealed = await cipher.seal(ws, name, value);
    await q(
      `INSERT INTO grad_secrets (id, workspace_id, name, key_id, nonce, ciphertext, allowed_hosts, created_at, updated_at, wrapped_key)
       VALUES ($1, $2, $3, $4, $5, $6, $8, $7, $7, NULL)`,
      [
        `sec_${name}_${ws}`,
        ws,
        name,
        sealed.keyId,
        sealed.nonce,
        sealed.ciphertext,
        now,
        allowedHosts,
      ],
    );
  };

  const source = async (
    id: string,
    ws: string,
    provider: string,
    host: string | null,
    secretName: string | null,
  ) =>
    q(
      `INSERT INTO grad_sources (id, workspace_id, dataset_id, provider, host, secret_name, created_at, updated_at)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $7)`,
      [id, ws, `ds_${ws}`, provider, host, secretName, now],
    );

  const job = async (
    id: string,
    ws: string,
    status: string,
    payload: Record<string, unknown>,
    kind = "import",
  ) =>
    q(
      `INSERT INTO grad_jobs (id, workspace_id, kind, status, max_attempts, payload, created_at, updated_at)
       VALUES ($1, $2, $3, $4, 3, $5::jsonb, $6, $6)`,
      [id, ws, kind, status, JSON.stringify(payload), now],
    );

  const run = async (
    id: string,
    ws: string,
    status: string,
    loggers: unknown[],
  ) => {
    await job(id, ws, status, {}, "train");
    await q(
      `INSERT INTO grad_runs (id, name, dataset_id, dataset_name, dataset_version, recipe_kind, resolved_config, price_per_million_tokens)
       VALUES ($1, $1, $2, 'data', 1, 'sft', $3::jsonb, 1)`,
      [id, `ds_${ws}`, JSON.stringify({ model: "m", loggers })],
    );
  };

  beforeAll(async () => {
    // A database at 0025 holding secrets and their references...
    const all = await loadMigrations();
    dir = await mkdtemp(path.join(tmpdir(), "grad-0026-"));
    for (const m of all.filter((m) => m.version < "0026")) {
      await copyFile(
        path.join(defaultMigrationsDir(), m.name),
        path.join(dir, m.name),
      );
    }
    const pool = new pg.Pool({ connectionString: url, max: 1 });
    try {
      await migrate(pool, { schema, dir });
    } finally {
      await pool.end();
    }

    client = new pg.Client({ connectionString: url });
    await client.connect();
    await q(`SET search_path TO "${schema}"`);
    for (const ws of ["ws_a", "ws_b"]) {
      await q(
        `INSERT INTO grad_datasets (id, workspace_id, name, created_at, updated_at) VALUES ($1, $2, 'data', $3, $3)`,
        [`ds_${ws}`, ws, now],
      );
    }

    // Also allowed on a self-hosted Langfuse, but not on zz.example.com.
    await secret("ws_a", "langfuse-prod", "pk-lf-1:sk-lf-1", [
      ...publicHosts,
      "lf.example.com",
    ]);
    await secret("ws_a", "hf", "hf_token_1");
    await secret("ws_a", "wandb-key", "wandb-1");
    await secret("ws_a", "shared", "shared-1");
    await secret("ws_a", "orphan", "nobody-uses-me");
    await secret("ws_b", "langfuse-prod", "pk-lf-b:sk-lf-b");
    // An integration named like a secret it doesn't come from.
    await secret("ws_a", "langsmith", "ls-1");

    await source("src_1", "ws_a", "langfuse", null, "langfuse-prod");
    await source(
      "src_2",
      "ws_a",
      "langfuse",
      "https://cloud.langfuse.com/",
      "langfuse-prod",
    );
    await source(
      "src_3",
      "ws_a",
      "langfuse",
      "https://lf.example.com",
      "langfuse-prod",
    );
    await source(
      "src_4",
      "ws_a",
      "phoenix",
      "https://phoenix.example.com",
      null,
    );
    await source("src_5", "ws_a", "gradiated", null, null);
    await source("src_6", "ws_b", "langfuse", null, "langfuse-prod");
    await source("src_7", "ws_a", "langsmith", null, "shared");
    await source("src_8", "ws_a", "langsmith", null, "missing-secret");
    // A host the secret was never allowed to reach: it failed before, and the
    // migration must not hand the secret to it now.
    await source(
      "src_9",
      "ws_a",
      "langfuse",
      "https://zz.example.com",
      "langfuse-prod",
    );

    await job("imp_1", "ws_a", "completed", {
      source: { kind: "hf", repo: "org/data", secret: "hf" },
    });
    await job("imp_2", "ws_a", "queued", {
      source: { kind: "hf", repo: "org/public" },
    });
    await job("imp_3", "ws_a", "queued", {
      artifact: {
        name: "a",
        source: { kind: "hf", repo: "org/model", revision: null, secret: "hf" },
      },
    });
    await job("imp_4", "ws_a", "completed", {
      artifact: {
        name: "b",
        source: { kind: "hf", repo: "org/open", revision: null, secret: null },
      },
    });
    // The same secret as an HF token too: a second integration shares it.
    await job("imp_5", "ws_a", "queued", {
      source: { kind: "hf", repo: "org/data", secret: "shared" },
    });

    await run("run_1", "ws_a", "running", [
      { kind: "wandb", project: "p", secret: "wandb-key" },
      {
        kind: "mlflow",
        tracking_uri: "https://mlflow.example.com/",
        experiment: "e",
      },
    ]);
    await run("run_2", "ws_a", "completed", [
      { kind: "mlflow", tracking_uri: "https://old.example.com" },
    ]);

    await q(
      `INSERT INTO grad_api_keys (id, workspace_id, name, prefix, key_hash, scopes, created_at)
       VALUES ('key_1', 'ws_a', 'k', 'grad_x', 'h1', '["secrets:read","runs:read"]', $1),
              ('key_2', 'ws_a', 'k2', 'grad_y', 'h2', '["secrets:write","secrets:read"]', $1)`,
      [now],
    );

    // ...then 0026.
    const after = new pg.Pool({ connectionString: url, max: 1 });
    after.on("connect", (c) =>
      c.on("notice", (n) => notices.push(n.message ?? "")),
    );
    try {
      expect(await migrate(after, { schema })).toEqual([
        "0026",
        "0027",
        "0028",
        "0029",
        "0030",
        "0031",
      ]);
    } finally {
      await after.end();
    }

    store = createPostgresStore({
      connectionString: url,
      clock: systemClock,
      schema,
    });
  });

  afterAll(async () => {
    await client?.end();
    await store?.close?.();
    await dropSchema(url, schema);
    await rm(dir, { recursive: true, force: true });
  });

  const integrations = async (ws: string) =>
    q<{
      id: string;
      name: string;
      provider: string;
      host: string;
      secret_name: string | null;
      status: string;
      last_error: string | null;
    }>(
      'SELECT * FROM grad_integrations WHERE workspace_id = $1 ORDER BY name COLLATE "C"',
      [ws],
    );

  it("makes one integration per secret, provider and host, named after the secret", async () => {
    const a = await integrations("ws_a");
    expect(
      a.map((i) => [i.name, i.provider, i.host, i.secret_name, i.status]),
    ).toEqual([
      ["hf", "huggingface", "https://huggingface.co", "hf", "pending"],
      [
        "langfuse-prod",
        "langfuse",
        "https://cloud.langfuse.com",
        "langfuse-prod",
        "pending",
      ],
      [
        "langfuse-prod-2",
        "langfuse",
        "https://lf.example.com",
        "langfuse-prod",
        "pending",
      ],
      [
        "langfuse-prod-3",
        "langfuse",
        "https://zz.example.com",
        null,
        "failing",
      ],
      [
        "missing-secret",
        "langsmith",
        "https://api.smith.langchain.com",
        null,
        "failing",
      ],
      ["mlflow", "mlflow", "https://mlflow.example.com", null, "pending"],
      ["phoenix", "phoenix", "https://phoenix.example.com", null, "pending"],
      ["shared", "huggingface", "https://huggingface.co", "shared", "pending"],
      [
        "shared-langsmith",
        "langsmith",
        "https://api.smith.langchain.com",
        "shared",
        "pending",
      ],
      ["wandb-key", "wandb", "https://api.wandb.ai", "wandb-key", "pending"],
    ]);
    expect(a.every((i) => /^int_[0-9a-f]{24}$/.test(i.id))).toBe(true);
    expect(a.find((i) => i.name === "missing-secret")?.last_error).toMatch(
      /grad integrations update missing-secret/,
    );
    expect(a.find((i) => i.name === "langfuse-prod-3")?.last_error).toMatch(
      /not allowed to be sent to https:\/\/zz\.example\.com.*grad integrations update langfuse-prod-3/,
    );
    // A finished run's secretless MLflow logger needs none.
    expect(a.some((i) => i.host === "https://old.example.com")).toBe(false);

    const b = await integrations("ws_b");
    expect(b.map((i) => [i.name, i.provider])).toEqual([
      ["langfuse-prod", "langfuse"],
    ]);
  });

  it("points sources at their integration", async () => {
    const byName = new Map(
      (await integrations("ws_a")).map((i) => [i.name, i.id]),
    );
    const rows = await q<{
      id: string;
      integration_id: string | null;
      integration_name: string | null;
    }>(
      "SELECT id, integration_id, integration_name FROM grad_sources ORDER BY id",
    );
    const bId = (await integrations("ws_b"))[0]?.id;
    expect(
      rows.map((r) => [r.id, r.integration_id, r.integration_name]),
    ).toEqual([
      ["src_1", byName.get("langfuse-prod"), "langfuse-prod"],
      ["src_2", byName.get("langfuse-prod"), "langfuse-prod"],
      ["src_3", byName.get("langfuse-prod-2"), "langfuse-prod-2"],
      ["src_4", byName.get("phoenix"), "phoenix"],
      ["src_5", null, null],
      ["src_6", bId, "langfuse-prod"],
      ["src_7", byName.get("shared-langsmith"), "shared-langsmith"],
      ["src_8", byName.get("missing-secret"), "missing-secret"],
      ["src_9", byName.get("langfuse-prod-3"), "langfuse-prod-3"],
    ]);
  });

  it("rewrites HF imports and run loggers from secret to integration", async () => {
    const byName = new Map(
      (await integrations("ws_a")).map((i) => [i.name, i.id]),
    );
    const payload = async (id: string) =>
      (
        await q<{ payload: Record<string, any> }>(
          "SELECT payload FROM grad_jobs WHERE id = $1",
          [id],
        )
      )[0]?.payload;

    expect((await payload("imp_1"))?.source).toEqual({
      kind: "hf",
      repo: "org/data",
      integration: "hf",
      integration_id: byName.get("hf"),
    });
    expect((await payload("imp_2"))?.source).toEqual({
      kind: "hf",
      repo: "org/public",
    });
    expect((await payload("imp_3"))?.artifact.source).toEqual({
      kind: "hf",
      repo: "org/model",
      revision: null,
      integration: "hf",
      integration_id: byName.get("hf"),
    });
    expect((await payload("imp_4"))?.artifact.source).toEqual({
      kind: "hf",
      repo: "org/open",
      revision: null,
      integration: null,
    });
    expect((await payload("imp_5"))?.source.integration).toBe("shared");

    const loggers = async (id: string) =>
      (
        await q<{ c: { loggers: unknown[] } }>(
          "SELECT resolved_config AS c FROM grad_runs WHERE id = $1",
          [id],
        )
      )[0]?.c.loggers;
    expect(await loggers("run_1")).toEqual([
      {
        kind: "wandb",
        project: "p",
        integration: "wandb-key",
        integration_id: byName.get("wandb-key"),
      },
      {
        kind: "mlflow",
        experiment: "e",
        integration: "mlflow",
        integration_id: byName.get("mlflow"),
      },
    ]);
    expect(await loggers("run_2")).toEqual([
      { kind: "mlflow", tracking_uri: "https://old.example.com" },
    ]);
  });

  it("keeps the sealed values readable as typed credentials", async () => {
    const deps = { store, secrets: cipher } as unknown as AppDependencies;
    const adapter = createLocalIntegrations({
      integrations: store.integrations,
      secrets: createSecretService(deps),
      transaction: (fn) => store.transaction(fn),
    });
    const id = async (ws: string, name: string) =>
      (await store.integrations.getByName(ws, name))?.id ?? "";

    expect(
      (await adapter.resolve("ws_a", await id("ws_a", "langfuse-prod"), "test"))
        ?.credentials,
    ).toEqual({
      public_key: "pk-lf-1",
      secret_key: "sk-lf-1",
    });
    expect(
      (await adapter.resolve("ws_a", await id("ws_a", "hf"), "test"))
        ?.credentials,
    ).toEqual({ token: "hf_token_1" });
    expect(
      (
        await adapter.resolve(
          "ws_a",
          await id("ws_a", "shared-langsmith"),
          "test",
        )
      )?.credentials,
    ).toEqual({ api_key: "shared-1" });
    expect(
      (await adapter.resolve("ws_b", await id("ws_b", "langfuse-prod"), "test"))
        ?.credentials,
    ).toEqual({
      public_key: "pk-lf-b",
      secret_key: "sk-lf-b",
    });

    // Two integrations share 'shared': deleting one keeps the other's value.
    expect(await adapter.delete("ws_a", await id("ws_a", "shared"))).toBe(true);
    expect(
      (
        await adapter.resolve(
          "ws_a",
          await id("ws_a", "shared-langsmith"),
          "test",
        )
      )?.credentials,
    ).toEqual({ api_key: "shared-1" });
  });

  it("reports secrets nothing referenced, and leaves them sealed", async () => {
    expect(notices.join("\n")).toMatch(
      /workspace ws_a has unreferenced secrets \(not migrated\): langsmith, orphan/,
    );
    expect(notices.join("\n")).not.toMatch(/ws_b/);
    expect(
      (await q("SELECT name FROM grad_secrets WHERE name = 'orphan'")).length,
    ).toBe(1);
  });

  it("renames secrets:* scopes to integrations:*", async () => {
    const keys = await q<{ id: string; scopes: string[] }>(
      "SELECT id, scopes FROM grad_api_keys ORDER BY id",
    );
    expect(keys.map((k) => [k.id, [...k.scopes].sort()])).toEqual([
      ["key_1", ["integrations:read", "runs:read"]],
      ["key_2", ["integrations:read", "integrations:write"]],
    ]);
  });
});

/** 0027: statuses take the main API's vocabulary, and the old ones still fit. */
describe("migration 0027: integration statuses", () => {
  it("renames untested to pending and ok to active, keeping failing", async () => {
    const schema = freshSchemaName();
    const url = postgresUrl();
    const all = await loadMigrations();
    const dir = await mkdtemp(path.join(tmpdir(), "grad-0027-"));
    for (const m of all.filter((m) => m.version < "0027")) {
      await copyFile(
        path.join(defaultMigrationsDir(), m.name),
        path.join(dir, m.name),
      );
    }
    const pool = new pg.Pool({ connectionString: url, max: 1 });
    try {
      await migrate(pool, { schema, dir });
      for (const [id, status] of [
        ["int_1", "untested"],
        ["int_2", "ok"],
        ["int_3", "failing"],
      ]) {
        await pool.query(
          `INSERT INTO "${schema}".grad_integrations (id, workspace_id, name, provider, host, status, created_at, updated_at)
           VALUES ($1, 'ws', $1, 'wandb', 'https://api.wandb.ai', $2, now(), now())`,
          [id, status],
        );
      }
      expect(await migrate(pool, { schema })).toEqual([
        "0027",
        "0028",
        "0029",
        "0030",
        "0031",
      ]);
      const rows = await pool.query<{ id: string; status: string }>(
        `SELECT id, status FROM "${schema}".grad_integrations ORDER BY id`,
      );
      expect(rows.rows.map((r) => [r.id, r.status])).toEqual([
        ["int_1", "pending"],
        ["int_2", "active"],
        ["int_3", "failing"],
      ]);
      // The release still serving during the upgrade may write the old
      // values; new rows default to pending.
      await pool.query(
        `INSERT INTO "${schema}".grad_integrations (id, workspace_id, name, provider, host, status, created_at, updated_at)
         VALUES ('int_4', 'ws', 'old', 'wandb', 'https://api.wandb.ai', 'ok', now(), now())`,
      );
      await pool.query(
        `INSERT INTO "${schema}".grad_integrations (id, workspace_id, name, provider, host, created_at, updated_at)
         VALUES ('int_5', 'ws', 'new', 'wandb', 'https://api.wandb.ai', now(), now())`,
      );
      expect(
        (
          await pool.query<{ status: string }>(
            `SELECT status FROM "${schema}".grad_integrations WHERE id = 'int_5'`,
          )
        ).rows[0]?.status,
      ).toBe("pending");
      await expect(
        pool.query(
          `UPDATE "${schema}".grad_integrations SET status = 'bogus' WHERE id = 'int_1'`,
        ),
      ).rejects.toThrow(/grad_integrations_status_check/);
    } finally {
      await pool.end();
      await dropSchema(url, schema);
      await rm(dir, { recursive: true, force: true });
    }
  });
});
