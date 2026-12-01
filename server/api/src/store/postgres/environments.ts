import type { Clock } from "../../clock.js";
import { conflict } from "../../errors.js";
import type { EnvironmentRecord, EnvironmentRepository } from "../types.js";
import { Params, type Db, type Row } from "./db.js";
import { iso, isoN, n, sn } from "./mappers.js";
import { filterSql, first, listNewest, nowIso } from "./shared.js";

const toEnvironment = (r: Row): EnvironmentRecord => ({
  id: String(r.id),
  workspace_id: String(r.workspace_id),
  name: String(r.name),
  version: String(r.version),
  format: String(r.format) as EnvironmentRecord["format"],
  bundle_key: String(r.bundle_key),
  bundle_sha256: String(r.bundle_sha256),
  bundle_bytes: n(r.bundle_bytes),
  task_count: n(r.task_count),
  tasks_meta: (r.tasks_meta ?? []) as EnvironmentRecord["tasks_meta"],
  default_spec: (r.default_spec ?? {}) as Record<string, unknown>,
  requires_compose: r.requires_compose === true,
  created_at: iso(r.created_at),
  deleted_at: isoN(r.deleted_at),
});

const isUniqueViolation = (error: unknown): boolean =>
  typeof error === "object" &&
  error !== null &&
  "code" in error &&
  (error as { code?: unknown }).code === "23505";

const resolveRef = async (
  db: Db,
  workspaceId: string,
  ref: string,
): Promise<EnvironmentRecord | null> => {
  if (ref.startsWith("env_")) {
    const row = first(
      await db.query(
        `SELECT * FROM grad_environments
         WHERE workspace_id = $1 AND id = $2 AND deleted_at IS NULL`,
        [workspaceId, ref],
      ),
    );

    return row ? toEnvironment(row) : null;
  }

  const at = ref.lastIndexOf("@");
  const name = at === -1 ? ref : ref.slice(0, at);
  const version = at === -1 ? "latest" : ref.slice(at + 1);
  if (!name || !version) return null;

  if (version === "latest") {
    const row = first(
      await db.query(
        `SELECT * FROM grad_environments
         WHERE workspace_id = $1 AND name = $2 AND deleted_at IS NULL
         ORDER BY created_at DESC, id COLLATE "C" DESC
         LIMIT 1`,
        [workspaceId, name],
      ),
    );

    return row ? toEnvironment(row) : null;
  }

  const row = first(
    await db.query(
      `SELECT * FROM grad_environments
       WHERE workspace_id = $1 AND name = $2 AND version = $3 AND deleted_at IS NULL`,
      [workspaceId, name, version],
    ),
  );

  return row ? toEnvironment(row) : null;
};

export const createEnvironmentRepository = (
  db: Db,
  clock: Clock,
): EnvironmentRepository => ({
  create: (input) =>
    db.atomic(async () => {
      await db.query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", [
        `env:${input.workspaceId}:${input.name}`,
      ]);

      let version = input.version;
      if (!version) {
        const existing = await db.query<{ version: string }>(
          `SELECT version FROM grad_environments
           WHERE workspace_id = $1 AND name = $2 AND deleted_at IS NULL`,
          [input.workspaceId, input.name],
        );
        let maxV = 0;
        for (const row of existing) {
          const match = /^v(\d+)$/.exec(row.version);
          if (match?.[1]) {
            const num = Number.parseInt(match[1], 10);
            if (num > maxV) maxV = num;
          }
        }
        version = `v${maxV + 1}`;
      }

      try {
        const row = first(
          await db.query(
            `INSERT INTO grad_environments
               (id, workspace_id, name, version, format, bundle_key, bundle_sha256,
                bundle_bytes, task_count, tasks_meta, default_spec, requires_compose, created_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, $11::jsonb, $12, $13::timestamptz)
             RETURNING *`,
            [
              input.id,
              input.workspaceId,
              input.name,
              version,
              input.format,
              input.bundleKey,
              input.bundleSha256,
              input.bundleBytes,
              input.taskCount,
              JSON.stringify(input.tasksMeta),
              JSON.stringify(input.defaultSpec),
              input.requiresCompose,
              nowIso(clock),
            ],
          ),
        );

        return toEnvironment(row ?? {});
      } catch (error) {
        if (isUniqueViolation(error)) {
          throw conflict(
            "environment_version_exists",
            `Environment '${input.name}@${version}' already exists in this workspace.`,
          );
        }
        throw error;
      }
    }),

  get: (workspaceId, ref) => resolveRef(db, workspaceId, ref),

  getById: async (id) => {
    const row = first(
      await db.query(
        `SELECT * FROM grad_environments WHERE id = $1 AND deleted_at IS NULL`,
        [id],
      ),
    );

    return row ? toEnvironment(row) : null;
  },

  list: async (workspaceId, filter, page) => {
    const params = new Params();
    let where = `workspace_id = ${params.add(workspaceId)} AND deleted_at IS NULL`;
    if (filter.name) where += ` AND name = ${params.add(filter.name)}`;
    where += filterSql(params, { q: filter.q });

    return listNewest(db, {
      table: "grad_environments",
      where,
      params,
      page,
      map: toEnvironment,
    });
  },

  softDelete: (workspaceId, ref) =>
    db.atomic(async () => {
      const existing = await resolveRef(db, workspaceId, ref);
      if (!existing) return null;

      const updated = first(
        await db.query(
          `UPDATE grad_environments
           SET deleted_at = $3::timestamptz
           WHERE workspace_id = $1 AND id = $2 AND deleted_at IS NULL
           RETURNING *`,
          [workspaceId, existing.id, nowIso(clock)],
        ),
      );

      return updated ? toEnvironment(updated) : null;
    }),
});

export const toEnvironmentRef = (
  env: Pick<EnvironmentRecord, "name" | "version">,
): string => `${env.name}@${env.version}`;

export { sn };
