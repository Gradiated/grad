import type { Clock } from "../../clock.js";
import type {
  IntegrationStatus,
  StoredIntegrationProvider,
} from "../../contracts.js";
import { conflict } from "../../errors.js";
import type { IntegrationRepository, IntegrationRow } from "../types.js";
import { Params, setClause, type Db, type Row } from "./db.js";
import { iso, isoN, sn } from "./mappers.js";
import { first, listNewest, nowIso } from "./shared.js";

/** Statuses as 0027 renamed them (a release before it may still write the old ones). */
const statusOf = (value: unknown): IntegrationStatus =>
  value === "untested"
    ? "pending"
    : value === "ok"
      ? "active"
      : (String(value) as IntegrationStatus);

const toIntegration = (r: Row): IntegrationRow => ({
  id: String(r.id),
  workspace_id: String(r.workspace_id),
  name: String(r.name),
  provider: String(r.provider) as StoredIntegrationProvider,
  host: String(r.host),
  secret_name: sn(r.secret_name),
  status: statusOf(r.status),
  last_error: sn(r.last_error),
  last_checked_at: isoN(r.last_checked_at),
  created_at: iso(r.created_at),
  updated_at: iso(r.updated_at),
});

const COLUMNS = {
  json: new Set<string>(),
  timestamps: new Set(["last_checked_at", "updated_at"]),
};

/** Unfinished jobs: what still needs an integration's credentials. */
const ACTIVE_IMPORT = "('queued', 'running')";
const ACTIVE_RUN = "('queued', 'running', 'awaiting_scores')";

export const createIntegrationRepository = (
  db: Db,
  clock: Clock,
): IntegrationRepository => ({
  create: async (input) => {
    const now = nowIso(clock);
    try {
      const rows = await db.query(
        `INSERT INTO grad_integrations
           (id, workspace_id, name, provider, host, secret_name, created_at, updated_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7::timestamptz, $7::timestamptz)
         RETURNING *`,
        [
          input.id,
          input.workspaceId,
          input.name,
          input.provider,
          input.host,
          input.secretName,
          now,
        ],
      );

      return toIntegration(rows[0] ?? {});
    } catch (error) {
      if ((error as { code?: unknown }).code === "23505") {
        throw conflict(
          "integration_exists",
          `An integration named '${input.name}' already exists in this workspace.`,
        );
      }
      throw error;
    }
  },

  get: async (workspaceId, id) => {
    const row = first(
      await db.query(
        "SELECT * FROM grad_integrations WHERE workspace_id = $1 AND id = $2",
        [workspaceId, id],
      ),
    );

    return row ? toIntegration(row) : null;
  },

  getByName: async (workspaceId, name) => {
    const row = first(
      await db.query(
        "SELECT * FROM grad_integrations WHERE workspace_id = $1 AND name = $2",
        [workspaceId, name],
      ),
    );

    return row ? toIntegration(row) : null;
  },

  list: (workspaceId, filter, page) => {
    const params = new Params();
    let where = `workspace_id = ${params.add(workspaceId)}`;
    if (filter.provider)
      where += ` AND provider = ${params.add(filter.provider)}`;

    return listNewest(db, {
      table: "grad_integrations",
      where,
      params,
      page,
      map: toIntegration,
    });
  },

  update: async (workspaceId, id, patch) => {
    const params = new Params();
    const sets = setClause(
      { ...patch, updated_at: nowIso(clock) },
      COLUMNS,
      params,
    );
    const rows = await db.query(
      `UPDATE grad_integrations SET ${sets.join(", ")}
        WHERE workspace_id = ${params.add(workspaceId)} AND id = ${params.add(id)}
        RETURNING *`,
      params.values,
    );

    return rows[0] ? toIntegration(rows[0]) : null;
  },

  delete: async (workspaceId, id) =>
    (
      await db.query(
        "DELETE FROM grad_integrations WHERE workspace_id = $1 AND id = $2 RETURNING id",
        [workspaceId, id],
      )
    ).length > 0,

  sharingSecret: async (workspaceId, secretName, exceptId) =>
    Number(
      (
        await db.query<{ n: string }>(
          `SELECT count(*) AS n FROM grad_integrations
            WHERE workspace_id = $1 AND secret_name = $2 AND id <> $3`,
          [workspaceId, secretName, exceptId],
        )
      )[0]?.n ?? 0,
    ),

  countAll: async () =>
    Number(
      (
        await db.query<{ n: string }>(
          "SELECT count(*) AS n FROM grad_integrations",
        )
      )[0]?.n ?? 0,
    ),

  usage: async (workspaceId, integrationId, limit) => {
    const params = [workspaceId, integrationId, limit];
    const [sources, imports, runs] = await Promise.all([
      db.query(
        `SELECT s.id, d.name AS dataset, count(*) OVER () AS total
           FROM grad_sources s JOIN grad_datasets d ON d.id = s.dataset_id
          WHERE s.workspace_id = $1 AND s.integration_id = $2
          ORDER BY s.id LIMIT $3`,
        params,
      ),
      db.query(
        `SELECT id, count(*) OVER () AS total FROM grad_jobs
          WHERE workspace_id = $1 AND kind = 'import' AND status IN ${ACTIVE_IMPORT}
            AND (payload->'source'->>'integration_id' = $2
                 OR payload->'artifact'->'source'->>'integration_id' = $2)
          ORDER BY id LIMIT $3`,
        params,
      ),
      db.query(
        `SELECT r.id, r.name, count(*) OVER () AS total
           FROM grad_runs r JOIN grad_jobs j ON j.id = r.id
          WHERE j.workspace_id = $1 AND j.status IN ${ACTIVE_RUN}
            AND r.resolved_config->'loggers' @> jsonb_build_array(
                  jsonb_build_object('integration_id', $2::text))
          ORDER BY r.id LIMIT $3`,
        params,
      ),
    ]);
    const total = (rows: Row[]) => Number(rows[0]?.total ?? 0);

    return {
      count: total(sources) + total(imports) + total(runs),
      sources: sources.map((r) => ({
        id: String(r.id),
        dataset: String(r.dataset),
      })),
      imports: imports.map((r) => ({ id: String(r.id) })),
      runs: runs.map((r) => ({ id: String(r.id), name: String(r.name) })),
    };
  },
});
