import type { Clock } from "../../clock.js";
import type { WorkerPresence } from "../../cache/index.js";
import type {
  DatasetJobPayload,
  DatasetJobRecord,
  DatasetJobRepository,
} from "../types.js";
import type { NotifyBus } from "../../cache/index.js";
import type { Db, Row } from "./db.js";
import { createJobBackedRepository } from "./jobs.js";
import { j, s, toJob } from "./mappers.js";

const toPayload = (r: Row): DatasetJobPayload => {
  const p = j<Record<string, unknown>>(r.payload, {});

  return {
    dataset_id: s(p.dataset_id),
    op: (p.op === "filter" || p.op === "export"
      ? p.op
      : "fold") as DatasetJobPayload["op"],
    fold: j<DatasetJobPayload["fold"]>(p.fold, null),
    params: j<DatasetJobPayload["params"]>(p.params, null),
    result: j<DatasetJobPayload["result"]>(p.result, null),
  };
};

/** Dataset jobs (folds; filters and exports later): payload-only grad_jobs rows. */
export const createDatasetJobRepository = (
  db: Db,
  clock: Clock,
  workers?: WorkerPresence,
  notify?: NotifyBus,
): DatasetJobRepository => {
  const repo = createJobBackedRepository<DatasetJobRecord>(db, clock, {
    kind: "dataset",
    table: null,
    workers,
    notify,
    types: {
      json: new Set(["fold", "params", "result"]),
      timestamps: new Set(),
    },
    map: (row) => ({ ...toJob(row), ...toPayload(row) }),
  });

  return {
    getById: repo.getById,
    get: repo.get,
    filterOf: async (datasetId) =>
      (
        await repo.findAll(
          "payload->>'dataset_id' = $1 AND payload->>'op' = 'filter'",
          [datasetId],
          1,
        )
      )[0] ?? null,
    update: repo.update,
    anyQueued: async (options) =>
      (
        await db.query(
          `SELECT 1 FROM grad_jobs WHERE kind = 'dataset'
           AND status = ANY($1::text[]) LIMIT 1`,
          [options?.running ? ["queued", "running"] : ["queued"]],
        )
      ).length > 0,
    foldFailures: async (datasetId) => {
      const [row] = await db.query(
        `SELECT count(*) AS n, max(finished_at) AS last
         FROM grad_jobs
         WHERE kind = 'dataset' AND payload->>'op' = 'fold' AND payload->>'dataset_id' = $1
           AND status = 'failed'
           AND finished_at > coalesce(
             (SELECT max(created_at) FROM grad_dataset_folds WHERE dataset_id = $1),
             'epoch'::timestamptz)`,
        [datasetId],
      );

      return {
        count: Number(row?.n ?? 0),
        last: row?.last
          ? new Date(row.last as string | Date).toISOString()
          : null,
      };
    },
    activeFold: (datasetId) =>
      repo.find(
        "payload->>'dataset_id' = $1 AND payload->>'op' = 'fold' AND status IN ('queued', 'running')",
        [datasetId],
      ),
    create: (input) =>
      repo.insert(
        {
          kind: "dataset",
          workspaceId: input.workspaceId,
          maxAttempts: input.maxAttempts,
          maxQueued: input.maxQueued,
          idempotency: input.idempotency,
          payload: {
            dataset_id: input.datasetId,
            op: input.op,
            fold: null,
            params: input.params ?? null,
            result: null,
          },
        },
        null,
      ),
  };
};
