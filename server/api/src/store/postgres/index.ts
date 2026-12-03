import { Pool } from "pg";

import {
  createMemoryNotifyBus,
  createMemoryWorkerPresence,
  MemoryCacheBackend,
  type CacheBackend,
  type NotifyBus,
  type WorkerPresence,
} from "../../cache/index.js";
import type { Clock } from "../../clock.js";
import { log } from "../../telemetry/log.js";
import { watchPool } from "../../telemetry/metrics.js";
import { migrate } from "../migrate.js";
import type { Repositories, Store } from "../types.js";
import { createArtifactRepository } from "./artifacts.js";
import { createApiKeyRepository, createDatasetRepository } from "./core.js";
import { createDb } from "./db.js";
import { createEnvironmentRepository } from "./environments.js";
import { createEvalRepository } from "./evals.js";
import { createJobRepository } from "./jobs.js";
import { createMediaRepository } from "./media.js";
import { createImportJobRepository, createRunRepository } from "./runs.js";
import { createDatasetJobRepository } from "./dataset-jobs.js";
import { createIntegrationRepository } from "./integrations.js";
import { createSecretRepository, createSourceRepository } from "./sources.js";
import { createTelemetryRepository } from "./telemetry.js";
import { postgresConnection } from "./tls.js";
import { createTrainerRepository } from "./trainers.js";
import { createUsageRepository } from "./usage.js";
import { createWorkerTokenRepository } from "./worker-tokens.js";
import { createWorkspaceRepository } from "./workspaces.js";

interface PostgresStoreOptions {
  connectionString: string;
  clock: Clock;
  /** Schema to create and use (search_path); tests isolate with one per case. */
  schema?: string;
  /** Client-side bound on one query (default QUERY_TIMEOUT_MS); tests shorten it. */
  queryTimeoutMs?: number;
  /** Shared cache backend for read-through auth/token caches (defaults to memory). */
  cache?: CacheBackend | undefined;
  /** Ephemeral worker presence + heartbeat stats backend (defaults to memory). */
  workers?: WorkerPresence | undefined;
  /** Cross-replica post-commit wake-up bus (defaults to memory). */
  notify?: NotifyBus | undefined;
}

const SCHEMA_RE = /^[a-z_][a-z0-9_]{0,62}$/;

/**
 * Fail fast instead of hanging when Postgres is down or a failover leaves a
 * dead TCP connection: a request waits at most 5 s for a connection, a
 * statement runs at most 30 s, an abandoned transaction is ended after 60 s,
 * and TCP keepalive probes an idle peer after 10 s. A peer that vanished
 * without a RST can't enforce statement_timeout, so the client gives up on a
 * query after QUERY_TIMEOUT_MS and the pool drops that connection.
 * JIT is off: these are short OLTP queries, and on a report the planner
 * overestimates (the usage summary of a 10k-row ledger) compiling took 1.3 s
 * of 1.7 s (p1-scale).
 */
const POOL_TIMEOUTS = {
  connectionTimeoutMillis: 5_000,
  keepAlive: true,
  keepAliveInitialDelayMillis: 10_000,
} as const;
const STATEMENT_TIMEOUT_MS = 30_000;
const QUERY_TIMEOUT_MS = STATEMENT_TIMEOUT_MS + 5_000;
const IDLE_IN_TRANSACTION_TIMEOUT_MS = 60_000;

/**
 * PostgreSQL-backed Store. Repositories share one pool; `transaction` runs on
 * a single client and every repository call made inside it (directly or via
 * the top-level store) joins that transaction.
 */
export const createPostgresStore = (options: PostgresStoreOptions): Store => {
  if (options.schema !== undefined && !SCHEMA_RE.test(options.schema)) {
    throw new Error(`Invalid schema name '${options.schema}'.`);
  }
  const connection = postgresConnection(options.connectionString);
  const pool = new Pool({
    ...connection,
    ...POOL_TIMEOUTS,
    query_timeout: options.queryTimeoutMs ?? QUERY_TIMEOUT_MS,
    options: [
      `-c statement_timeout=${STATEMENT_TIMEOUT_MS}`,
      `-c idle_in_transaction_session_timeout=${IDLE_IN_TRANSACTION_TIMEOUT_MS}`,
      "-c jit=off",
      ...(options.schema ? [`-c search_path=${options.schema}`] : []),
    ].join(" "),
  });
  const logLost = (error: Error) => {
    log("error", "postgres connection lost", { error });
  };
  // The pool listens for 'error' on idle clients only. A backend that dies
  // while a client is checked out (a transaction between two queries, during
  // a Postgres restart or failover) would emit an unhandled 'error' and exit
  // the process (r8 P1-2). With a listener, the query in flight or the next
  // one rejects instead, the request answers 503 and the pool drops the client.
  pool.on("error", logLost);
  pool.on("connect", (client) => client.on("error", logLost));

  const unwatch = watchPool(pool);
  const db = createDb(pool);
  const { clock } = options;
  const cache = options.cache ?? new MemoryCacheBackend({ clock });
  const workers = options.workers ?? createMemoryWorkerPresence(clock);
  const notify = options.notify ?? createMemoryNotifyBus();

  const repos: Repositories = {
    apiKeys: createApiKeyRepository(db, clock, cache),
    datasets: createDatasetRepository(db, clock),
    environments: createEnvironmentRepository(db, clock),
    jobs: createJobRepository(db, clock, workers, notify),
    imports: createImportJobRepository(db, clock, workers, notify),
    datasetJobs: createDatasetJobRepository(db, clock, workers, notify),
    runs: createRunRepository(db, clock, workers, notify),
    trainers: createTrainerRepository(db, clock, workers, notify),
    media: createMediaRepository(db, clock),
    artifacts: createArtifactRepository(db, clock),
    evals: createEvalRepository(db, clock, workers, notify),
    usage: createUsageRepository(db, clock),
    secrets: createSecretRepository(db, clock),
    integrations: createIntegrationRepository(db, clock),
    sources: createSourceRepository(db, clock),
    workerTokens: createWorkerTokenRepository(db, clock, cache),
    workspaces: createWorkspaceRepository(db, cache),
  };

  return {
    ...repos,
    telemetry: createTelemetryRepository(db, workers),
    transaction: (fn) => db.atomic(fn),
    migrate: async () => {
      // Its own connection: the serving pool's client-side query timeout
      // would cut a long migration off.
      const migrator = new Pool({
        ...connection,
        max: 1,
      });
      migrator.on("error", logLost);
      try {
        await migrate(migrator, { schema: options.schema });
      } finally {
        await migrator.end();
      }
    },
    ping: async () => {
      try {
        await db.query("SELECT 1");
        return true;
      } catch {
        return false;
      }
    },
    dbNow: async () => {
      const rows = await db.query<{ now: Date }>("SELECT now() AS now");

      return new Date(rows[0]?.now ?? Date.now());
    },
    unreferencedKeys: async (keys) =>
      keys.length === 0
        ? []
        : (
            await db.query<{ key: string }>(
              `SELECT k.key FROM unnest($1::text[]) AS k(key)
               WHERE NOT EXISTS (SELECT 1 FROM grad_artifacts a WHERE a.storage_key = k.key AND a.expired_at IS NULL)
                 AND NOT EXISTS (SELECT 1 FROM grad_dataset_parts p WHERE p.key = k.key)
                 AND NOT EXISTS (SELECT 1 FROM grad_dataset_fold_files f WHERE f.key = k.key)
                 AND NOT EXISTS (SELECT 1 FROM grad_trainer_ops o WHERE o.request_key = k.key)
                 AND NOT EXISTS (SELECT 1 FROM grad_trainer_ops o WHERE o.result_key = k.key)
                 AND NOT EXISTS (SELECT 1 FROM grad_eval_outputs eo WHERE eo.trajectory_key = k.key)
                 AND NOT EXISTS (SELECT 1 FROM grad_media m WHERE m.storage_key = k.key)
                 AND NOT EXISTS (SELECT 1 FROM grad_environments e WHERE e.bundle_key = k.key AND e.deleted_at IS NULL)`,
              [[...keys]],
            )
          ).map((r) => r.key),
    close: () => {
      unwatch();

      return pool.end();
    },
  };
};
