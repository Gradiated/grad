import type { NotifyBus, WorkerPresence } from "../../cache/index.js";
import type { Clock } from "../../clock.js";
import { decodeCursor, toPage } from "../cursor.js";
import type { EvalRecord, EvalRepository, EvalResultRow } from "../types.js";
import { Params, type Db, type Row } from "./db.js";
import { createJobBackedRepository } from "./jobs.js";
import { toEvalDomain, toEvalOutput, toJob } from "./mappers.js";
import { first } from "./shared.js";

const toResult = (r: Row): EvalResultRow => ({
  task_index: Number(r.task_index),
  task_id: String(r.task_id),
  model: String(r.model),
  score: Number(r.score),
  passed: r.passed === true,
  sample_scores: (r.sample_scores as unknown[]).map(Number),
  record: (r.record ?? {}) as EvalResultRow["record"],
});

export const createEvalRepository = (
  db: Db,
  clock: Clock,
  workers?: WorkerPresence,
  notify?: NotifyBus,
): EvalRepository => {
  const repo = createJobBackedRepository<EvalRecord>(db, clock, {
    kind: "eval",
    table: "grad_evals",
    workers,
    notify,
    types: {
      json: new Set([
        "models",
        "model_targets",
        "baseline_eval",
        "env",
        "gate",
        "rubric",
        "judge_models",
        "judge_targets",
        "local_scorers",
        "summary",
      ]),
      timestamps: new Set(["last_output_at"]),
    },
    map: (row) => ({ ...toJob(row), ...toEvalDomain(row) }),
  });

  return {
    get: repo.get,
    getById: repo.getById,
    list: repo.list,
    update: repo.update,
    create: ({
      workspaceId,
      maxAttempts,
      maxQueued,
      waitingOn,
      idempotency,
      status,
      totalOutputs,
      ...domain
    }) =>
      repo.insert(
        {
          kind: "eval",
          workspaceId,
          maxAttempts,
          maxQueued,
          waitingOn,
          idempotency,
          status,
        },
        {
          ...domain,
          total_outputs: totalOutputs,
        },
      ),
    listAwaitingScores: async (limit) =>
      (
        await db.query(
          `SELECT * FROM grad_jobs JOIN grad_evals USING (id)
           WHERE kind = 'eval' AND status = 'awaiting_scores'
           ORDER BY updated_at LIMIT $1`,
          [limit],
        )
      ).map((row) => ({
        ...toJob<EvalRecord["status"]>(row),
        ...toEvalDomain(row),
      })),
    listAwaitingOutputs: async (limit) =>
      (
        await db.query(
          `SELECT * FROM grad_jobs JOIN grad_evals USING (id)
           WHERE kind = 'eval' AND status = 'awaiting_outputs'
           ORDER BY updated_at LIMIT $1`,
          [limit],
        )
      ).map((row) => ({
        ...toJob<EvalRecord["status"]>(row),
        ...toEvalDomain(row),
      })),

    insertOutputs: async (outputs) => {
      if (outputs.length === 0) return 0;
      const stripNul = (value: unknown): unknown => {
        if (typeof value === "string") {
          return value.includes("\0") ? value.replace(/\0/g, "") : value;
        }
        if (Array.isArray(value)) return value.map(stripNul);
        if (value && typeof value === "object") {
          const out: Record<string, unknown> = {};
          for (const [k, v] of Object.entries(value)) out[k] = stripNul(v);
          return out;
        }
        return value;
      };
      const rows = await db.query(
        `INSERT INTO grad_eval_outputs
           (id, eval_id, attempt, task_index, task_id, model, sample_index, record, input, output,
            expected_output, scores, error, prompt_tokens, completion_tokens, cost_usd, created_at,
            trajectory, trajectory_key)
         SELECT id, eval_id, attempt, task_index, task_id, model, sample_index, record, input, output,
                expected_output, scores, error, prompt_tokens, completion_tokens, cost_usd, created_at,
                trajectory, trajectory_key
         FROM jsonb_to_recordset($1::jsonb) AS o(
           id TEXT, eval_id TEXT, attempt INTEGER, task_index INTEGER, task_id TEXT, model TEXT,
           sample_index INTEGER, record JSONB, input JSONB, output TEXT, expected_output JSONB,
           scores JSONB, error TEXT, prompt_tokens INTEGER, completion_tokens INTEGER,
           cost_usd DOUBLE PRECISION, created_at TIMESTAMPTZ,
           trajectory JSONB, trajectory_key TEXT)
         ON CONFLICT (eval_id, model, task_index, sample_index) DO NOTHING
         RETURNING id`,
        [
          JSON.stringify(
            outputs.map((o) =>
              stripNul({
                ...o,
                expected_output: o.expected_output ?? null,
                trajectory: o.trajectory ?? null,
                trajectory_key: o.trajectory_key ?? null,
              }),
            ),
          ),
        ],
      );

      return rows.length;
    },
    countOutputs: async (evalId) =>
      Number(
        first(
          await db.query(
            "SELECT count(*) AS n FROM grad_eval_outputs WHERE eval_id = $1",
            [evalId],
          ),
        )?.n ?? 0,
      ),
    everyCallFailed: async (evalId) => {
      // Each EXISTS stops at its first row: an eval with answers reads one or two.
      const row = first(
        await db.query(
          `SELECT EXISTS (SELECT 1 FROM grad_eval_outputs WHERE eval_id = $1) AS any,
                  EXISTS (SELECT 1 FROM grad_eval_outputs WHERE eval_id = $1
                          AND output IS NOT NULL) AS answered,
                  (SELECT error FROM grad_eval_outputs WHERE eval_id = $1
                   ORDER BY task_index, model COLLATE "C", sample_index LIMIT 1) AS error`,
          [evalId],
        ),
      );
      if (row?.any !== true || row.answered === true) return null;

      return { error: row.error === null ? null : String(row.error) };
    },
    listScoreRows: async (evalId, after, limit) =>
      (
        await db.query(
          `SELECT id, task_index, task_id, model, sample_index, scores, error,
                  prompt_tokens, completion_tokens, cost_usd, output IS NOT NULL AS answered,
                  CASE WHEN jsonb_typeof(trajectory->'turns') = 'number'
                       THEN (trajectory->>'turns')::double precision
                       ELSE NULL END AS turns
           FROM grad_eval_outputs
           WHERE eval_id = $1${
             after
               ? ` AND (task_index, model COLLATE "C", sample_index) > ($3::int, $4::text COLLATE "C", $5::int)`
               : ""
           }
           ORDER BY task_index, model COLLATE "C", sample_index
           LIMIT $2`,
          after
            ? [evalId, limit, after.task_index, after.model, after.sample_index]
            : [evalId, limit],
        )
      ).map((r) => ({
        id: String(r.id),
        task_index: Number(r.task_index),
        task_id: String(r.task_id),
        model: String(r.model),
        sample_index: Number(r.sample_index),
        scores: (r.scores ?? {}) as Record<string, number>,
        error: r.error === null ? null : String(r.error),
        prompt_tokens: Number(r.prompt_tokens),
        completion_tokens: Number(r.completion_tokens),
        cost_usd: Number(r.cost_usd),
        answered: r.answered === true,
        turns:
          r.turns === null || r.turns === undefined ? null : Number(r.turns),
      })),
    // One row per model: 1M outputs take 0.4 s and 17 MB of heap (row objects and string
    // keys took 2.3 s and 357 MB). Unordered, so the aggregate never sorts (or spills).
    listDoneOutputs: async (evalId, samples) =>
      Object.fromEntries(
        (
          await db.query(
            `SELECT model, json_agg(task_index::int8 * $2 + sample_index) AS done
             FROM grad_eval_outputs WHERE eval_id = $1 GROUP BY model`,
            [evalId, samples],
          )
        ).map((r) => [String(r.model), r.done as number[]]),
      ),
    listOutputs: async (evalId, filter, page) => {
      const params = new Params();
      let where = `eval_id = ${params.add(evalId)}`;
      if (filter.model) where += ` AND model = ${params.add(filter.model)}`;
      if (filter.missingScorer) {
        where += ` AND error IS NULL AND NOT (scores ? ${params.add(filter.missingScorer)})`;
      }
      const after = decodeCursor(page.cursor, ["int", "text", "int"]);
      if (after) {
        where += ` AND (task_index, model COLLATE "C", sample_index) > (${params.add(after[0])}::int, ${params.add(after[1])}::text, ${params.add(after[2])}::int)`;
      }
      const rows = await db.query(
        `SELECT * FROM grad_eval_outputs WHERE ${where}
         ORDER BY task_index, model COLLATE "C", sample_index
         LIMIT ${params.add(page.limit + 1)}`,
        params.values,
      );

      return toPage(rows.map(toEvalOutput), page.limit, (o) => [
        o.task_index,
        o.model,
        o.sample_index,
      ]);
    },
    listOutputKeys: async (evalId, filter, page) => {
      const params = new Params();
      let where = `eval_id = ${params.add(evalId)}`;
      if (filter.model) where += ` AND model = ${params.add(filter.model)}`;
      const after = decodeCursor(page.cursor, ["int", "text", "int"]);
      if (after) {
        where += ` AND (task_index, model COLLATE "C", sample_index) > (${params.add(after[0])}::int, ${params.add(after[1])}::text, ${params.add(after[2])}::int)`;
      }
      const rows = await db.query(
        `SELECT id, eval_id, task_index, task_id, model, sample_index
         FROM grad_eval_outputs WHERE ${where}
         ORDER BY task_index, model COLLATE "C", sample_index
         LIMIT ${params.add(page.limit + 1)}`,
        params.values,
      );

      return toPage(
        rows.map((r) => ({
          id: String(r.id),
          eval_id: String(r.eval_id),
          task_index: Number(r.task_index),
          task_id: String(r.task_id),
          model: String(r.model),
          sample_index: Number(r.sample_index),
        })),
        page.limit,
        (o) => [o.task_index, o.model, o.sample_index],
      );
    },
    listOutputsForJudging: async (evalId, page) => {
      const params = new Params();
      let where = `eval_id = ${params.add(evalId)} AND error IS NULL AND judge_attempt IS NULL`;
      const after = decodeCursor(page.cursor, ["int", "text", "int"]);
      if (after) {
        where += ` AND (task_index, model COLLATE "C", sample_index) > (${params.add(after[0])}::int, ${params.add(after[1])}::text, ${params.add(after[2])}::int)`;
      }
      const rows = await db.query(
        `SELECT * FROM grad_eval_outputs WHERE ${where}
         ORDER BY task_index, model COLLATE "C", sample_index
         LIMIT ${params.add(page.limit + 1)}`,
        params.values,
      );

      return toPage(rows.map(toEvalOutput), page.limit, (o) => [
        o.task_index,
        o.model,
        o.sample_index,
      ]);
    },
    attemptUsage: async (evalId, attempt) => {
      const row = first(
        await db.query(
          `SELECT COALESCE(SUM(CASE WHEN attempt = $2 THEN prompt_tokens + completion_tokens ELSE 0 END), 0)
                + COALESCE(SUM(CASE WHEN judge_attempt = $2 THEN judge_tokens ELSE 0 END), 0) AS tokens,
                  COALESCE(SUM(CASE WHEN attempt = $2 THEN cost_usd ELSE 0 END), 0)
                + COALESCE(SUM(CASE WHEN judge_attempt = $2 THEN judge_cost_usd ELSE 0 END), 0) AS cost_usd
           FROM grad_eval_outputs WHERE eval_id = $1 AND (attempt = $2 OR judge_attempt = $2)`,
          [evalId, attempt],
        ),
      );

      return {
        tokens: Number(row?.tokens ?? 0),
        cost_usd: Number(row?.cost_usd ?? 0),
      };
    },
    setScores: async (evalId, entries) => {
      if (entries.length === 0) return 0;
      const ids = [...new Set(entries.map((e) => e.output_id))];
      const known = new Set(
        (
          await db.query(
            "SELECT id FROM grad_eval_outputs WHERE eval_id = $1 AND id = ANY($2::text[])",
            [evalId, ids],
          )
        ).map((r) => String(r.id)),
      );
      const merged = new Map<string, Record<string, number>>();
      let accepted = 0;
      for (const entry of entries) {
        if (!known.has(entry.output_id)) continue;
        const scores = merged.get(entry.output_id) ?? {};
        scores[entry.scorer] = entry.score;
        merged.set(entry.output_id, scores);
        accepted += 1;
      }
      if (merged.size > 0) {
        await db.query(
          `UPDATE grad_eval_outputs o SET scores = o.scores || x.scores
           FROM jsonb_to_recordset($2::jsonb) AS x(id text, scores jsonb)
           WHERE o.eval_id = $1 AND o.id = x.id`,
          [
            evalId,
            JSON.stringify(
              [...merged.entries()].map(([id, scores]) => ({ id, scores })),
            ),
          ],
        );
      }

      return accepted;
    },
    setWorkerJudgeScores: async (evalId, attempt, entries) => {
      if (entries.length === 0) return 0;
      const rows = await db.query(
        `UPDATE grad_eval_outputs o
         SET scores = o.scores || x.scores,
             judge_attempt = $2,
             judge_tokens = x.judge_tokens,
             judge_cost_usd = x.judge_cost_usd,
             cost_usd = o.cost_usd + x.judge_cost_usd,
             error = COALESCE(o.error, x.error)
         FROM jsonb_to_recordset($3::jsonb) AS x(
           id text, scores jsonb, judge_tokens integer, judge_cost_usd double precision, error text
         )
         WHERE o.eval_id = $1 AND o.id = x.id AND o.error IS NULL AND o.judge_attempt IS NULL
         RETURNING o.id`,
        [
          evalId,
          attempt,
          JSON.stringify(
            entries.map((e) => ({
              id: e.output_id,
              scores: e.scores,
              judge_tokens: e.judge_tokens,
              judge_cost_usd: e.judge_cost_usd,
              error: e.error,
            })),
          ),
        ],
      );

      return rows.length;
    },
    listTaskMeanScores: async (evalId, model) => {
      const rows = await db.query(
        `SELECT task_id, round(avg(COALESCE(score, 0))::numeric, 4)::float8 AS score
         FROM grad_eval_outputs
         WHERE eval_id = $1 AND model = $2
         GROUP BY task_id`,
        [evalId, model],
      );

      return new Map(rows.map((r) => [String(r.task_id), Number(r.score)]));
    },
    countMissingScores: async (evalId, scorers) => {
      if (scorers.length === 0) return 0;
      const row = first(
        await db.query(
          `SELECT COUNT(*) AS count FROM grad_eval_outputs
           WHERE eval_id = $1 AND error IS NULL AND NOT (scores ?& $2::text[])`,
          [evalId, [...scorers]],
        ),
      );

      return Number(row?.count ?? 0);
    },
    setCombinedScores: async (evalId, scores) => {
      if (scores.length === 0) return;
      await db.query(
        `UPDATE grad_eval_outputs o SET score = x.score
         FROM jsonb_to_recordset($2::jsonb) AS x(id text, score double precision)
         WHERE o.eval_id = $1 AND o.id = x.id`,
        [evalId, JSON.stringify(scores)],
      );
    },
    listResults: async (evalId, filter, page) => {
      const params = new Params();
      let where = `eval_id = ${params.add(evalId)}`;
      if (filter.model) where += ` AND model = ${params.add(filter.model)}`;
      const after = decodeCursor(page.cursor, ["int", "text"]);
      if (after) {
        where += ` AND (task_index, model COLLATE "C") > (${params.add(after[0])}::int, ${params.add(after[1])}::text)`;
      }
      const threshold = params.add(filter.passThreshold);
      const having =
        filter.maxScore === undefined
          ? ""
          : `HAVING round(avg(COALESCE(score, 0))::numeric, 4) < ${params.add(filter.maxScore)}`;
      const rows = await db.query(
        `SELECT task_index, task_id, model,
                round(avg(COALESCE(score, 0))::numeric, 4)::float8 AS score,
                bool_or(COALESCE(score, 0) >= ${threshold}::float8) AS passed,
                array_agg(round(COALESCE(score, 0)::numeric, 4)::float8 ORDER BY sample_index) AS sample_scores,
                (array_agg(record ORDER BY sample_index))[1] AS record
         FROM grad_eval_outputs WHERE ${where}
         GROUP BY task_index, task_id, model ${having}
         ORDER BY task_index, model COLLATE "C"
         LIMIT ${params.add(page.limit + 1)}`,
        params.values,
      );

      return toPage(rows.map(toResult), page.limit, (r) => [
        r.task_index,
        r.model,
      ]);
    },
  };
};
