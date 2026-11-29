-- Per-token op results (forward, sample, render) expire after 24 h like
-- result objects, inline ones too (services/trainers.ts expireResults): the
-- sweep's index covers both. Its predicate must match EXPIRING_RESULT in
-- store/postgres/trainers.ts.
DROP INDEX IF EXISTS grad_trainer_ops_results_idx;
CREATE INDEX IF NOT EXISTS grad_trainer_ops_expiring_results_idx
  ON grad_trainer_ops (finished_at)
  WHERE result_key IS NOT NULL
    OR (result IS NOT NULL AND type IN ('forward', 'sample', 'render'));
