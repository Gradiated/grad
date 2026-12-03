-- A finished router or decision run's held-out examples with predictions (at most 500,
-- bounded by the trainer; docs/RUN_REPORTS.md). Kept apart from grad_runs so listing
-- and reading runs never loads them.
CREATE TABLE grad_run_examples (
  run_id TEXT PRIMARY KEY REFERENCES grad_runs (id) ON DELETE CASCADE,
  examples JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
