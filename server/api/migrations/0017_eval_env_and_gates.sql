-- Eval phase 2: client-driven environment evals (mode='env', status='awaiting_outputs'),
-- trajectory storage (inline JSONB or S3 key), worker-side judging of stored outputs,
-- baseline_eval pairing and server-side regression gates.

ALTER TABLE grad_jobs DROP CONSTRAINT IF EXISTS grad_jobs_status_check;
ALTER TABLE grad_jobs ADD CONSTRAINT grad_jobs_status_check CHECK (status IN (
  'queued', 'running', 'awaiting_outputs', 'awaiting_scores', 'completed', 'failed', 'cancelled',
  'stopped_budget', 'stopped_balance', 'parked')) NOT VALID;
ALTER TABLE grad_jobs VALIDATE CONSTRAINT grad_jobs_status_check;

CREATE INDEX IF NOT EXISTS grad_jobs_awaiting_outputs_idx
  ON grad_jobs (updated_at) WHERE status = 'awaiting_outputs';

ALTER TABLE grad_evals DROP CONSTRAINT IF EXISTS grad_evals_mode_check;
ALTER TABLE grad_evals ADD CONSTRAINT grad_evals_mode_check
  CHECK (mode IN ('eval', 'score', 'env')) NOT VALID;
ALTER TABLE grad_evals VALIDATE CONSTRAINT grad_evals_mode_check;

ALTER TABLE grad_evals
  ADD COLUMN IF NOT EXISTS env JSONB,
  ADD COLUMN IF NOT EXISTS baseline_eval JSONB,
  ADD COLUMN IF NOT EXISTS gate JSONB,
  ADD COLUMN IF NOT EXISTS last_output_at TIMESTAMPTZ;

ALTER TABLE grad_eval_outputs
  ADD COLUMN IF NOT EXISTS trajectory JSONB,
  ADD COLUMN IF NOT EXISTS trajectory_key TEXT,
  -- Worker attempt that ran judge items over this stored env-eval output (idempotency + billing).
  ADD COLUMN IF NOT EXISTS judge_attempt INTEGER,
  ADD COLUMN IF NOT EXISTS judge_tokens INTEGER NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS judge_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0;
