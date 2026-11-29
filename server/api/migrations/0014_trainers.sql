-- Interactive trainers (docs/TRAINER_API.md). A trainer is a job of kind
-- 'trainer' on the one queue: a GPU worker claims it, loads the base and the
-- LoRA, and runs its ops in seq order. A trainer idle past its timeout parks:
-- its job status is 'parked' (its state saved, no worker, not claimable) until
-- the next op queues it again.

-- Wider checks (expansion only). NOT VALID then VALIDATE: the add takes a
-- brief lock and validation scans without blocking writes.
ALTER TABLE grad_jobs DROP CONSTRAINT IF EXISTS grad_jobs_kind_check;
ALTER TABLE grad_jobs ADD CONSTRAINT grad_jobs_kind_check
  CHECK (kind IN ('train', 'import', 'eval', 'trainer')) NOT VALID;
ALTER TABLE grad_jobs VALIDATE CONSTRAINT grad_jobs_kind_check;
ALTER TABLE grad_jobs DROP CONSTRAINT IF EXISTS grad_jobs_status_check;
ALTER TABLE grad_jobs ADD CONSTRAINT grad_jobs_status_check CHECK (status IN (
  'queued', 'running', 'awaiting_scores', 'completed', 'failed', 'cancelled', 'stopped_budget',
  'stopped_balance', 'parked')) NOT VALID;
ALTER TABLE grad_jobs VALIDATE CONSTRAINT grad_jobs_status_check;
ALTER TABLE grad_usage DROP CONSTRAINT IF EXISTS grad_usage_kind_check;
ALTER TABLE grad_usage ADD CONSTRAINT grad_usage_kind_check
  CHECK (kind IN ('run', 'eval', 'trainer')) NOT VALID;
ALTER TABLE grad_usage VALIDATE CONSTRAINT grad_usage_kind_check;

CREATE TABLE IF NOT EXISTS grad_trainers (
  id TEXT PRIMARY KEY REFERENCES grad_jobs (id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  model TEXT NOT NULL,
  adapter JSONB NOT NULL,
  -- Optimizer steps taken (as of the last finished op).
  step INTEGER NOT NULL DEFAULT 0 CHECK (step >= 0),
  -- Billed so far (one usage row per op that processed tokens).
  tokens BIGINT NOT NULL DEFAULT 0 CHECK (tokens >= 0),
  cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (cost_usd >= 0),
  max_cost_usd DOUBLE PRECISION NOT NULL CHECK (max_cost_usd > 0),
  idle_timeout_s INTEGER NOT NULL CHECK (idle_timeout_s > 0),
  -- Save the state every N optimizer steps (null: never).
  autosave_every INTEGER CHECK (autosave_every > 0),
  max_seq_len INTEGER NOT NULL CHECK (max_seq_len > 0),
  price_per_million_tokens DOUBLE PRECISION NOT NULL,
  price_version TEXT,
  from_artifact_id TEXT,
  from_checkpoint_id TEXT,
  -- What the next claim resumes: the latest saved state (a save_state, a park
  -- or from_checkpoint). Null: start from the base (or from_artifact).
  state_checkpoint_id TEXT,
  -- What the worker reported once loaded: tokenizer, template, stop token ids.
  info JSONB,
  -- The attempt that reported ready (a claim's attempt is loading until then).
  ready_attempt INTEGER NOT NULL DEFAULT 0,
  -- Ops created so far: the next op must carry seq next_seq + 1 (checked under this row's lock).
  next_seq INTEGER NOT NULL DEFAULT 0 CHECK (next_seq >= 0),
  -- The last op that finished done: what a state saved now has applied.
  applied_seq INTEGER NOT NULL DEFAULT 0 CHECK (applied_seq >= 0),
  -- Set by close: ops up to this seq still run, later ones are refused.
  close_seq INTEGER,
  last_op_at TIMESTAMPTZ,
  parked_at TIMESTAMPTZ,
  closed_at TIMESTAMPTZ
);

-- Ops: the client's futures, run in seq order. A request or result over 256
-- KiB (per-token tensors) is an object in storage (request_key, result_key),
-- never a row: an RL batch is megabytes. json, not jsonb: never queried.
CREATE TABLE IF NOT EXISTS grad_trainer_ops (
  trainer_id TEXT NOT NULL REFERENCES grad_trainers (id) ON DELETE CASCADE,
  seq INTEGER NOT NULL CHECK (seq >= 1),
  id TEXT NOT NULL UNIQUE,
  type TEXT NOT NULL CHECK (type IN (
    'forward_backward', 'forward', 'optim_step', 'sample', 'save_state', 'export', 'render')),
  status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
  request JSON,
  request_key TEXT,
  result JSON,
  result_key TEXT,
  error JSONB,
  -- Worst-case tokens (the budget reservation while it is pending), then the real ones.
  max_tokens BIGINT NOT NULL DEFAULT 0 CHECK (max_tokens >= 0),
  tokens BIGINT NOT NULL DEFAULT 0 CHECK (tokens >= 0),
  cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (cost_usd >= 0),
  attempt INTEGER,
  -- A resend of the same seq with the same body returns this op.
  request_hash TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL,
  started_at TIMESTAMPTZ,
  finished_at TIMESTAMPTZ,
  PRIMARY KEY (trainer_id, seq)
);
CREATE INDEX IF NOT EXISTS grad_trainer_ops_pending_idx
  ON grad_trainer_ops (trainer_id, seq) WHERE status IN ('queued', 'running');
CREATE INDEX IF NOT EXISTS grad_trainer_ops_results_idx
  ON grad_trainer_ops (finished_at) WHERE result_key IS NOT NULL;
-- The orphaned-blob sweep keeps the payload objects a row still names.
CREATE INDEX IF NOT EXISTS grad_trainer_ops_request_key_idx
  ON grad_trainer_ops (request_key) WHERE request_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS grad_trainer_ops_result_key_idx
  ON grad_trainer_ops (result_key) WHERE result_key IS NOT NULL;

-- Trainer checkpoints (save_state, parks, autosaves, close) live in the
-- checkpoint registry next to runs' (run_id null), one per (trainer, the last
-- op seq it applied).
ALTER TABLE grad_artifacts ADD COLUMN IF NOT EXISTS trainer_id TEXT
  REFERENCES grad_trainers (id) ON DELETE SET NULL;
ALTER TABLE grad_artifacts ADD COLUMN IF NOT EXISTS trainer_seq INTEGER;
CREATE UNIQUE INDEX IF NOT EXISTS grad_artifacts_trainer_checkpoint_idx
  ON grad_artifacts (trainer_id, trainer_seq) WHERE kind = 'checkpoint' AND trainer_id IS NOT NULL;

-- Long-polls (a worker waiting for its next op, a client for an op's result)
-- wake on these: one LISTEN per replica (services/trainer-signals.ts).
CREATE OR REPLACE FUNCTION grad_notify_trainer_op() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_notify('grad_trainers', NEW.trainer_id);
  RETURN NULL;
END $$;

CREATE OR REPLACE FUNCTION grad_notify_trainer() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_notify('grad_trainers', NEW.id);
  RETURN NULL;
END $$;

DROP TRIGGER IF EXISTS grad_trainer_ops_notify ON grad_trainer_ops;
CREATE TRIGGER grad_trainer_ops_notify AFTER INSERT OR UPDATE OF status ON grad_trainer_ops
  FOR EACH ROW EXECUTE FUNCTION grad_notify_trainer_op();

DROP TRIGGER IF EXISTS grad_trainers_notify ON grad_trainers;
CREATE TRIGGER grad_trainers_notify AFTER UPDATE OF close_seq ON grad_trainers
  FOR EACH ROW EXECUTE FUNCTION grad_notify_trainer();

-- Parked trainers 7 days past their last op close (maintenance).
CREATE INDEX IF NOT EXISTS grad_trainers_parked_idx
  ON grad_trainers (last_op_at) WHERE parked_at IS NOT NULL AND closed_at IS NULL;
