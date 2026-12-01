-- Optional total_steps progress hint on trainers, and client-logged trainer metrics.

ALTER TABLE grad_trainers
  ADD COLUMN IF NOT EXISTS total_steps INTEGER CHECK (total_steps IS NULL OR total_steps >= 1);

CREATE TABLE IF NOT EXISTS grad_trainer_metrics (
  seq BIGSERIAL PRIMARY KEY,
  trainer_id TEXT NOT NULL REFERENCES grad_trainers (id) ON DELETE CASCADE,
  step INTEGER NOT NULL CHECK (step >= 0),
  metrics JSONB NOT NULL,
  timestamp TIMESTAMPTZ NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS grad_trainer_metrics_trainer_seq_idx
  ON grad_trainer_metrics (trainer_id, seq DESC);
