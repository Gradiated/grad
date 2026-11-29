-- Trainer phase 2 (docs/TRAINER_API.md): snapshots and the sample lane.
--
-- An op is on the train lane (seq-ordered, as before) or the sample lane
-- (samples from a snapshot: no seq, idempotent on the client's key, a
-- deadline, batched by generation config). A snapshot is a frozen copy of the
-- adapter, taken by a train-lane `snapshot` op and named by its seq; its row
-- says whether it is pending (op not run), live (on the worker and in its
-- saved states) or released.

-- Sample-lane ops have no seq: the seq key becomes a unique index (NULLs are
-- distinct) and the id the key.
ALTER TABLE grad_trainer_ops DROP CONSTRAINT IF EXISTS grad_trainer_ops_pkey;
ALTER TABLE grad_trainer_ops ALTER COLUMN seq DROP NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS grad_trainer_ops_seq_idx ON grad_trainer_ops (trainer_id, seq);

ALTER TABLE grad_trainer_ops
  ADD COLUMN IF NOT EXISTS lane TEXT NOT NULL DEFAULT 'train',
  -- The snapshot a sample-lane op samples (or null).
  ADD COLUMN IF NOT EXISTS snapshot_seq INTEGER,
  -- The client's idempotency key of a sample-lane op (the wire's request_key;
  -- request_key here is the large request's storage key).
  ADD COLUMN IF NOT EXISTS client_key TEXT,
  -- Ops sharing a sample_key batch into one generate (null: a seeded op, alone).
  ADD COLUMN IF NOT EXISTS sample_key TEXT,
  -- A queued sample-lane op past this fails deadline_exceeded, unrun.
  ADD COLUMN IF NOT EXISTS deadline_at TIMESTAMPTZ,
  -- Worker compute time (a sample batch's, on each of its ops).
  ADD COLUMN IF NOT EXISTS compute_ms INTEGER,
  -- Insertion order: the sample lane is FIFO even for ops created in the same millisecond.
  ADD COLUMN IF NOT EXISTS queue_order BIGINT GENERATED ALWAYS AS IDENTITY;
ALTER TABLE grad_trainer_ops DROP CONSTRAINT IF EXISTS grad_trainer_ops_lane_check;
ALTER TABLE grad_trainer_ops ADD CONSTRAINT grad_trainer_ops_lane_check CHECK (
  (lane = 'train' AND seq IS NOT NULL) OR (lane = 'sample' AND seq IS NULL AND snapshot_seq IS NOT NULL)
) NOT VALID;
ALTER TABLE grad_trainer_ops VALIDATE CONSTRAINT grad_trainer_ops_lane_check;
ALTER TABLE grad_trainer_ops DROP CONSTRAINT IF EXISTS grad_trainer_ops_type_check;
ALTER TABLE grad_trainer_ops ADD CONSTRAINT grad_trainer_ops_type_check CHECK (type IN (
  'forward_backward', 'forward', 'optim_step', 'sample', 'save_state', 'export', 'render', 'snapshot')) NOT VALID;
ALTER TABLE grad_trainer_ops VALIDATE CONSTRAINT grad_trainer_ops_type_check;
CREATE UNIQUE INDEX IF NOT EXISTS grad_trainer_ops_client_key_idx
  ON grad_trainer_ops (trainer_id, client_key) WHERE lane = 'sample';
-- The sample claim (oldest first) and the deadline sweep.
CREATE INDEX IF NOT EXISTS grad_trainer_ops_sample_queue_idx
  ON grad_trainer_ops (trainer_id, queue_order) WHERE lane = 'sample' AND status = 'queued';
CREATE INDEX IF NOT EXISTS grad_trainer_ops_deadline_idx
  ON grad_trainer_ops (deadline_at) WHERE lane = 'sample' AND status = 'queued';

CREATE TABLE IF NOT EXISTS grad_trainer_snapshots (
  trainer_id TEXT NOT NULL REFERENCES grad_trainers (id) ON DELETE CASCADE,
  seq INTEGER NOT NULL CHECK (seq >= 1),
  -- The optimizer step it froze (null while pending).
  step INTEGER,
  status TEXT NOT NULL CHECK (status IN ('pending', 'live', 'released')),
  created_at TIMESTAMPTZ NOT NULL,
  last_sample_at TIMESTAMPTZ,
  released_at TIMESTAMPTZ,
  PRIMARY KEY (trainer_id, seq)
);
-- The idle sweep releases live snapshots snapshot_ttl_s after their last sample.
CREATE INDEX IF NOT EXISTS grad_trainer_snapshots_idle_idx
  ON grad_trainer_snapshots ((COALESCE(last_sample_at, created_at))) WHERE status = 'live';

ALTER TABLE grad_trainers
  ADD COLUMN IF NOT EXISTS max_snapshots INTEGER NOT NULL DEFAULT 4 CHECK (max_snapshots BETWEEN 1 AND 8),
  ADD COLUMN IF NOT EXISTS snapshot_ttl_s INTEGER NOT NULL DEFAULT 600 CHECK (snapshot_ttl_s > 0),
  -- Cumulative worker compute per lane and time loaded (utilization).
  ADD COLUMN IF NOT EXISTS train_ms BIGINT NOT NULL DEFAULT 0 CHECK (train_ms >= 0),
  ADD COLUMN IF NOT EXISTS sample_ms BIGINT NOT NULL DEFAULT 0 CHECK (sample_ms >= 0),
  ADD COLUMN IF NOT EXISTS ready_ms BIGINT NOT NULL DEFAULT 0 CHECK (ready_ms >= 0),
  -- Set while a worker holds it loaded (from ready to park, close or failure).
  ADD COLUMN IF NOT EXISTS ready_at TIMESTAMPTZ;
