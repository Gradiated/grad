-- Checkpoint TTLs on trainers (for autosave/park checkpoints) and tombstone
-- expiry tracking on trainer checkpoints so expired checkpoints return
-- 410 checkpoint_expired instead of 404 after their S3 state blob is swept.

ALTER TABLE grad_trainers
  ADD COLUMN IF NOT EXISTS checkpoint_ttl_s INTEGER
    CHECK (checkpoint_ttl_s >= 300 AND checkpoint_ttl_s <= 7776000);

ALTER TABLE grad_artifacts
  ADD COLUMN IF NOT EXISTS expired_at TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS grad_artifacts_trainer_expired_sweep_idx
  ON grad_artifacts (expires_at)
  WHERE kind = 'checkpoint'
    AND trainer_id IS NOT NULL
    AND expires_at IS NOT NULL
    AND expired_at IS NULL;
