-- Phase 11 Wave 1B: sample streaming chunks, content-addressed media uploads,
-- and hot-swap adapter / media references on trainer ops.

CREATE TABLE IF NOT EXISTS grad_trainer_op_chunks (
  trainer_id TEXT NOT NULL REFERENCES grad_trainers (id) ON DELETE CASCADE,
  op_id TEXT NOT NULL REFERENCES grad_trainer_ops (id) ON DELETE CASCADE,
  seq INTEGER NOT NULL CHECK (seq >= 1),
  payload JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL,
  PRIMARY KEY (op_id, seq)
);
CREATE INDEX IF NOT EXISTS grad_trainer_op_chunks_created_idx
  ON grad_trainer_op_chunks (created_at);

CREATE OR REPLACE FUNCTION grad_notify_trainer_chunk() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_notify('grad_trainers', NEW.trainer_id);
  RETURN NULL;
END $$;

DROP TRIGGER IF EXISTS grad_trainer_op_chunks_notify ON grad_trainer_op_chunks;
CREATE TRIGGER grad_trainer_op_chunks_notify AFTER INSERT ON grad_trainer_op_chunks
  FOR EACH ROW EXECUTE FUNCTION grad_notify_trainer_chunk();

CREATE TABLE IF NOT EXISTS grad_media (
  id TEXT PRIMARY KEY,
  workspace_id TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('image', 'audio')),
  mime TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  size_bytes BIGINT NOT NULL CHECK (size_bytes > 0),
  storage_key TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS grad_media_workspace_sha256_idx
  ON grad_media (workspace_id, sha256);
CREATE INDEX IF NOT EXISTS grad_media_storage_key_idx
  ON grad_media (storage_key);

ALTER TABLE grad_trainer_ops
  ADD COLUMN IF NOT EXISTS media_ids TEXT[],
  ADD COLUMN IF NOT EXISTS adapter_ref JSONB;
