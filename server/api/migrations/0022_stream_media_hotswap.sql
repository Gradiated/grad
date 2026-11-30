-- Phase 11 Wave 1B: content-addressed media uploads and hot-swap adapter /
-- media references on trainer ops. Streaming token deltas flow through
-- Redis/Valkey Streams (or an in-memory bus when REDIS_URL is unset), not PG.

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
