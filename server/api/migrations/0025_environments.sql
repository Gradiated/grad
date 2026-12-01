-- Remote environments registry and server-side remote environment evaluations.

CREATE TABLE IF NOT EXISTS grad_environments (
  id TEXT PRIMARY KEY,
  workspace_id TEXT NOT NULL,
  name TEXT NOT NULL,
  version TEXT NOT NULL,
  format TEXT NOT NULL CHECK (format IN ('harbor', 'sandbox')),
  bundle_key TEXT NOT NULL,
  bundle_sha256 TEXT NOT NULL,
  bundle_bytes BIGINT NOT NULL CHECK (bundle_bytes >= 0),
  task_count INTEGER NOT NULL CHECK (task_count >= 0),
  tasks_meta JSONB NOT NULL DEFAULT '[]'::jsonb,
  default_spec JSONB NOT NULL DEFAULT '{}'::jsonb,
  requires_compose BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  deleted_at TIMESTAMPTZ
);

CREATE UNIQUE INDEX IF NOT EXISTS grad_environments_ws_name_version_idx
  ON grad_environments (workspace_id, name, version)
  WHERE deleted_at IS NULL;

CREATE INDEX IF NOT EXISTS grad_environments_ws_created_idx
  ON grad_environments (workspace_id, created_at DESC, id COLLATE "C" DESC)
  WHERE deleted_at IS NULL;

CREATE INDEX IF NOT EXISTS grad_environments_bundle_key_idx
  ON grad_environments (bundle_key);

ALTER TABLE grad_evals
  ADD COLUMN IF NOT EXISTS environment_id TEXT REFERENCES grad_environments (id),
  ADD COLUMN IF NOT EXISTS environment_ref TEXT,
  ADD COLUMN IF NOT EXISTS environment_options JSONB;

ALTER TABLE grad_evals
  ALTER COLUMN dataset_id DROP NOT NULL,
  ALTER COLUMN dataset_name DROP NOT NULL,
  ALTER COLUMN dataset_version DROP NOT NULL;

ALTER TABLE grad_evals DROP CONSTRAINT IF EXISTS grad_evals_mode_check;
ALTER TABLE grad_evals ADD CONSTRAINT grad_evals_mode_check
  CHECK (mode IN ('eval', 'score', 'env', 'remote_env')) NOT VALID;
ALTER TABLE grad_evals VALIDATE CONSTRAINT grad_evals_mode_check;
