-- Shared short-lived endpoint grants and trajectory history.
-- Token material is never persisted. Workspace is inherited from the trainer.
CREATE TABLE grad_endpoint_grants (
  token_hash BYTEA PRIMARY KEY CHECK (octet_length(token_hash) = 32),
  trainer_id TEXT NOT NULL REFERENCES grad_trainers(id) ON DELETE CASCADE,
  snapshot_seq INTEGER,
  thinking TEXT NOT NULL CHECK (thinking IN ('auto', 'on', 'off')),
  preserve_thinking BOOLEAN NOT NULL,
  expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX grad_endpoint_grants_expiry ON grad_endpoint_grants(expires_at);
CREATE INDEX grad_endpoint_grants_trainer ON grad_endpoint_grants(trainer_id);

-- Lease the individual conversation, not a DB connection, while generating.
CREATE TABLE grad_endpoint_sessions (
  trainer_id TEXT NOT NULL REFERENCES grad_trainers(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  trajectories JSON NOT NULL DEFAULT '[]',
  lease_owner TEXT,
  lease_expires_at TIMESTAMPTZ,
  expires_at TIMESTAMPTZ NOT NULL,
  PRIMARY KEY (trainer_id, name)
);
CREATE INDEX grad_endpoint_sessions_expiry ON grad_endpoint_sessions(expires_at);
