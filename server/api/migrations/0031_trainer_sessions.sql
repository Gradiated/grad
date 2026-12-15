-- Shared short-lived endpoint grants, trajectory history and stream replay.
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

CREATE TABLE grad_trainer_chunks (
  op_id TEXT NOT NULL REFERENCES grad_trainer_ops(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL CHECK (seq BETWEEN 1 AND 32768),
  chunk JSON NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (op_id, seq)
);
CREATE INDEX grad_trainer_chunks_expiry ON grad_trainer_chunks(created_at);
