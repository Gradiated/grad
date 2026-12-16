-- Only the caller holds the bearer token. No signing material is persisted.
CREATE TABLE grad_local_transfers (
    digest text PRIMARY KEY,
    grant_data jsonb NOT NULL,
    expires_at timestamptz NOT NULL
);
CREATE INDEX grad_local_transfers_expiry ON grad_local_transfers (expires_at);
