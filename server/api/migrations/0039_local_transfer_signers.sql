-- Earlier development builds used 0038 for three different transfer schemas.
-- Keep any existing verification keys so outstanding links remain usable.
-- Only public Ed25519 verification keys. No per-object or per-request rows.
CREATE TABLE IF NOT EXISTS grad_local_transfer_signers (
    public_key bytea PRIMARY KEY CHECK (octet_length(public_key) = 32),
    expires_at timestamptz NOT NULL
);
