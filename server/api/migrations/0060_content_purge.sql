-- Only the isolated, opt-in S3 worker consumes these intents. No payloads.
CREATE TABLE grad_deleted_datasets (
    id text PRIMARY KEY,
    workspace_id text NOT NULL,
    deleted_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE grad_version_purge (
    key text PRIMARY KEY,
    queued_at timestamptz NOT NULL DEFAULT now(),
    retry_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX grad_version_purge_due ON grad_version_purge(retry_at);
-- Recheck the scan cutoff after a crash, including a lost S3 delete response.
ALTER TABLE grad_content_cleanup ADD COLUMN orphan_before bigint;
