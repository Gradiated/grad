-- Several keys can refer to one content-deduplicated import. Reserve each
-- key and attach the winning job in the same transaction.
CREATE TABLE grad_dataset_import_keys (
    workspace_id text NOT NULL,
    idempotency_key text NOT NULL,
    request_hash text NOT NULL,
    job_id text REFERENCES grad_jobs(id) ON DELETE CASCADE,
    PRIMARY KEY (workspace_id, idempotency_key)
);
CREATE INDEX grad_dataset_import_keys_job ON grad_dataset_import_keys(job_id);

-- Apply the metadata together with the readable version.
ALTER TABLE grad_dataset_versions ADD COLUMN import_metadata jsonb;
