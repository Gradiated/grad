ALTER TABLE grad_media ADD COLUMN last_upload_at timestamptz;
CREATE TABLE grad_deleted_media (
    workspace_id text NOT NULL,
    sha256 text NOT NULL,
    PRIMARY KEY (workspace_id, sha256)
);
