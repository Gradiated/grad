-- online-index: grad_dataset_expiry grad_datasets
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_dataset_expiry ON grad_datasets
    (workspace_id, updated_at);
