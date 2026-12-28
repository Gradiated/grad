-- online-index: grad_eval_expiry grad_jobs
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_eval_expiry ON grad_jobs
    (workspace_id, finished_at) WHERE kind='eval';
