-- online-index: grad_jobs_project grad_jobs
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_jobs_project ON grad_jobs
    (workspace_id, project_id) WHERE project_id IS NOT NULL;
