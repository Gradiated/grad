-- online-index: grad_jobs_project_recent grad_jobs
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_jobs_project_recent ON grad_jobs (project_id,created_at DESC,id DESC) WHERE project_id IS NOT NULL;
