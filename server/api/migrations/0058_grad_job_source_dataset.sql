-- online-index: grad_job_source_dataset grad_jobs
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_job_source_dataset ON grad_jobs
    ((payload#>>'{params,source_dataset_id}')) WHERE payload#>>'{params,source_dataset_id}' IS NOT NULL;
