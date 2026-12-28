-- online-index: grad_job_input_dataset grad_jobs
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_job_input_dataset ON grad_jobs
    ((payload->>'dataset_id')) WHERE payload ? 'dataset_id';
