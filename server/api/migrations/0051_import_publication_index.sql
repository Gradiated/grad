-- online-index: grad_jobs_import_publication_idx grad_jobs
-- A reset can supersede an inline import that shares a pushed version.
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_jobs_import_publication_idx
  ON grad_jobs ((payload->>'dataset_id'), (payload->>'dataset_version'))
  WHERE kind = 'import' AND status = 'completed';
