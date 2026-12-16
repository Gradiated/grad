-- online-index: grad_jobs_dataset_fold_history_idx grad_jobs
-- Recovery backs off failed folds and claims resume completed checkpoints.
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_jobs_dataset_fold_history_idx
  ON grad_jobs ((payload->>'dataset_id'), status, finished_at DESC)
  WHERE kind = 'dataset' AND payload->>'op' = 'fold' AND status IN ('failed', 'completed');
