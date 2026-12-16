-- online-index: grad_dataset_versions_delta_fold_idx grad_dataset_versions
-- Bound the foreign-key check when a replaced checkpoint is retired.
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_dataset_versions_delta_fold_idx
  ON grad_dataset_versions (delta_fold) WHERE delta_fold IS NOT NULL;
