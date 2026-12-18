-- online-index: grad_dataset_versions_base_fold_idx grad_dataset_versions
-- Bound the foreign-key check when a replaced checkpoint is retired.
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_dataset_versions_base_fold_idx
  ON grad_dataset_versions (base_fold) WHERE base_fold IS NOT NULL;
