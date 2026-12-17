-- Older replicas may still register parts during a rolling upgrade.
ALTER TABLE grad_dataset_parts ADD COLUMN import_validated boolean NOT NULL DEFAULT false;
