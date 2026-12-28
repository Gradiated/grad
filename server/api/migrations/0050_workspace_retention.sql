ALTER TABLE grad_runs ADD COLUMN deleted_dataset_id text,
  DROP CONSTRAINT grad_device_input,
  ADD CONSTRAINT grad_device_input CHECK (
    dataset_id IS NOT NULL OR deleted_dataset_id IS NOT NULL OR
    (dataset_version=0 AND dataset_name='local' AND price_per_million_tokens=0)
  );
CREATE TABLE grad_content_cleanup (
  key text PRIMARY KEY,
  queued_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX grad_content_cleanup_queue ON grad_content_cleanup(queued_at);
CREATE INDEX grad_dataset_expiry ON grad_datasets(workspace_id, updated_at);
CREATE INDEX grad_eval_expiry ON grad_jobs(workspace_id, finished_at) WHERE kind='eval';
