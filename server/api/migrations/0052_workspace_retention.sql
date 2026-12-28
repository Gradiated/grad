-- Keep the ALTERs for grad_runs, grad_jobs and grad_evals in separate migrations
-- (0052–0054) so a concurrent job submission can finish inserting its run or evaluation.
ALTER TABLE grad_runs ADD COLUMN deleted_dataset_id text,
  DROP CONSTRAINT grad_device_input,
  ADD CONSTRAINT grad_device_input CHECK (
    dataset_id IS NOT NULL OR deleted_dataset_id IS NOT NULL OR
    (dataset_version=0 AND dataset_name='local' AND price_per_million_tokens=0)
  ) NOT VALID;
CREATE TABLE grad_content_cleanup (
  key text PRIMARY KEY,
  queued_at timestamptz NOT NULL DEFAULT now(),
  missing_since timestamptz
);
CREATE INDEX grad_content_cleanup_queue ON grad_content_cleanup(queued_at);
