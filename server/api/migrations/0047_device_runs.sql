-- A local snapshot has no workspace dataset. Keep the FK for every managed
-- snapshot. The zero version is reserved for an unpublished local input.
ALTER TABLE grad_runs ALTER COLUMN dataset_id DROP NOT NULL;
ALTER TABLE grad_runs ADD CONSTRAINT grad_device_input
  CHECK (dataset_id IS NOT NULL OR (dataset_version=0 AND dataset_name='local' AND price_per_million_tokens=0));

-- Keep this invariant even during a rolling upgrade. A report can never
-- become a queued or leased job, including through an older resume handler.
ALTER TABLE grad_jobs ADD CONSTRAINT grad_device_observation
  CHECK (payload->>'executor' IS DISTINCT FROM 'device' OR
         (kind='train' AND status IN ('running','completed','failed','cancelled')
           AND worker_id IS NULL AND worker_key IS NULL AND lease_expires_at IS NULL
           AND attempt=1 AND max_attempts=1));
