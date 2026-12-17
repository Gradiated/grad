-- A release decision must survive retries, including after the provider has
-- released the host. Ordinary credential rotation does not retire the host.
ALTER TABLE grad_worker_tokens ADD COLUMN IF NOT EXISTS retired_at TIMESTAMPTZ;
