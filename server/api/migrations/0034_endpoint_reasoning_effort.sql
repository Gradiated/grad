-- Existing grants keep the model template's default effort.
ALTER TABLE grad_endpoint_grants ADD COLUMN reasoning_effort TEXT
  CHECK (reasoning_effort IN ('low', 'medium', 'xhigh'));
