ALTER TABLE grad_jobs ADD COLUMN input_expired boolean NOT NULL DEFAULT false,
  ADD CONSTRAINT grad_no_expired_input CHECK (NOT input_expired OR status NOT IN ('queued','running')) NOT VALID;
