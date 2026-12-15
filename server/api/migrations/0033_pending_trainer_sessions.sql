-- A first turn needs a fenced lease before there is history to retain.
-- Existing sessions (and writes by older servers) count as saved by default.
ALTER TABLE grad_endpoint_sessions ADD COLUMN pending BOOLEAN NOT NULL DEFAULT false;
