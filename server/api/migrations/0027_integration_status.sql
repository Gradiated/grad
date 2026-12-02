-- Integration statuses take the main API's vocabulary: untested -> pending,
-- ok -> active (failing stays). Expand-only: the CHECK widens to both sets,
-- so the release still serving during the upgrade (which writes untested
-- and ok) keeps working; a later release narrows it.
ALTER TABLE grad_integrations DROP CONSTRAINT IF EXISTS grad_integrations_status_check;
ALTER TABLE grad_integrations ADD CONSTRAINT grad_integrations_status_check
  CHECK (status IN ('pending', 'active', 'failing', 'untested', 'ok'));
ALTER TABLE grad_integrations ALTER COLUMN status SET DEFAULT 'pending';

UPDATE grad_integrations SET status = 'pending' WHERE status = 'untested';
UPDATE grad_integrations SET status = 'active' WHERE status = 'ok';
