CREATE TABLE grad_registered_workers (
    id text PRIMARY KEY,
    workspace_id text NOT NULL,
    owner text NOT NULL,
    name text NOT NULL,
    token_hash text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now(),
    last_seen_at timestamptz,
    revoked_at timestamptz
);
CREATE UNIQUE INDEX grad_worker_names ON grad_registered_workers(workspace_id,name) WHERE revoked_at IS NULL;

-- Fail closed during rolling upgrades even if an old scheduler tries to
-- lease a private run. Re-registering a name never retargets old runs.
ALTER TABLE grad_jobs ADD CONSTRAINT grad_private_assignment CHECK (
    payload->>'executor' IS DISTINCT FROM 'registered' OR
    (kind='train' AND payload->>'assignment' IS NOT NULL AND
     (status<>'running' OR worker_key IS NOT DISTINCT FROM 'registered:' || (payload->>'assignment')))
);
