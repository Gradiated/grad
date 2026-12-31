-- A legacy intent with an unknown bucket must be reconciled by an operator.
-- Never infer its target from the worker's current environment.
ALTER TABLE grad_version_purge ADD COLUMN bucket text NOT NULL DEFAULT '';
ALTER TABLE grad_version_purge DROP CONSTRAINT grad_version_purge_pkey,
    ADD PRIMARY KEY (bucket, key);
