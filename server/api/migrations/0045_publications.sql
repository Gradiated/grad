-- A viewer gets a live allowlisted projection only. A publisher opts in
-- separately to a particular immutable checkpoint and reviewed launch.
CREATE TABLE grad_publications (
    id text PRIMARY KEY,
    workspace_id text NOT NULL,
    run_ids text[] NOT NULL CHECK (cardinality(run_ids) BETWEEN 1 AND 8),
    project_id text NOT NULL,
    checkpoint_id text,
    checkpoint_metadata jsonb,
    parent_publication text REFERENCES grad_publications(id),
    final_artifact text,
    listed boolean NOT NULL DEFAULT false,
    actor text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    revoked_at timestamptz,
    revoked_by text,
    FOREIGN KEY (workspace_id,project_id) REFERENCES grad_projects(workspace_id,id),
    FOREIGN KEY (workspace_id,checkpoint_id) REFERENCES grad_artifacts(workspace_id,id),
    FOREIGN KEY (workspace_id,final_artifact) REFERENCES grad_artifacts(workspace_id,id),
    CHECK (checkpoint_id IS NULL OR cardinality(run_ids)=1)
);
CREATE INDEX grad_publications_live ON grad_publications(project_id) WHERE revoked_at IS NULL;
CREATE TABLE grad_fork_grants (
    workspace_id text NOT NULL,
    project_id text NOT NULL,
    publication_id text REFERENCES grad_publications(id),
    checkpoint_id text NOT NULL,
    final_artifact text,
    actor text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id,publication_id),
    UNIQUE (workspace_id,checkpoint_id),
    FOREIGN KEY (workspace_id,project_id) REFERENCES grad_projects(workspace_id,id),
    FOREIGN KEY (workspace_id,checkpoint_id) REFERENCES grad_artifacts(workspace_id,id)
);

-- Only the self-hosted archive importer may mark an unowned state as resumable.
ALTER TABLE grad_artifacts ADD COLUMN imported_state boolean NOT NULL DEFAULT false;

-- Small receipts only, never source, state archives or bearer headers.
CREATE TABLE grad_project_receipts (
    workspace_id text NOT NULL,
    request_key text NOT NULL,
    request_hash text NOT NULL,
    result jsonb,
    PRIMARY KEY (workspace_id,request_key)
);
