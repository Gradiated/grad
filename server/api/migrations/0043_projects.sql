-- The trigger also covers old server replicas during a rolling upgrade.
CREATE TABLE grad_projects (
    id text PRIMARY KEY DEFAULT ('prj_' || left(replace(gen_random_uuid()::text, '-', ''), 24)),
    workspace_id text NOT NULL,
    slug text NOT NULL CHECK (slug ~ '^[a-z0-9][a-z0-9._-]{0,63}$'),
    name text NOT NULL CHECK (length(name) BETWEEN 1 AND 128),
    origin text,
    repository text,
    directory text,
    git_ref text,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (workspace_id, id),
    UNIQUE (workspace_id, slug)
);

ALTER TABLE grad_jobs ADD COLUMN project_id text,
    ADD CONSTRAINT grad_job_project FOREIGN KEY (workspace_id, project_id)
    REFERENCES grad_projects(workspace_id, id);

CREATE FUNCTION grad_assign_default_project() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    SELECT id INTO NEW.project_id FROM grad_projects
    WHERE workspace_id=NEW.workspace_id AND slug='default';
    IF NEW.project_id IS NULL THEN
        INSERT INTO grad_projects(workspace_id, slug, name)
        VALUES(NEW.workspace_id,'default','Default')
        ON CONFLICT (workspace_id,slug) DO UPDATE SET slug=excluded.slug
        RETURNING id INTO NEW.project_id;
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER grad_assign_default_project BEFORE INSERT ON grad_jobs
    FOR EACH ROW WHEN (NEW.kind IN ('train','trainer') AND NEW.project_id IS NULL)
    EXECUTE FUNCTION grad_assign_default_project();

-- Private immutable inputs live outside the job payload handed to workers.
CREATE TABLE grad_run_inputs (
    job_id text PRIMARY KEY REFERENCES grad_jobs(id) ON DELETE CASCADE,
    launch jsonb NOT NULL CHECK (octet_length(launch::text) <= 1048576)
);
