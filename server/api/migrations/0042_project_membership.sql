-- Grad owns the directory even when workspace identity comes from Cloud.
CREATE TABLE grad_projects (
    id text PRIMARY KEY DEFAULT 'prj_' || replace(gen_random_uuid()::text, '-', ''),
    workspace_id text NOT NULL,
    name text NOT NULL CHECK (char_length(name) BETWEEN 1 AND 200 AND name = btrim(name) AND name !~ '[[:cntrl:]]'),
    created_at timestamptz NOT NULL DEFAULT now(),
    idempotency_key text,
    UNIQUE (workspace_id, idempotency_key),
    UNIQUE (workspace_id, id)
);
CREATE UNIQUE INDEX grad_projects_name ON grad_projects (workspace_id, lower(name));

ALTER TABLE grad_jobs ADD COLUMN project_id text;
INSERT INTO grad_projects (workspace_id, name)
SELECT DISTINCT workspace_id, 'Default project' FROM grad_jobs WHERE kind IN ('train', 'trainer');
UPDATE grad_jobs j SET project_id = p.id FROM grad_projects p
WHERE j.workspace_id = p.workspace_id AND j.kind IN ('train', 'trainer');
ALTER TABLE grad_jobs
    ADD CONSTRAINT grad_job_project_required CHECK (kind NOT IN ('train', 'trainer') OR project_id IS NOT NULL),
    ADD CONSTRAINT grad_job_project_fk FOREIGN KEY (workspace_id, project_id) REFERENCES grad_projects(workspace_id, id);

-- There is no workspace table in standalone Grad. Bootstrap on first use.
-- The seed is an ordinary project. Never prefer it in a multi-project workspace.
CREATE FUNCTION grad_ensure_project(ws text) RETURNS void LANGUAGE sql AS $$
    INSERT INTO grad_projects (workspace_id, name)
    SELECT ws, 'Default project' WHERE NOT EXISTS (SELECT FROM grad_projects WHERE workspace_id = ws)
    ON CONFLICT DO NOTHING
$$;

-- Resolve omitted selections inside the job transaction, including inserts
-- from older writers during rolling upgrades. Failed jobs leave no seed.
CREATE FUNCTION grad_seed_job_project() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM grad_ensure_project(NEW.workspace_id);
    SELECT min(id) INTO NEW.project_id FROM grad_projects
    WHERE workspace_id = NEW.workspace_id HAVING count(*) = 1;
    IF NEW.project_id IS NULL THEN
        RAISE EXCEPTION 'Select a project before creating a run or trainer.' USING ERRCODE = 'GR001';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER grad_seed_job_project BEFORE INSERT ON grad_jobs
    FOR EACH ROW WHEN (NEW.kind IN ('train', 'trainer') AND NEW.project_id IS NULL)
    EXECUTE FUNCTION grad_seed_job_project();

-- Capture lineage at creation. Promotion inherits the checkpoint's origin even
-- after a move. A workspace upload or import has no producing project.
ALTER TABLE grad_artifacts ADD COLUMN source_project_id text,
    ADD CONSTRAINT grad_artifact_source_project_fk FOREIGN KEY (workspace_id, source_project_id)
        REFERENCES grad_projects(workspace_id, id);
UPDATE grad_artifacts a SET source_project_id = j.project_id FROM grad_jobs j
WHERE a.workspace_id = j.workspace_id AND j.id = coalesce(a.run_id, a.trainer_id,
    CASE WHEN a.manifest #>> '{provenance,source}' = 'trainer' THEN a.manifest #>> '{provenance,trainer_id}' END);

CREATE FUNCTION grad_capture_source_project() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.source_id IS NOT NULL THEN
        SELECT source_project_id INTO NEW.source_project_id FROM grad_artifacts
        WHERE workspace_id = NEW.workspace_id AND id = NEW.source_id;
    ELSE
        SELECT project_id INTO NEW.source_project_id FROM grad_jobs
        WHERE workspace_id = NEW.workspace_id AND id = coalesce(NEW.run_id, NEW.trainer_id,
            CASE WHEN NEW.manifest #>> '{provenance,source}' = 'trainer' THEN NEW.manifest #>> '{provenance,trainer_id}' END);
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER grad_capture_source_project BEFORE INSERT ON grad_artifacts
    FOR EACH ROW EXECUTE FUNCTION grad_capture_source_project();
