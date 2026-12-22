-- Keep project IDs and all memberships intact. Reserve existing slugs first,
-- then resolve collisions in creation order within each workspace.
ALTER TABLE grad_projects DROP COLUMN idempotency_key;
DROP INDEX grad_projects_name;
CREATE UNIQUE INDEX grad_projects_name ON grad_projects (workspace_id, name);

DO $$
DECLARE
    p record;
    base text;
    slug text;
    n integer;
BEGIN
    FOR p IN SELECT id, workspace_id, name FROM grad_projects
        WHERE name COLLATE "C" !~ '^[a-z0-9]+(-[a-z0-9]+)*$'
        ORDER BY workspace_id, created_at, id
    LOOP
        base := trim(both '-' FROM regexp_replace(lower(p.name COLLATE "C"), '[^a-z0-9]+', '-', 'g'));
        base := coalesce(nullif(base, ''), 'project');
        slug := base;
        n := 1;
        WHILE EXISTS (SELECT FROM grad_projects WHERE workspace_id = p.workspace_id AND name = slug) LOOP
            n := n + 1;
            slug := rtrim(left(base, 199 - length(n::text)), '-') || '-' || n;
        END LOOP;
        UPDATE grad_projects SET name = slug WHERE id = p.id;
    END LOOP;
END $$;

ALTER TABLE grad_projects ADD CONSTRAINT grad_project_slug
    CHECK (name COLLATE "C" ~ '^[a-z0-9]+(-[a-z0-9]+)*$');

CREATE OR REPLACE FUNCTION grad_seed_job_project() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO grad_projects (workspace_id, name)
    SELECT NEW.workspace_id, 'default-project'
    WHERE NOT EXISTS (SELECT FROM grad_projects WHERE workspace_id = NEW.workspace_id)
    ON CONFLICT DO NOTHING RETURNING id INTO NEW.project_id;
    IF FOUND THEN
        RETURN NEW;
    END IF;

    -- Another first job may have won the insert. Older writers also omit the ID.
    SELECT min(id) INTO NEW.project_id FROM grad_projects
    WHERE workspace_id = NEW.workspace_id HAVING count(*) = 1;
    IF NEW.project_id IS NULL THEN
        RAISE EXCEPTION 'Select a project before creating a run or trainer.' USING ERRCODE = 'GR001';
    END IF;
    RETURN NEW;
END $$;

ALTER TABLE grad_artifacts RENAME COLUMN source_project_id TO project_id;
ALTER TABLE grad_artifacts RENAME CONSTRAINT grad_artifact_source_project_fk TO grad_artifact_project_fk;

CREATE OR REPLACE FUNCTION grad_capture_source_project() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.source_id IS NOT NULL THEN
        SELECT project_id INTO NEW.project_id FROM grad_artifacts
        WHERE workspace_id = NEW.workspace_id AND id = NEW.source_id;
    ELSE
        SELECT project_id INTO NEW.project_id FROM grad_jobs
        WHERE workspace_id = NEW.workspace_id AND id = coalesce(NEW.run_id, NEW.trainer_id,
            CASE WHEN NEW.manifest #>> '{provenance,source}' = 'trainer' THEN NEW.manifest #>> '{provenance,trainer_id}' END);
    END IF;
    RETURN NEW;
END $$;
