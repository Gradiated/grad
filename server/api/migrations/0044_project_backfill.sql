INSERT INTO grad_projects(workspace_id,slug,name)
SELECT DISTINCT workspace_id,'default','Default' FROM grad_jobs
WHERE kind IN ('train','trainer') AND project_id IS NULL
ON CONFLICT DO NOTHING;

UPDATE grad_jobs j SET project_id=p.id FROM grad_projects p
WHERE p.workspace_id=j.workspace_id AND p.slug='default'
  AND j.kind IN ('train','trainer') AND j.project_id IS NULL;

ALTER TABLE grad_jobs ADD CONSTRAINT grad_training_has_project
    CHECK (kind NOT IN ('train','trainer') OR project_id IS NOT NULL) NOT VALID;
ALTER TABLE grad_jobs VALIDATE CONSTRAINT grad_training_has_project;
