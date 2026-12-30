ALTER TABLE grad_evals ADD COLUMN outputs_expired boolean NOT NULL DEFAULT false,
  ADD COLUMN writeback_superseded boolean NOT NULL DEFAULT false;

-- Dataset consumers use either a relational reference or an import/export payload.
CREATE VIEW grad_dataset_consumers AS
SELECT c.dataset_id, j.id, j.workspace_id,
       CASE WHEN j.status IN ('queued','running','awaiting_scores','awaiting_outputs')
            THEN 'infinity'::timestamptz ELSE coalesce(j.finished_at,j.updated_at) END AS last_use
FROM grad_jobs j JOIN (
  SELECT dataset_id, id FROM grad_runs WHERE dataset_id IS NOT NULL
  UNION ALL SELECT dataset_id, id FROM grad_evals WHERE dataset_id IS NOT NULL
  UNION ALL SELECT payload->>'dataset_id', id FROM grad_jobs WHERE payload ? 'dataset_id'
  UNION ALL SELECT payload#>>'{params,source_dataset_id}', id FROM grad_jobs
    WHERE payload#>>'{params,source_dataset_id}' IS NOT NULL
) c USING (id);

CREATE VIEW grad_active_eval_inputs AS
  SELECT j.workspace_id, input.eval_id
  FROM grad_jobs j
  LEFT JOIN grad_runs r USING(id)
  LEFT JOIN grad_evals e USING(id)
  CROSS JOIN LATERAL (VALUES (j.waiting_on), (r.resolved_config->>'label_eval_id'), (e.baseline_eval->>'id')) input(eval_id)
  WHERE j.finished_at IS NULL AND input.eval_id IS NOT NULL;
