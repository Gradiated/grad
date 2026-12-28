ALTER TABLE grad_runs ADD COLUMN deleted_dataset_id text,
  DROP CONSTRAINT grad_device_input,
  ADD CONSTRAINT grad_device_input CHECK (
    dataset_id IS NOT NULL OR deleted_dataset_id IS NOT NULL OR
    (dataset_version=0 AND dataset_name='local' AND price_per_million_tokens=0)
  ) NOT VALID;
CREATE TABLE grad_content_cleanup (
  key text PRIMARY KEY,
  queued_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX grad_content_cleanup_queue ON grad_content_cleanup(queued_at);

ALTER TABLE grad_jobs ADD COLUMN input_expired boolean NOT NULL DEFAULT false,
  ADD CONSTRAINT grad_no_expired_input CHECK (NOT input_expired OR status NOT IN ('queued','running')) NOT VALID;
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
