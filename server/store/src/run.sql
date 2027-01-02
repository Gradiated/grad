SELECT jsonb_build_object(
    'id',j.id, 'project_id',j.project_id, 'workspace_id',j.workspace_id, 'name',r.name,
    'dataset_id',coalesce(r.dataset_id,r.deleted_dataset_id,'local:'||(j.payload->>'input')), 'dataset_name',r.dataset_name, 'dataset_version',r.dataset_version,
    'recipe_kind',r.recipe_kind, 'status',j.status,
    'resolved_config', (r.resolved_config - 'max_seq_len') ||
      CASE WHEN r.resolved_config ? 'loggers' THEN
        jsonb_build_object('loggers',ARRAY(SELECT item - 'integration_id' FROM jsonb_array_elements(r.resolved_config->'loggers') AS item))
      ELSE '{}'::jsonb END,
    'max_cost_usd',r.max_cost_usd, 'price_per_million_tokens',r.price_per_million_tokens,
    'tokens_processed',r.billed_tokens + r.attempt_tokens,
    'cost_usd', round((r.billed_tokens + r.attempt_tokens)::numeric * r.price_per_million_tokens::numeric / 1000000,6),
    'current_step',r.current_step, 'total_steps',r.total_steps, 'attempt',j.attempt, 'max_attempts',j.max_attempts,
    'phase',ph.payload->>'phase', 'phase_since',ph.created_at, 'last_interruption',it.event,
    'workers_online',NULL,'autoscaling',NULL,'queue_position',NULL,
    'queue_message',CASE WHEN j.status='queued' AND j.payload ? 'encrypted_resume' THEN j.last_error END,
    'min_gpu_memory_gb',j.min_gpu_memory_gb, 'latest_metric',r.latest_metric,
    'eval_report', CASE WHEN r.eval_report IS NOT NULL AND r.checkpoint_evals <> '[]'::jsonb
      THEN r.eval_report || jsonb_build_object('checkpoint_evals',r.checkpoint_evals) ELSE r.eval_report END,
    'checkpoint_evals',r.checkpoint_evals, 'artifact_id',r.artifact_id,
    'error',CASE WHEN j.status IN ('queued','cancelled') AND j.payload ? 'encrypted_resume' THEN NULL ELSE j.last_error END,
    'created_at',j.created_at, 'updated_at',j.updated_at, 'finished_at',j.finished_at
) || CASE WHEN j.payload->>'executor'='device' THEN jsonb_build_object('compute','local','dataset_sha256',j.payload->>'input','cancel_requested',j.status='running' AND (j.payload->>'cancel')::bool) WHEN j.payload->>'executor'='registered' THEN jsonb_build_object('compute',j.payload->>'compute') ELSE '{}'::jsonb END
FROM grad_jobs j JOIN grad_runs r USING (id)
LEFT JOIN LATERAL (
    SELECT payload,created_at FROM grad_job_events WHERE job_id=j.id AND type='phase' ORDER BY seq DESC LIMIT 1
) ph ON j.status IN ('queued','running') OR j.worker_id IS NOT NULL
LEFT JOIN LATERAL (
    SELECT jsonb_build_object(
        'attempt',attempt, 'reason',coalesce(payload->>'reason','lease_lost'), 'step',coalesce(payload->'step','0'),
        'resume_step',payload->'resume_step', 'at',created_at, 'message',coalesce(payload->>'message','')
    ) AS event FROM grad_job_events WHERE job_id=j.id AND type='attempt' AND key='interrupted' ORDER BY seq DESC LIMIT 1
) it ON true
WHERE j.kind='train'
