SELECT jsonb_build_object(
    'id',j.id, 'workspace_id',j.workspace_id, 'name',e.name, 'status',j.status,
    'mode',e.mode, 'models',e.models, 'baseline',e.baseline, 'baseline_eval',e.baseline_eval,
    'env',e.env, 'gate',e.gate,
    'task_source',jsonb_build_object('kind','dataset', 'dataset',e.dataset_name, 'version',e.dataset_version),
    'rubric',e.rubric, 'samples',e.samples, 'temperature',e.temperature, 'max_tokens',e.max_tokens,
    'pass_threshold',e.pass_threshold, 'judge_models',e.judge_models, 'local_scorers',e.local_scorers,
    'progress',jsonb_build_object('total_outputs',e.total_outputs, 'generated',e.generated,
        'pending_local_scores',CASE WHEN j.status='awaiting_scores' THEN (
            SELECT count(*) FROM grad_eval_outputs o WHERE o.eval_id=j.id AND o.error IS NULL
            AND NOT (o.scores ?& ARRAY(SELECT jsonb_array_elements_text(e.local_scorers)))
        ) ELSE 0 END),
    'summary',e.summary, 'total_cost_usd',e.total_cost_usd, 'scored_dataset_version',e.scored_dataset_version,
    'error',j.last_error, 'waiting_reason',CASE WHEN j.status='queued'
        AND (j.payload->>'eval_retry_at')::timestamptz>now() THEN 'rate_limited' END,
    'last_output_at',e.last_output_at,
    'created_at',j.created_at, 'updated_at',j.updated_at, 'completed_at',j.finished_at
)
FROM grad_jobs j JOIN grad_evals e USING (id)
WHERE j.kind='eval'
