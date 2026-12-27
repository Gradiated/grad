WITH claimed AS (
    UPDATE grad_jobs SET status='running',worker_id=$1,worker_key=$2,attempt=attempt+(NOT $5::bool)::int,
      last_error=NULL,lease_seconds=$3,
      lease_expires_at=now()+make_interval(secs=>$3::int),updated_at=now(),
      billed_through=CASE WHEN $5 THEN billed_through ELSE 0 END,
      billed_at=CASE WHEN $5 THEN billed_at END,
      billed_cost=CASE WHEN $5 THEN billed_cost ELSE 0 END
    WHERE id=$4 RETURNING *,{claim_columns}
), run AS (
    UPDATE grad_runs r SET billed_tokens=billed_tokens+attempt_tokens,attempt_tokens=0,
       current_step=coalesce((SELECT max(step) FROM grad_artifacts WHERE kind='checkpoint' AND run_id=r.id
          AND expired_at IS NULL AND (expires_at IS NULL OR expires_at>now())),0),latest_metric=NULL
    WHERE r.id=(SELECT id FROM claimed) AND NOT $5 RETURNING *
), snapshot AS (
    SELECT * FROM run
    UNION ALL SELECT * FROM grad_runs WHERE id=$4 AND $5
)
SELECT jsonb_build_object(
    'kind','train','id',j.id,'attempt',j.attempt,'lease_seconds',j.lease_seconds,'lease_expires_at',j.lease_expires_at,
    'run',jsonb_build_object('id',r.id,'workspace_id',j.workspace_id,'name',r.name,'recipe_kind',r.recipe_kind,
          'resolved_config',r.resolved_config,'total_steps',r.total_steps),
    'dataset',jsonb_build_object('version',r.dataset_version,'record_count',
          CASE WHEN r.resolved_config->>'label_eval_id' IS NULL THEN coalesce(v.record_count,0)
          ELSE (SELECT count(*) FROM grad_eval_outputs o
                WHERE o.eval_id=r.resolved_config->>'label_eval_id' AND o.output IS NOT NULL) END,
          'download_url',CASE WHEN j.payload->>'executor'='registered' THEN '/v1/workers/trainer-jobs/'
                              ELSE '/v1/trainer-jobs/' END||j.id||'/dataset?attempt='||j.attempt),
    'resume',(SELECT jsonb_build_object('step',step,'checkpoint_id',id,'storage_key',storage_key) FROM grad_artifacts
        WHERE run_id=r.id AND kind='checkpoint' AND expired_at IS NULL AND (expires_at IS NULL OR expires_at>now())
        ORDER BY step DESC,attempt DESC LIMIT 1),
    'price_per_million_tokens',r.price_per_million_tokens,'max_cost_usd',CASE WHEN r.max_cost_usd IS NOT NULL THEN
        greatest(0,r.max_cost_usd-r.billed_tokens*r.price_per_million_tokens/1000000) END,'import',NULL,'eval',NULL), j.max_attempts, a.storage_key,
    j.claim_kind, j.claim_attempt, j.claim_wait
FROM claimed j JOIN snapshot r USING(id)
LEFT JOIN grad_artifacts a ON a.workspace_id=j.workspace_id AND a.kind='release'
    AND a.id=r.resolved_config->'base_artifact'->>'id'
    AND a.sha256=r.resolved_config->'base_artifact'->>'sha256'
LEFT JOIN grad_dataset_versions v ON v.dataset_id=r.dataset_id AND v.version=r.dataset_version
