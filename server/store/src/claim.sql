WITH claimed AS (
    UPDATE grad_jobs SET status='running',worker_id=$1,worker_key=$2,attempt=attempt+1,
      failed_attempts=failed_attempts+(status='running')::int,lease_seconds=$3,
      lease_expires_at=now()+make_interval(secs=>$3::int),updated_at=now(),
      billed_through=0,billed_at=NULL,billed_cost=0
    WHERE id=$4 RETURNING *
), run AS (
    UPDATE grad_runs r SET billed_tokens=billed_tokens+attempt_tokens,attempt_tokens=0,
       current_step=coalesce((SELECT max(step) FROM grad_artifacts WHERE kind='checkpoint' AND run_id=r.id
          AND expired_at IS NULL AND (expires_at IS NULL OR expires_at>now())),0),latest_metric=NULL
    WHERE r.id=(SELECT id FROM claimed) RETURNING *
)
SELECT jsonb_build_object(
    'kind','train','id',j.id,'attempt',j.attempt,'lease_seconds',j.lease_seconds,'lease_expires_at',j.lease_expires_at,
    'run',jsonb_build_object('id',r.id,'workspace_id',j.workspace_id,'name',r.name,'recipe_kind',r.recipe_kind,
          'resolved_config',r.resolved_config,'total_steps',r.total_steps),
    'dataset',jsonb_build_object('version',r.dataset_version,'record_count',
          CASE WHEN r.resolved_config->>'label_eval_id' IS NULL THEN coalesce(v.record_count,0)
          ELSE (SELECT count(*) FROM grad_eval_outputs o
                WHERE o.eval_id=r.resolved_config->>'label_eval_id' AND o.output IS NOT NULL) END,
          'download_url','/v1/trainer-jobs/'||j.id||'/dataset?attempt='||j.attempt),
    'resume',(SELECT jsonb_build_object('step',step,'checkpoint_id',id,'storage_key',storage_key) FROM grad_artifacts
        WHERE run_id=r.id AND kind='checkpoint' AND expired_at IS NULL AND (expires_at IS NULL OR expires_at>now())
        ORDER BY step DESC,attempt DESC LIMIT 1),
    'price_per_million_tokens',r.price_per_million_tokens,'max_cost_usd',CASE WHEN r.max_cost_usd IS NOT NULL THEN
        greatest(0,r.max_cost_usd-r.billed_tokens*r.price_per_million_tokens/1000000) END,'import',NULL,'eval',NULL)
FROM claimed j JOIN run r USING(id)
LEFT JOIN grad_dataset_versions v ON v.dataset_id=r.dataset_id AND v.version=r.dataset_version
