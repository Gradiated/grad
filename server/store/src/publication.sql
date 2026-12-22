SELECT jsonb_strip_nulls(jsonb_build_object(
    'id',j.id,'name',coalesce(t.name,r.name),'model',coalesce(t.model,r.resolved_config->>'model'),
    'status',j.status,'step',coalesce(t.step,r.current_step),'total_steps',coalesce(t.total_steps,r.total_steps),
    'metrics',coalesce(curve.points,'[]'::jsonb),
    'checkpoint',CASE WHEN a.id IS NOT NULL THEN jsonb_build_object('id',a.id,'step',a.step,'expires_at',a.expires_at) END,
    'source',CASE WHEN $4 AND a.id IS NOT NULL THEN
        jsonb_build_object('files',i.launch->'files','variant',i.launch->'variant','settings',i.launch->'settings',
        'revision',i.launch->'revision','script',i.launch->'script','cursor',$5::jsonb->'cursor',
        'driver',$5::jsonb->'driver') END))
FROM grad_jobs j
LEFT JOIN grad_trainers t ON t.id=j.id
LEFT JOIN grad_runs r ON r.id=j.id
LEFT JOIN grad_run_inputs i ON i.job_id=j.id
LEFT JOIN grad_artifacts a ON a.id=$3 AND a.workspace_id=$1 AND a.trainer_id=j.id
    AND a.expired_at IS NULL AND (a.expires_at IS NULL OR a.expires_at>now())
LEFT JOIN LATERAL (
    SELECT jsonb_agg(jsonb_build_object('step',step,'metrics',safe.value) ORDER BY step,seq) points
    FROM (
        (SELECT step,seq,metrics FROM grad_trainer_metrics WHERE trainer_id=t.id ORDER BY seq DESC LIMIT 500)
        UNION ALL
        (SELECT step,seq,payload FROM grad_job_events WHERE job_id=r.id AND type='metric' ORDER BY seq DESC LIMIT 500)
    ) series
    CROSS JOIN LATERAL (
        SELECT jsonb_object_agg(key,value) value FROM jsonb_each(series.metrics)
        WHERE key IN ('loss','reward','mean_reward','correct_tokens','incorrect_tokens','eval_loss','accuracy','eval_accuracy')
        AND jsonb_typeof(value)='number'
    ) safe WHERE safe.value IS NOT NULL
) curve ON true
WHERE j.workspace_id=$1 AND j.id=$2 AND j.project_id IS NOT NULL
