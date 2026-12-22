SELECT jsonb_build_object('id',j.id,'kind','trainer','attempt',j.attempt,'lease_seconds',j.lease_seconds,
    'lease_expires_at',j.lease_expires_at,'run',null,'import',null,'artifact_import',null,'eval',null,
    'price_per_million_tokens',t.price_per_million_tokens,'max_cost_usd',greatest(0,t.max_cost_usd-t.cost_usd),
    'dataset',null,'resume',CASE WHEN s.id IS NOT NULL THEN
        jsonb_build_object('checkpoint_id',s.id,'step',s.step,'storage_key',s.storage_key) END,
    'base',CASE WHEN a.id IS NOT NULL THEN
        jsonb_build_object('artifact_id',a.id,'sha256',a.sha256,'storage_key',a.storage_key) END,
    'trainer',jsonb_build_object('id',j.id,'workspace_id',j.workspace_id,'name',t.name,'model',t.model,'mode',t.mode,'task',t.task,
        'adapter',t.adapter,'idle_timeout_s',t.idle_timeout_s,'max_seq_len',t.max_seq_len,'autosave_every',t.autosave_every,
        'applied_seq',CASE WHEN t.mode='sample' OR s.trainer_id=t.id THEN t.applied_seq WHEN s.id IS NULL THEN 0 END)),
    (t.state_checkpoint_id IS NOT NULL AND s.id IS NULL) OR
    (s.id IS NULL AND t.from_artifact_id IS NOT NULL AND a.id IS NULL)
FROM grad_jobs j JOIN grad_trainers t USING(id)
LEFT JOIN grad_artifacts s ON s.workspace_id=j.workspace_id AND s.id=t.state_checkpoint_id AND s.kind='checkpoint'
    AND s.expired_at IS NULL AND (s.expires_at IS NULL OR s.expires_at>now())
LEFT JOIN grad_artifacts a ON a.workspace_id=j.workspace_id AND a.id=t.from_artifact_id AND a.kind='release' AND s.id IS NULL
WHERE j.id=$1
