SELECT jsonb_build_object(
    'id',j.id, 'project_id',j.project_id, 'name',t.name, 'model',t.model, 'modalities',jsonb_build_array('text'),
    'mode',t.mode, 'task',t.task, 'adapter',t.adapter,
    'status', CASE j.status
        WHEN 'running' THEN CASE WHEN t.ready_attempt=j.attempt THEN 'ready' ELSE 'loading' END
        WHEN 'parked' THEN 'parked'
        WHEN 'completed' THEN 'closed'
        WHEN 'failed' THEN 'failed'
        ELSE 'queued' END,
    'step',t.step, 'total_steps',t.total_steps, 'next_seq',t.next_seq+1,
    'pending_ops',p.pending_ops, 'closing',t.close_seq IS NOT NULL AND j.status NOT IN ('completed','failed'),
    'max_snapshots',t.max_snapshots, 'snapshot_ttl_s',t.snapshot_ttl_s, 'checkpoint_ttl_s',t.checkpoint_ttl_s,
    'sample_queue',jsonb_build_object('queued',p.queued, 'running',p.running),
    'utilization',jsonb_build_object('train_s',t.train_ms/1000., 'sample_s',t.sample_ms/1000.,
        'ready_s',t.ready_ms/1000.+greatest(0,extract(epoch FROM now()-t.ready_at))),
    'usage',jsonb_build_object('tokens',t.tokens,'cost_usd',t.cost_usd) ||
        CASE WHEN t.prompt_tokens>0 OR t.sampled_tokens>0 THEN jsonb_build_object(
            'prompt_tokens',t.prompt_tokens, 'sampled_tokens',t.sampled_tokens) ELSE '{}'::jsonb END,
    'max_cost_usd',t.max_cost_usd, 'reserved_cost_usd',round(p.reserved_tokens*t.price_per_million_tokens::numeric/1000000,6),
    'price_per_million_tokens',t.price_per_million_tokens, 'calibrated_lrs','{}'::jsonb,
    'idle_timeout_s',t.idle_timeout_s, 'max_seq_len',t.max_seq_len,
    'tokenizer',CASE WHEN t.info IS NOT NULL THEN jsonb_build_object(
        'repo',t.info->'tokenizer_repo','revision',t.info->'tokenizer_revision') END,
    'template_revision',t.info->'template_revision', 'stop_token_ids',t.info->'stop_token_ids', 'queue_message',NULL,
    'from_artifact',t.from_artifact_id, 'from_checkpoint',t.from_checkpoint_id,
    'last_checkpoint',t.state_checkpoint_id, 'error',j.last_error, 'created_at',j.created_at, 'closed_at',t.closed_at
), j.workspace_id
FROM grad_jobs j JOIN grad_trainers t USING (id)
CROSS JOIN LATERAL (
    SELECT count(*) FILTER (WHERE lane='train') AS pending_ops,
           count(*) FILTER (WHERE lane='sample' AND status='queued') AS queued,
           count(*) FILTER (WHERE lane='sample' AND status='running') AS running,
           coalesce(sum(max_tokens),0) AS reserved_tokens
    FROM grad_trainer_ops WHERE trainer_id=j.id AND status IN ('queued','running')
) p
WHERE j.kind='trainer'
