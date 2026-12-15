SELECT jsonb_build_object(
 'id',o.id,'trainer_id',o.trainer_id,'seq',o.seq,'lane',o.lane,'snapshot_seq',o.snapshot_seq,
 'request_key',o.client_key,'type',o.type,'status',o.status,'result_url',null,
 'error',o.error,'usage',jsonb_build_object('tokens',o.tokens,'cost_usd',o.cost_usd,
 'prompt_tokens',o.prompt_tokens,'sampled_tokens',o.sampled_tokens),'compute_ms',o.compute_ms,
 'created_at',o.created_at,'started_at',o.started_at,'finished_at',o.finished_at)
 || CASE WHEN o.result_key IS NULL THEN '{}'::jsonb ELSE jsonb_build_object('result_key',o.result_key) END, o.queue_order, o.result
FROM grad_trainer_ops o JOIN grad_jobs j ON o.trainer_id=j.id
WHERE j.workspace_id=$1 AND o.trainer_id=$2
