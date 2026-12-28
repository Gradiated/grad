SELECT d.id FROM grad_datasets d
WHERE d.workspace_id=$1 AND d.updated_at <= now()-make_interval(days=>$2)
AND NOT EXISTS (
    SELECT FROM grad_dataset_consumers c
    WHERE c.dataset_id=d.id AND c.workspace_id=d.workspace_id
      AND c.last_use>now()-make_interval(days=>$2)
)
AND NOT EXISTS (SELECT FROM grad_dataset_versions WHERE dataset_id=d.id AND state='pending')
ORDER BY d.updated_at LIMIT 16 FOR UPDATE OF d SKIP LOCKED
