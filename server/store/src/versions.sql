WITH versions AS (
    SELECT version,state,created_at,ready_at,record_count,base_fold IS NULL OR delta_fold IS NULL AS exact
      FROM grad_dataset_versions WHERE dataset_id=$1
    UNION ALL SELECT 0,'ready',created_at,created_at,0,true FROM grad_datasets WHERE id=$1
)
SELECT jsonb_build_object(
    'version',v.version,'state',v.state,'created_at',v.created_at,'ready_at',v.ready_at,
    'record_count',v.record_count,'record_count_exact',v.exact AND v.state='ready',
    'kind',CASE WHEN v.version=0 THEN 'created' WHEN p.source_id IS NOT NULL THEN 'sync'
        WHEN j.kind='dataset' OR (d.metadata ? 'view' AND v.version=1) THEN 'filter' WHEN p.job_id IS NOT NULL THEN 'import'
        WHEN p.updates>0 THEN 'score' WHEN p.rows IS NOT NULL THEN 'push' ELSE 'unknown' END,
    'job_id',p.job_id,'eval_id',e.id,'provider',j.payload->'source'->'provider',
    'counts',CASE WHEN p.rows IS NOT NULL THEN jsonb_strip_nulls(jsonb_build_object(
        'written_rows',p.rows,'new_rows',j.payload->'sync'->'new_rows',
        'updated_rows',j.payload->'sync'->'updated_rows')) END
) FROM versions v JOIN grad_datasets d ON d.id=$1 LEFT JOIN LATERAL (
    SELECT min(job_id) AS job_id,min(source_id) AS source_id,sum(rows) AS rows,sum(updates) AS updates
    FROM grad_dataset_parts WHERE dataset_id=$1 AND version=v.version
) p ON true
LEFT JOIN grad_jobs j ON j.id=p.job_id
LEFT JOIN grad_evals e ON e.dataset_id=$1 AND e.scored_dataset_version=v.version
WHERE ($2::int IS NULL OR v.version<$2) ORDER BY v.version DESC LIMIT $3
