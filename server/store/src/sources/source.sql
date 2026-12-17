SELECT jsonb_build_object(
    'id',j.id,'workspace_id',j.workspace_id,'dataset',d.name,
    'provider',jsonb_build_object('kind',j.provider,'integration',j.integration_name,'project',j.project,'filters',j.filters),
    'schedule',j.schedule,'next_sync_at',j.next_sync_at,'sample_rate',j.sample_rate,
    'max_records_per_sync',j.max_records_per_sync,'max_records_per_day',j.max_records_per_day,
    'records_today',CASE WHEN j.records_day=(now() AT TIME ZONE 'UTC')::date::text THEN j.records_today ELSE 0 END,
    'version_interval',j.version_interval,'pending_records',j.pending_records,
    'status',j.status,'paused_reason',j.paused_reason,'last_error',j.last_error,'last_error_at',j.last_error_at,
    'consecutive_failures',j.consecutive_failures,'pending_full',j.pending_full,'last_synced_at',j.last_synced_at,
    'reconciliation_seconds',CASE WHEN j.provider IN ('braintrust','gradiated') THEN 0 ELSE 3600 END,
    'last_sync',CASE WHEN l.id IS NOT NULL THEN jsonb_build_object(
       'import_id',l.id,'status',l.status,'full',coalesce(l.payload->'source'->'full','false'),
       'dataset_version',l.payload->'dataset_version','error',l.last_error,'created_at',l.created_at,'finished_at',l.finished_at
    ) || CASE WHEN jsonb_typeof(l.payload->'sync')='object' THEN jsonb_build_object('sync',(l.payload->'sync')-'checkpoint') ELSE '{}' END END,
    'created_at',j.created_at,'updated_at',j.updated_at
)
FROM grad_sources j JOIN grad_datasets d ON d.id=j.dataset_id AND d.workspace_id=j.workspace_id
LEFT JOIN grad_jobs l ON l.id=j.sync_job_id AND l.workspace_id=j.workspace_id WHERE true
