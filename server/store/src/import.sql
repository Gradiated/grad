SELECT jsonb_build_object(
    'id',j.id, 'workspace_id',j.workspace_id, 'dataset',j.name, 'status',j.status,
    'source',((j.payload->'source') - 'integration_id') #- '{manifest,verified}',
    'connector',j.payload->'connector', 'attempt',j.attempt,
    'imported_count',coalesce(j.payload->'imported_count','0'),
    'dropped_count',coalesce(j.payload->'dropped_count','0'),
    'detected_scores',coalesce(j.payload->'detected_scores','[]'),
    'drop_reasons',coalesce(j.payload->'drop_reasons','[]'),
    'dataset_version',j.payload->'dataset_version', 'error',j.last_error,
    'created_at',j.created_at, 'updated_at',j.updated_at
) || CASE WHEN jsonb_typeof(j.payload->'sync')='object' THEN
      jsonb_build_object('sync',(j.payload->'sync') - 'checkpoint') ELSE '{}'::jsonb END
FROM (
    SELECT id,workspace_id,payload->>'dataset' AS name,status,payload,attempt,last_error,created_at,updated_at
    FROM grad_jobs WHERE kind='import' AND NOT (payload ? 'artifact')
) j WHERE true
