SELECT jsonb_build_object(
    'id',j.id, 'workspace_id',j.workspace_id, 'dataset',j.name, 'status',j.status,
    'source',((j.payload->'source') - 'integration_id') #- '{manifest,verified}',
    'connector',j.payload->'connector', 'attempt',j.attempt,
    'imported_count',coalesce(j.payload->'imported_count','0'),
    'dropped_count',coalesce(j.payload->'dropped_count','0'),
    'detected_scores',coalesce(j.payload->'detected_scores','[]'),
    'drop_reasons',coalesce(j.payload->'drop_reasons','[]'),
    'dataset_version',CASE WHEN j.status='completed' THEN j.payload->'dataset_version' END, 'error',j.last_error,
    'created_at',j.created_at, 'updated_at',j.updated_at
) || CASE WHEN jsonb_typeof(j.payload->'sync')='object' THEN
      jsonb_build_object('sync',(j.payload->'sync') - 'checkpoint') ELSE '{}'::jsonb END
FROM (
    -- The worker lease ends when it commits parts. Clients wait for publication
    -- before consuming the version, including when filtering imports by status.
    SELECT i.id,i.workspace_id,i.payload->>'dataset' AS name,
           CASE WHEN publication.error IS NOT NULL THEN 'failed'
                WHEN i.status='completed' AND v.state='pending' THEN 'running'
                ELSE i.status END AS status,
           i.payload,i.attempt,coalesce(publication.error,i.last_error) AS last_error,i.created_at,i.updated_at
    FROM grad_jobs i LEFT JOIN grad_dataset_versions v
      ON v.dataset_id=i.payload->>'dataset_id' AND v.version=(i.payload->>'dataset_version')::int
    CROSS JOIN LATERAL (SELECT CASE
        WHEN i.status='completed' AND v.state='superseded'
          THEN 'Import version was superseded before publication. Check the latest dataset version.'
        WHEN i.status='completed' AND v.state='pending' AND i.finished_at<=now()-interval '1 hour'
          THEN 'Dataset publication timed out. The data is staged and recovery continues. Check the fold worker before retrying.'
        END AS error) publication
    WHERE i.kind='import' AND NOT (i.payload ? 'artifact')
) j WHERE true
