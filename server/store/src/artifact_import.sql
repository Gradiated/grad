SELECT jsonb_build_object(
    'id',j.id,'workspace_id',j.workspace_id,'status',j.status,'name',j.name,
    'base_model',a->'base_model','format',a->'format','source',jsonb_build_object(
        'kind',src->'kind','upload_id',coalesce(src->'upload_id',src->'sha256'),
        'repo',src->'repo','revision',src->'revision','integration',src->'integration'),
    'artifact_id',a->'artifact_id','error',j.last_error,'error_code',a->'error_code',
    'attempt',j.attempt,'created_at',j.created_at,'updated_at',j.updated_at
) FROM (
    SELECT id,workspace_id,status,attempt,created_at,updated_at,last_error,payload->'artifact'->'source' AS src,
           payload->'artifact' AS a,payload->'artifact'->>'name' AS name
    FROM grad_jobs WHERE kind='import' AND payload ? 'artifact'
) j WHERE true
