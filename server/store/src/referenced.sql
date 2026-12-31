SELECT EXISTS (SELECT FROM grad_artifacts WHERE storage_key=$1 AND expired_at IS NULL)
    -- A trainer release also owns its content-addressed serving copy.
    OR EXISTS (SELECT FROM grad_artifacts WHERE kind='release' AND expired_at IS NULL
        AND split_part($1,'/',1)='artifacts' AND sha256=split_part($1,'/',3)
        AND starts_with(storage_key, 'ws/' || split_part($1,'/',2) || '/jobs/'))
    OR EXISTS (SELECT FROM grad_datasets WHERE split_part($1,'/',3)='datasets' AND id=split_part($1,'/',4))
    OR EXISTS (SELECT FROM grad_dataset_parts WHERE key=$1)
    OR EXISTS (SELECT FROM grad_dataset_parts p JOIN grad_datasets d ON d.id=p.dataset_id
        WHERE p.key=split_part($1,'/',2) AND $1=encode(sha256(convert_to(d.workspace_id,'UTF8')),'hex')||'/'||p.key)
    OR EXISTS (SELECT FROM grad_dataset_fold_files WHERE key=$1)
    OR EXISTS (SELECT FROM grad_trainer_ops WHERE request_key=$1 OR result_key=$1)
    OR EXISTS (SELECT FROM grad_eval_outputs WHERE trajectory_key=$1)
    OR EXISTS (SELECT FROM grad_media WHERE storage_key=$1)
    OR EXISTS (SELECT FROM grad_environments WHERE bundle_key=$1 AND deleted_at IS NULL)
    OR EXISTS (SELECT FROM grad_jobs j WHERE j.id=split_part($1,'/',4)
        AND split_part($1,'/',3)='jobs'
        AND ((status='running' AND attempt::text=split_part($1,'/',5))
            OR (kind='dataset' AND status='completed' AND payload->>'op'='export'
                AND EXISTS (SELECT FROM grad_datasets d WHERE d.workspace_id=j.workspace_id
                    AND d.id=coalesce(j.payload->>'dataset_id',j.payload#>>'{params,source_dataset_id}'))
                AND payload#>'{result,files}' @> jsonb_build_array(jsonb_build_object('key',$1::text)))))
    OR EXISTS (SELECT FROM grad_jobs WHERE split_part($1,'/',1)='uploads' AND kind='import'
        AND status IN ('queued','running') AND (payload->>'upload_key'=$1
            -- Digest-only references derive the key from the workspace. Be
            -- conservative for legacy percent-encoded workspace paths.
            OR ((workspace_id=split_part($1,'/',2) OR strpos(split_part($1,'/',2),'%')>0)
                AND (payload->'source'->>'sha256'=split_part($1,'/',3)
                    OR payload->'artifact'->'source'->>'sha256'=split_part($1,'/',3)))))
