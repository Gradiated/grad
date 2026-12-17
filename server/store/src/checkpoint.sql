SELECT jsonb_build_object(
    'id',id, 'workspace_id',workspace_id, 'run_id',run_id, 'trainer_id',trainer_id,
    'name',NULLIF(manifest->>'name',''), 'attempt',attempt, 'step',step, 'eval_score',eval_score,
    'format',format, 'base_model',base_model, 'sha256',sha256, 'size_bytes',size_bytes,
    'metadata',manifest, 'best',best, 'final',final, 'expires_at',expires_at, 'created_at',created_at
)
FROM grad_artifacts
WHERE kind='checkpoint' AND workspace_id=$1 AND run_id=$2
  AND expired_at IS NULL AND (expires_at IS NULL OR expires_at>now())
  AND ($3::int IS NULL OR (step,attempt,id COLLATE "C") > ($3,$4::int,$5::text))
ORDER BY step,attempt,id COLLATE "C" LIMIT $6
