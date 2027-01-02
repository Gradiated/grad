WITH active AS (
    SELECT workspace_id, count(*) AS n
    FROM grad_jobs
    WHERE kind=$1 AND payload->>'executor' IS DISTINCT FROM 'registered' AND status='running' AND lease_expires_at>now()
    GROUP BY workspace_id
)
SELECT j.id
FROM grad_jobs j LEFT JOIN active a USING (workspace_id)
LEFT JOIN grad_trainers t ON j.kind='trainer' AND t.id=j.id
WHERE ($8::bool OR t.task IS DISTINCT FROM 'embedding')
  AND j.payload->>'executor' IS DISTINCT FROM 'registered'
  AND (j.kind<>'train' OR NOT (j.payload ? 'encrypted_resume'))
  -- Local retries bypass remote lease recovery and restart at step zero.
  AND (NOT $5 OR j.attempt=0 OR NOT coalesce((
      SELECT starts_with(storage_key,'/') FROM grad_artifacts
      WHERE run_id=j.id AND kind='checkpoint' AND expired_at IS NULL
        AND (expires_at IS NULL OR expires_at>now())
      ORDER BY step DESC,attempt DESC LIMIT 1), false))
  AND j.kind=$1 AND j.waiting_on IS NULL AND coalesce(a.n,0)<$2::int
  AND (j.status='queued' OR (
      j.status='running' AND j.lease_expires_at<=now() AND j.kind<>'trainer'
      AND (j.kind<>'train' OR $5::bool)
      AND CASE WHEN j.kind='eval' THEN j.failed_attempts+1 ELSE j.attempt END < j.max_attempts))
  AND (j.kind<>'import' OR j.payload->>'retry_at' IS NULL OR (j.payload->>'retry_at')::timestamptz<=now())
  AND (j.kind<>'eval' OR j.payload->>'eval_retry_at' IS NULL
      OR (j.payload->>'eval_retry_at')::timestamptz<=now())
  AND (NOT $5 OR j.payload->>'executor'='local')
  -- A provider sync pins the dataset's head: it waits for a pending version's fold.
  AND (j.kind<>'import' OR j.payload->'source'->>'kind' IS DISTINCT FROM 'provider'
      OR NOT EXISTS (
      SELECT FROM grad_datasets d WHERE d.id=j.payload->>'dataset_id'
      AND (greatest(j.created_at,coalesce((SELECT min(v.created_at) FROM grad_dataset_versions v
          WHERE v.dataset_id=d.id AND v.state='pending' AND v.version>d.ready_version),d.updated_at))
          > now()-(CASE WHEN j.payload ? 'continuation' THEN interval '24 hours' ELSE interval '15 minutes' END) OR EXISTS (SELECT FROM grad_jobs f WHERE f.kind='dataset' AND f.payload->>'op'='fold'
                     AND f.payload->>'dataset_id'=d.id AND ((f.status='queued' AND f.created_at>now()-interval '15 minutes')
                     OR (f.status='running' AND f.lease_expires_at>now()))))
      AND d.version>greatest(d.ready_version,
          coalesce((SELECT max(v.version) FROM grad_dataset_versions v WHERE v.dataset_id=d.id AND v.state='ready'),0))))
  -- Workers run only dataset folds; the recovery loop retires legacy filters and exports.
  -- A fold the server couldn't prepare waits until its retry_at.
  AND (j.kind<>'dataset' OR (j.payload->>'op'='fold' AND j.id <> ALL($9::text[])
      AND (j.payload->>'retry_at' IS NULL
      OR (j.payload->>'retry_at')::timestamptz<=now())))
  AND ($4::float8 IS NULL OR j.min_gpu_memory_gb IS NULL OR j.min_gpu_memory_gb<=$4)
  AND (j.kind<>'train' OR EXISTS (
      SELECT FROM grad_runs r WHERE r.id=j.id AND ($3::text[] IS NULL OR r.recipe_kind=ANY($3))
      -- Pre-upgrade workers list the embedding recipe but retain the whole batch's activations.
      AND ($5 OR $8 OR r.recipe_kind<>'embedding')
      AND ($6::text[] IS NULL OR r.resolved_config->>'model'=ANY($6))))
  -- Only known CPU-sized jobs can bypass a compatible but busy local GPU.
  AND NOT EXISTS (
      SELECT FROM jsonb_to_recordset($7::jsonb) AS gpu(worker text, memory float8, recipes text[], models text[], encoder_trainer bool)
      WHERE (gpu.encoder_trainer OR t.task IS DISTINCT FROM 'embedding')
        AND (j.min_gpu_memory_gb IS NULL OR j.min_gpu_memory_gb<=gpu.memory)
        AND (j.min_gpu_memory_gb IS NULL OR j.min_gpu_memory_gb>4 OR NOT EXISTS (
            SELECT FROM grad_jobs busy WHERE busy.worker_id=gpu.worker
              AND busy.status='running' AND busy.lease_expires_at>now()))
        AND (j.kind='trainer' OR EXISTS (
            SELECT FROM grad_runs r WHERE r.id=j.id
              AND (gpu.encoder_trainer OR r.recipe_kind<>'embedding')
              AND (gpu.recipes IS NULL OR r.recipe_kind=ANY(gpu.recipes))
              AND (gpu.models IS NULL OR r.resolved_config->>'model'=ANY(gpu.models)))))
ORDER BY coalesce(a.n,0), j.created_at, j.id COLLATE "C"
LIMIT 1
