WITH active AS (
    SELECT workspace_id, count(*) AS n
    FROM grad_jobs
    WHERE kind=$1 AND status='running' AND lease_expires_at>now()
    GROUP BY workspace_id
)
SELECT j.id
FROM grad_jobs j LEFT JOIN active a USING (workspace_id)
WHERE j.kind=$1 AND j.waiting_on IS NULL AND coalesce(a.n,0)<$2::int
  AND (j.status='queued' OR (
      j.status='running' AND j.lease_expires_at<=now() AND j.kind<>'trainer'
      AND CASE WHEN j.kind='train' AND NOT $5::bool THEN j.failed_attempts+1
               ELSE j.attempt END < j.max_attempts))
  AND (NOT $5 OR j.payload->>'executor'='local')
  AND ($4::float8 IS NULL OR j.min_gpu_memory_gb IS NULL OR j.min_gpu_memory_gb<=$4)
  AND (j.kind<>'train' OR EXISTS (
      SELECT FROM grad_runs r WHERE r.id=j.id AND ($3::text[] IS NULL OR r.recipe_kind=ANY($3))
      AND ($6::text[] IS NULL OR (r.recipe_kind='sft' AND r.resolved_config->>'model'=ANY($6)))))
ORDER BY coalesce(a.n,0), j.created_at, j.id COLLATE "C"
LIMIT 1
