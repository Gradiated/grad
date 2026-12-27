WITH delta AS (
    SELECT j.id, j.workspace_id, j.attempt, j.billed_through AS previous,
           ($2::bigint - j.billed_through) AS tokens,
           ($2::bigint - j.billed_through) * r.price_per_million_tokens / 1000000 AS cost,
           coalesce(r.price_version, 'catalog') AS version,
           'train:' || (r.resolved_config->>'model') AS sku,
           round(r.price_per_million_tokens::numeric * 1000000000) AS nano_per_mtok
      FROM grad_jobs j JOIN grad_runs r USING(id)
     WHERE j.id = $1 AND coalesce(j.payload->>'executor','local') NOT IN ('registered','device')
       AND j.worker_key IS NOT NULL AND $2 > j.billed_through
), billed AS (
    UPDATE grad_jobs j SET billed_through = $2, billed_at = now(), billed_cost = j.billed_cost + d.cost
      FROM delta d WHERE j.id = d.id RETURNING d.*
)
INSERT INTO grad_usage (idempotency_key,workspace_id,kind,ref_id,attempt,tokens_from,tokens_through,
                        tokens,cost_usd,price_version,created_at,amount_nano_usd,sku)
SELECT concat('run-usage:',id,':',attempt,':',$2::bigint),workspace_id,'run',id,attempt,previous,$2,
       tokens,cost,version,now(),round(tokens * nano_per_mtok / 1000000)::bigint,sku FROM billed
