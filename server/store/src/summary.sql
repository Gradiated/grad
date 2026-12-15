, refs AS (
    SELECT ref_id AS id, ref_name AS name, usage_kind AS kind,
           sum(tokens) AS tokens, round(sum(cost_usd::numeric),8) AS cost_usd
    FROM u GROUP BY ref_id,ref_name,usage_kind
), kinds AS (
    SELECT usage_kind AS kind,sum(tokens) AS tokens,round(sum(cost_usd::numeric),8) AS cost_usd,count(*) AS records
    FROM u GROUP BY usage_kind
), groups AS (
    SELECT CASE $4::text
        WHEN 'day' THEN to_char(created_at AT TIME ZONE 'UTC','YYYY-MM-DD')
        WHEN 'week' THEN to_char(date_trunc('week',created_at AT TIME ZONE 'UTC'),'YYYY-MM-DD')
        WHEN 'month' THEN to_char(created_at AT TIME ZONE 'UTC','YYYY-MM')
        WHEN 'model' THEN model WHEN 'recipe' THEN recipe WHEN 'kind' THEN usage_kind END AS key,
        sum(tokens) AS tokens,round(sum(cost_usd::numeric),8) AS cost_usd,count(*) AS records
    FROM u WHERE $4 IS NOT NULL GROUP BY 1
)
SELECT jsonb_build_object(
    'cost_usd',coalesce(round(sum(cost_usd::numeric),8),0),'tokens',coalesce(sum(tokens),0),
    'sampled_tokens',coalesce(sum(sampled_tokens),0),'records',count(*),
    'by_kind',coalesce((SELECT jsonb_agg(k ORDER BY k.kind) FROM kinds k),'[]'),
    'top_runs',coalesce((SELECT jsonb_agg(t) FROM (SELECT * FROM refs WHERE kind IN ('training','trainer') ORDER BY cost_usd DESC,id LIMIT 5) t),'[]'),
    'top_evals',coalesce((SELECT jsonb_agg(t) FROM (SELECT * FROM refs WHERE kind NOT IN ('training','trainer') ORDER BY cost_usd DESC,id LIMIT 5) t),'[]'),
    'group_by',$4,'groups',coalesce((SELECT jsonb_agg(g ORDER BY CASE WHEN $4 NOT IN ('day','week','month') THEN g.cost_usd END DESC,g.key) FROM groups g),'[]')
) FROM u
