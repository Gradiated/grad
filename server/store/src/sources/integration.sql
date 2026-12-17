CROSS JOIN LATERAL (
    SELECT jsonb_build_object('count',s.n+i.n+r.n,'sources',s.used,'imports',i.used,'runs',r.used) AS used_by
    FROM (SELECT 1) base
CROSS JOIN LATERAL (
    SELECT coalesce(max(n),0) AS n,coalesce(jsonb_agg(jsonb_build_object('id',id,'dataset',dataset)),'[]') AS used
    FROM (SELECT src.id,d.name AS dataset,count(*) OVER () AS n FROM grad_sources src JOIN grad_datasets d ON d.id=src.dataset_id
          WHERE src.workspace_id=j.workspace_id AND src.integration_id=j.id ORDER BY src.id LIMIT 100) a
) s
CROSS JOIN LATERAL (
    SELECT coalesce(max(n),0) AS n,coalesce(jsonb_agg(jsonb_build_object('id',id)),'[]') AS used
    FROM (SELECT id,count(*) OVER () AS n FROM grad_jobs WHERE workspace_id=j.workspace_id AND kind='import' AND status IN ('queued','running')
          AND (payload->'source'->>'integration_id'=j.id OR payload->'artifact'->'source'->>'integration_id'=j.id)
          ORDER BY id LIMIT 100) a
) i
CROSS JOIN LATERAL (
    SELECT coalesce(max(n),0) AS n,coalesce(jsonb_agg(jsonb_build_object('id',id,'name',name)),'[]') AS used
    FROM (SELECT t.id,t.name,count(*) OVER () AS n FROM grad_runs t JOIN grad_jobs g USING(id) WHERE g.workspace_id=j.workspace_id
          AND g.status IN ('queued','running','awaiting_scores') AND t.resolved_config->'loggers' @> jsonb_build_array(jsonb_build_object('integration_id',j.id))
          ORDER BY t.id LIMIT 100) a
) r
) usage
