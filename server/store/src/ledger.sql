SELECT u.*,
    CASE WHEN u.kind = 'run' THEN 'training'
         WHEN u.kind = 'trainer' THEN 'trainer'
         WHEN e.mode = 'score' THEN 'scoring'
         WHEN lr.recipe_kind = 'distill' THEN 'teacher'
         WHEN lr.id IS NOT NULL THEN 'labeling'
         ELSE 'eval' END AS usage_kind,
    COALESCE(r.name, e.name, t.name) AS ref_name,
    COALESCE(r.id, lr.id, e.run_id) AS run_id,
    COALESCE(r.resolved_config->>'model', em.models, t.model) AS model,
    COALESCE(r.recipe_kind, lr.recipe_kind, cr.recipe_kind) AS recipe
  FROM grad_usage u
  LEFT JOIN grad_runs r ON u.kind = 'run' AND r.id = u.ref_id
  LEFT JOIN grad_evals e ON u.kind = 'eval' AND e.id = u.ref_id
  LEFT JOIN grad_trainers t ON u.kind = 'trainer' AND t.id = u.ref_id
  LEFT JOIN grad_runs cr ON cr.id = e.run_id
  LEFT JOIN LATERAL (
    SELECT x.id, x.recipe_kind FROM grad_runs x
    WHERE u.kind = 'eval' AND x.resolved_config->>'label_eval_id' = u.ref_id
    LIMIT 1
  ) lr ON true
  LEFT JOIN LATERAL (
    SELECT string_agg(m, ', ' ORDER BY m) AS models
    FROM jsonb_array_elements_text(e.models) m
  ) em ON true
  WHERE u.workspace_id = $1 AND ($2::text IS NULL OR u.created_at >= $2::text::timestamptz)
    AND ($3::text IS NULL OR u.created_at < $3::text::timestamptz)
