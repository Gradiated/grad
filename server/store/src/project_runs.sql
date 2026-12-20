WITH jobs AS (
    SELECT j.* FROM grad_jobs j WHERE j.workspace_id=$1 AND j.project_id=$2
      AND ($3::text IS NULL OR j.id=$3)
      AND NOT EXISTS (SELECT 1 FROM grad_trainers t WHERE t.id=j.id AND t.mode='sample')
    ORDER BY j.created_at DESC,j.id DESC LIMIT 100
)
SELECT jsonb_build_object('id',j.id,'project_id',j.project_id,'kind',j.kind,
    'name',coalesce(t.name,r.name),'model',coalesce(t.model,r.resolved_config->>'model'),
    'status',j.status,'step',coalesce(t.step,r.current_step),'total_steps',coalesce(t.total_steps,r.total_steps),
    'cost_usd',coalesce(t.cost_usd,round((r.billed_tokens+r.attempt_tokens)::numeric*r.price_per_million_tokens::numeric/1000000,6)),'created_at',j.created_at,'finished_at',j.finished_at,
    'parent_id',coalesce(parent.trainer_id,b.run_ids[1],parent.manifest->'imported_from'->>'id'),'parent_step',parent.step,
    'parent_checkpoint',coalesce(b.checkpoint_id,parent.manifest->'imported_from'->>'checkpoint',t.from_checkpoint_id),
    'parent_publication',CASE WHEN b.revoked_at IS NULL THEN b.id END,
    'parent_project_id',original.project_id,
    'final_artifact',(SELECT id FROM grad_artifacts WHERE workspace_id=$1 AND kind='release' AND expired_at IS NULL
          AND manifest->>'trainer_id'=j.id AND manifest->'step'=to_jsonb(t.step) ORDER BY created_at DESC LIMIT 1),
    'parent_artifact',coalesce(g.final_artifact,(SELECT a.id FROM grad_artifacts a
        JOIN grad_trainers pt ON pt.id=parent.trainer_id WHERE a.workspace_id=$1 AND a.kind='release'
        AND a.expired_at IS NULL AND a.manifest->>'trainer_id'=pt.id
        AND a.manifest->'step'=to_jsonb(pt.step) ORDER BY a.created_at DESC LIMIT 1)),
    'evaluations',coalesce(evaluated.results,'[]'::jsonb),
    'launch',CASE WHEN $3 IS NULL THEN i.launch - 'files' ELSE i.launch END,
    'metrics',coalesce(points.history,'[]'::jsonb),'checkpoints',coalesce(states.items,'[]'::jsonb))
FROM jobs j
LEFT JOIN grad_trainers t ON t.id=j.id
LEFT JOIN grad_runs r ON r.id=j.id
LEFT JOIN grad_run_inputs i ON i.job_id=j.id
LEFT JOIN grad_artifacts parent ON parent.id=t.from_checkpoint_id AND parent.workspace_id=$1
LEFT JOIN grad_fork_grants g ON g.workspace_id=$1 AND g.checkpoint_id=t.from_checkpoint_id
LEFT JOIN grad_publications b ON b.id=g.publication_id
LEFT JOIN grad_jobs original ON original.id=parent.trainer_id AND original.workspace_id=$1
-- Match only a final release label within this workspace. Pair scores by
-- evaluation ID so disjoint samples never produce an apparent improvement.
LEFT JOIN LATERAL (
    SELECT jsonb_agg(item) results FROM (
        SELECT jsonb_build_object('id',e.id,'dataset',e.dataset_name,'version',e.dataset_version,
            'samples',e.samples,'tasks',score->'tasks','score',score->'overall','errors',score->'errors',
            'model_ref',a.id) item
        FROM grad_artifacts a JOIN grad_evals e ON e.models ? a.id
        JOIN grad_jobs ej ON ej.id=e.id AND ej.workspace_id=$1 AND ej.status='completed'
        CROSS JOIN LATERAL jsonb_array_elements(e.summary) score
        WHERE a.workspace_id=$1 AND a.kind='release' AND score->>'model'=a.id
          AND ((a.manifest->>'trainer_id'=t.id AND a.manifest->'step'=to_jsonb(t.step))
               OR (a.run_id=r.id AND a.step=r.current_step))
        ORDER BY ej.finished_at DESC LIMIT 20
    ) latest
) evaluated ON true
LEFT JOIN LATERAL (
    SELECT jsonb_agg(jsonb_build_object('step',step,'metrics',metrics) ORDER BY step,seq) history
    FROM (
        (SELECT step,seq,metrics FROM grad_trainer_metrics WHERE trainer_id=t.id ORDER BY seq DESC LIMIT 500)
        UNION ALL
        (SELECT step,seq,payload FROM grad_job_events WHERE job_id=r.id AND type='metric' ORDER BY seq DESC LIMIT 500)
    ) series
) points ON true
LEFT JOIN LATERAL (
    SELECT jsonb_agg(jsonb_build_object('id',a.id,'step',a.step,'expires_at',a.expires_at,
        'sha256',a.sha256,'size_bytes',a.size_bytes,'format',a.manifest->'format','metadata',a.manifest->'user_metadata','can_restore',a.trainer_id IS NOT NULL
        AND a.manifest->>'format'='trainer_state' AND a.expired_at IS NULL
        AND (a.expires_at IS NULL OR a.expires_at>now())) ORDER BY a.step,a.created_at) items
    FROM grad_artifacts a WHERE a.workspace_id=$1 AND a.kind='checkpoint'
        AND (a.trainer_id=t.id OR a.run_id=r.id)
) states ON true
ORDER BY j.created_at DESC,j.id DESC
