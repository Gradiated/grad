-- The trainer chooses the later checkpoint on a tie. Older checkpoints
-- carry only a metric name, so infer the direction for those rows.
WITH eligible AS (
    SELECT id, step, attempt, row_number() OVER (ORDER BY step DESC, attempt DESC) AS position,
        CASE WHEN manifest->>'metric_mode' = 'min'
               OR (manifest->>'metric_mode' IS DISTINCT FROM 'max'
                   AND manifest->>'metric_name' IN ('eval_loss', 'eval_kl', 'loss'))
             THEN -eval_score ELSE eval_score END AS score
    FROM grad_artifacts
    WHERE kind = 'checkpoint' AND run_id = $1 AND expired_at IS NULL
      AND (expires_at IS NULL OR expires_at > now())
), pins AS (
    SELECT $2::boolean AS closing,
           (SELECT id FROM eligible WHERE score IS NOT NULL
            ORDER BY score DESC, step DESC, attempt DESC LIMIT 1) AS best_id,
           (SELECT id FROM eligible ORDER BY step DESC, attempt DESC LIMIT 1) AS final_id
)
UPDATE grad_artifacts a
SET best = CASE WHEN closing THEN a.id IS NOT DISTINCT FROM best_id ELSE a.best END,
    final = CASE WHEN closing THEN a.id IS NOT DISTINCT FROM final_id ELSE a.final END,
    expires_at = CASE
        WHEN closing AND a.id IN (best_id, final_id) THEN NULL
        WHEN NOT closing THEN now()
        ELSE a.expires_at END
FROM pins
WHERE a.run_id = $1 AND a.kind = 'checkpoint' AND (
    (closing AND (a.best OR a.final OR a.id IN (best_id, final_id))) OR
    (NOT closing AND a.id IN (SELECT id FROM eligible WHERE position > 3)
        AND a.id IS DISTINCT FROM best_id AND NOT a.best AND NOT a.final AND a.expires_at IS NOT NULL)
)
RETURNING a.id
