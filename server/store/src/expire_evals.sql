-- The caller holds a lock on the eval. Recheck dependencies after acquiring it.
WITH expired AS (
    UPDATE grad_evals SET outputs_expired = true
    WHERE id = $1 AND NOT EXISTS (
        SELECT FROM grad_active_eval_inputs WHERE workspace_id=$2 AND eval_id=$1
    ) RETURNING id
), removed AS (
    DELETE FROM grad_eval_outputs WHERE eval_id IN (SELECT id FROM expired)
    RETURNING trajectory_key
)
INSERT INTO grad_content_cleanup(key)
SELECT DISTINCT trajectory_key FROM removed WHERE trajectory_key IS NOT NULL
ON CONFLICT (key) DO UPDATE SET queued_at=now(),orphan_before=NULL,missing_since=NULL
