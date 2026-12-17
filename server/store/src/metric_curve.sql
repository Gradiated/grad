-- A retry can rewrite a suffix of the curve. Walk backwards to find the
-- smallest subsequent step, then keep the newest point in each sample.
-- Only fetch full payloads after downsampling each of train and eval.
WITH points AS (
    SELECT seq, step,
           coalesce(jsonb_typeof(payload->'eval_loss') = 'number'
             OR (jsonb_typeof(payload->'eval_metrics') = 'object'
                 AND payload->'eval_metrics' <> '{}'::jsonb), false) AS has_eval,
           min(step) OVER (ORDER BY seq DESC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS later_step
    FROM grad_job_events WHERE job_id=$1 AND type='metric' AND seq>$2
), kept AS (
    SELECT seq, row_number() OVER (PARTITION BY has_eval ORDER BY seq) AS rn,
           count(*) OVER (PARTITION BY has_eval) AS n
    FROM points WHERE later_step IS NULL OR step < later_step
)
SELECT e.seq,e.attempt,e.type,e.step,e.payload,to_jsonb(e.created_at)
FROM kept JOIN grad_job_events e USING (seq)
WHERE (kept.n-kept.rn) % ceil(kept.n::numeric / $3::bigint)::bigint = 0
ORDER BY e.seq
