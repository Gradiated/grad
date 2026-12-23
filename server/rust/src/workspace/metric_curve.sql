-- Keep the same newest-first stride and separate eval quota as the hosted
-- curve. Rank only sequence numbers and fetch full metrics after sampling.
WITH points AS (
    SELECT seq, body->>'step' AS step,
           coalesce(json_type(body,'$.metric.eval_loss') IN ('real','integer')
             OR (json_type(body,'$.metric.eval_metrics') = 'object'
                 AND body->'metric'->'eval_metrics' <> '{}'), 0) AS has_eval,
           min(body->>'step') OVER (
               ORDER BY seq DESC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
           ) AS later_step
    FROM events WHERE run=?1 AND seq>?2 AND body->>'type'='metric'
), kept AS (
    SELECT seq, step, row_number() OVER (PARTITION BY has_eval ORDER BY seq DESC)-1 AS rank,
           count(*) OVER (PARTITION BY has_eval) AS n
    FROM points WHERE later_step IS NULL OR step < later_step
)
SELECT e.seq,e.body FROM kept JOIN events e USING (seq)
WHERE kept.rank % ((kept.n+?3-1)/?3) = 0 AND kept.step>?4
ORDER BY e.seq
