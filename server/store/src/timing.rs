//! Claims and run phases, timed in the transaction that writes them and
//! counted once it commits, as `outcomes` counts finished jobs. Phase events
//! are stamped, and claims and phase ends timed, when they're written, not at
//! their transaction's start: a wait for a lock counts in the phase it waited in.
use crate::{
    metrics::{self, Histogram, CLAIM_LATENCY_BUCKETS, RUN_PHASES, RUN_PHASE_BUCKETS},
    outcomes, StoreError,
};
use deadpool_postgres::tokio_postgres::Transaction;
use serde_json::Value;

/// Claims and phase ends a transaction wrote, not yet counted.
#[must_use = "record timings once their transaction commits"]
#[derive(Default)]
pub(crate) struct Timed {
    /// Each claim's kind, and a first claim's seconds since the job's creation.
    claims: Vec<(String, Option<f64>)>,
    /// Each phase a run attempt left, and its seconds in that phase.
    phases: Vec<(String, f64)>,
}

impl Timed {
    pub(crate) fn add(&mut self, other: Self) {
        self.claims.extend(other.claims);
        self.phases.extend(other.phases);
    }

    /// Count them. Call this only after their transaction committed.
    pub(crate) fn record(self) {
        if self.claims.is_empty() && self.phases.is_empty() {
            return;
        }
        metrics::time(|timings| {
            for (kind, wait) in self.claims {
                if let Some(wait) = wait {
                    timings
                        .claim_latency
                        .entry(kind.clone())
                        .or_insert_with(|| Histogram::new(CLAIM_LATENCY_BUCKETS))
                        .observe(wait);
                }
                *timings.attempts.entry(kind).or_default() += 1;
            }
            for (phase, seconds) in self.phases {
                timings
                    .phases
                    .entry(phase)
                    .or_insert_with(|| Histogram::new(RUN_PHASE_BUCKETS))
                    .observe(seconds);
            }
        });
    }
}

/// A new attempt of job `id`, which this transaction just claimed.
pub(crate) async fn claimed(tx: &Transaction<'_>, id: &str) -> Result<Timed, StoreError> {
    let row = tx
        .query_one(
            &format!(
                "SELECT {},attempt,greatest(0,extract(epoch FROM clock_timestamp()-created_at))::float8
                 FROM grad_jobs WHERE id=$1",
                outcomes::kind("grad_jobs")
            ),
            &[&id],
        )
        .await?;
    let wait = match row.try_get::<_, i32>(1)? {
        1 => Some(row.try_get(2)?),
        _ => None,
    };
    Ok(Timed {
        claims: vec![(row.try_get(0)?, wait)],
        phases: Vec::new(),
    })
}

/// Write a run's phase event for `attempt`, and time the phase it leaves.
/// A replayed event or a repeat of the same phase times nothing.
pub(crate) async fn enter(
    tx: &Transaction<'_>,
    id: &str,
    attempt: i32,
    key: &str,
    step: i32,
    payload: &Value,
) -> Result<Timed, StoreError> {
    Ok(write(tx, id, attempt, key, step, payload)
        .await?
        .unwrap_or_default())
}

/// Whether `step` is the first training step of run `id`'s `attempt`: the
/// attempt hasn't entered training, and its latest phase began at an earlier
/// step (a step during an evaluation at that step doesn't end it).
pub(crate) async fn first_step(
    tx: &Transaction<'_>,
    id: &str,
    attempt: i32,
    step: i32,
) -> Result<bool, StoreError> {
    let row = tx
        .query_one(
            "SELECT NOT EXISTS (SELECT FROM grad_job_events WHERE job_id=$1 AND attempt=$2
                AND type='phase' AND payload->>'phase'='training')
              AND coalesce((SELECT step<$3 FROM grad_job_events WHERE job_id=$1 AND type='phase'
                ORDER BY seq DESC LIMIT 1),false)",
            &[&id, &attempt, &step],
        )
        .await?;
    Ok(row.try_get(0)?)
}

/// Write a run's phase event, stamped now, and time nothing: the start of a
/// run's wait. Its sequence number, unless the event was already stored.
pub(crate) async fn mark(
    tx: &Transaction<'_>,
    id: &str,
    attempt: i32,
    key: &str,
    step: i32,
    payload: &Value,
) -> Result<Option<i64>, StoreError> {
    let row = tx
        .query_opt(
            "INSERT INTO grad_job_events(job_id,attempt,type,key,step,payload,created_at)
             VALUES ($1,$2,'phase',$3,$4,$5,clock_timestamp())
             ON CONFLICT (job_id,attempt,type,key) DO NOTHING RETURNING seq",
            &[&id, &attempt, &key, &step, payload],
        )
        .await?;
    Ok(row.map(|row| row.try_get(0)).transpose()?)
}

/// The phase event, if it was written, and the phase it ends.
async fn write(
    tx: &Transaction<'_>,
    id: &str,
    attempt: i32,
    key: &str,
    step: i32,
    payload: &Value,
) -> Result<Option<Timed>, StoreError> {
    let Some(seq) = mark(tx, id, attempt, key, step, payload).await? else {
        return Ok(None);
    };
    let left = current(tx, id, attempt, seq, false)
        .await?
        .filter(|(phase, _)| payload["phase"].as_str() != Some(phase));
    Ok(Some(Timed {
        claims: Vec::new(),
        phases: left.into_iter().collect(),
    }))
}

/// Time the phase a run's `attempt` ends in.
pub(crate) async fn end(tx: &Transaction<'_>, id: &str, attempt: i32) -> Result<Timed, StoreError> {
    Ok(Timed {
        claims: Vec::new(),
        phases: current(tx, id, attempt, i64::MAX, false)
            .await?
            .into_iter()
            .collect(),
    })
}

/// Time the phase a run's `attempt` ends in, if its lease is live when it
/// ends. A worker whose lease ran out stopped at an unknown time, as for an
/// interrupted attempt: its last phase isn't timed.
pub(crate) async fn end_live(
    tx: &Transaction<'_>,
    id: &str,
    attempt: i32,
) -> Result<Timed, StoreError> {
    Ok(Timed {
        claims: Vec::new(),
        phases: current(tx, id, attempt, i64::MAX, true)
            .await?
            .into_iter()
            .collect(),
    })
}

/// The phase `attempt` of run `id` was in before event `before`, with its
/// seconds from the first of the run's latest events for that phase until
/// `before` (now, when it doesn't exist). With `leased`, only if the job's
/// lease is live at that end. The server writes a `queued` phase with the
/// attempt before the one it waits for, and again on each resume: a wait is
/// timed from the latest one.
async fn current(
    tx: &Transaction<'_>,
    id: &str,
    attempt: i32,
    before: i64,
    leased: bool,
) -> Result<Option<(String, f64)>, StoreError> {
    let Some(row) = tx
        .query_opt(
            "WITH ended AS MATERIALIZED (
                SELECT coalesce((SELECT created_at FROM grad_job_events WHERE seq=$2),clock_timestamp()) AS at
            ), latest AS (
                SELECT seq,attempt,payload->>'phase' AS phase,created_at FROM grad_job_events
                WHERE job_id=$1 AND type='phase' AND seq<$2 ORDER BY seq DESC LIMIT 1
            )
            SELECT l.phase,l.attempt,greatest(0,extract(epoch FROM ended.at
                -CASE WHEN l.phase='queued' THEN l.created_at ELSE min(e.created_at) END))::float8
            FROM ended, latest l JOIN grad_job_events e ON e.job_id=$1 AND e.type='phase' AND e.seq<=l.seq
              AND e.seq>coalesce((SELECT max(d.seq) FROM grad_job_events d WHERE d.job_id=$1 AND d.type='phase'
                AND d.seq<l.seq AND (d.attempt,d.payload->>'phase') IS DISTINCT FROM (l.attempt,l.phase)),0)
            WHERE NOT $3 OR EXISTS (SELECT FROM grad_jobs j WHERE j.id=$1 AND j.lease_expires_at>ended.at)
            GROUP BY l.phase,l.attempt,l.created_at,ended.at",
            &[&id, &before, &leased],
        )
        .await?
    else {
        return Ok(None);
    };
    let Some(phase) = row.try_get::<_, Option<String>>(0)? else {
        return Ok(None);
    };
    let owner = row.try_get::<_, i32>(1)? + i32::from(phase == "queued");
    if owner != attempt || !RUN_PHASES.contains(&phase.as_str()) {
        return Ok(None);
    }
    Ok(Some((phase, row.try_get(2)?)))
}
