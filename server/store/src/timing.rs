//! Claims, timed in the transaction that writes them and counted once it
//! commits, as `outcomes` counts finished jobs.
use crate::{
    metrics::{self, Histogram, CLAIM_LATENCY_BUCKETS},
    outcomes, StoreError,
};
use deadpool_postgres::tokio_postgres::Row;

/// Claims a transaction wrote, not yet counted.
#[must_use = "record timings once their transaction commits"]
#[derive(Default)]
pub(crate) struct Timed {
    /// Each claim's kind, and a first claim's seconds since the job became
    /// claimable.
    claims: Vec<(String, Option<f64>)>,
}

impl Timed {
    /// A new attempt, from the row a claim's `UPDATE` returned with
    /// [`columns`]. Only a first claim times its wait.
    pub(crate) fn claim(row: &Row) -> Result<Self, StoreError> {
        let wait = match row.try_get::<_, i32>("claim_attempt")? {
            1 => Some(row.try_get("claim_wait")?),
            _ => None,
        };
        Ok(Self {
            claims: vec![(row.try_get("claim_kind")?, wait)],
        })
    }

    /// Count them. Call this only after their transaction committed.
    pub(crate) fn record(self) {
        if self.claims.is_empty() {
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
        });
    }
}

/// When job `row` (its name or alias in a statement) last became claimable:
/// its creation, or its last [`CLAIMABLE`] stamp. A run's or eval's
/// `updated_at` counts too when it's later: before a first claim only its
/// creation and releases write it, so a replica without stamps still moves
/// it. Time the server spends preparing a claimable job before handing it
/// out, such as converting a legacy import's data, counts as waiting, and so
/// does any back-off (`retry_at`) before a job's first claim.
pub(crate) fn claimable_since(row: &str) -> String {
    format!(
        "CASE WHEN {row}.kind IN ('train','eval')
           THEN greatest(({row}.payload->>'claimable_at')::timestamptz,{row}.updated_at)
           ELSE coalesce(({row}.payload->>'claimable_at')::timestamptz,{row}.created_at) END"
    )
}

/// The claim columns of `table`, the job a claim's `UPDATE` leases, for its
/// `RETURNING`. Only a first claim reads its wait, so only it looks it up. A
/// first claim waited from when its job last became claimable
/// ([`claimable_since`]) until the lease is written (not the transaction's
/// start: a claim that waited for the claim lock waited). The `grad_jobs p`
/// subquery reads the job as it was before this `UPDATE`; the version
/// subquery reads the row it returns, for the `source_version` it pins.
///
/// A provider sync waits while its dataset has a pending version, so it's
/// claimable from when the latest one up to the version it pins became ready:
/// a fold readies its version and supersedes those below, so that's found
/// walking the key down from the pin. An inline push's version, ready as it's
/// created, never held it.
pub(crate) fn columns(table: &str) -> String {
    format!(
        "{} AS claim_kind,{table}.attempt AS claim_attempt,
         CASE WHEN {table}.attempt=1 THEN greatest(0,extract(epoch FROM clock_timestamp()-greatest(
           (SELECT {} FROM grad_jobs p WHERE p.id={table}.id),
           (SELECT v.ready_at FROM grad_dataset_versions v
            WHERE {table}.kind='import' AND {table}.payload->'source'->>'kind'='provider'
              AND v.dataset_id={table}.payload->>'dataset_id'
              AND v.version<=({table}.payload->>'source_version')::int
              AND v.ready_at>v.created_at
            ORDER BY v.version DESC LIMIT 1))))::float8 END AS claim_wait",
        outcomes::kind(table),
        claimable_since("p")
    )
}

/// The payload a queued job gets when it becomes claimable again: a run's
/// label eval completes or it's resumed, or an eval's client outputs are in.
/// For other kinds, nothing else that writes a waiting job (such as a
/// trainer's ops) restarts its wait.
pub(crate) const CLAIMABLE: &str = "jsonb_build_object('claimable_at',clock_timestamp())";
