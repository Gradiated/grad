//! Aggregates for metrics and autoscaling. A single query classifies queue
//! entries, counts leased workers and enforces per-workspace demand limits.
//! Job outcomes and queries are counted in this process, per replica.
use crate::{
    db::{Client, Transaction},
    Store, StoreError,
};
use deadpool_postgres::tokio_postgres::Error as PgError;
use std::{
    collections::BTreeMap,
    future::Future,
    sync::{LazyLock, Mutex, PoisonError},
    time::{Duration, Instant},
};

/// Every grad_job_failures_total `error_code`.
pub const JOB_ERROR_CODES: [&str; 5] = [
    "attempts_exhausted",
    "preemptions_exhausted",
    "invalid_artifact",
    "source_unavailable",
    "job_error",
];

/// (kind, terminal statuses, error codes) for every series a kind can reach,
/// exported at 0 before its first job finishes. Only train and eval jobs are
/// cancelled or preempted, only artifact imports carry an artifact's code,
/// and trainers never count failed attempts.
pub const REACHABLE_OUTCOMES: [(&str, &[&str], &[&str]); 6] = [
    (
        "train",
        &[
            "completed",
            "failed",
            "cancelled",
            "stopped_budget",
            "stopped_balance",
        ],
        &["attempts_exhausted", "preemptions_exhausted", "job_error"],
    ),
    (
        "eval",
        &["completed", "failed", "cancelled"],
        &["attempts_exhausted", "preemptions_exhausted", "job_error"],
    ),
    (
        "import",
        &["completed", "failed"],
        &[
            "attempts_exhausted",
            "invalid_artifact",
            "source_unavailable",
            "job_error",
        ],
    ),
    (
        "sync",
        &["completed", "failed"],
        &["attempts_exhausted", "job_error"],
    ),
    (
        "dataset",
        &["completed", "failed"],
        &["attempts_exhausted", "job_error"],
    ),
    ("trainer", &["completed", "failed"], &["job_error"]),
];

/// grad_job_duration_seconds buckets, from minutes of setup to two days.
pub const JOB_DURATION_BUCKETS: &[f64] = &[
    10., 30., 60., 300., 600., 1800., 3600., 7200., 14400., 28800., 86400., 172800.,
];

/// A Prometheus histogram: observations per bucket (not cumulative), with
/// those above the last bound counted only in `count`.
#[derive(Clone, Debug)]
pub struct Histogram {
    pub bounds: &'static [f64],
    pub buckets: Vec<u64>,
    pub sum: f64,
    pub count: u64,
}

impl Histogram {
    pub fn new(bounds: &'static [f64]) -> Self {
        Self {
            bounds,
            buckets: vec![0; bounds.len()],
            sum: 0.,
            count: 0,
        }
    }

    pub fn observe(&mut self, value: f64) {
        if let Some(i) = self.bounds.iter().position(|bound| value <= *bound) {
            self.buckets[i] += 1;
        }
        self.sum += value;
        self.count += 1;
    }
}

/// Labels: (kind, recipe_kind, status) and (kind, recipe_kind, error_code).
#[derive(Clone, Debug, Default)]
pub struct JobOutcomes {
    pub durations: BTreeMap<(String, String, String), Histogram>,
    pub failures: BTreeMap<(String, String, String), u64>,
}

static OUTCOMES: Mutex<JobOutcomes> = Mutex::new(JobOutcomes {
    durations: BTreeMap::new(),
    failures: BTreeMap::new(),
});

/// The jobs this process has finished since it started.
pub fn job_outcomes() -> JobOutcomes {
    OUTCOMES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

pub(crate) fn record(f: impl FnOnce(&mut JobOutcomes)) {
    f(&mut OUTCOMES.lock().unwrap_or_else(PoisonError::into_inner));
}

/// grad_db_query_duration_seconds buckets, from 5 ms to 30 s.
pub const QUERY_DURATION_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1., 2.5, 5., 10., 30.,
];

/// grad_db_query_duration_seconds and grad_db_query_errors_total.
#[derive(Clone, Debug)]
pub struct Queries {
    pub duration: Histogram,
    pub errors: u64,
}

static QUERIES: LazyLock<Mutex<Queries>> = LazyLock::new(|| {
    Mutex::new(Queries {
        duration: Histogram::new(QUERY_DURATION_BUCKETS),
        errors: 0,
    })
});

/// The PostgreSQL queries this process has sent since it started.
pub fn queries() -> Queries {
    QUERIES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

pub(crate) fn record_query(elapsed: Duration, failed: bool) {
    let mut queries = QUERIES.lock().unwrap_or_else(PoisonError::into_inner);
    queries.duration.observe(elapsed.as_secs_f64());
    queries.errors += u64::from(failed);
    #[cfg(test)]
    RECORDED.with(|n| n.set((n.get().0 + 1, n.get().1 + u64::from(failed))));
}

#[cfg(test)]
thread_local! {
    /// Queries and failures this thread recorded, for exact unit tests.
    pub(crate) static RECORDED: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

pub const KINDS: [&str; 6] = ["train", "trainer", "import", "sync", "dataset", "eval"];
pub const STATES: [&str; 7] = [
    "queued",
    "blocked",
    "rate_limited",
    "waiting_for_compute",
    "running",
    "awaiting_outputs",
    "awaiting_scores",
];

#[derive(Default)]
pub struct Kind {
    pub jobs: BTreeMap<String, i64>,
    pub open: i64,
    pub oldest_seconds: f64,
    pub fair_share_wait: f64,
    pub over_limit: i64,
    pub workers: i64,
    pub worker_phases: BTreeMap<String, u64>,
    pub tokens_per_second: f64,
    pub gpu_memory_used_bytes: f64,
    pub gpu_utilization: f64,
    pub rejections: u64,
}

pub struct Source {
    pub provider: String,
    pub count: i64,
    pub paused: i64,
    pub failures: i32,
    pub lag: f64,
}

#[derive(Default)]
pub struct Snapshot {
    pub kinds: BTreeMap<String, Kind>,
    pub workspaces: Vec<(String, String, String, i64)>,
    pub sources: Vec<Source>,
    pub lag: f64,
    /// Seconds the oldest dataset version with parts has waited for its fold.
    pub unfolded_age: f64,
}

/// A queue snapshot gets 30 s in all after its checkout, the TypeScript
/// server's statement_timeout, and PostgreSQL enforces it: each query's
/// statement_timeout is what is left when it starts, and a transaction left
/// idle ends after 5 s, so the snapshot's locks don't outlast it. A statement
/// still unanswered 5 s past what was left is on a connection that stopped
/// answering: it counts as failed and its session is closed, not pooled.
struct Budget(Instant);

impl Budget {
    fn start() -> Self {
        Self(Instant::now() + Duration::from_secs(30))
    }

    fn left(&self) -> Duration {
        self.0.saturating_duration_since(Instant::now())
    }

    async fn answered<T>(
        &self,
        statement: impl Future<Output = Result<T, PgError>>,
    ) -> Result<T, StoreError> {
        Ok(
            crate::db::watchdog(self.left() + Duration::from_secs(5), statement)
                .await
                .ok_or(StoreError::Unavailable)??,
        )
    }

    async fn begin<'a>(&self, session: &'a mut Client) -> Result<Transaction<'a>, StoreError> {
        let tx = self.answered(session.transaction()).await?;
        self.answered(tx.control("SET LOCAL idle_in_transaction_session_timeout = '5s'"))
            .await?;
        Ok(tx)
    }

    /// Runs a query with what is left of the budget as its timeout. A spent
    /// budget sends nothing: running out of time is no database failure.
    async fn run<T>(
        &self,
        tx: &Transaction<'_>,
        query: impl Future<Output = Result<T, PgError>>,
    ) -> Result<T, StoreError> {
        let left = self.left();
        if left.is_zero() {
            return Err(StoreError::Unavailable);
        }
        let timeout = format!("SET LOCAL statement_timeout = {}", left.as_millis().max(1));
        // Polled in order, the timeout goes out ahead of the query, in the
        // same round trip.
        let ((), rows) =
            tokio::try_join!(self.answered(tx.control(&timeout)), self.answered(query))?;
        Ok(rows)
    }
}

impl Store {
    pub async fn metrics_snapshot(&self, by_workspace: bool) -> Result<Snapshot, StoreError> {
        let mut session = self.db().await?;
        let budget = Budget::start();
        let client = budget.begin(&mut session).await?;
        let mut snapshot = Snapshot::default();
        for kind in KINDS {
            snapshot.kinds.insert(kind.into(), Kind::default());
        }
        if let Ok(counts) = self.rejections.lock() {
            for (kind, n) in counts.iter() {
                if let Some(entry) = snapshot.kinds.get_mut(*kind) {
                    entry.rejections = *n;
                }
            }
        }
        let rows=budget.run(&client, client.query("WITH jobs AS (
            SELECT j.kind AS pool, CASE WHEN j.kind='import' AND j.payload->'source' ? 'source_id' THEN 'sync' ELSE j.kind END AS kind,
              CASE WHEN j.status='running' AND j.lease_expires_at<=now() THEN 'queued'
                   WHEN j.status='queued' AND j.waiting_on IS NOT NULL THEN 'blocked'
                   WHEN j.status='queued' AND j.kind='eval'
                     AND (j.payload->>'eval_retry_at')::timestamptz>now() THEN 'rate_limited'
                   WHEN j.status='queued' AND p.phase='waiting_for_compute' THEN 'waiting_for_compute' ELSE j.status END AS state,
              j.workspace_id, CASE WHEN j.kind='eval' AND j.status='queued'
                  THEN greatest(j.updated_at,(j.payload->>'eval_retry_at')::timestamptz)
                  ELSE j.updated_at END AS updated_at,
              j.worker_id IS NOT NULL AND j.lease_expires_at>now() AS leased
            FROM grad_jobs j LEFT JOIN LATERAL (
                SELECT e.payload->>'phase' AS phase FROM grad_job_events e WHERE e.job_id=j.id AND e.type='phase' ORDER BY e.seq DESC LIMIT 1
            ) p ON j.status='queued'
            WHERE j.status IN ('queued','running','awaiting_outputs','awaiting_scores') OR j.worker_id IS NOT NULL
        ), grouped AS (
            SELECT pool,kind,state,workspace_id,count(*) AS n,
              count(*) FILTER(WHERE state IN ('queued','waiting_for_compute') OR leased) AS open,
              max(EXTRACT(epoch FROM now()-updated_at)) FILTER(WHERE state IN ('queued','waiting_for_compute')) AS age
            FROM jobs GROUP BY 1,2,3,4
        ), demand AS (
            SELECT pool, workspace_id, min(updated_at) FILTER(WHERE state IN ('queued','waiting_for_compute')) AS oldest,
                count(*) FILTER(WHERE state IN ('queued','waiting_for_compute')) AS q,
                count(*) FILTER(WHERE state='running' AND leased) AS r, coalesce(($1::jsonb->>pool)::int,8) AS cap
            FROM jobs GROUP BY 1,2
        )
        SELECT kind,state,CASE WHEN $2 THEN workspace_id END,sum(n)::bigint,sum(open)::bigint,coalesce(max(age),0)::float8,NULL::text[]
            FROM grouped GROUP BY 1,2,3
        UNION ALL
        SELECT pool,'cap',NULL,sum(greatest(0,q-greatest(0,cap-r)))::bigint,0,
            coalesce(max(EXTRACT(epoch FROM now()-oldest)) FILTER(WHERE q>0 AND r<cap),0)::float8,NULL::text[]
            FROM demand GROUP BY pool
        UNION ALL
        SELECT kind,'worker',NULL,count(DISTINCT worker_id),0,
            coalesce(max(EXTRACT(epoch FROM now()-coalesce(billed_at,updated_at))) FILTER (WHERE status='running'),0)::float8,
            array_agg(id || ':' || attempt)
            FROM grad_jobs WHERE worker_id IS NOT NULL AND lease_expires_at>now() GROUP BY kind",
            &[&self.limits.running(),&by_workspace])).await?;
        let mut leased = BTreeMap::new();
        for row in rows {
            let kind: &str = row.try_get(0)?;
            let state: &str = row.try_get(1)?;
            let n: i64 = row.try_get(3)?;
            let age: f64 = row.try_get(5)?;
            let Some(entry) = snapshot.kinds.get_mut(kind) else {
                continue;
            };
            match state {
                "worker" => {
                    entry.workers = n;
                    leased.insert(kind.to_owned(), row.try_get::<_, Vec<String>>(6)?);
                    snapshot.lag = snapshot.lag.max(age);
                }
                "cap" => {
                    entry.over_limit = n;
                    entry.fair_share_wait = age.max(0.);
                }
                _ => {
                    entry.open += row.try_get::<_, i64>(4)?;
                    entry.oldest_seconds = entry.oldest_seconds.max(age);
                    if STATES.contains(&state) {
                        *entry.jobs.entry(state.into()).or_default() += n;
                        if let Some(ws) = row.try_get::<_, Option<String>>(2)? {
                            snapshot
                                .workspaces
                                .push((ws, kind.to_owned(), state.to_owned(), n));
                        }
                    }
                }
            }
        }
        // Imports and source syncs share one concurrency cap. Never subtract
        // their excess from a different kind in the same worker pool.
        for pool in KINDS {
            let mut excess = snapshot.kinds[pool].over_limit;
            for kind in [pool, "sync"] {
                let Some(entry) = snapshot.kinds.get_mut(kind) else {
                    continue;
                };
                let take = excess.min(entry.open);
                entry.open -= take;
                excess -= take;
                if pool != "import" || excess == 0 {
                    break;
                }
            }
        }
        for row in budget.run(&client, client.query("SELECT provider,count(*),count(*) FILTER(WHERE status='paused'),
            coalesce(max(consecutive_failures),0)::int,
            coalesce(max(EXTRACT(epoch FROM now()-coalesce(last_synced_at,created_at))) FILTER(WHERE status='active' AND schedule IS NOT NULL),0)::float8
            FROM grad_sources GROUP BY provider",&[])).await?{
            snapshot.sources.push(Source{provider:row.try_get(0)?,count:row.try_get(1)?,paused:row.try_get(2)?,failures:row.try_get(3)?,lag:row.try_get(4)?});
        }
        // As v0.4.2: a view's empty version waits for its filter, not a fold.
        snapshot.unfolded_age = budget.run(&client, client.query_one(
            "SELECT coalesce(extract(epoch FROM now()-min(v.created_at)),0)::float8 FROM grad_dataset_versions v
             WHERE v.state='pending' AND EXISTS (SELECT 1 FROM grad_dataset_parts p
               WHERE p.dataset_id=v.dataset_id AND p.version=v.version)",
            &[],
        ))
        .await?
        .try_get(0)?;
        budget.answered(client.commit()).await?;
        drop(session);
        futures_util::future::join_all(snapshot.kinds.iter_mut().filter_map(|(kind, entry)| {
            leased
                .remove(kind)
                .map(|attempts| self.worker_stats(attempts, entry))
        }))
        .await;
        Ok(snapshot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The snapshot's limits as PostgreSQL sees them, and a spent budget that
    /// sends nothing.
    #[tokio::test(flavor = "current_thread")]
    async fn the_snapshot_budget_reaches_postgres() {
        let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
            return;
        };
        let store = Store::connect_lazy(&url).unwrap();
        let mut session = store.db().await.unwrap();
        let budget = Budget::start();
        let tx = budget.begin(&mut session).await.unwrap();
        let show = "SHOW idle_in_transaction_session_timeout";
        let idle: String = budget
            .run(&tx, tx.query_one(show, &[]))
            .await
            .unwrap()
            .get(0);
        assert_eq!(idle, "5s");
        let left =
            "SELECT extract(epoch FROM current_setting('statement_timeout')::interval)::float8";
        let left: f64 = budget
            .run(&tx, tx.query_one(left, &[]))
            .await
            .unwrap()
            .get(0);
        assert!(left > 25. && left <= 30., "{left}");
        let spent = Budget(Instant::now());
        let before = RECORDED.get();
        let skipped = spent.run(&tx, tx.query_one("SELECT 1", &[])).await;
        assert!(matches!(skipped, Err(StoreError::Unavailable)));
        assert_eq!(RECORDED.get(), before);
    }
}
