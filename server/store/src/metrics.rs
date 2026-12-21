//! Aggregates for metrics and autoscaling. A single query classifies queue
//! entries, counts leased workers and enforces per-workspace demand limits.
//! Job outcomes and queries are counted in this process, per replica.
use crate::{
    db::{Client, Transaction},
    Store, StoreError,
};
use deadpool_postgres::tokio_postgres::{types::Type, Error as PgError};
use futures_util::future::join;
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

/// grad_db_query_duration_seconds, grad_db_query_errors_total and
/// grad_db_queries_cancelled_total.
#[derive(Clone, Debug)]
pub struct Queries {
    pub duration: Histogram,
    pub errors: u64,
    pub cancelled: u64,
}

static QUERIES: LazyLock<Mutex<Queries>> = LazyLock::new(|| {
    Mutex::new(Queries {
        duration: Histogram::new(QUERY_DURATION_BUCKETS),
        errors: 0,
        cancelled: 0,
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
    RECORDED.with(|n| {
        let (timed, errors, cancelled) = n.get();
        n.set((timed + 1, errors + u64::from(failed), cancelled));
    });
}

/// A query whose caller stopped waiting before it finished.
pub(crate) fn record_cancelled() {
    QUERIES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .cancelled += 1;
    #[cfg(test)]
    RECORDED.with(|n| {
        let (timed, errors, cancelled) = n.get();
        n.set((timed, errors, cancelled + 1));
    });
}

#[cfg(test)]
thread_local! {
    /// Timed, failed and cancelled queries this thread recorded, for exact
    /// unit tests.
    static RECORDED: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// (timed, failed, cancelled) queries that `work` records on this thread.
#[cfg(test)]
pub(crate) async fn recorded<T>(work: impl Future<Output = T>) -> ((u64, u64, u64), T) {
    let (n, e, c) = RECORDED.get();
    let out = work.await;
    let (after_n, after_e, after_c) = RECORDED.get();
    ((after_n - n, after_e - e, after_c - c), out)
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
    pub oldest_seconds: Option<f64>,
    pub fair_share_wait: Option<f64>,
    pub over_limit: i64,
    pub workers: i64,
    pub worker_phases: BTreeMap<String, u64>,
    pub tokens_per_second: f64,
    pub gpu_memory_used_bytes: f64,
    pub gpu_utilization: f64,
}

pub struct Source {
    pub provider: String,
    pub count: i64,
    pub paused: i64,
    pub failures: i32,
    pub lag: Option<f64>,
}

/// Ages are seconds before `taken`, when the snapshot's transaction began,
/// and None when nothing waits. A row committed after that reads as negative:
/// its age at `taken` plus the time since is its age when served.
pub struct Snapshot {
    pub taken: Instant,
    pub kinds: BTreeMap<String, Kind>,
    pub workspaces: Vec<(String, String, String, i64)>,
    pub sources: Vec<Source>,
    pub lag: Option<f64>,
    /// The oldest dataset version with parts still waiting for its fold.
    pub unfolded_age: Option<f64>,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            taken: Instant::now(),
            kinds: BTreeMap::new(),
            workspaces: Vec::new(),
            sources: Vec::new(),
            lag: None,
            unfolded_age: None,
        }
    }
}

/// A queue snapshot gets 30 s after its checkout, the TypeScript server's
/// statement_timeout, and PostgreSQL enforces it: each query goes out with
/// what is left as its statement_timeout, in one protocol exchange so its
/// parsing and lock waits count too, and a transaction left idle ends after
/// 5 s, so the snapshot's locks don't outlast it. A statement still
/// unanswered 5 s after the budget ran out is on a connection that stopped
/// answering: it counts as failed and its session is closed, not pooled.
struct Budget(Instant);

impl Budget {
    fn start() -> Self {
        Self(Instant::now() + Duration::from_secs(30))
    }

    fn left(&self) -> Duration {
        self.0.saturating_duration_since(Instant::now())
    }

    /// `work`, cut off 5 s after the budget ran out.
    async fn answered<T>(&self, work: impl Future<Output = T>) -> Result<T, StoreError> {
        let limit = (self.0 + Duration::from_secs(5)).saturating_duration_since(Instant::now());
        crate::db::watchdog(limit, work)
            .await
            .ok_or(StoreError::Unavailable)
    }

    /// Begins the snapshot's transaction, and returns it with when its now()
    /// most likely is: halfway through BEGIN's round trip. Anything queued
    /// ahead of BEGIN on the connection, such as the ROLLBACK of a transaction
    /// dropped unfinished, moves the estimate by half its time: milliseconds.
    async fn begin<'a>(
        &self,
        session: &'a mut Client,
    ) -> Result<(Transaction<'a>, Instant), StoreError> {
        let sent = Instant::now();
        let tx = self.answered(session.transaction()).await??;
        let taken = sent + sent.elapsed() / 2;
        self.answered(tx.control("SET LOCAL idle_in_transaction_session_timeout = '5s'"))
            .await??;
        Ok((tx, taken))
    }

    /// Runs a `query_typed` query with what is left of the budget as its
    /// statement_timeout, sent together in one round trip. A budget with less
    /// than a millisecond left sends nothing: running out of time is no
    /// database failure.
    async fn run<T>(
        &self,
        tx: &Transaction<'_>,
        query: impl Future<Output = Result<T, PgError>>,
    ) -> Result<T, StoreError> {
        let left = self.left().as_millis();
        if left == 0 {
            return Err(StoreError::Unavailable);
        }
        let timeout = format!("SET LOCAL statement_timeout = {left}");
        // `join` polls the SET first, so PostgreSQL gets it first, and waits
        // for both: each is recorded with its own outcome.
        let (set, rows) = self.answered(join(tx.control(&timeout), query)).await?;
        set?;
        Ok(rows?)
    }
}

fn oldest(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    a.into_iter().chain(b).reduce(f64::max)
}

impl Store {
    /// Jobs this process refused over the queue limits since it started.
    pub fn queue_rejections(&self) -> BTreeMap<&'static str, u64> {
        self.rejections
            .lock()
            .map(|counts| counts.clone())
            .unwrap_or_default()
    }

    pub async fn metrics_snapshot(&self, by_workspace: bool) -> Result<Snapshot, StoreError> {
        let mut session = self.db().await?;
        let budget = Budget::start();
        let mut snapshot = Snapshot::default();
        let (client, taken) = budget.begin(&mut session).await?;
        snapshot.taken = taken;
        for kind in KINDS {
            snapshot.kinds.insert(kind.into(), Kind::default());
        }
        for row in budget.run(&client, client.query_typed("SELECT provider,count(*),count(*) FILTER(WHERE status='paused'),
            coalesce(max(consecutive_failures),0)::int,
            (max(EXTRACT(epoch FROM now()-coalesce(last_synced_at,created_at))) FILTER(WHERE status='active' AND schedule IS NOT NULL))::float8
            FROM grad_sources GROUP BY provider",&[])).await?{
            snapshot.sources.push(Source{provider:row.try_get(0)?,count:row.try_get(1)?,paused:row.try_get(2)?,failures:row.try_get(3)?,lag:row.try_get(4)?});
        }
        // As v0.4.2: a view's empty version waits for its filter, not a fold.
        snapshot.unfolded_age = budget.run(&client, client.query_typed_one(
            "SELECT extract(epoch FROM now()-min(v.created_at))::float8 FROM grad_dataset_versions v
             WHERE v.state='pending' AND EXISTS (SELECT 1 FROM grad_dataset_parts p
               WHERE p.dataset_id=v.dataset_id AND p.version=v.version)",
            &[],
        ))
        .await?
        .try_get(0)?;
        // grad_jobs goes last, so the snapshot holds its lock only through its
        // own query: DDL queued behind that lock blocks every job query.
        let rows=budget.run(&client, client.query_typed("WITH jobs AS (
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
        SELECT kind,state,CASE WHEN $2 THEN workspace_id END,sum(n)::bigint,sum(open)::bigint,max(age)::float8,NULL::text[]
            FROM grouped GROUP BY 1,2,3
        UNION ALL
        SELECT pool,'cap',NULL,sum(greatest(0,q-greatest(0,cap-r)))::bigint,0,
            (max(EXTRACT(epoch FROM now()-oldest)) FILTER(WHERE q>0 AND r<cap))::float8,NULL::text[]
            FROM demand GROUP BY pool
        UNION ALL
        SELECT kind,'worker',NULL,count(DISTINCT worker_id),0,
            (max(EXTRACT(epoch FROM now()-coalesce(billed_at,updated_at))) FILTER (WHERE status='running'))::float8,
            array_agg(id || ':' || attempt)
            FROM grad_jobs WHERE worker_id IS NOT NULL AND lease_expires_at>now() GROUP BY kind",
            &[(&self.limits.running(),Type::JSONB),(&by_workspace,Type::BOOL)])).await?;
        let mut leased = BTreeMap::new();
        for row in rows {
            let kind: &str = row.try_get(0)?;
            let state: &str = row.try_get(1)?;
            let n: i64 = row.try_get(3)?;
            let age: Option<f64> = row.try_get(5)?;
            let Some(entry) = snapshot.kinds.get_mut(kind) else {
                continue;
            };
            match state {
                "worker" => {
                    entry.workers = n;
                    leased.insert(kind.to_owned(), row.try_get::<_, Vec<String>>(6)?);
                    snapshot.lag = oldest(snapshot.lag, age);
                }
                "cap" => {
                    entry.over_limit = n;
                    entry.fair_share_wait = age;
                }
                _ => {
                    entry.open += row.try_get::<_, i64>(4)?;
                    entry.oldest_seconds = oldest(entry.oldest_seconds, age);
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
        budget.answered(client.commit()).await??;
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

    /// The snapshot's limits as PostgreSQL sees them, one deadline across a
    /// query's lock wait and run, and a spent budget that sends nothing.
    #[tokio::test(flavor = "current_thread")]
    async fn the_snapshot_budget_reaches_postgres() {
        let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
            return;
        };
        let store = Store::connect_lazy(&url).unwrap();
        let mut session = store.db().await.unwrap();
        let budget = Budget::start();
        let (tx, _) = budget.begin(&mut session).await.unwrap();
        let show = "SHOW idle_in_transaction_session_timeout";
        let idle: String = budget
            .run(&tx, tx.query_typed_one(show, &[]))
            .await
            .unwrap()
            .get(0);
        assert_eq!(idle, "5s");
        let left =
            "SELECT extract(epoch FROM current_setting('statement_timeout')::interval)::float8";
        let left: f64 = budget
            .run(&tx, tx.query_typed_one(left, &[]))
            .await
            .unwrap()
            .get(0);
        assert!(left > 25. && left <= 30., "{left}");
        let spent = Budget(Instant::now());
        let (counts, skipped) = recorded(spent.run(&tx, tx.query_typed_one("SELECT 1", &[]))).await;
        assert!(matches!(skipped, Err(StoreError::Unavailable)));
        assert_eq!(counts, (0, 0, 0));
        drop(tx);

        // A lock wait of 0.7 s and a run of 0.6 s each fit a 1 s budget, but
        // not together.
        let table = crate::new_id("grad_budget");
        let admin = store.db().await.unwrap();
        admin
            .batch_execute(&format!(
                "CREATE TABLE {table} (x int); INSERT INTO {table} VALUES (1)"
            ))
            .await
            .unwrap();
        let mut locker = store.db().await.unwrap();
        let lock = locker.transaction().await.unwrap();
        lock.batch_execute(&format!("LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE"))
            .await
            .unwrap();
        let release = async {
            tokio::time::sleep(Duration::from_millis(700)).await;
            lock.commit().await.unwrap();
        };
        let budget = Budget(Instant::now() + Duration::from_secs(1));
        let (tx, _) = budget.begin(&mut session).await.unwrap();
        let slow = format!("SELECT pg_sleep(0.6) FROM {table}");
        let (counts, ((), slow)) =
            recorded(join(release, budget.run(&tx, tx.query_typed(&slow, &[])))).await;
        assert!(
            matches!(slow, Err(StoreError::Query(ref code)) if code == "57014"),
            "{slow:?}"
        );
        assert_eq!(counts, (1, 1, 0));
        // In the aborted transaction the SET fails, and so does the query
        // sent with it: two failures, each recorded once.
        let budget = Budget::start();
        let (counts, aborted) =
            recorded(budget.run(&tx, tx.query_typed_one("SELECT 1", &[]))).await;
        assert!(
            matches!(aborted, Err(StoreError::Query(ref code)) if code == "25P02"),
            "{aborted:?}"
        );
        assert_eq!(counts, (2, 2, 0));
        drop(tx);
        admin
            .batch_execute(&format!("DROP TABLE {table}"))
            .await
            .unwrap();
    }
}
