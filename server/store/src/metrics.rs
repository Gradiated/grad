//! Aggregates for metrics and autoscaling. A single query classifies queue
//! entries, counts leased workers and enforces per-workspace demand limits.
//! Job outcomes, claims and queries are counted in this process, per replica.
use crate::{db::Client, Store, StoreError};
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
/// exported at 0 before its first job finishes. Only train and eval jobs can
/// be cancelled. Imports and syncs also have a preemption budget.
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
            "preemptions_exhausted",
            "invalid_artifact",
            "source_unavailable",
            "job_error",
        ],
    ),
    (
        "sync",
        &["completed", "failed"],
        &["attempts_exhausted", "preemptions_exhausted", "job_error"],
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

/// grad_job_claim_latency_seconds buckets: from a job becoming claimable to
/// its first claim, waiting for a worker.
pub const CLAIM_LATENCY_BUCKETS: &[f64] = &[
    1., 5., 15., 30., 60., 120., 300., 600., 1800., 3600., 7200., 21600., 86400.,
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

/// Every grad_checkpoints_total `reason`.
pub const CHECKPOINT_REASONS: [&str; 2] = ["periodic", "emergency"];

static CHECKPOINTS: Mutex<BTreeMap<(String, &str), u64>> = Mutex::new(BTreeMap::new());

/// Checkpoints this process registered since it started, by
/// (recipe_kind, reason).
pub fn checkpoints() -> BTreeMap<(String, &'static str), u64> {
    CHECKPOINTS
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

/// The TypeScript server's rule (`observeCheckpoint` in
/// `server/api/src/telemetry/metrics.ts` at `c5de13fb^`). The worker sends
/// `reason: "emergency"` for a save made before its compute goes away.
pub(crate) fn checkpoint_reason(metadata: &serde_json::Value) -> &'static str {
    if metadata["emergency"] == true || metadata["reason"] == "emergency" {
        "emergency"
    } else {
        "periodic"
    }
}

/// Count a new checkpoint. Call this only after its transaction committed.
pub(crate) fn count_checkpoint(recipe_kind: &str, reason: &'static str) {
    *CHECKPOINTS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry((recipe_kind.to_owned(), reason))
        .or_default() += 1;
}

/// Claims by kind: attempts, and first claims' waits.
#[derive(Clone, Debug, Default)]
pub struct JobTimings {
    pub attempts: BTreeMap<String, u64>,
    pub claim_latency: BTreeMap<String, Histogram>,
}

static TIMINGS: Mutex<JobTimings> = Mutex::new(JobTimings {
    attempts: BTreeMap::new(),
    claim_latency: BTreeMap::new(),
});

/// The claims this process has counted since it started.
pub fn job_timings() -> JobTimings {
    TIMINGS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

pub(crate) fn time(f: impl FnOnce(&mut JobTimings)) {
    f(&mut TIMINGS.lock().unwrap_or_else(PoisonError::into_inner));
}

/// The ops whose 404 counts: neither can miss a key.
pub(crate) const PUT: &str = "put";
pub(crate) const LIST_OLDER: &str = "listOlder";

/// Every grad_storage_operation_* `op`, named as the TypeScript server named
/// them. The presigners come last: only an S3 bucket has them.
pub const STORAGE_OPS: [&str; 10] = [
    PUT,
    "get",
    "getRange",
    "getStream",
    "head",
    LIST_OLDER,
    "delete",
    "copy",
    "presignUpload",
    "presignDownload",
];

/// grad_storage_operation_duration_seconds buckets, as the TypeScript server's.
pub const STORAGE_DURATION_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1., 2.5, 5., 10., 30.,
];

/// Object storage calls by `op`: their durations and unexpected failures.
#[derive(Clone, Debug, Default)]
pub struct StorageOps {
    pub durations: BTreeMap<&'static str, Histogram>,
    pub errors: BTreeMap<&'static str, u64>,
    /// Calls whose caller stopped waiting before they finished.
    pub cancelled: BTreeMap<&'static str, u64>,
}

static STORAGE: Mutex<StorageOps> = Mutex::new(StorageOps {
    durations: BTreeMap::new(),
    errors: BTreeMap::new(),
    cancelled: BTreeMap::new(),
});

/// The object storage calls this process has made since it started.
pub fn storage_ops() -> StorageOps {
    STORAGE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// One call's duration, and its failure, under one lock, so a scrape sees
/// both or neither.
pub(crate) fn observe_storage(op: &'static str, seconds: f64, failed: bool) {
    let mut ops = STORAGE.lock().unwrap_or_else(PoisonError::into_inner);
    ops.durations
        .entry(op)
        .or_insert_with(|| Histogram::new(STORAGE_DURATION_BUCKETS))
        .observe(seconds);
    if failed {
        *ops.errors.entry(op).or_default() += 1;
    }
}

pub(crate) fn count_storage_error(op: &'static str) {
    let mut ops = STORAGE.lock().unwrap_or_else(PoisonError::into_inner);
    *ops.errors.entry(op).or_default() += 1;
}

/// A call its caller stopped waiting for: no outcome, so no duration either.
pub(crate) fn cancel_storage(op: &'static str) {
    let mut ops = STORAGE.lock().unwrap_or_else(PoisonError::into_inner);
    *ops.cancelled.entry(op).or_default() += 1;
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
    pub queued_gpu_gb: f64,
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

/// Ages are seconds before `taken`, when PostgreSQL most likely started the
/// snapshot's first query, and None when nothing waits. A row committed after
/// that reads as negative: its age at `taken` plus the time since is its age
/// when served.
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
/// statement_timeout, and PostgreSQL enforces it. Each query runs on its own,
/// so it holds its locks and its now() only while it runs, behind a
/// `SET statement_timeout` of what is left, sent with it in one round trip.
/// It is one protocol exchange, so its parsing and lock waits count too. A
/// statement still unanswered 5 s after the budget ran out is on a connection
/// that stopped answering: it counts as failed, and the session is closed.
struct Budget(Instant);

impl Budget {
    fn start() -> Self {
        Self(Instant::now() + Duration::from_secs(30))
    }

    fn left(&self) -> Duration {
        self.0.saturating_duration_since(Instant::now())
    }

    /// Until 5 s after the budget ran out: the snapshot's cutoff.
    fn grace(&self) -> Duration {
        (self.0 + Duration::from_secs(5)).saturating_duration_since(Instant::now())
    }

    /// `work`, cut off at the snapshot's cutoff.
    async fn answered<T>(&self, work: impl Future<Output = T>) -> Result<T, StoreError> {
        crate::db::watchdog(self.grace(), work)
            .await
            .ok_or(StoreError::Unavailable)
    }

    /// Runs a `query_typed` query with what is left of the budget as its
    /// statement_timeout, and returns it with when PostgreSQL most likely
    /// started it, and so took its now() and its ages: halfway through the
    /// round trip of the SET just ahead of it. With under 100 ms left it sends
    /// nothing: the query would hardly finish, and running out of time is no
    /// database failure. So the session's timeout never drops below 100 ms,
    /// which leaves the RESET after the snapshot room to run.
    async fn run<T>(
        &self,
        session: &Client,
        query: impl Future<Output = Result<T, PgError>>,
    ) -> Result<(T, Instant), StoreError> {
        let left = self.left();
        if left < Duration::from_millis(100) {
            return Err(StoreError::Unavailable);
        }
        let left = left.as_millis();
        let timeout = format!("SET statement_timeout = {left}");
        let sent = Instant::now();
        let set = async { (session.control(&timeout).await, Instant::now()) };
        // `join` polls the SET first, so PostgreSQL gets it first, and waits
        // for both: each is recorded with its own outcome.
        let ((set, answered), rows) = self.answered(join(set, query)).await?;
        set?;
        Ok((rows?, sent + (answered - sent) / 2))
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
        let session = self.db().await?;
        // Its statement_timeout must not reach the pool: the session is only
        // pooled again once it is reset.
        session.close_on_drop();
        let budget = Budget::start();
        let result = self.snapshot_queries(&session, &budget, by_workspace).await;
        // A session that still answers is reset for the pool, after an error
        // too, within 5 s and the snapshot's cutoff. With under a second of
        // that left it is closed unasked, as a reset cut short would count a
        // healthy connection's statement as failed. After a watchdog, or with
        // the connection gone, it is closed.
        let limit = budget.grace().min(Duration::from_secs(5));
        if session.answering() && limit >= Duration::from_secs(1) {
            let reset = session.control("RESET statement_timeout");
            if let Some(Ok(())) = crate::db::watchdog(limit, reset).await {
                session.pool_on_drop();
            }
        }
        drop(session);
        let (mut snapshot, mut leased) = result?;
        futures_util::future::join_all(snapshot.kinds.iter_mut().filter_map(|(kind, entry)| {
            leased
                .remove(kind)
                .map(|attempts| self.worker_stats(attempts, entry))
        }))
        .await;
        Ok(snapshot)
    }

    /// The snapshot's queries, and the attempts each kind's workers lease.
    async fn snapshot_queries(
        &self,
        session: &Client,
        budget: &Budget,
        by_workspace: bool,
    ) -> Result<(Snapshot, BTreeMap<String, Vec<String>>), StoreError> {
        // Awaited on its own, so a SET PostgreSQL refuses stops the snapshot
        // before any query runs without a limit. Later queries' SETs only
        // lower it.
        let limit = format!("SET statement_timeout = {}", budget.left().as_millis());
        budget.answered(session.control(&limit)).await??;
        let mut snapshot = Snapshot::default();
        for kind in KINDS {
            snapshot.kinds.insert(kind.into(), Kind::default());
        }
        let (rows, taken)=budget.run(session, session.query_typed("WITH jobs AS (
            SELECT j.kind AS pool, CASE WHEN j.kind='import' AND j.payload->'source' ? 'source_id' THEN 'sync' ELSE j.kind END AS kind,
              CASE WHEN j.status='running' AND j.lease_expires_at<=now() THEN 'queued'
                   WHEN j.status='queued' AND (j.waiting_on IS NOT NULL OR j.payload ? 'encrypted_resume') THEN 'blocked'
                   WHEN j.status='queued' AND j.kind='eval'
                     AND (j.payload->>'eval_retry_at')::timestamptz>now() THEN 'rate_limited'
                   WHEN j.status='queued' AND p.phase='waiting_for_compute' THEN 'waiting_for_compute' ELSE j.status END AS state,
              j.id, j.created_at, j.min_gpu_memory_gb,
              j.workspace_id, CASE WHEN j.kind='eval' AND j.status='queued'
                  THEN greatest(j.updated_at,(j.payload->>'eval_retry_at')::timestamptz)
                  ELSE j.updated_at END AS updated_at,
              j.worker_id IS NOT NULL AND j.lease_expires_at>now() AS leased
            FROM grad_jobs j LEFT JOIN LATERAL (
                SELECT e.payload->>'phase' AS phase FROM grad_job_events e WHERE e.job_id=j.id AND e.type='phase' ORDER BY e.seq DESC LIMIT 1
            ) p ON j.status='queued'
            WHERE (j.status IN ('queued','running','awaiting_outputs','awaiting_scores') OR j.worker_id IS NOT NULL)
              -- The autoscaler must never provision compute for another machine.
              AND coalesce(j.payload->>'executor','local') NOT IN ('registered','device')
              -- Match remote lease recovery before counting queued jobs or sizing GPUs.
              -- Local claims can fail an expired run sooner based on its attempt number.
              AND NOT (j.status='running' AND j.lease_expires_at IS NOT NULL AND j.lease_expires_at<=now()
                AND (j.kind='trainer' OR (j.kind='train' AND
                  (j.failed_attempts+1>=j.max_attempts OR j.preemptions>=$3))))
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
        ), ranked AS (
            SELECT pool, workspace_id, min_gpu_memory_gb,
              row_number() OVER (PARTITION BY pool,workspace_id ORDER BY created_at,id COLLATE \"C\") AS position
            FROM jobs WHERE pool IN ('train','trainer') AND state IN ('queued','waiting_for_compute')
        ), gpu AS (
            SELECT pool, workspace_id, max(min_gpu_memory_gb) AS gpu_gb
            FROM ranked JOIN demand USING(pool,workspace_id)
            WHERE position<=cap-r GROUP BY pool,workspace_id
        )
        SELECT kind,state,CASE WHEN $2 THEN workspace_id END,sum(n)::bigint,sum(open)::bigint,max(age)::float8,NULL::text[],NULL::float8
            FROM grouped GROUP BY 1,2,3
        UNION ALL
        SELECT pool,'cap',NULL,sum(greatest(0,q-greatest(0,cap-r)))::bigint,0,
            (max(EXTRACT(epoch FROM now()-oldest)) FILTER(WHERE q>0 AND r<cap))::float8,NULL::text[],
            coalesce(max(gpu_gb),0)
            FROM demand LEFT JOIN gpu USING(pool,workspace_id) GROUP BY pool
        UNION ALL
        SELECT kind,'worker',NULL,count(DISTINCT worker_id),0,
            (max(EXTRACT(epoch FROM now()-coalesce(billed_at,updated_at))) FILTER (WHERE status='running'))::float8,
            array_agg(id || ':' || attempt),NULL::float8
            FROM grad_jobs WHERE worker_id IS NOT NULL AND lease_expires_at>now()
            AND coalesce(payload->>'executor','local') NOT IN ('registered','device') GROUP BY kind",
            &[(&self.limits.running(),Type::JSONB),(&by_workspace,Type::BOOL),(&self.policy.max_preemptions,Type::INT4)])).await?;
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
                    entry.queued_gpu_gb = row.try_get(7)?;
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
        // Ages are kept as of `taken`: a later query's shift back by how much
        // later it was sent.
        snapshot.taken = taken;
        let shift = |sent: Instant| sent.duration_since(taken).as_secs_f64();
        let (rows, sent) = budget.run(session, session.query_typed("SELECT provider,count(*),count(*) FILTER(WHERE status='paused'),
            coalesce(max(consecutive_failures),0)::int,
            (max(EXTRACT(epoch FROM now()-coalesce(last_synced_at,created_at))) FILTER(WHERE status='active' AND schedule IS NOT NULL))::float8
            FROM grad_sources GROUP BY provider",&[])).await?;
        for row in rows {
            let lag = row
                .try_get::<_, Option<f64>>(4)?
                .map(|age| age - shift(sent));
            snapshot.sources.push(Source {
                provider: row.try_get(0)?,
                count: row.try_get(1)?,
                paused: row.try_get(2)?,
                failures: row.try_get(3)?,
                lag,
            });
        }
        // As v0.4.2: a view's empty version waits for its filter, not a fold.
        let (row, sent) = budget.run(session, session.query_typed_one(
            "SELECT extract(epoch FROM now()-min(v.created_at))::float8 FROM grad_dataset_versions v
             WHERE v.state='pending' AND EXISTS (SELECT 1 FROM grad_dataset_parts p
               WHERE p.dataset_id=v.dataset_id AND p.version=v.version)",
            &[],
        ))
        .await?;
        snapshot.unfolded_age = row
            .try_get::<_, Option<f64>>(0)?
            .map(|age| age - shift(sent));
        Ok((snapshot, leased))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The snapshot's limit as PostgreSQL sees it, one deadline across a
    /// query's lock wait and run, and a spent budget that sends nothing.
    #[tokio::test(flavor = "current_thread")]
    async fn the_snapshot_budget_reaches_postgres() {
        let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
            return;
        };
        let store = Store::connect_lazy(&url).unwrap();
        let session = store.db().await.unwrap();
        session.close_on_drop();
        let budget = Budget::start();
        let left =
            "SELECT extract(epoch FROM current_setting('statement_timeout')::interval)::float8";
        let (row, _) = budget
            .run(&session, session.query_typed_one(left, &[]))
            .await
            .unwrap();
        let left: f64 = row.get(0);
        assert!(left > 25. && left <= 30., "{left}");
        for spent in [Instant::now(), Instant::now() + Duration::from_millis(50)] {
            let spent = Budget(spent);
            let (counts, skipped) =
                recorded(spent.run(&session, session.query_typed_one("SELECT 1", &[]))).await;
            assert!(matches!(skipped, Err(StoreError::Unavailable)));
            assert_eq!(counts, (0, 0, 0));
        }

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
        let slow = format!("SELECT pg_sleep(0.6) FROM {table}");
        let (counts, ((), slow)) = recorded(join(
            release,
            budget.run(&session, session.query_typed(&slow, &[])),
        ))
        .await;
        admin
            .batch_execute(&format!("DROP TABLE {table}"))
            .await
            .unwrap();
        assert!(
            matches!(slow, Err(StoreError::Query(ref code)) if code == "57014"),
            "{slow:?}"
        );
        assert_eq!(counts, (1, 1, 0));
    }

    /// A snapshot that PostgreSQL failed still resets its session for the
    /// pool: the next checkout gets the same backend, with its own timeout.
    #[tokio::test]
    async fn a_failed_snapshot_keeps_its_session() {
        let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
            return;
        };
        let admin = Store::connect_lazy(&url).unwrap().db().await.unwrap();
        let schema = crate::new_id("grad_empty");
        admin
            .batch_execute(&format!("CREATE SCHEMA {schema}"))
            .await
            .unwrap();
        let mut empty = url::Url::parse(&url).unwrap();
        empty
            .query_pairs_mut()
            .append_pair("options", &format!("-csearch_path={schema}"));
        let store = Store::from_pool(crate::connection::pool(empty.as_str(), 1).unwrap()).unwrap();
        let backend = || async {
            let session = store.db().await.unwrap();
            let row = session
                .query_one(
                    "SELECT pg_backend_pid(), current_setting('statement_timeout')",
                    &[],
                )
                .await
                .unwrap();
            (row.get::<_, i32>(0), row.get::<_, String>(1))
        };
        let before = backend().await;
        let failed = store.metrics_snapshot(false).await;
        let after = backend().await;
        admin
            .batch_execute(&format!("DROP SCHEMA {schema}"))
            .await
            .unwrap();
        assert!(matches!(failed, Err(StoreError::Query(ref code)) if code == "42P01"));
        assert_eq!(after, before);
    }

    async fn backend_pid(session: &Client) -> i32 {
        let row = session.query_one("SELECT pg_backend_pid()", &[]).await;
        row.unwrap().get(0)
    }

    /// A session whose settings changed reaches the pool only once reset.
    #[tokio::test]
    async fn a_snapshot_session_is_pooled_only_once_reset() {
        let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
            return;
        };
        let store = Store::from_pool(crate::connection::pool(&url, 1).unwrap()).unwrap();
        let timeout = |session: Client| async move {
            let row = session
                .query_one("SHOW statement_timeout", &[])
                .await
                .unwrap();
            (row.get::<_, String>(0), session)
        };
        let session = store.db().await.unwrap();
        session.close_on_drop();
        session
            .control("SET statement_timeout = 1234")
            .await
            .unwrap();
        drop(session);
        let (left, session) = timeout(store.db().await.unwrap()).await;
        assert_ne!(left, "1234ms");
        session.close_on_drop();
        session
            .control("SET statement_timeout = 1234")
            .await
            .unwrap();
        session.pool_on_drop();
        drop(session);
        let (left, session) = timeout(store.db().await.unwrap()).await;
        assert_eq!(left, "1234ms");
        session.discard();
        // A session a watchdog gave up on stays closed, reset or not.
        let session = store.db().await.unwrap();
        let stalled = backend_pid(&session).await;
        let cut = crate::db::watchdog(
            Duration::from_millis(50),
            session.query("SELECT pg_sleep(1)", &[]),
        );
        assert!(cut.await.is_none());
        session.pool_on_drop();
        drop(session);
        assert_ne!(backend_pid(&store.db().await.unwrap()).await, stalled);
    }
    #[test]
    fn only_a_marked_save_is_an_emergency_checkpoint() {
        for (metadata, reason) in [
            (serde_json::json!({"emergency": true}), "emergency"),
            (serde_json::json!({"reason": "emergency"}), "emergency"),
            (
                serde_json::json!({"emergency": "true", "upload_seconds": 1.5}),
                "periodic",
            ),
            (
                serde_json::json!({"emergency": false, "reason": "periodic"}),
                "periodic",
            ),
            (serde_json::json!({}), "periodic"),
            (serde_json::json!(null), "periodic"),
        ] {
            assert_eq!(checkpoint_reason(&metadata), reason, "{metadata}");
        }
    }
}
