//! Low-cardinality HTTP and queue metrics. The KEDA and Prometheus endpoints
//! share a bounded-age snapshot, refreshed by at most one concurrent scrape.
use crate::{Listeners, ServerError, ServerError::Configuration as Invalid};
use axum::{
    extract::{MatchedPath, Query, Request, State},
    http::{header, HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use futures_util::future::{BoxFuture, FutureExt, Shared};
use grad_store::{
    billing::UsageBacklog,
    metrics::{
        Histogram, JobOutcomes, JobTimings, Queries, Snapshot, StorageOps, CHECKPOINT_REASONS,
        CLAIM_LATENCY_BUCKETS, JOB_DURATION_BUCKETS, JOB_ERROR_CODES, KINDS, REACHABLE_OUTCOMES,
        STATES, STORAGE_DURATION_BUCKETS,
    },
    Store,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, PoisonError,
    },
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;
use time::OffsetDateTime;

pub(crate) struct Settings {
    token: Option<[u8; 32]>,
    by_workspace: bool,
    port: Option<u16>,
}

impl Settings {
    pub(crate) fn read(
        value: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>, ServerError> {
        let flag = |name, default| match value(name).as_deref() {
            Some("true" | "1") => Ok(true),
            Some("false" | "0") => Ok(false),
            None => Ok(default),
            _ => Err(Invalid("Metrics flags expect a boolean.")),
        };
        if !flag("METRICS_ENABLED", true)? {
            return Ok(None);
        }
        let port = value("METRICS_PORT")
            .map(|s| {
                s.parse::<u16>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or(Invalid("METRICS_PORT must be between 1 and 65535"))
            })
            .transpose()?;
        let raw_token = value("METRICS_TOKEN").filter(|s| !s.is_empty());
        let token = raw_token.as_deref().map(str::trim);
        if token == Some("") {
            return Err(Invalid("METRICS_TOKEN cannot contain only whitespace."));
        }
        let by_workspace = flag("METRICS_WORKSPACE_LABEL", false)?;
        // Only a dedicated listener may serve anonymous scrapes.
        if port.is_none() && token.is_none() {
            const MISSING: &str =
                "Set METRICS_TOKEN for API-port scrapes or METRICS_PORT for a dedicated listener.";
            if value("METRICS_ENABLED").is_some() {
                return Err(Invalid(MISSING));
            }
            eprintln!(
                "Metrics disabled. {MISSING} Set METRICS_ENABLED=false to silence this warning."
            );
            return Ok(None);
        }
        Ok(Some(Self {
            port,
            token: token.map(|s| Sha256::digest(s).into()),
            by_workspace,
        }))
    }
}

/// A queue snapshot. It is reused for FRESH after its refresh finished, at
/// `at`, and served stale until its data, taken at `data.taken`, is
/// STALE_LIMIT old.
struct Sample {
    at: Instant,
    timestamp: String,
    data: Snapshot,
}

type HttpTotals = BTreeMap<(String, String, String), (u64, f64)>;

#[derive(Default)]
struct Requests {
    active: AtomicU64,
    totals: Mutex<HttpTotals>,
}

#[derive(Default)]
struct Probe {
    last_success: AtomicU64,
    failures: AtomicU64,
}

impl Probe {
    async fn run(self: Arc<Self>, store: Store) {
        let mut ticks = tokio::time::interval(Duration::from_secs(30));
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticks.tick().await;
            match store.probe_valkey().await {
                None => return,
                Some(true) => self.last_success.store(
                    OffsetDateTime::now_utc().unix_timestamp() as u64,
                    Ordering::Relaxed,
                ),
                Some(false) => {
                    self.failures.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

struct BacklogSample {
    at: Instant,
    data: Option<UsageBacklog>,
}

struct Metrics {
    cloud: bool,
    backlog: tokio::sync::Mutex<Option<BacklogSample>>,
    billing: Arc<crate::billing::Billing>,
    health: Arc<crate::maintenance::Health>,
    probe: Arc<Probe>,
    _probe_task: tokio_util::task::AbortOnDropHandle<()>,
    settings: Settings,
    store: Store,
    snapshots: Mutex<Snapshots>,
    requests: Requests,
}

type Refresh = Shared<BoxFuture<'static, Option<Arc<Sample>>>>;

/// The latest queue snapshot and the one refresh in flight, if any.
#[derive(Default)]
struct Snapshots {
    last: Option<Arc<Sample>>,
    refresh: Option<Refresh>,
}

/// A snapshot younger than this is served without a refresh.
const FRESH: Duration = Duration::from_secs(5);
/// How long a scrape waits for the queue snapshot at most: Prometheus gives
/// up at 10 s by default, and the slowest prod scrape took 3.1 s.
const SNAPSHOT_BUDGET: Duration = Duration::from_secs(8);
/// How long `/metrics/queue` waits for it: KEDA's metrics-api scaler gives up
/// after 3 s by default.
const QUEUE_BUDGET: Duration = Duration::from_secs(2);
/// While a refresh fails or runs past the budget, the last snapshot is served
/// if it is younger than this.
const STALE_LIMIT: Duration = Duration::from_secs(120);

/// Ends the refresh in flight, also if it panics.
struct Settle<'a>(&'a Mutex<Snapshots>);

impl Drop for Settle<'_> {
    fn drop(&mut self) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .refresh = None;
    }
}

impl Metrics {
    /// Ledger contention must not suppress queue metrics used by autoscaling.
    /// Coalesce concurrent readers and cache failed samples too.
    async fn usage(&self) -> Option<UsageBacklog> {
        if !self.billing.enabled() {
            return None;
        }
        tokio::time::timeout(Duration::from_millis(500), async {
            let mut last = self.backlog.lock().await;
            if let Some(sample) = last
                .as_ref()
                .filter(|s| s.at.elapsed() < Duration::from_secs(5))
            {
                return sample.data;
            }
            *last = Some(BacklogSample {
                at: Instant::now(),
                data: None,
            });
            let data = self.store.usage_backlog().await.ok();
            *last = Some(BacklogSample {
                at: Instant::now(),
                data,
            });
            data
        })
        .await
        .ok()
        .flatten()
    }

    /// A fresh snapshot, or the refresh in flight, starting one if none is.
    /// It runs on its own task: a caller that stops waiting cancels none of
    /// its queries, and what it finds serves the callers after it.
    fn refresh(self: &Arc<Self>) -> Result<Arc<Sample>, Refresh> {
        let mut snapshots = self
            .snapshots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(sample) = snapshots.last.as_ref().filter(|s| s.at.elapsed() < FRESH) {
            return Ok(sample.clone());
        }
        let refresh = snapshots.refresh.get_or_insert_with(|| {
            // A panic is printed by the panic hook.
            let task = tokio::spawn(self.clone().snapshot());
            async move { task.await.ok().flatten() }.boxed().shared()
        });
        Err(refresh.clone())
    }

    async fn snapshot(self: Arc<Self>) -> Option<Arc<Sample>> {
        let _settle = Settle(&self.snapshots);
        // A refresh ends within its checkout, 35 s for the snapshot's
        // statements, and its Valkey reads.
        let data = match self
            .store
            .metrics_snapshot(self.settings.by_workspace)
            .await
        {
            Ok(data) => data,
            Err(error) => {
                eprintln!("Queue metrics snapshot failed: {error}");
                return None;
            }
        };
        // `sampled_at`: when the data was taken, the time its age runs from.
        let taken = OffsetDateTime::now_utc() - data.taken.elapsed();
        let Ok(timestamp) = crate::tickets::timestamp(taken) else {
            eprintln!("Queue metrics snapshot failed: cannot format the time.");
            return None;
        };
        let sample = Arc::new(Sample {
            at: Instant::now(),
            timestamp,
            data,
        });
        self.snapshots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last = Some(sample.clone());
        Some(sample)
    }

    /// The snapshot to serve: a fresh one, or the refresh it waits up to
    /// `budget` for. When that fails or runs late, the last one if it is
    /// younger than STALE_LIMIT.
    async fn current(self: &Arc<Self>, budget: Duration) -> Option<Arc<Sample>> {
        let refresh = match self.refresh() {
            Ok(sample) => return Some(sample),
            Err(refresh) => refresh,
        };
        match tokio::time::timeout(budget, refresh).await {
            Ok(Some(sample)) => Some(sample),
            _ => self.last(STALE_LIMIT),
        }
    }

    /// The last snapshot, if younger than `age`.
    fn last(&self, age: Duration) -> Option<Arc<Sample>> {
        let snapshots = self
            .snapshots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        snapshots
            .last
            .clone()
            .filter(|s| s.data.taken.elapsed() < age)
    }
}

pub(crate) fn attach(
    app: Router,
    store: Store,
    billing: Arc<crate::billing::Billing>,
    health: Arc<crate::maintenance::Health>,
    settings: Option<Settings>,
    cloud: bool,
) -> Listeners {
    let Some(settings) = settings else {
        return (app, None);
    };
    let port = settings.port;
    let probe = Arc::new(Probe::default());
    let state = Arc::new(Metrics {
        cloud,
        backlog: Default::default(),
        billing,
        health,
        _probe_task: tokio_util::task::AbortOnDropHandle::new(tokio::spawn(
            probe.clone().run(store.clone()),
        )),
        probe,
        settings,
        store,
        snapshots: Default::default(),
        requests: Default::default(),
    });
    let app = app.layer(middleware::from_fn_with_state(state.clone(), observe));
    let metrics = Router::new()
        .route("/metrics", get(scrape))
        .route("/metrics/queue", get(queue))
        .route_layer(middleware::from_fn_with_state(state.clone(), authorize))
        .with_state(state);
    match port {
        Some(port) => (app, Some((port, metrics))),
        None => (app.merge(metrics), None),
    }
}

async fn authorize(State(state): State<Arc<Metrics>>, req: Request, next: Next) -> Response {
    if let Some(expected) = state.settings.token {
        let mut headers = req.headers().get_all(header::AUTHORIZATION).iter();
        let valid = headers
            .next()
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split_once([' ', '\t']))
            .map(|(scheme, token)| (scheme, token.trim()))
            .filter(|(scheme, token)| scheme.eq_ignore_ascii_case("bearer") && !token.is_empty())
            .is_some_and(|(_, token)| bool::from(expected.ct_eq(&Sha256::digest(token))));
        if !valid || headers.next().is_some() {
            return (
                StatusCode::UNAUTHORIZED,
                [(header::WWW_AUTHENTICATE, "Bearer realm=\"metrics\"")],
                "unauthorized\n",
            )
                .into_response();
        }
    }
    next.run(req).await
}

struct InFlight<'a>(&'a AtomicU64);
impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

async fn observe(State(state): State<Arc<Metrics>>, req: Request, next: Next) -> Response {
    let start = Instant::now();
    state.requests.active.fetch_add(1, Ordering::Relaxed);
    let _guard = InFlight(&state.requests.active);
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map(|m| m.as_str().replace('{', ":").replace('}', ""))
        .unwrap_or_else(|| "unmatched".into());
    let method = match req.method().as_str() {
        m @ ("GET" | "HEAD" | "POST" | "PUT" | "PATCH" | "DELETE" | "OPTIONS") => m,
        _ => "OTHER",
    }
    .to_owned();
    let response = next.run(req).await;
    let status = match response.status().as_u16() {
        501 => "501".to_owned(),
        s => format!("{}xx", s / 100),
    };
    if let Ok(mut totals) = state.requests.totals.lock() {
        let total = totals.entry((method, route, status)).or_default();
        total.0 += 1;
        total.1 += start.elapsed().as_secs_f64();
    }
    response
}

#[derive(Deserialize)]
struct Filter {
    kinds: Option<String>,
}

fn depth(sample: &Sample, kinds: Option<&str>, cloud: bool) -> Value {
    let filter = kinds.unwrap_or(if cloud { "train" } else { "train,import" });
    let mut desired = BTreeSet::new();
    for kind in filter.split(',').map(str::trim) {
        match kind {
            "train" => desired.extend(["train", "trainer"]),
            "import" => desired.extend(["import", "sync", "dataset"]),
            "trainer" | "dataset" | "eval" => {
                desired.insert(kind);
            }
            _ => (),
        }
    }
    let mut open = 0;
    let mut queued = 0;
    let mut waiting = 0;
    let mut running = 0;
    for kind in desired.iter().filter_map(|k| sample.data.kinds.get(*k)) {
        let count = |s: &str| kind.jobs.get(s).copied().unwrap_or_default();
        open += kind.open;
        queued += count("queued");
        waiting += count("waiting_for_compute");
        running += count("running");
    }
    json!({"open":open,"queued":queued,"running":running,"waiting_for_compute":waiting,"sampled_at":sample.timestamp})
}

async fn queue(
    State(state): State<Arc<Metrics>>,
    Query(filter): Query<Filter>,
) -> Result<Json<Value>, StatusCode> {
    let snapshot = state
        .current(QUEUE_BUDGET)
        .await
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)?;
    Ok(Json(depth(&snapshot, filter.kinds.as_deref(), state.cloud)))
}

fn label(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// What this process counts, served even when PostgreSQL is down.
fn process_metrics(requests: &Requests) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "grad_build_info{{version=\"{}\"}} 1",
        env!("CARGO_PKG_VERSION")
    );
    let _ = writeln!(
        out,
        "# TYPE grad_http_requests_total counter\ngrad_http_requests_in_flight {}",
        requests.active.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# TYPE grad_access_audit_lost_total counter\ngrad_access_audit_lost_total {}",
        crate::access_audit::LOST_TOTAL.load(Ordering::Relaxed)
    );
    if let Ok(totals) = requests.totals.lock() {
        for ((method, route, status), (count, sum)) in totals.iter() {
            let tags = format!(
                "method=\"{method}\",route=\"{}\",status_class=\"{status}\"",
                label(route)
            );
            let _ = writeln!(out, "grad_http_requests_total{{{tags}}} {count}");
            let _ = writeln!(
                out,
                "grad_http_request_duration_seconds_count{{{tags}}} {count}"
            );
            let _ = writeln!(
                out,
                "grad_http_request_duration_seconds_sum{{{tags}}} {sum}"
            );
        }
    }
    out
}

/// The snapshot's gauges as of `now`: ages count on from when it was taken,
/// as if nothing moved since, and are 0 when nothing waits.
fn format_metrics(sample: &Sample, requests: &Requests, now: Instant) -> String {
    let late = now
        .saturating_duration_since(sample.data.taken)
        .as_secs_f64();
    let age = |seconds: Option<f64>| seconds.map_or(0., |s| (s + late).max(0.));
    let mut out = process_metrics(requests);
    let _ = writeln!(out, "# TYPE grad_jobs gauge\n# TYPE grad_jobs_open gauge\n# TYPE grad_queued_gpu_memory_gb gauge");
    // Written with no samples too, so tests/metrics.rs sees every family the
    // alerts and dashboard read. The source families below are too.
    let _ = writeln!(out, "# TYPE grad_worker_phase gauge");
    for (name, k) in &sample.data.kinds {
        let _ = writeln!(out, "grad_jobs_open{{kind=\"{name}\"}} {}", k.open);
        if matches!(name.as_str(), "train" | "trainer") {
            let _ = writeln!(
                out,
                "grad_queued_gpu_memory_gb{{kind=\"{name}\"}} {}",
                k.queued_gpu_gb
            );
        }
        for status in STATES {
            let _ = writeln!(
                out,
                "grad_jobs{{kind=\"{name}\",status=\"{status}\"}} {}",
                k.jobs.get(status).unwrap_or(&0)
            );
        }
        let _ = writeln!(
            out,
            "grad_job_oldest_queued_age_seconds{{kind=\"{name}\"}} {}",
            age(k.oldest_seconds)
        );
        if name != "sync" {
            let _ = writeln!(
                out,
                "grad_jobs_over_workspace_limit{{kind=\"{name}\"}} {}",
                k.over_limit
            );
            let _ = writeln!(
                out,
                "grad_job_fair_share_wait_seconds{{kind=\"{name}\"}} {}",
                age(k.fair_share_wait)
            );
            let _ = writeln!(out, "grad_workers_online{{kind=\"{name}\"}} {}", k.workers);
            let _ = writeln!(
                out,
                "grad_worker_tokens_per_second{{kind=\"{name}\"}} {}",
                k.tokens_per_second
            );
            let _ = writeln!(
                out,
                "grad_worker_gpu_memory_used_bytes{{kind=\"{name}\"}} {}",
                k.gpu_memory_used_bytes
            );
            let _ = writeln!(
                out,
                "grad_worker_gpu_utilization_ratio{{kind=\"{name}\"}} {}",
                k.gpu_utilization
            );
            for (phase, count) in &k.worker_phases {
                let _ = writeln!(
                    out,
                    "grad_worker_phase{{kind=\"{name}\",phase=\"{}\"}} {count}",
                    label(phase)
                );
            }
        }
    }
    for (ws, kind, status, count) in &sample.data.workspaces {
        let _ = writeln!(
            out,
            "grad_workspace_jobs{{workspace=\"{}\",kind=\"{kind}\",status=\"{status}\"}} {count}",
            label(ws)
        );
    }
    for name in [
        "grad_sources",
        "grad_sources_paused",
        "grad_source_consecutive_failures",
        "grad_source_sync_lag_seconds",
    ] {
        let _ = writeln!(out, "# TYPE {name} gauge");
    }
    for source in &sample.data.sources {
        let tag = label(&source.provider);
        let _ = writeln!(out, "grad_sources{{provider=\"{tag}\"}} {}", source.count);
        let _ = writeln!(
            out,
            "grad_sources_paused{{provider=\"{tag}\"}} {}",
            source.paused
        );
        let _ = writeln!(
            out,
            "grad_source_consecutive_failures{{provider=\"{tag}\"}} {}",
            source.failures
        );
        let _ = writeln!(
            out,
            "grad_source_sync_lag_seconds{{provider=\"{tag}\"}} {}",
            age(source.lag)
        );
    }
    let _ = writeln!(out, "grad_usage_flush_lag_seconds {}", age(sample.data.lag));
    let _ = writeln!(
        out,
        "# TYPE grad_dataset_unfolded_age_seconds gauge\ngrad_dataset_unfolded_age_seconds {}",
        age(sample.data.unfolded_age)
    );
    out
}

fn gauge(body: &mut String, name: &str, value: impl std::fmt::Display) {
    maybe_gauge(body, name, Some(value));
}

/// A gauge's `# TYPE` line on every scrape, and its sample when it has one.
fn maybe_gauge(body: &mut String, name: &str, value: Option<impl std::fmt::Display>) {
    let _ = writeln!(body, "# TYPE {name} gauge");
    if let Some(value) = value {
        let _ = writeln!(body, "{name} {value}");
    }
}

/// A family's `# HELP` and `# TYPE`, written even before its first sample.
fn family(body: &mut String, name: &str, kind: &str, help: &str) {
    let help = help.replace('\\', "\\\\").replace('\n', "\\n");
    let _ = writeln!(body, "# HELP {name} {help}\n# TYPE {name} {kind}");
}

/// A histogram's cumulative `_bucket` lines, `_sum` and `_count`.
fn histogram(body: &mut String, name: &str, labels: &str, histogram: &Histogram) {
    let sep = if labels.is_empty() { "" } else { "," };
    let mut total = 0;
    for (bound, count) in histogram.bounds.iter().zip(&histogram.buckets) {
        total += count;
        let _ = writeln!(body, "{name}_bucket{{{labels}{sep}le=\"{bound}\"}} {total}");
    }
    let count = histogram.count;
    let _ = writeln!(body, "{name}_bucket{{{labels}{sep}le=\"+Inf\"}} {count}");
    let labels = if labels.is_empty() {
        String::new()
    } else {
        format!("{{{labels}}}")
    };
    let _ = writeln!(body, "{name}_sum{labels} {}", histogram.sum);
    let _ = writeln!(body, "{name}_count{labels} {count}");
}

/// Every series the alerts and dashboards read starts at 0. Otherwise
/// `increase()` misses the jobs that finish before a series' first scrape.
fn with_zero_series(mut outcomes: JobOutcomes) -> JobOutcomes {
    for (kind, statuses, codes) in REACHABLE_OUTCOMES {
        let recipes: &[&str] = if kind == "train" {
            &grad_core::RECIPE_KINDS
        } else {
            &["none"]
        };
        for recipe in recipes {
            for status in statuses {
                outcomes
                    .durations
                    .entry((kind.into(), (*recipe).into(), (*status).into()))
                    .or_insert_with(|| Histogram::new(JOB_DURATION_BUCKETS));
            }
            for code in codes {
                outcomes
                    .failures
                    .entry((kind.into(), (*recipe).into(), (*code).into()))
                    .or_default();
            }
        }
    }
    outcomes
}

fn job_metrics(body: &mut String, outcomes: &JobOutcomes) {
    family(
        body,
        "grad_job_duration_seconds",
        "histogram",
        "Time from creating a job to its terminal status, by kind, recipe and status.",
    );
    for ((kind, recipe, status), duration) in &outcomes.durations {
        let labels = format!(
            "kind=\"{}\",recipe_kind=\"{}\",status=\"{}\"",
            label(kind),
            label(recipe),
            label(status)
        );
        histogram(body, "grad_job_duration_seconds", &labels, duration);
    }
    family(
        body,
        "grad_job_failures_total",
        "counter",
        &format!(
            "Jobs that ended failed, by kind, recipe and error code ({}).",
            JOB_ERROR_CODES.join(", ")
        ),
    );
    for ((kind, recipe, code), count) in &outcomes.failures {
        let _ = writeln!(
            body,
            "grad_job_failures_total{{kind=\"{}\",recipe_kind=\"{}\",error_code=\"{}\"}} {count}",
            label(kind),
            label(recipe),
            label(code)
        );
    }
}

/// grad_http_errors_total: problem+json responses this process sent, by code.
static ERRORS: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

/// Codes exported at 0 from the first scrape, so their first error counts:
/// the TypeScript server's six, `store_unavailable` (which this server sends
/// where that one sent `auth_unavailable` and `database_unavailable`),
/// `shutting_down`, `other`, and the auth and fencing codes the dashboard
/// reads that this server sends.
const SEEDED_ERROR_CODES: [&str; 15] = [
    "lease_lost",
    "queue_limit",
    "auth_unavailable",
    "worker_auth_unavailable",
    "database_unavailable",
    "internal_error",
    "store_unavailable",
    "unauthorized",
    "forbidden",
    "worker_host_mismatch",
    "gpu_memory_exceeds_token",
    "job_kind_forbidden",
    "workspace_suspended",
    "shutting_down",
    "other",
];

/// Distinct codes counted, besides the seeded ones, before the rest count as
/// `other`. Cloud passes product API codes through, so the vocabulary is not
/// this server's alone.
const MAX_ERROR_CODES: usize = 256;

/// Count one problem+json response.
pub(crate) fn count_error(code: &str) {
    count(
        &mut ERRORS.lock().unwrap_or_else(PoisonError::into_inner),
        code,
    );
}

/// A code outside the vocabulary's shape, or a new unseeded one once
/// MAX_ERROR_CODES are counted, counts as `other`.
fn count(errors: &mut BTreeMap<String, u64>, code: &str) {
    let known = code.len() <= 64
        && code.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
        && code
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    let seeded = |code: &str| SEEDED_ERROR_CODES.contains(&code);
    let room = errors.contains_key(code)
        || seeded(code)
        || errors.keys().filter(|k| !seeded(k)).count() < MAX_ERROR_CODES;
    let code = if known && room { code } else { "other" };
    match errors.get_mut(code) {
        Some(count) => *count += 1,
        None => {
            errors.insert(code.into(), 1);
        }
    }
}

fn error_metrics(body: &mut String, errors: &BTreeMap<String, u64>) {
    family(
        body,
        "grad_http_errors_total",
        "counter",
        "problem+json error responses by error code (queue_limit, lease_lost, auth_unavailable, ...).",
    );
    let mut series: BTreeMap<&str, u64> = SEEDED_ERROR_CODES.iter().map(|c| (*c, 0)).collect();
    series.extend(errors.iter().map(|(code, count)| (code.as_str(), *count)));
    for (code, count) in series {
        let _ = writeln!(body, "grad_http_errors_total{{code=\"{code}\"}} {count}");
    }
}

fn token_review_metrics(body: &mut String, reviews: &crate::internal::TokenReviews) {
    family(
        body,
        "grad_token_reviews_total",
        "counter",
        "Kubernetes TokenReviews, by result (authenticated, rejected, error, saturated: refused because 8 were in flight).",
    );
    for (result, count) in reviews.results() {
        let _ = writeln!(
            body,
            "grad_token_reviews_total{{result=\"{result}\"}} {count}"
        );
    }
    family(
        body,
        "grad_token_review_duration_seconds",
        "histogram",
        "Kubernetes TokenReview call duration.",
    );
    histogram(
        body,
        "grad_token_review_duration_seconds",
        "",
        &reviews.duration,
    );
    family(
        body,
        "grad_token_reviews_in_flight",
        "gauge",
        "Kubernetes TokenReviews in flight on this replica.",
    );
    let _ = writeln!(body, "grad_token_reviews_in_flight {}", reviews.in_flight);
}

/// Counted by this process, so served without a snapshot too.
fn rejection_metrics(body: &mut String, counts: &BTreeMap<&str, u64>) {
    let _ = writeln!(body, "# TYPE grad_queue_limit_rejections_total counter");
    for kind in ["eval", "import", "train", "trainer"] {
        let _ = writeln!(
            body,
            "grad_queue_limit_rejections_total{{kind=\"{kind}\"}} {}",
            counts.get(kind).unwrap_or(&0)
        );
    }
}

/// Registered checkpoints, every recipe and reason from 0.
fn checkpoint_metrics(body: &mut String, mut counts: BTreeMap<(String, &str), u64>) {
    for recipe in grad_core::RECIPE_KINDS {
        for reason in CHECKPOINT_REASONS {
            counts.entry((recipe.into(), reason)).or_default();
        }
    }
    family(
        body,
        "grad_checkpoints_total",
        "counter",
        "Checkpoints registered, by recipe and reason (periodic, emergency).",
    );
    for ((recipe, reason), count) in &counts {
        let _ = writeln!(
            body,
            "grad_checkpoints_total{{recipe_kind=\"{}\",reason=\"{reason}\"}} {count}",
            label(recipe)
        );
    }
}

fn query_metrics(body: &mut String, queries: &Queries) {
    family(
        body,
        "grad_db_query_duration_seconds",
        "histogram",
        "Postgres query duration.",
    );
    histogram(
        body,
        "grad_db_query_duration_seconds",
        "",
        &queries.duration,
    );
    family(
        body,
        "grad_db_query_errors_total",
        "counter",
        "Postgres queries that failed.",
    );
    let _ = writeln!(body, "grad_db_query_errors_total {}", queries.errors);
    family(
        body,
        "grad_db_queries_cancelled_total",
        "counter",
        "Postgres queries whose caller stopped waiting before they finished, left out of grad_db_query_duration_seconds.",
    );
    let _ = writeln!(
        body,
        "grad_db_queries_cancelled_total {}",
        queries.cancelled
    );
}

/// Every kind starts at 0, so a replica exports grad_job_attempts_total
/// before its first claim and `rate()` sees it.
fn with_zero_timings(mut timings: JobTimings) -> JobTimings {
    for kind in KINDS {
        timings.attempts.entry(kind.into()).or_default();
        timings
            .claim_latency
            .entry(kind.into())
            .or_insert_with(|| Histogram::new(CLAIM_LATENCY_BUCKETS));
    }
    timings
}

fn timing_metrics(body: &mut String, timings: &JobTimings) {
    family(
        body,
        "grad_job_claim_latency_seconds",
        "histogram",
        "Time from a job becoming claimable (created, or unblocked or resumed before any claim) to its first claim.",
    );
    for (kind, latency) in &timings.claim_latency {
        let labels = format!("kind=\"{}\"", label(kind));
        histogram(body, "grad_job_claim_latency_seconds", &labels, latency);
    }
    family(
        body,
        "grad_job_attempts_total",
        "counter",
        "Job attempts started (claims).",
    );
    for (kind, count) in &timings.attempts {
        let _ = writeln!(
            body,
            "grad_job_attempts_total{{kind=\"{}\"}} {count}",
            label(kind)
        );
    }
}

/// Each op the backend can call starts at 0, so the first failure after a
/// restart raises the error rate GradStorageErrors reads.
fn with_zero_storage(
    mut ops: StorageOps,
    reachable: impl IntoIterator<Item = &'static str>,
) -> StorageOps {
    for op in reachable {
        ops.durations
            .entry(op)
            .or_insert_with(|| Histogram::new(STORAGE_DURATION_BUCKETS));
        ops.errors.entry(op).or_default();
        ops.cancelled.entry(op).or_default();
    }
    ops
}

fn storage_metrics(body: &mut String, ops: &StorageOps) {
    family(
        body,
        "grad_storage_operation_duration_seconds",
        "histogram",
        "Object storage operation duration, by operation.",
    );
    for (op, duration) in &ops.durations {
        let labels = format!("op=\"{}\"", label(op));
        histogram(
            body,
            "grad_storage_operation_duration_seconds",
            &labels,
            duration,
        );
    }
    family(
        body,
        "grad_storage_operation_errors_total",
        "counter",
        "Object storage operations that failed, by operation.",
    );
    for (op, count) in &ops.errors {
        let _ = writeln!(
            body,
            "grad_storage_operation_errors_total{{op=\"{}\"}} {count}",
            label(op)
        );
    }
    family(
        body,
        "grad_storage_operations_cancelled_total",
        "counter",
        "Object storage operations whose caller stopped waiting before they finished, by operation. They're left out of grad_storage_operation_duration_seconds.",
    );
    for (op, count) in &ops.cancelled {
        let _ = writeln!(
            body,
            "grad_storage_operations_cancelled_total{{op=\"{}\"}} {count}",
            label(op)
        );
    }
}

fn price_metrics(body: &mut String, age: Option<Duration>) {
    gauge(body, "grad_price_list_confirmed", u8::from(age.is_some()));
    // A replica that cannot price work must never look freshest in max(age).
    match age {
        Some(age) => gauge(body, "grad_price_list_age_seconds", age.as_secs_f64()),
        None => gauge(body, "grad_price_list_age_seconds", "+Inf"),
    }
}

/// A scrape's wait for the snapshot: 80% of the timeout Prometheus sends with
/// every scrape, as 8 s is of its 10 s default, and at most SNAPSHOT_BUDGET.
fn scrape_budget(headers: &HeaderMap) -> Duration {
    headers
        .get("x-prometheus-scrape-timeout-seconds")
        .and_then(|value| value.to_str().ok()?.trim().parse::<f64>().ok())
        .filter(|seconds| *seconds > 0.)
        .and_then(|seconds| Duration::try_from_secs_f64(seconds * 0.8).ok())
        .map_or(SNAPSHOT_BUDGET, |budget| budget.min(SNAPSHOT_BUDGET))
}

async fn scrape(State(state): State<Arc<Metrics>>, headers: HeaderMap) -> Response {
    // Every part answers within the budget, or is left out, so the scrape
    // reaches Prometheus before it gives up.
    let budget = scrape_budget(&headers);
    // On its own task, so a short scrape can't cut the shared billing sample
    // off and leave its cache empty.
    let usage = tokio::spawn({
        let state = state.clone();
        async move { state.usage().await }
    });
    let (snapshot, valkey, backlog) = tokio::join!(
        state.current(budget),
        tokio::time::timeout(budget, state.store.valkey_healthy()),
        tokio::time::timeout(budget, usage)
    );
    // Without Valkey the ping returns at once, so one still running at the
    // budget timed out: down, as SELF_HOSTING.md documents a timeout.
    let valkey = valkey.unwrap_or(Some(false));
    let backlog = backlog.ok().and_then(Result::ok).flatten();
    // Without a snapshot the queue gauges are missing, but the failed queries
    // this process counted still reach the database error alert.
    let mut body = match &snapshot {
        Some(snapshot) => format_metrics(snapshot, &state.requests, Instant::now()),
        None => process_metrics(&state.requests),
    };
    job_metrics(
        &mut body,
        &with_zero_series(grad_store::metrics::job_outcomes()),
    );
    error_metrics(
        &mut body,
        &ERRORS.lock().unwrap_or_else(PoisonError::into_inner),
    );
    token_review_metrics(&mut body, &crate::internal::token_reviews());
    query_metrics(&mut body, &grad_store::metrics::queries());
    rejection_metrics(&mut body, &state.store.queue_rejections());
    checkpoint_metrics(&mut body, grad_store::metrics::checkpoints());
    timing_metrics(
        &mut body,
        &with_zero_timings(grad_store::metrics::job_timings()),
    );
    let reachable = state.store.objects().ok().into_iter().flat_map(|o| o.ops());
    storage_metrics(
        &mut body,
        &with_zero_storage(grad_store::metrics::storage_ops(), reachable),
    );
    let health = &state.health;
    gauge(
        &mut body,
        "grad_maintenance_last_tick_timestamp_seconds",
        health.tick.load(Ordering::Relaxed),
    );
    let _ = writeln!(body, "# TYPE grad_maintenance_step_errors_total counter");
    for (step, errors) in [
        ("jobs", &health.jobs),
        ("trainers", &health.trainers),
        ("storage", &health.storage),
    ] {
        let _ = writeln!(
            body,
            "grad_maintenance_step_errors_total{{step=\"{step}\"}} {}",
            errors.load(Ordering::Relaxed)
        );
    }
    if state.billing.enabled() {
        price_metrics(&mut body, state.billing.price_age());
        let _ = writeln!(
            body,
            "# TYPE grad_usage_export_failures_total counter\ngrad_usage_export_failures_total {}",
            state.billing.export_failures()
        );
        gauge(
            &mut body,
            "grad_usage_backlog_sample_complete",
            u8::from(backlog.is_some_and(UsageBacklog::complete)),
        );
        // A failed sample omits these samples, not their families.
        maybe_gauge(
            &mut body,
            "grad_usage_export_lag_seconds",
            backlog.map(|u| u.oldest_seconds),
        );
        maybe_gauge(
            &mut body,
            "grad_usage_export_pending_rows",
            backlog.map(|u| u.pending),
        );
        maybe_gauge(
            &mut body,
            "grad_usage_parked_rows",
            backlog.map(|u| u.parked),
        );
    }
    if let Some(up) = valkey {
        gauge(
            &mut body,
            "grad_redis_probe_last_success_timestamp_seconds",
            state.probe.last_success.load(Ordering::Relaxed),
        );
        let _ = writeln!(
            body,
            "# TYPE grad_redis_probe_failures_total counter\ngrad_redis_probe_failures_total {}",
            state.probe.failures.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            body,
            "# TYPE grad_valkey_up gauge\ngrad_valkey_up {}",
            u8::from(up)
        );
    }
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unconfirmed_prices_are_distinct_from_a_new_refresh() {
        let mut body = String::new();
        price_metrics(&mut body, None);
        assert!(body.contains("grad_price_list_confirmed 0\n"));
        assert!(body.contains("grad_price_list_age_seconds +Inf\n"));
        body.clear();
        price_metrics(&mut body, Some(Duration::ZERO));
        assert!(body.contains("grad_price_list_confirmed 1\n"));
        assert!(body.contains("grad_price_list_age_seconds 0\n"));
    }

    #[test]
    fn job_outcomes_write_their_families_and_cumulative_buckets() {
        let mut body = String::new();
        job_metrics(&mut body, &JobOutcomes::default());
        assert_eq!(
            body.lines()
                .filter(|l| !l.starts_with("# HELP "))
                .collect::<Vec<_>>(),
            [
                "# TYPE grad_job_duration_seconds histogram",
                "# TYPE grad_job_failures_total counter"
            ]
        );
        let mut duration = Histogram::new(grad_store::metrics::JOB_DURATION_BUCKETS);
        for seconds in [5., 45., 200_000.] {
            duration.observe(seconds);
        }
        let key = |last: &str| ("train".into(), "sft".into(), last.into());
        let outcomes = JobOutcomes {
            durations: [(key("failed"), duration)].into(),
            failures: [(key("job_error"), 2)].into(),
        };
        body.clear();
        job_metrics(&mut body, &outcomes);
        let tags = r#"kind="train",recipe_kind="sft",status="failed""#;
        for line in [
            format!(r#"grad_job_duration_seconds_bucket{{{tags},le="10"}} 1"#),
            format!(r#"grad_job_duration_seconds_bucket{{{tags},le="30"}} 1"#),
            format!(r#"grad_job_duration_seconds_bucket{{{tags},le="60"}} 2"#),
            format!(r#"grad_job_duration_seconds_bucket{{{tags},le="172800"}} 2"#),
            format!(r#"grad_job_duration_seconds_bucket{{{tags},le="+Inf"}} 3"#),
            format!("grad_job_duration_seconds_sum{{{tags}}} 200050"),
            format!("grad_job_duration_seconds_count{{{tags}}} 3"),
            r#"grad_job_failures_total{kind="train",recipe_kind="sft",error_code="job_error"} 2"#
                .into(),
        ] {
            assert!(
                body.lines().any(|l| l == line),
                "{line} missing from {body}"
            );
        }
        let mut plain = String::new();
        histogram(
            &mut plain,
            "grad_example_seconds",
            "",
            &Histogram::new(&[1.]),
        );
        assert_eq!(
            plain,
            "grad_example_seconds_bucket{le=\"1\"} 0\ngrad_example_seconds_bucket{le=\"+Inf\"} 0\n\
             grad_example_seconds_sum 0\ngrad_example_seconds_count 0\n"
        );
    }

    #[test]
    fn job_outcome_series_start_at_zero_and_keep_their_counts() {
        let mut failed = Histogram::new(JOB_DURATION_BUCKETS);
        failed.observe(20.);
        let outcomes = with_zero_series(JobOutcomes {
            durations: [(("train".into(), "sft".into(), "failed".into()), failed)].into(),
            failures: [(("train".into(), "sft".into(), "job_error".into()), 3)].into(),
        });
        // Train: 9 recipes, 5 statuses and 3 codes. Eval: 3 and 3.
        // Import: 2 and 5. Sync: 2 and 3. Dataset: 2 and 2. Trainer: 2 and 1.
        assert_eq!(outcomes.durations.len(), 9 * 5 + 3 + 2 * 4);
        assert_eq!(outcomes.failures.len(), 9 * 3 + 3 + 5 + 3 + 2 + 1);
        let mut body = String::new();
        job_metrics(&mut body, &outcomes);
        for line in [
            r#"grad_job_duration_seconds_count{kind="train",recipe_kind="sft",status="failed"} 1"#,
            r#"grad_job_duration_seconds_count{kind="train",recipe_kind="grpo",status="completed"} 0"#,
            r#"grad_job_duration_seconds_bucket{kind="sync",recipe_kind="none",status="failed",le="+Inf"} 0"#,
            r#"grad_job_failures_total{kind="train",recipe_kind="sft",error_code="job_error"} 3"#,
            r#"grad_job_failures_total{kind="eval",recipe_kind="none",error_code="attempts_exhausted"} 0"#,
            r#"grad_job_failures_total{kind="import",recipe_kind="none",error_code="preemptions_exhausted"} 0"#,
            r#"grad_job_failures_total{kind="sync",recipe_kind="none",error_code="preemptions_exhausted"} 0"#,
            // The TypeScript server's help, word for word.
            "# HELP grad_job_failures_total Jobs that ended failed, by kind, recipe and error code \
             (attempts_exhausted, preemptions_exhausted, invalid_artifact, source_unavailable, job_error).",
        ] {
            assert!(
                body.lines().any(|l| l == line),
                "{line} missing from {body}"
            );
        }
    }

    #[test]
    fn error_codes_start_at_zero_and_unknown_codes_count_as_other() {
        let mut body = String::new();
        let errors = [("queue_limit".into(), 2), ("validation_error".into(), 1)];
        error_metrics(&mut body, &errors.into());
        let lines: Vec<_> = body.lines().collect();
        assert_eq!(
            lines[..2],
            [
                // The TypeScript server's help, word for word.
                "# HELP grad_http_errors_total problem+json error responses by error code \
                 (queue_limit, lease_lost, auth_unavailable, ...).",
                "# TYPE grad_http_errors_total counter",
            ]
        );
        assert_eq!(lines.len(), 2 + SEEDED_ERROR_CODES.len() + 1);
        for line in [
            r#"grad_http_errors_total{code="database_unavailable"} 0"#,
            r#"grad_http_errors_total{code="store_unavailable"} 0"#,
            r#"grad_http_errors_total{code="worker_host_mismatch"} 0"#,
            r#"grad_http_errors_total{code="queue_limit"} 2"#,
            r#"grad_http_errors_total{code="validation_error"} 1"#,
        ] {
            assert!(lines.contains(&line), "{line} missing from {body}");
        }

        let mut errors = BTreeMap::new();
        let longest = format!("code_{}", "z".repeat(59));
        for code in ["Bad", "", "9lives", "a-b", "a\"}", &format!("{longest}z")] {
            count(&mut errors, code);
        }
        count(&mut errors, &longest);
        assert_eq!(errors, [("other".into(), 6), (longest, 1)].into());
        // Seeded codes take none of the MAX_ERROR_CODES unseeded slots.
        count(&mut errors, "queue_limit");
        for n in 1..MAX_ERROR_CODES {
            count(&mut errors, &format!("code_{n}"));
        }
        count(&mut errors, "one_too_many");
        count(&mut errors, "code_9");
        count(&mut errors, "lease_lost");
        assert_eq!(errors.len(), MAX_ERROR_CODES + 3);
        assert_eq!((errors["other"], errors["code_9"]), (7, 2));
        assert_eq!((errors["queue_limit"], errors["lease_lost"]), (1, 1));

        count_error("unit_test_count_error");
        let errors = ERRORS.lock().unwrap_or_else(PoisonError::into_inner);
        let counted = errors.get("unit_test_count_error").copied();
        assert_eq!(counted, Some(1));
    }

    #[test]
    fn token_reviews_start_at_zero_with_the_typescript_names() {
        let mut body = String::new();
        token_review_metrics(&mut body, &crate::internal::TokenReviews::default());
        let bounds = "0.005 0.01 0.025 0.05 0.1 0.25 0.5 1 2.5 5 10 30 +Inf";
        let mut expected = vec![
            "# HELP grad_token_reviews_total Kubernetes TokenReviews, by result (authenticated, \
             rejected, error, saturated: refused because 8 were in flight)."
                .to_owned(),
            "# TYPE grad_token_reviews_total counter".into(),
        ];
        for result in ["authenticated", "rejected", "error", "saturated"] {
            expected.push(format!("grad_token_reviews_total{{result=\"{result}\"}} 0"));
        }
        expected.extend([
            "# HELP grad_token_review_duration_seconds Kubernetes TokenReview call duration."
                .into(),
            "# TYPE grad_token_review_duration_seconds histogram".into(),
        ]);
        for le in bounds.split(' ') {
            expected.push(format!(
                "grad_token_review_duration_seconds_bucket{{le=\"{le}\"}} 0"
            ));
        }
        expected.extend([
            "grad_token_review_duration_seconds_sum 0".into(),
            "grad_token_review_duration_seconds_count 0".into(),
            "# HELP grad_token_reviews_in_flight Kubernetes TokenReviews in flight on this replica."
                .into(),
            "# TYPE grad_token_reviews_in_flight gauge".into(),
            "grad_token_reviews_in_flight 0".into(),
        ]);
        assert_eq!(body.lines().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn query_metrics_keep_the_typescript_families() {
        let mut duration = Histogram::new(grad_store::metrics::QUERY_DURATION_BUCKETS);
        for seconds in [0.003, 0.2, 40.] {
            duration.observe(seconds);
        }
        let mut body = String::new();
        query_metrics(
            &mut body,
            &Queries {
                duration,
                errors: 2,
                cancelled: 4,
            },
        );
        for line in [
            "# HELP grad_db_query_duration_seconds Postgres query duration.",
            "# TYPE grad_db_query_duration_seconds histogram",
            r#"grad_db_query_duration_seconds_bucket{le="0.005"} 1"#,
            r#"grad_db_query_duration_seconds_bucket{le="0.1"} 1"#,
            r#"grad_db_query_duration_seconds_bucket{le="0.25"} 2"#,
            r#"grad_db_query_duration_seconds_bucket{le="30"} 2"#,
            r#"grad_db_query_duration_seconds_bucket{le="+Inf"} 3"#,
            "grad_db_query_duration_seconds_count 3",
            "# HELP grad_db_query_errors_total Postgres queries that failed.",
            "# TYPE grad_db_query_errors_total counter",
            "grad_db_query_errors_total 2",
            "# TYPE grad_db_queries_cancelled_total counter",
            "grad_db_queries_cancelled_total 4",
        ] {
            assert!(
                body.lines().any(|l| l == line),
                "{line} missing from {body}"
            );
        }
    }

    #[test]
    fn timings_start_at_zero_with_the_typescript_help() {
        let mut body = String::new();
        timing_metrics(&mut body, &with_zero_timings(JobTimings::default()));
        // Per kind: 13 bounds, +Inf, _sum and _count, then the counter. Each
        // family: HELP and TYPE.
        assert_eq!(body.lines().count(), 6 * 17 + 2 * 2);
        for kind in KINDS {
            let line = format!(r#"grad_job_attempts_total{{kind="{kind}"}} 0"#);
            assert!(body.lines().any(|l| l == line), "{line} missing");
        }
        for line in [
            r#"grad_job_claim_latency_seconds_bucket{kind="sync",le="86400"} 0"#,
            // The TypeScript server timed this from creation, which counted a
            // run blocked on a label eval or sitting cancelled as waiting.
            "# HELP grad_job_claim_latency_seconds Time from a job becoming claimable \
             (created, or unblocked or resumed before any claim) to its first claim.",
            // The TypeScript server's help, word for word.
            "# HELP grad_job_attempts_total Job attempts started (claims).",
        ] {
            assert!(
                body.lines().any(|l| l == line),
                "{line} missing from {body}"
            );
        }
    }

    #[test]
    fn a_scrape_waits_within_its_scrapers_timeout() {
        let budget = |value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(
                "X-Prometheus-Scrape-Timeout-Seconds",
                value.parse().unwrap(),
            );
            scrape_budget(&headers)
        };
        assert_eq!(scrape_budget(&HeaderMap::new()), SNAPSHOT_BUDGET);
        assert_eq!(budget("10"), SNAPSHOT_BUDGET);
        assert_eq!(budget("5"), Duration::from_secs(4));
        assert_eq!(budget("0.5"), Duration::from_millis(400));
        assert_eq!(budget("60"), SNAPSHOT_BUDGET);
        for invalid in ["0", "-1", "NaN", "inf", "1e400", "ten"] {
            assert_eq!(budget(invalid), SNAPSHOT_BUDGET, "{invalid}");
        }
    }

    #[test]
    fn checkpoints_start_at_zero_for_every_recipe_and_reason() {
        let mut body = String::new();
        checkpoint_metrics(&mut body, [(("sft".into(), "emergency"), 2)].into());
        let lines: Vec<_> = body.lines().collect();
        assert_eq!(
            lines[..2],
            [
                "# HELP grad_checkpoints_total Checkpoints registered, by recipe and reason (periodic, emergency).",
                "# TYPE grad_checkpoints_total counter",
            ]
        );
        assert_eq!(
            lines.len(),
            2 + grad_core::RECIPE_KINDS.len() * CHECKPOINT_REASONS.len()
        );
        for line in [
            r#"grad_checkpoints_total{recipe_kind="sft",reason="emergency"} 2"#,
            r#"grad_checkpoints_total{recipe_kind="sft",reason="periodic"} 0"#,
            r#"grad_checkpoints_total{recipe_kind="grpo",reason="emergency"} 0"#,
        ] {
            assert!(lines.contains(&line), "{line} missing from {body}");
        }
    }

    #[test]
    fn storage_series_start_at_zero_with_the_typescript_buckets() {
        let mut body = String::new();
        storage_metrics(&mut body, &StorageOps::default());
        assert_eq!(
            body,
            "# HELP grad_storage_operation_duration_seconds Object storage operation duration, by operation.\n\
             # TYPE grad_storage_operation_duration_seconds histogram\n\
             # HELP grad_storage_operation_errors_total Object storage operations that failed, by operation.\n\
             # TYPE grad_storage_operation_errors_total counter\n\
             # HELP grad_storage_operations_cancelled_total Object storage operations whose caller stopped \
             waiting before they finished, by operation. They're left out of \
             grad_storage_operation_duration_seconds.\n\
             # TYPE grad_storage_operations_cancelled_total counter\n"
        );
        let mut put = Histogram::new(STORAGE_DURATION_BUCKETS);
        put.observe(0.02);
        let ops = StorageOps {
            durations: [("put", put)].into(),
            errors: [("put", 2)].into(),
            cancelled: [("get", 3)].into(),
        };
        // A storage directory can call every op but the presigners.
        let local: Vec<_> = grad_store::Objects::local("unused".into()).ops().collect();
        assert_eq!(local.len(), 8);
        assert!(!local.iter().any(|op| op.starts_with("presign")));
        let ops = with_zero_storage(ops, local);
        assert_eq!(
            (ops.durations.len(), ops.errors.len(), ops.cancelled.len()),
            (8, 8, 8)
        );
        body.clear();
        storage_metrics(&mut body, &ops);
        let bounds = [
            "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30",
        ];
        for (i, bound) in bounds.iter().enumerate() {
            let below = u8::from(i >= 2);
            let line = format!(
                r#"grad_storage_operation_duration_seconds_bucket{{op="put",le="{bound}"}} {below}"#
            );
            assert!(
                body.lines().any(|l| l == line),
                "{line} missing from {body}"
            );
        }
        for line in [
            r#"grad_storage_operation_duration_seconds_bucket{op="put",le="+Inf"} 1"#,
            r#"grad_storage_operation_duration_seconds_count{op="put"} 1"#,
            r#"grad_storage_operation_duration_seconds_count{op="head"} 0"#,
            r#"grad_storage_operation_errors_total{op="put"} 2"#,
            r#"grad_storage_operation_errors_total{op="listOlder"} 0"#,
            r#"grad_storage_operations_cancelled_total{op="get"} 3"#,
            r#"grad_storage_operations_cancelled_total{op="put"} 0"#,
        ] {
            assert!(
                body.lines().any(|l| l == line),
                "{line} missing from {body}"
            );
        }
    }

    #[test]
    fn api_metrics_require_a_token() {
        assert!(Settings::read(|_| None).unwrap().is_none());
        assert!(Settings::read(|k| (k == "METRICS_TOKEN").then(String::new))
            .unwrap()
            .is_none());
        for port in [None, Some("9464")] {
            assert!(matches!(
                Settings::read(|k| match k {
                    "METRICS_PORT" => port.map(str::to_owned),
                    "METRICS_TOKEN" => Some("  ".into()),
                    _ => None,
                }),
                Err(Invalid("METRICS_TOKEN cannot contain only whitespace."))
            ));
        }
        let dedicated = Settings::read(|k| (k == "METRICS_PORT").then(|| "9464".into()))
            .unwrap()
            .unwrap();
        assert_eq!(dedicated.port, Some(9464));
        assert!(dedicated.token.is_none() && !dedicated.by_workspace);
    }

    #[test]
    fn settings_validate_ports_and_flags() {
        for (name, value) in [
            ("METRICS_ENABLED", "maybe"),
            ("METRICS_ENABLED", "true"),
            ("METRICS_ENABLED", "1"),
            ("METRICS_PORT", "0"),
            ("METRICS_PORT", "65536"),
            ("METRICS_WORKSPACE_LABEL", "?"),
        ] {
            assert!(Settings::read(|k| (k == name).then(|| value.to_owned())).is_err());
        }
        assert!(
            Settings::read(|k| (k == "METRICS_ENABLED").then(|| "false".into()))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn cloud_queue_defaults_to_training_and_preserves_explicit_pool_filters() {
        let mut sample = Sample {
            at: Instant::now(),
            timestamp: String::new(),
            data: Snapshot::default(),
        };
        for kind in ["train", "trainer", "import", "sync", "dataset", "eval"] {
            sample
                .data
                .kinds
                .entry(kind.into())
                .or_default()
                .jobs
                .insert("queued".into(), 1);
        }
        assert_eq!(depth(&sample, None, true)["queued"], 2);
        assert_eq!(depth(&sample, None, false)["queued"], 5);
        assert_eq!(depth(&sample, Some("import"), true)["queued"], 3);
        assert_eq!(depth(&sample, Some("train,import"), true)["queued"], 5);
        sample.data.kinds.remove("train");
        sample.data.kinds.remove("trainer");
        assert_eq!(depth(&sample, None, true)["queued"], 0);
    }

    #[test]
    fn exposition_escapes_labels_and_aggregates_sources() {
        let sample = Sample {
            at: Instant::now(),
            timestamp: String::new(),
            data: Snapshot {
                kinds: [(
                    "train".into(),
                    grad_store::metrics::Kind {
                        tokens_per_second: 18.,
                        queued_gpu_gb: 120.,
                        gpu_memory_used_bytes: 12345.,
                        gpu_utilization: 0.4,
                        worker_phases: [("training".into(), 1)].into(),
                        ..Default::default()
                    },
                )]
                .into(),
                workspaces: vec![("a\"b\nc".into(), "train".into(), "queued".into(), 2)],
                sources: vec![
                    grad_store::metrics::Source {
                        provider: "test".into(),
                        count: 3,
                        paused: 1,
                        failures: 2,
                        lag: Some(12.),
                    },
                    // Synced after the snapshot's transaction began.
                    grad_store::metrics::Source {
                        provider: "new".into(),
                        count: 1,
                        paused: 0,
                        failures: 0,
                        lag: Some(-2.),
                    },
                ],
                unfolded_age: Some(42.),
                ..Snapshot::default()
            },
        };
        let requests = Requests::default();
        let tags = ("GET".into(), "/health/ready".into(), "2xx".into());
        requests.totals.lock().unwrap().insert(tags, (1, 0.01));
        let text = format_metrics(&sample, &requests, sample.data.taken);
        // A `# TYPE` line that drifted from its samples' name would hide a
        // dropped metric from tests/metrics.rs.
        for family in text.lines().filter_map(|l| l.strip_prefix("# TYPE ")) {
            let name = family.split_once(' ').unwrap().0;
            assert!(
                text.lines()
                    .any(|l| l.starts_with(&format!("{name}{{"))
                        || l.starts_with(&format!("{name} "))),
                "{name} has no samples in {text}"
            );
        }
        assert!(text.contains(r#"workspace="a\"b\nc""#));
        assert!(text.contains(r#"grad_queued_gpu_memory_gb{kind="train"} 120"#));
        assert!(text.contains(r#"grad_worker_phase{kind="train",phase="training"} 1"#));
        assert!(text.contains(r#"grad_worker_tokens_per_second{kind="train"} 18"#));
        assert!(text.contains(r#"grad_worker_gpu_memory_used_bytes{kind="train"} 12345"#));
        assert!(text.contains(r#"grad_worker_gpu_utilization_ratio{kind="train"} 0.4"#));
        assert!(text.contains("grad_sources_paused{provider=\"test\"} 1"));
        assert!(text.contains("grad_source_sync_lag_seconds{provider=\"test\"} 12"));
        assert!(text.contains("grad_dataset_unfolded_age_seconds 42"));
        assert!(text.contains("grad_source_sync_lag_seconds{provider=\"new\"} 0\n"));
        // Served 30 s later, the ages count on and none waiting stays 0.
        let later = format_metrics(
            &sample,
            &Requests::default(),
            sample.data.taken + Duration::from_secs(30),
        );
        assert!(later.contains("grad_source_sync_lag_seconds{provider=\"test\"} 42\n"));
        assert!(later.contains("grad_source_sync_lag_seconds{provider=\"new\"} 28\n"));
        assert!(later.contains("grad_dataset_unfolded_age_seconds 72\n"));
        assert!(later.contains("grad_job_oldest_queued_age_seconds{kind=\"train\"} 0\n"));
        assert!(later.contains("grad_usage_flush_lag_seconds 0\n"));
    }
}
