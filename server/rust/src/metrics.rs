//! Low-cardinality HTTP and queue metrics. The KEDA and Prometheus endpoints
//! share a bounded-age snapshot, refreshed by at most one concurrent scrape.
use crate::{Listeners, ServerError, ServerError::Configuration as Invalid};
use axum::{
    extract::{MatchedPath, Query, Request, State},
    http::{header, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use futures_util::future::{BoxFuture, FutureExt, Shared};
use grad_store::{
    billing::UsageBacklog,
    metrics::{
        Histogram, JobOutcomes, Queries, Snapshot, JOB_DURATION_BUCKETS, JOB_ERROR_CODES,
        REACHABLE_OUTCOMES, STATES,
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

struct Settings {
    token: Option<[u8; 32]>,
    by_workspace: bool,
    port: Option<u16>,
}

impl Settings {
    fn read(value: impl Fn(&str) -> Option<String>) -> Result<Option<Self>, ServerError> {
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
        let token = value("METRICS_TOKEN")
            .filter(|s| !s.is_empty())
            .map(|s| Sha256::digest(s).into());
        Ok(Some(Self {
            port,
            token,
            by_workspace: flag("METRICS_WORKSPACE_LABEL", false)?,
        }))
    }
}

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

type Refresh = Shared<BoxFuture<'static, Result<Arc<Sample>, StatusCode>>>;

/// The latest queue snapshot and the one refresh in flight, if any.
#[derive(Default)]
struct Snapshots {
    last: Option<Arc<Sample>>,
    refresh: Option<Refresh>,
}

/// A snapshot younger than this is served without a refresh.
const FRESH: Duration = Duration::from_secs(5);
/// A refresh's own deadline, the TypeScript server's statement_timeout, for
/// a connection that stops answering. A slow statement ends sooner, at the
/// snapshot's 25 s statement_timeout. Past this, the statement in flight is a
/// failed query and its session is closed.
const REFRESH_LIMIT: Duration = Duration::from_secs(30);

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
            let task = tokio::spawn(self.clone().snapshot());
            async move { task.await.unwrap_or(Err(StatusCode::INTERNAL_SERVER_ERROR)) }
                .boxed()
                .shared()
        });
        Err(refresh.clone())
    }

    async fn snapshot(self: Arc<Self>) -> Result<Arc<Sample>, StatusCode> {
        let _settle = Settle(&self.snapshots);
        let data = grad_store::db::watchdog(
            REFRESH_LIMIT,
            self.store.metrics_snapshot(self.settings.by_workspace),
        )
        .await;
        let Some(Ok(data)) = data else {
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        };
        let timestamp = crate::tickets::timestamp(OffsetDateTime::now_utc())
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let sample = Arc::new(Sample {
            at: Instant::now(),
            timestamp,
            data,
        });
        self.snapshots
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last = Some(sample.clone());
        Ok(sample)
    }

    async fn sample(self: &Arc<Self>) -> Result<Arc<Sample>, StatusCode> {
        match self.refresh() {
            Ok(sample) => Ok(sample),
            Err(refresh) => refresh.await,
        }
    }

    /// The last snapshot, if younger than `age`.
    fn last(&self, age: Duration) -> Option<Arc<Sample>> {
        let snapshots = self
            .snapshots
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        snapshots.last.clone().filter(|s| s.at.elapsed() < age)
    }
}

pub(crate) fn attach(
    app: Router,
    store: Store,
    billing: Arc<crate::billing::Billing>,
    health: Arc<crate::maintenance::Health>,
) -> Result<Listeners, ServerError> {
    let Some(settings) = Settings::read(|key| std::env::var(key).ok())? else {
        return Ok((app, None));
    };
    let port = settings.port;
    let probe = Arc::new(Probe::default());
    let state = Arc::new(Metrics {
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
    Ok(match port {
        Some(port) => (app, Some((port, metrics))),
        None => (app.merge(metrics), None),
    })
}

async fn authorize(State(state): State<Arc<Metrics>>, req: Request, next: Next) -> Response {
    if let Some(expected) = state.settings.token {
        let mut headers = req.headers().get_all(header::AUTHORIZATION).iter();
        let valid = headers
            .next()
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split_once(' '))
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

fn depth(sample: &Sample, filter: &str) -> Value {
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
    let snapshot = state.sample().await?;
    Ok(Json(depth(
        &snapshot,
        filter.kinds.as_deref().unwrap_or("train,import"),
    )))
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

fn format_metrics(sample: &Sample, requests: &Requests) -> String {
    let mut out = process_metrics(requests);
    let _ = writeln!(out, "# TYPE grad_jobs gauge\n# TYPE grad_jobs_open gauge");
    let _ = writeln!(out, "# TYPE grad_queue_limit_rejections_total counter");
    for (name, k) in &sample.data.kinds {
        if matches!(name.as_str(), "train" | "trainer" | "eval" | "import") {
            let _ = writeln!(
                out,
                "grad_queue_limit_rejections_total{{kind=\"{name}\"}} {}",
                k.rejections
            );
        }
        let _ = writeln!(out, "grad_jobs_open{{kind=\"{name}\"}} {}", k.open);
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
            k.oldest_seconds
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
                k.fair_share_wait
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
            source.lag
        );
    }
    let _ = writeln!(out, "grad_usage_flush_lag_seconds {}", sample.data.lag);
    let _ = writeln!(
        out,
        "# TYPE grad_dataset_unfolded_age_seconds gauge\ngrad_dataset_unfolded_age_seconds {}",
        sample.data.unfolded_age
    );
    out
}

fn gauge(body: &mut String, name: &str, value: impl std::fmt::Display) {
    let _ = writeln!(body, "# TYPE {name} gauge\n{name} {value}");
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
}

fn price_metrics(body: &mut String, age: Option<Duration>) {
    gauge(body, "grad_price_list_confirmed", u8::from(age.is_some()));
    // A replica that cannot price work must never look freshest in max(age).
    match age {
        Some(age) => gauge(body, "grad_price_list_age_seconds", age.as_secs_f64()),
        None => gauge(body, "grad_price_list_age_seconds", "+Inf"),
    }
}

/// How long a scrape waits for the queue snapshot: Prometheus gives up at
/// 10 s by default, and the slowest prod scrape took 3.1 s.
const SNAPSHOT_BUDGET: Duration = Duration::from_secs(8);
/// While a refresh runs past the budget, the last snapshot is served if it is
/// younger than this: long enough for a refresh near its limit at 60 s
/// scrape intervals.
const STALE_LIMIT: Duration = Duration::from_secs(120);

async fn scrape(State(state): State<Arc<Metrics>>) -> Response {
    let snapshot = async {
        let refresh = match state.refresh() {
            Ok(sample) => return Some(sample),
            Err(refresh) => refresh,
        };
        match tokio::time::timeout(SNAPSHOT_BUDGET, refresh).await {
            Ok(result) => result.ok(),
            Err(_) => state.last(STALE_LIMIT),
        }
    };
    let (snapshot, valkey, backlog) =
        tokio::join!(snapshot, state.store.valkey_healthy(), state.usage());
    // Without PostgreSQL the queue gauges are missing, but the failed queries
    // this process counted still reach the database error alert.
    let mut body = match &snapshot {
        Some(snapshot) => format_metrics(snapshot, &state.requests),
        None => process_metrics(&state.requests),
    };
    job_metrics(
        &mut body,
        &with_zero_series(grad_store::metrics::job_outcomes()),
    );
    query_metrics(&mut body, &grad_store::metrics::queries());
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
        if let Some(usage) = backlog {
            gauge(
                &mut body,
                "grad_usage_export_lag_seconds",
                usage.oldest_seconds,
            );
            gauge(&mut body, "grad_usage_export_pending_rows", usage.pending);
            gauge(&mut body, "grad_usage_parked_rows", usage.parked);
        }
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
        // Import: 2 and 4. Sync and dataset: 2 and 2. Trainer: 2 and 1.
        assert_eq!(outcomes.durations.len(), 9 * 5 + 3 + 2 * 4);
        assert_eq!(outcomes.failures.len(), 9 * 3 + 3 + 4 + 2 + 2 + 1);
        let mut body = String::new();
        job_metrics(&mut body, &outcomes);
        for line in [
            r#"grad_job_duration_seconds_count{kind="train",recipe_kind="sft",status="failed"} 1"#,
            r#"grad_job_duration_seconds_count{kind="train",recipe_kind="grpo",status="completed"} 0"#,
            r#"grad_job_duration_seconds_bucket{kind="sync",recipe_kind="none",status="failed",le="+Inf"} 0"#,
            r#"grad_job_failures_total{kind="train",recipe_kind="sft",error_code="job_error"} 3"#,
            r#"grad_job_failures_total{kind="eval",recipe_kind="none",error_code="attempts_exhausted"} 0"#,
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
        ] {
            assert!(
                body.lines().any(|l| l == line),
                "{line} missing from {body}"
            );
        }
    }

    #[test]
    fn settings_validate_ports_and_flags() {
        let settings = Settings::read(|_| None).unwrap().unwrap();
        assert!(settings.port.is_none() && settings.token.is_none() && !settings.by_workspace);
        for (name, value) in [
            ("METRICS_ENABLED", "maybe"),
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
    fn exposition_escapes_labels_and_aggregates_sources() {
        let sample = Sample {
            at: Instant::now(),
            timestamp: String::new(),
            data: Snapshot {
                kinds: [(
                    "train".into(),
                    grad_store::metrics::Kind {
                        tokens_per_second: 18.,
                        gpu_memory_used_bytes: 12345.,
                        gpu_utilization: 0.4,
                        worker_phases: [("training".into(), 1)].into(),
                        ..Default::default()
                    },
                )]
                .into(),
                workspaces: vec![("a\"b\nc".into(), "train".into(), "queued".into(), 2)],
                sources: vec![grad_store::metrics::Source {
                    provider: "test".into(),
                    count: 3,
                    paused: 1,
                    failures: 2,
                    lag: 12.,
                }],
                unfolded_age: 42.,
                ..Snapshot::default()
            },
        };
        let text = format_metrics(&sample, &Requests::default());
        assert!(text.contains(r#"workspace="a\"b\nc""#));
        assert!(text.contains(r#"grad_worker_phase{kind="train",phase="training"} 1"#));
        assert!(text.contains(r#"grad_worker_tokens_per_second{kind="train"} 18"#));
        assert!(text.contains(r#"grad_worker_gpu_memory_used_bytes{kind="train"} 12345"#));
        assert!(text.contains(r#"grad_worker_gpu_utilization_ratio{kind="train"} 0.4"#));
        assert!(text.contains("grad_sources_paused{provider=\"test\"} 1"));
        assert!(text.contains("grad_source_sync_lag_seconds{provider=\"test\"} 12"));
        assert!(text.contains("grad_dataset_unfolded_age_seconds 42"));
    }
}
