//! Resource namespaces: `client.datasets()`, `client.runs()`, ...

use reqwest::Method;
use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::download::{self, DownloadOptions, DownloadedArtifact, TempDir, TempFile};
use crate::error::{ApiErrorBody, Error, Result};
use crate::events::{RunEvent, RunEventStream, RunEventsPage};
use crate::models::*;
use crate::transport::{Body, Deadline, Req};
use crate::usage::{UsageQuery, UsageSummaryQuery};
use crate::util::{self, check_path_param, encode_segment as seg};
use crate::{enc, Client};

/// Scores per `POST /v1/evals/{id}/scores` (the server takes up to 10,000).
const SCORES_PER_REQUEST: usize = 1000;

/// Options for job creation and checking for an existing run during planning.
#[derive(Debug, Clone, Default)]
pub struct CreateOptions {
    /// Your own key, to retry the call (even from another process) without
    /// creating a second job. Default: a fresh key, reused by the SDK's retries.
    pub idempotency_key: Option<String>,
}

/// Polling options for `wait` helpers.
#[derive(Debug, Clone)]
pub struct WaitOptions {
    /// Poll for this long (`None` waits forever). If a poll interval reaches
    /// the deadline, allow one final status check lasting at most one second.
    pub timeout: Option<Duration>,
    /// First poll interval (default 500 ms); doubles up to `max_interval`.
    pub interval: Duration,
    /// Maximum poll interval (default 5 s).
    pub max_interval: Duration,
    /// Consecutive transient errors tolerated before giving up (default 30).
    pub max_transient_errors: u32,
}

impl Default for WaitOptions {
    fn default() -> Self {
        WaitOptions {
            timeout: Some(Duration::from_secs(24 * 3600)),
            interval: Duration::from_millis(500),
            max_interval: Duration::from_secs(5),
            max_transient_errors: 30,
        }
    }
}

impl WaitOptions {
    pub fn timeout(mut self, d: Duration) -> Self {
        self.timeout = Some(d);
        self
    }
}

struct Poller {
    opts: WaitOptions,
    start: Instant,
    delay: Duration,
    errors: u32,
    retry_after: Option<Duration>,
    final_read: bool,
}

impl Poller {
    fn new(opts: &WaitOptions) -> Self {
        Poller {
            opts: opts.clone(),
            start: Instant::now(),
            delay: opts.interval,
            errors: 0,
            retry_after: None,
            final_read: false,
        }
    }

    fn remaining(&self, grace: Duration) -> Option<Duration> {
        self.opts
            .timeout
            .map(|t| t.saturating_add(grace).saturating_sub(self.start.elapsed()))
    }

    fn expired(&self) -> bool {
        self.remaining(Duration::ZERO).is_some_and(|r| r.is_zero())
    }

    fn client<'a>(&self, client: &'a Client) -> std::borrow::Cow<'a, Client> {
        if self.final_read {
            let mut once = client.clone().with_max_retries(0);
            once.transport.allow_login_replay = false;
            std::borrow::Cow::Owned(once)
        } else {
            std::borrow::Cow::Borrowed(client)
        }
    }

    async fn read<T>(
        &mut self,
        what: &str,
        id: &str,
        status: &str,
        request: impl std::future::Future<Output = Result<T>>,
    ) -> Result<T> {
        // A late wakeup consumes the grace period too.
        let grace = if std::mem::take(&mut self.final_read) {
            Duration::from_secs(1)
        } else {
            Duration::ZERO
        };
        let result = match self.remaining(grace) {
            Some(remaining) if remaining.is_zero() => {
                return Err(self.timeout_error(what, id, status))
            }
            Some(remaining) => tokio::time::timeout(remaining, request)
                .await
                .map_err(|_| self.timeout_error(what, id, status))?,
            None => request.await,
        };
        // The extra check is best-effort, even with no normal retries.
        if !grace.is_zero()
            && result
                .as_ref()
                .is_err_and(|e| e.is_transient() || matches!(e, Error::Decode { .. }))
        {
            return Err(self.timeout_error(what, id, status));
        }
        let value = result?;
        self.errors = 0;
        Ok(value)
    }

    /// Handle a poll error: Ok(()) to retry later, Err to give up.
    fn on_error(&mut self, e: Error) -> Result<()> {
        if e.is_transient() && self.errors < self.opts.max_transient_errors {
            self.errors += 1;
            self.retry_after = e.api().and_then(|body| body.retry_after);
            Ok(())
        } else {
            Err(e)
        }
    }

    async fn sleep(&mut self) {
        // Jitter only the local backoff, then enforce the server's floor and wait deadline.
        let jitter = 0.9 + util::unit_random() * 0.2;
        let mut d = self
            .delay
            .mul_f64(jitter)
            .max(self.retry_after.take().unwrap_or_default());
        if let Some(r) = self.remaining(Duration::ZERO) {
            if r.is_zero() {
                return;
            }
            d = d.min(r);
        }
        tokio::time::sleep(d).await;
        // Only a regular poll interval can earn a final status check. Never
        // retry errors past the deadline or shorten a server's Retry-After.
        self.final_read = self.errors == 0 && self.expired();
        self.delay = (self.delay * 2).min(self.opts.max_interval);
    }

    fn timeout_error(&self, what: &str, id: &str, status: &str) -> Error {
        Error::WaitTimeout {
            what: what.into(),
            id: id.into(),
            status: status.into(),
            after: self.start.elapsed(),
        }
    }
}

#[cfg(test)]
#[tokio::test]
async fn late_wakeup_cannot_restart_the_final_poll_budget() {
    let mut poll = Poller::new(&WaitOptions::default().timeout(Duration::from_secs(1)));
    let elapsed = Duration::from_secs(2);
    if let Some(start) = poll.start.checked_sub(elapsed) {
        poll.start = start;
    } else {
        tokio::time::sleep(elapsed).await;
    }
    poll.final_read = true;
    let result = poll.read("run", "r", "queued", async { Ok(()) }).await;
    assert!(matches!(result, Err(Error::WaitTimeout { .. })));
}

macro_rules! resource {
    ($name:ident) => {
        #[derive(Clone, Copy)]
        pub struct $name<'a> {
            pub(crate) c: &'a Client,
        }
    };
}

resource!(Models);
resource!(Keys);
resource!(Datasets);
resource!(Imports);
resource!(Runs);
resource!(Checkpoints);
resource!(Artifacts);
resource!(Evals);
resource!(Integrations);
resource!(UsageLedger);
resource!(Sources);
resource!(Trainers);

async fn get<T: DeserializeOwned>(c: &Client, req: Req) -> Result<T> {
    c.t().json(req).await
}

fn body<T: serde::Serialize>(v: &T) -> Result<Value> {
    serde_json::to_value(v).map_err(enc)
}

/// Tracks the cursors one listing has followed so a server that repeats a
/// cursor (or hands out cursors with empty pages) cannot make a pager loop.
#[derive(Debug, Default)]
pub struct CursorTrail {
    path: String,
    seen: std::collections::HashSet<String>,
    pages: usize,
}

impl CursorTrail {
    pub fn new(path: impl Into<String>) -> Self {
        CursorTrail {
            path: path.into(),
            ..Default::default()
        }
    }

    /// Record a page that was fetched with `sent` and returned `items` rows and
    /// `next`. Returns the cursor to fetch next, `None` when paging is done
    /// (no cursor, or an empty page), or `Error::PaginationLoop` when `next`
    /// was already followed (or equals the cursor that produced this page).
    pub fn advance(
        &mut self,
        sent: Option<&str>,
        items: usize,
        next: Option<&str>,
    ) -> Result<Option<String>> {
        self.pages += 1;
        if let Some(s) = sent {
            self.seen.insert(s.to_string());
        }
        let next = match next {
            Some(n) if !n.is_empty() => n,
            _ => return Ok(None),
        };
        if self.seen.contains(next) {
            return Err(Error::PaginationLoop {
                path: self.path.clone(),
                cursor: next.to_string(),
            });
        }
        if items == 0 {
            return Ok(None);
        }
        Ok(Some(next.to_string()))
    }

    /// Pages recorded so far.
    pub fn pages(&self) -> usize {
        self.pages
    }

    fn limit_error(&self) -> Error {
        Error::PaginationLimit {
            path: self.path.clone(),
            pages: self.pages,
        }
    }
}

/// Page budget for collect-all helpers (at most 200 rows per page).
const MAX_COLLECT_PAGES: usize = 500;

/// Follow `next_cursor` until exhausted. Stops on an empty page, fails with
/// `PaginationLoop` on a repeated cursor and `PaginationLimit` past
/// `MAX_COLLECT_PAGES` pages, so the result is always bounded.
async fn collect_all<T: DeserializeOwned>(
    c: &Client,
    path: &str,
    page_size: u32,
    extra: Vec<(String, String)>,
) -> Result<Vec<T>> {
    let mut out = Vec::new();
    let mut cursor: Option<String> = None;
    let mut trail = CursorTrail::new(path);
    loop {
        if trail.pages() >= MAX_COLLECT_PAGES {
            return Err(trail.limit_error());
        }
        let req = Req::get(path)
            .query(extra.clone())
            .param("limit", page_size)
            .opt_param("cursor", cursor.clone());
        let page: Page<T> = c.t().json(req).await?;
        let n = page.data.len();
        out.extend(page.data);
        match trail.advance(cursor.as_deref(), n, page.next_cursor.as_deref())? {
            Some(next) => cursor = Some(next),
            None => return Ok(out),
        }
    }
}

impl Models<'_> {
    /// Trainable base models (`GET /v1/base-models`).
    pub async fn list(&self) -> Result<Vec<TrainableModel>> {
        let page: Page<TrainableModel> = get(self.c, Req::get("/v1/base-models")).await?;
        Ok(page.data)
    }

    /// One catalog model by id; returns [`Error::NotFound`] (`model_not_found`) if absent.
    pub async fn get(&self, model_id: &str) -> Result<TrainableModel> {
        let models = self.list().await?;
        if let Some(model) = models.into_iter().find(|m| m.id == model_id) {
            return Ok(model);
        }
        Err(Error::NotFound(Box::new(ApiErrorBody {
            status: 404,
            code: "model_not_found".into(),
            title: "Model not found".into(),
            detail: format!(
                "Model '{}' is not in this server's catalog (see client.models().list()).",
                model_id
            ),
            request_id: None,
            errors: None,
            method: "GET".into(),
            url: format!("{}/v1/base-models", self.c.base_url()),
            retry_after: None,
            problem: None,
        })))
    }
}

impl Keys<'_> {
    /// Create a scoped key; the secret is only returned here.
    pub async fn create(&self, name: &str, scopes: &[String]) -> Result<CreatedApiKey> {
        get(
            self.c,
            Req::post("/v1/keys").json(json!({ "name": name, "scopes": scopes })),
        )
        .await
    }

    /// Create a key without scopes: an `admin` key on a self-hosted server,
    /// or one with the caller's role on Gradiated Cloud (after `grad login`).
    /// `expires_at` (RFC 3339) is for Cloud. The secret is only returned here.
    pub async fn create_unscoped(
        &self,
        name: &str,
        expires_at: Option<&str>,
    ) -> Result<CreatedApiKey> {
        let mut body = json!({ "name": name });
        if let Some(at) = expires_at {
            body["expires_at"] = json!(at);
        }
        get(self.c, Req::post("/v1/keys").json(body)).await
    }

    pub async fn get(&self, id: &str) -> Result<ApiKey> {
        check_path_param("key id", id)?;
        get(self.c, Req::get(format!("/v1/keys/{}", seg(id)))).await
    }

    pub async fn list(&self, p: &ListParams) -> Result<Page<ApiKey>> {
        get(self.c, Req::get("/v1/keys").query(p.query())).await
    }

    pub async fn list_all(&self) -> Result<Vec<ApiKey>> {
        collect_all(self.c, "/v1/keys", LIST_API_KEYS_LIMIT_MAX, vec![]).await
    }

    pub async fn revoke(&self, id: &str) -> Result<ApiKey> {
        check_path_param("key id", id)?;
        get(
            self.c,
            Req::new(Method::DELETE, format!("/v1/keys/{}", seg(id))),
        )
        .await
    }
}

/// Options for [`Datasets::push_file`].
#[derive(Debug, Clone)]
pub struct PushOptions {
    /// Records per request (default 1000, server max 50000).
    pub batch_records: usize,
    /// Approximate bytes per request (default 8 MiB; the server caps JSON bodies).
    pub batch_bytes: usize,
}

impl Default for PushOptions {
    fn default() -> Self {
        PushOptions {
            batch_records: 1000,
            batch_bytes: 8 * 1024 * 1024,
        }
    }
}

/// Progress of a chunked push.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PushProgress {
    pub records_sent: u64,
    pub batches_sent: u64,
}

/// Options for [`Datasets::import_file`].
#[derive(Debug, Clone, Default)]
pub struct ImportFileOptions {
    /// Keys merged into dataset metadata on successful import.
    pub metadata: Option<BTreeMap<String, Value>>,
    /// Reuse this key when retrying the import across processes.
    pub idempotency_key: Option<String>,
    /// `auto` (default), `jsonl`, `json` or `parquet`.
    pub format: Option<String>,
    /// Connector (`auto`, `openai_chat`, `otel`, `langfuse`, ...).
    pub connector: Option<String>,
}

/// Options of [`Datasets::download`].
#[derive(Debug, Clone)]
pub struct DatasetDownloadOptions {
    /// `jsonl` (default) or `parquet`.
    pub format: DatasetExportFormat,
    /// Version to export (default: the latest ready version).
    pub version: Option<i64>,
    /// Include stored provider payloads in the export.
    pub include_raw: bool,
    /// Polling of the export job.
    pub wait: WaitOptions,
}

impl Default for DatasetDownloadOptions {
    fn default() -> Self {
        DatasetDownloadOptions {
            format: DatasetExportFormat::Jsonl,
            version: None,
            include_raw: false,
            wait: WaitOptions::default(),
        }
    }
}

impl Datasets<'_> {
    /// Datasets, newest first; `search` keeps names containing it (any case) or the exact id.
    pub async fn list(&self, search: Option<&str>, p: &ListParams) -> Result<Page<Dataset>> {
        get(
            self.c,
            Req::get("/v1/datasets")
                .query(p.query())
                .opt_param("q", search),
        )
        .await
    }

    /// Every dataset (optionally matching `search`), newest first (all pages, bounded).
    pub async fn list_all(&self, search: Option<&str>) -> Result<Vec<Dataset>> {
        let extra = search
            .map(|s| vec![("q".to_string(), s.to_string())])
            .unwrap_or_default();
        collect_all(self.c, "/v1/datasets", LIST_DATASETS_LIMIT_MAX, extra).await
    }

    pub async fn get(&self, name: &str) -> Result<Dataset> {
        check_path_param("dataset name", name)?;
        get(self.c, Req::get(format!("/v1/datasets/{}", seg(name)))).await
    }

    /// One page of versions, newest first, with their readiness and provenance.
    pub async fn versions(
        &self,
        name: &str,
        p: &ListParams,
    ) -> Result<Page<DatasetVersionSummary>> {
        check_path_param("dataset name", name)?;
        get(
            self.c,
            Req::get(format!("/v1/datasets/{}/versions", seg(name))).query(p.query()),
        )
        .await
    }

    /// Delete a dataset and its versions (`409` while referenced by runs, evals, sources, or active imports).
    pub async fn delete(&self, name: &str) -> Result<()> {
        check_path_param("dataset name", name)?;
        let req = Req::new(Method::DELETE, format!("/v1/datasets/{}", seg(name)));
        self.c.t().send(&req).await.map(drop)
    }

    /// Record count of the dataset's latest version.
    pub async fn count(&self, name: &str) -> Result<i64> {
        Ok(self.get(name).await?.record_count)
    }

    pub async fn create(
        &self,
        name: &str,
        metadata: Option<Map<String, Value>>,
    ) -> Result<Dataset> {
        let mut b = json!({ "name": name });
        if let Some(m) = metadata {
            b["metadata"] = Value::Object(m);
        }
        get(self.c, Req::post("/v1/datasets").json(b)).await
    }

    /// Resolve or commit a single file snapshot, without appending to a named dataset.
    pub async fn training_input(
        &self,
        request: &TrainingInputRequest,
    ) -> Result<TrainingInputResult> {
        get(
            self.c,
            Req::post("/v1/training-inputs").json(body(request)?),
        )
        .await
    }

    /// Append records as a new dataset version (creates the dataset if needed).
    /// Small pushes go inline; pushes exceeding inline limits are gzipped, uploaded via
    /// `/v1/uploads`, and committed atomically as a single version.
    pub async fn push(&self, name: &str, records: &[Value]) -> Result<Dataset> {
        check_path_param("dataset name", name)?;
        if records.is_empty() {
            return Err(Error::InvalidInput("push needs at least one record".into()));
        }
        const INLINE_MAX_RECORDS: usize = 50_000;
        const INLINE_MAX_BYTES: usize = 16 * 1024 * 1024;
        let inline_bytes: usize = records
            .iter()
            .take(INLINE_MAX_RECORDS)
            .map(|r| serde_json::to_vec(r).map(|v| v.len() + 1).unwrap_or(0))
            .sum();
        if records.len() <= INLINE_MAX_RECORDS && inline_bytes <= INLINE_MAX_BYTES {
            return get(
                self.c,
                Req::post(format!("/v1/datasets/{}/records", seg(name)))
                    .json(json!({ "records": records })),
            )
            .await;
        }
        let mut tmp = TempFile::new_in(&std::env::temp_dir(), &format!("grad-push-{}", name))?;
        {
            use flate2::write::GzEncoder;
            use flate2::Compression;
            use std::io::Write;
            let file = tmp
                .file
                .take()
                .ok_or_else(|| Error::InvalidInput("temp file unavailable".into()))?;
            let mut gz = GzEncoder::new(file, Compression::default());
            for rec in records {
                let line = serde_json::to_vec(rec).map_err(enc)?;
                gz.write_all(&line).map_err(|e| Error::io(&tmp.path, e))?;
                gz.write_all(b"\n").map_err(|e| Error::io(&tmp.path, e))?;
            }
            gz.finish().map_err(|e| Error::io(&tmp.path, e))?;
        }
        let ticket = self.c.upload_file(&tmp.path).await?;
        get(
            self.c,
            Req::post(format!("/v1/datasets/{}/records", seg(name))).json(json!({
                "upload_id": ticket.upload_id,
                "format": "jsonl.gz",
            })),
        )
        .await
    }

    /// Stream a JSONL file and push it as a single atomic dataset version.
    /// Small files go in one inline request; larger files are gzipped, uploaded via
    /// `/v1/uploads`, and committed atomically. Lines are validated before anything is sent.
    pub async fn push_file(
        &self,
        name: &str,
        path: &Path,
        opts: &PushOptions,
        mut on_progress: impl FnMut(PushProgress),
    ) -> Result<Dataset> {
        check_path_param("dataset name", name)?;
        let batch_records = opts.batch_records.clamp(1, 50_000);
        // First pass: validate every line so a bad line never leaves a half-pushed dataset.
        let mut total = 0u64;
        let mut total_bytes = 0usize;
        for_each_jsonl(path, |_, v| {
            total += 1;
            total_bytes = total_bytes
                .saturating_add(serde_json::to_vec(&v).map(|b| b.len() + 1).unwrap_or(0));
            Ok(())
        })?;
        if total == 0 {
            return Err(Error::InvalidInput(format!(
                "{} has no records",
                path.display()
            )));
        }
        if total as usize <= batch_records && total_bytes <= opts.batch_bytes {
            let mut batch: Vec<Value> = Vec::with_capacity(total as usize);
            for_each_jsonl(path, |_, v| {
                batch.push(v);
                Ok(())
            })?;
            let ds = get(
                self.c,
                Req::post(format!("/v1/datasets/{}/records", seg(name)))
                    .json(json!({ "records": batch })),
            )
            .await?;
            on_progress(PushProgress {
                records_sent: total,
                batches_sent: 1,
            });
            return Ok(ds);
        }
        let mut tmp = TempFile::new_in(&std::env::temp_dir(), &format!("grad-push-{}", name))?;
        {
            use flate2::write::GzEncoder;
            use flate2::Compression;
            use std::io::Write;
            let file = std::fs::File::open(path).map_err(|e| Error::io(path, e))?;
            let reader = std::io::BufReader::new(file);
            let out = tmp
                .file
                .take()
                .ok_or_else(|| Error::InvalidInput("temp file unavailable".into()))?;
            let mut gz = GzEncoder::new(out, Compression::default());
            for line in reader.lines() {
                let line = line.map_err(|e| Error::io(path, e))?;
                let t = line.trim();
                if !t.is_empty() {
                    gz.write_all(t.as_bytes())
                        .map_err(|e| Error::io(&tmp.path, e))?;
                    gz.write_all(b"\n").map_err(|e| Error::io(&tmp.path, e))?;
                }
            }
            gz.finish().map_err(|e| Error::io(&tmp.path, e))?;
        }
        let ticket = self.c.upload_file(&tmp.path).await?;
        let ds = get(
            self.c,
            Req::post(format!("/v1/datasets/{}/records", seg(name))).json(json!({
                "upload_id": ticket.upload_id,
                "format": "jsonl.gz",
            })),
        )
        .await?;
        on_progress(PushProgress {
            records_sent: total,
            batches_sent: 1,
        });
        Ok(ds)
    }

    pub async fn records(
        &self,
        name: &str,
        version: Option<u64>,
        p: &ListParams,
    ) -> Result<DatasetRecordsPage> {
        self.records_with_raw(name, version, p, false).await
    }

    /// [`Self::records`], with each record's stored provider payloads when `include_raw`.
    pub async fn records_with_raw(
        &self,
        name: &str,
        version: Option<u64>,
        p: &ListParams,
        include_raw: bool,
    ) -> Result<DatasetRecordsPage> {
        check_path_param("dataset name", name)?;
        get(
            self.c,
            Req::get(format!("/v1/datasets/{}/records", seg(name)))
                .opt_param("version", version)
                .opt_param("include_raw", include_raw.then_some(true))
                .query(p.query()),
        )
        .await
    }

    /// Exact record lookup in a version; returns an empty page when the ID is absent.
    /// Set `include_raw` to retrieve stored provider payloads.
    pub async fn record(
        &self,
        name: &str,
        id: &str,
        version: Option<u64>,
        include_raw: bool,
    ) -> Result<DatasetRecordsPage> {
        check_path_param("dataset name", name)?;
        get(
            self.c,
            Req::get(format!("/v1/datasets/{}/records", seg(name)))
                .opt_param("version", version)
                .opt_param("id", Some(id))
                .opt_param("include_raw", include_raw.then_some(true))
                .opt_param("limit", Some(1)),
        )
        .await
    }

    /// Preview chat-template rendering and loss masks.
    pub async fn render(
        &self,
        name: &str,
        req: &RenderDatasetRequest,
    ) -> Result<RenderDatasetResponse> {
        check_path_param("dataset name", name)?;
        get(
            self.c,
            Req::post(format!("/v1/datasets/{}/render", seg(name))).json(body(req)?),
        )
        .await
    }

    /// Import a built-in benchmark (`gsm8k`, `mmlu`, `mmlu_pro`, `arc_challenge`, `arc_easy`,
    /// `hellaswag`, `winogrande`, `truthfulqa_mc1`, `boolq`, `openbookqa`, `commonsense_qa`,
    /// `math500`, `aime24`, `aime25`, `ifeval`) at a pinned revision. Evals without a rubric
    /// use the benchmark's answer check.
    pub async fn from_benchmark(
        &self,
        name: &str,
        benchmark: &str,
        limit: Option<i64>,
    ) -> Result<ImportJob> {
        self.create_import(
            name,
            &CreateImportRequest {
                source: ImportSource {
                    kind: ImportSourceKind::Benchmark,
                    benchmark: Some(ImportSourceBenchmark::from(benchmark)),
                    limit,
                    ..Default::default()
                },
                connector: Some(CreateImportRequestConnector::Auto),
                metadata: None,
            },
        )
        .await
    }

    /// Deprecated alias for [`Datasets::from_benchmark`].
    #[deprecated(note = "use `from_benchmark`")]
    pub async fn import_benchmark(
        &self,
        name: &str,
        benchmark: &str,
        limit: Option<i64>,
    ) -> Result<ImportJob> {
        self.from_benchmark(name, benchmark, limit).await
    }

    /// Score the records' own answers with a rubric (`POST /v1/datasets/{name}/score`):
    /// an eval in mode `score`, billed like one. Wait with [`Datasets::wait_scored`].
    pub async fn score(
        &self,
        name: &str,
        req: &ScoreDatasetRequest,
        opts: &CreateOptions,
    ) -> Result<EvalRun> {
        check_path_param("dataset name", name)?;
        get(
            self.c,
            Req::post(format!("/v1/datasets/{}/score", seg(name)))
                .key(opts.idempotency_key.as_deref())
                .json(body(req)?),
        )
        .await
    }

    /// Wait for score publication and return the eval and current dataset metadata.
    /// The head may have advanced. Use the eval's `scored_dataset_version` to
    /// read the scored records. The dataset fetch uses normal request limits.
    pub async fn wait_scored(
        &self,
        id: &str,
        opts: &WaitOptions,
        on_progress: impl FnMut(&EvalRun),
    ) -> Result<(EvalRun, Dataset)> {
        let ev = self.c.evals().wait(id, opts, on_progress).await?;
        let dataset = self.get(&ev.task_source.dataset).await?;
        Ok((ev, dataset))
    }

    /// Save a filtered view (`POST /v1/datasets/{name}/filter`); field filters
    /// run on the server at no cost, and the same filter returns the same view.
    /// The view is returned once readable (its filter job has run).
    pub async fn filter(&self, name: &str, req: &FilterDatasetRequest) -> Result<Dataset> {
        check_path_param("dataset name", name)?;
        let view: Dataset = get(
            self.c,
            Req::post(format!("/v1/datasets/{}/filter", seg(name))).json(body(req)?),
        )
        .await?;
        if view.ready_version >= view.version {
            return Ok(view);
        }
        self.wait_ready(&view.name, view.version, &WaitOptions::default())
            .await
    }

    /// Poll until `version` of the dataset is readable: a new version is
    /// pending until the dataset's fold job merges it (seconds for a small
    /// dataset, a few minutes for a large or constantly syncing one).
    pub async fn wait_ready(
        &self,
        name: &str,
        version: i64,
        opts: &WaitOptions,
    ) -> Result<Dataset> {
        self.poll_ready(
            name,
            version,
            Poller::new(opts),
            ("dataset", name, "pending"),
        )
        .await
    }

    async fn poll_ready(
        &self,
        name: &str,
        version: i64,
        mut poll: Poller,
        (what, id, status): (&str, &str, &str),
    ) -> Result<Dataset> {
        loop {
            match poll
                .read(what, id, status, poll.client(self.c).datasets().get(name))
                .await
            {
                Ok(d) if d.ready_version >= version => return Ok(d),
                Ok(_) => {}
                Err(e) => poll.on_error(e)?,
            }
            if poll.expired() {
                return Err(poll.timeout_error(what, id, status));
            }
            poll.sleep().await;
        }
    }

    /// Export a version server-side and write it to `path`: one file, or for
    /// a Parquet export of several files, a directory of
    /// `part-NNNNN.parquet` files. JSONL is gzip-compressed when `path` ends
    /// in `.gz`.
    pub async fn download(
        &self,
        name: &str,
        path: &Path,
        opts: &DatasetDownloadOptions,
    ) -> Result<PathBuf> {
        check_path_param("dataset name", name)?;
        let mut req = CreateDatasetExportRequest {
            format: Some(opts.format.clone()),
            include_raw: opts.include_raw.then_some(true),
            ..Default::default()
        };
        req.version = opts.version;
        let mut export: DatasetExport = get(
            self.c,
            Req::post(format!("/v1/datasets/{}/exports", seg(name))).json(body(&req)?),
        )
        .await?;
        let running = |e: &DatasetExport| {
            matches!(
                e.status,
                DatasetExportStatus::Queued | DatasetExportStatus::Running
            )
        };
        let mut poll = Poller::new(&opts.wait);
        while running(&export) {
            if poll.expired() {
                return Err(poll.timeout_error("export", &export.id, export.status.as_str()));
            }
            poll.sleep().await;
            let client = poll.client(self.c);
            let request = get(
                &client,
                Req::get(format!(
                    "/v1/datasets/{}/exports/{}",
                    seg(name),
                    seg(&export.id)
                )),
            );
            match poll
                .read("export", &export.id, export.status.as_str(), request)
                .await
            {
                Ok(e) => export = e,
                Err(e) => poll.on_error(e)?,
            }
        }
        if export.status != DatasetExportStatus::Completed {
            return Err(Error::InvalidInput(format!(
                "export {} of '{}' {}: {}",
                export.id,
                name,
                export.status.as_str(),
                export.error.as_deref().unwrap_or("no detail")
            )));
        }
        let count = export.files.len();
        let parquet = opts.format == DatasetExportFormat::Parquet;
        if parquet && count != 1 {
            std::fs::create_dir_all(path).map_err(|e| Error::io(path, e))?;
            for i in 0..count {
                let url = self.export_url(name, &export, i).await?;
                let target = path.join(format!("part-{i:05}.parquet"));
                let _ = std::fs::remove_file(&target);
                self.fetch_into(&url, &target, false).await?;
            }
            // Parts left by an earlier, bigger download.
            if let Ok(entries) = std::fs::read_dir(path) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let index = name
                        .strip_prefix("part-")
                        .and_then(|n| n.strip_suffix(".parquet"))
                        .and_then(|n| n.parse::<usize>().ok());
                    if index.is_some_and(|i| i >= count) {
                        let _ = std::fs::remove_file(entry.path());
                    }
                }
            }
            return Ok(path.to_path_buf());
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))?;
        }
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".part");
        let tmp = PathBuf::from(tmp);
        std::fs::File::create(&tmp).map_err(|e| Error::io(&tmp, e))?;
        // gzip members concatenate into one valid gzip file; plain JSONL is gunzipped.
        let gunzip = !parquet && path.extension().is_none_or(|e| e != "gz");
        for i in 0..count {
            let fetched = match self.export_url(name, &export, i).await {
                Ok(url) => self.fetch_into(&url, &tmp, gunzip).await,
                Err(e) => Err(e),
            };
            if let Err(e) = fetched {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
        }
        std::fs::rename(&tmp, path).map_err(|e| Error::io(path, e))?;
        Ok(path.to_path_buf())
    }

    /// File `i`'s URL: the export's own for the first, then a fresh one from
    /// `GET /exports/{id}` (they last an hour).
    async fn export_url(&self, name: &str, export: &DatasetExport, i: usize) -> Result<String> {
        if i == 0 {
            return Ok(export.files[0].url.clone());
        }
        let fresh: DatasetExport = get(
            self.c,
            Req::get(format!(
                "/v1/datasets/{}/exports/{}",
                seg(name),
                seg(&export.id)
            )),
        )
        .await?;
        fresh.files.get(i).map(|f| f.url.clone()).ok_or_else(|| {
            Error::InvalidInput(format!("export {} lists fewer files now", export.id))
        })
    }

    /// Append a presigned URL's body to `target` (no API key: the URL is signed).
    async fn fetch_into(&self, url: &str, target: &Path, gunzip: bool) -> Result<()> {
        use std::io::Write;
        let mut req = Req::new(Method::GET, url.to_string());
        req.absolute = true;
        req.auth = false;
        req.accept = Some("application/octet-stream");
        req.deadline = Deadline::Streaming;
        let mut resp = self.c.t().send(&req).await?;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(target)
            .map_err(|e| Error::io(target, e))?;
        let mut out: Box<dyn Write> = if gunzip {
            Box::new(flate2::write::MultiGzDecoder::new(file))
        } else {
            Box::new(file)
        };
        let interrupted = |e: reqwest::Error| Error::Connection {
            method: "GET".into(),
            url: "<presigned export URL>".into(),
            cause: format!("download interrupted: {e}"),
        };
        while let Some(chunk) = resp.chunk().await.map_err(interrupted)? {
            out.write_all(&chunk).map_err(|e| Error::io(target, e))?;
        }
        out.flush().map_err(|e| Error::io(target, e))?;
        Ok(())
    }

    /// Run `keep` over the records of `version` (default: current) here and
    /// save the matching ids as a view named `view` (default: hashed).
    pub async fn filter_with(
        &self,
        name: &str,
        version: Option<u64>,
        view: Option<&str>,
        mut keep: impl FnMut(&DatasetRecord) -> bool,
    ) -> Result<Dataset> {
        let version = match version {
            Some(v) => v,
            None => self.get(name).await?.version as u64,
        };
        let mut ids = Vec::new();
        let mut trail = CursorTrail::new(format!("GET /v1/datasets/{name}/records"));
        let mut cursor: Option<String> = None;
        loop {
            let page = self
                .records(
                    name,
                    Some(version),
                    &ListParams {
                        limit: Some(1000),
                        cursor: cursor.clone(),
                    },
                )
                .await?;
            for rec in &page.data {
                if let Some(id) = rec.id.as_ref().filter(|_| keep(rec)) {
                    ids.push(id.clone());
                }
            }
            cursor = trail.advance(
                cursor.as_deref(),
                page.data.len(),
                page.next_cursor.as_deref(),
            )?;
            if cursor.is_none() {
                break;
            }
            if trail.pages() > MAX_COLLECT_PAGES {
                return Err(trail.limit_error());
            }
        }
        self.filter(
            name,
            &FilterDatasetRequest {
                ids: Some(ids),
                version: Some(version as i64),
                name: view.map(str::to_string),
                ..Default::default()
            },
        )
        .await
    }

    /// Start an import job (`POST /v1/datasets/{name}/imports`).
    pub async fn create_import(&self, name: &str, req: &CreateImportRequest) -> Result<ImportJob> {
        self.start_import(name, req, None).await
    }

    async fn start_import(
        &self,
        name: &str,
        req: &CreateImportRequest,
        key: Option<&str>,
    ) -> Result<ImportJob> {
        check_path_param("dataset name", name)?;
        get(
            self.c,
            Req::post(format!("/v1/datasets/{}/imports", seg(name)))
                .key(key)
                .json(body(req)?),
        )
        .await
    }

    /// Upload a local file (streamed, never buffered) and start an import job.
    pub async fn import_file(
        &self,
        name: &str,
        path: &Path,
        opts: &ImportFileOptions,
    ) -> Result<ImportJob> {
        let ticket = self.c.upload_file(path).await?;
        self.start_import(
            name,
            &CreateImportRequest {
                metadata: opts.metadata.clone(),
                source: ImportSource {
                    kind: ImportSourceKind::Upload,
                    upload_id: Some(ticket.upload_id),
                    format: opts.format.as_deref().map(ImportSourceFormat::from),
                    ..Default::default()
                },
                connector: opts
                    .connector
                    .as_deref()
                    .map(CreateImportRequestConnector::from),
            },
            opts.idempotency_key.as_deref(),
        )
        .await
    }

    /// Import a Hugging Face dataset (pulled by the trainer worker). For a
    /// gated or private dataset set `source.integration` to a huggingface
    /// integration (default: the workspace's only one; with none, public access):
    /// the worker gets the token, never this process.
    pub async fn from_hf(
        &self,
        name: &str,
        source: ImportSource,
        connector: Option<String>,
    ) -> Result<ImportJob> {
        let connector = connector.as_deref().map(CreateImportRequestConnector::from);
        self.create_import(
            name,
            &CreateImportRequest {
                source,
                connector,
                metadata: None,
            },
        )
        .await
    }

    /// Connect an observability provider to dataset `name` (see [`Sources::create`]).
    pub async fn add_source(
        &self,
        name: &str,
        provider: &SourceProvider,
        schedule: Option<&str>,
    ) -> Result<Source> {
        self.c.sources().create(name, provider, schedule).await
    }

    /// The sources syncing into dataset `name`.
    pub async fn sources(&self, name: &str) -> Result<Vec<Source>> {
        self.c.sources().list_all(Some(name)).await
    }
}

impl UsageLedger<'_> {
    /// Billed rows matching `q`, newest first: one per billed increment of a run or eval attempt.
    pub async fn list(&self, q: &UsageQuery) -> Result<Page<UsageRecord>> {
        get(self.c, Req::get("/v1/usage").query(q.query())).await
    }

    /// Every billed row matching `q`'s filters (its `limit` and `cursor` are ignored).
    pub async fn list_all(&self, q: &UsageQuery) -> Result<Vec<UsageRecord>> {
        collect_all(self.c, "/v1/usage", LIST_USAGE_LIMIT_MAX, q.filters()).await
    }

    /// Total cost and tokens, by kind, the top runs and evals, and `group_by`
    /// groups over a period (default: the current UTC month).
    pub async fn summary(&self, q: &UsageSummaryQuery) -> Result<UsageSummary> {
        get(self.c, Req::get("/v1/usage/summary").query(q.query())).await
    }
}

impl Integrations<'_> {
    /// Connect a provider. The integration starts `pending`; [`Self::test`] checks it.
    pub async fn create(&self, req: &CreateIntegration) -> Result<Integration> {
        if req.provider.is_empty() {
            return Err(Error::InvalidInput(
                "an integration needs a provider (for example \"langfuse\")".into(),
            ));
        }
        get(self.c, Req::post("/v1/integrations").json(body(req)?)).await
    }

    pub async fn get(&self, name: impl IntegrationName) -> Result<Integration> {
        let name = name.integration_name();
        check_path_param("integration name", &name)?;
        get(self.c, Req::get(format!("/v1/integrations/{}", seg(&name)))).await
    }

    /// One page of integrations, optionally of one provider.
    pub async fn list(&self, provider: Option<&str>, p: &ListParams) -> Result<Page<Integration>> {
        get(
            self.c,
            Req::get("/v1/integrations")
                .query(p.query())
                .opt_param("provider", provider),
        )
        .await
    }

    pub async fn list_all(&self, provider: Option<&str>) -> Result<Vec<Integration>> {
        let extra = provider
            .map(|p| vec![("provider".to_string(), p.to_string())])
            .unwrap_or_default();
        collect_all(
            self.c,
            "/v1/integrations",
            LIST_INTEGRATIONS_LIMIT_MAX,
            extra,
        )
        .await
    }

    /// Rotate credentials (fields left out keep their value) or change the host. Every
    /// paused source using the integration resumes.
    pub async fn update(
        &self,
        name: impl IntegrationName,
        change: &IntegrationUpdate,
    ) -> Result<Integration> {
        let name = name.integration_name();
        check_path_param("integration name", &name)?;
        get(
            self.c,
            Req::new(Method::PATCH, format!("/v1/integrations/{}", seg(&name))).json(body(change)?),
        )
        .await
    }

    /// Delete an integration; while anything uses it the server answers
    /// [`Error::Conflict`] `integration_in_use` ([`Error::used_by`] lists what).
    pub async fn delete(&self, name: impl IntegrationName) -> Result<()> {
        let name = name.integration_name();
        check_path_param("integration name", &name)?;
        let req = Req::new(Method::DELETE, format!("/v1/integrations/{}", seg(&name)));
        self.c.t().send(&req).await.map(drop)
    }

    /// One cheap authenticated call to the provider: the integration with its new
    /// `status` (`ok` or `failing`) and `last_error`.
    pub async fn test(&self, name: impl IntegrationName) -> Result<Integration> {
        let name = name.integration_name();
        check_path_param("integration name", &name)?;
        get(
            self.c,
            Req::post(format!("/v1/integrations/{}/test", seg(&name))),
        )
        .await
    }
}

impl Sources<'_> {
    /// Connect `provider` (an integration, a kind, or both; see [`SourceProvider`]) to
    /// `dataset`. A source feeds exactly one dataset; a
    /// dataset can have several sources, and deleting it deletes them.
    /// `schedule` is a five-field UTC cron (at most once a minute); without one
    /// the source syncs only on request.
    pub async fn create(
        &self,
        dataset: &str,
        provider: &SourceProvider,
        schedule: Option<&str>,
    ) -> Result<Source> {
        let opts = SourceOptions {
            schedule: schedule.map(str::to_string),
            ..Default::default()
        };
        self.create_with(dataset, provider, &opts).await
    }

    /// [`Sources::create`] with sampling and record caps: `opts.sample_rate` keeps that
    /// share of traces (by trace id), `max_records_per_sync` / `max_records_per_day` cap
    /// the new traces taken.
    pub async fn create_with(
        &self,
        dataset: &str,
        provider: &SourceProvider,
        opts: &SourceOptions,
    ) -> Result<Source> {
        check_path_param("dataset name", dataset)?;
        if provider.kind.is_empty() && provider.integration.is_none() {
            return Err(Error::InvalidInput(
                "a source needs an integration (SourceProvider::from_integration) or a kind (SourceProvider::langfuse())".into(),
            ));
        }
        let mut b = body(opts)?;
        b["provider"] = body(provider)?;
        get(
            self.c,
            Req::post(format!("/v1/datasets/{}/sources", seg(dataset)))
                .key(opts.idempotency_key.as_deref())
                .json(b),
        )
        .await
    }

    /// Change a source from its next sync: filters, sampling, record caps or the schedule.
    /// Traces already synced stay. A full rescan reconsiders available history under the new settings.
    pub async fn update(&self, id: &str, change: &SourceUpdate) -> Result<Source> {
        check_path_param("source id", id)?;
        get(
            self.c,
            Req::new(Method::PATCH, format!("/v1/sources/{}", seg(id))).json(body(change)?),
        )
        .await
    }

    pub async fn get(&self, id: &str) -> Result<Source> {
        check_path_param("source id", id)?;
        get(self.c, Req::get(format!("/v1/sources/{}", seg(id)))).await
    }

    /// One page of sources, optionally for one dataset.
    pub async fn list(&self, dataset: Option<&str>, p: &ListParams) -> Result<Page<Source>> {
        get(
            self.c,
            Req::get("/v1/sources")
                .query(p.query())
                .opt_param("dataset", dataset),
        )
        .await
    }

    pub async fn list_all(&self, dataset: Option<&str>) -> Result<Vec<Source>> {
        let extra = dataset
            .map(|d| vec![("dataset".to_string(), d.to_string())])
            .unwrap_or_default();
        collect_all(self.c, "/v1/sources", LIST_SOURCES_LIMIT_MAX, extra).await
    }

    /// Queue an incremental sync or a full provider rescan. See [`Sources::sync_with`].
    pub async fn sync(&self, id: &str, full: bool) -> Result<ImportJob> {
        self.sync_with(
            id,
            &SourceSyncOptions {
                full,
                ..Default::default()
            },
        )
        .await
    }

    /// Queue a sync, repair a range, or replay the mapping from stored payloads.
    /// The response identifies reused jobs. Wait on it with [`Imports::wait`].
    pub async fn sync_with(&self, id: &str, options: &SourceSyncOptions) -> Result<ImportJob> {
        check_path_param("source id", id)?;
        let mut request = json!({ "full": options.full });
        if let Some((from, to)) = &options.range {
            request["from"] = json!(from);
            request["to"] = json!(to);
        }
        if options.replay {
            request["replay"] = json!(true);
        }
        if let Some(manifest) = &options.manifest {
            request["manifest"] = body(manifest)?;
        }
        get(
            self.c,
            Req::post(format!("/v1/sources/{}/sync", seg(id))).json(request),
        )
        .await
    }

    /// Disconnect a source; its dataset and versions stay.
    pub async fn delete(&self, id: &str) -> Result<()> {
        check_path_param("source id", id)?;
        let req = Req::new(Method::DELETE, format!("/v1/sources/{}", seg(id)));
        self.c.t().send(&req).await.map(drop)
    }

    /// Disconnect a source.
    #[deprecated(note = "use `delete`")]
    pub async fn remove(&self, id: &str) -> Result<()> {
        self.delete(id).await
    }
}

/// Selects an incremental sync, a full provider rescan, a time range repair, or a mapping replay.
#[derive(Debug, Clone, Default)]
pub struct SourceSyncOptions {
    pub full: bool,
    /// Half-open range as a pair of RFC 3339 timestamps.
    pub range: Option<(String, String)>,
    pub replay: bool,
    /// Apply a manifest and files already staged with purpose `dataset_import`.
    pub manifest: Option<SourceManifest>,
}

/// Call `f(line_number, value)` for every non-empty JSONL line; errors name the line.
pub fn for_each_jsonl(path: &Path, mut f: impl FnMut(usize, Value) -> Result<()>) -> Result<()> {
    let file = std::fs::File::open(path).map_err(|e| Error::io(path, e))?;
    let reader = std::io::BufReader::new(file);
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| Error::io(path, e))?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(t).map_err(|e| {
            Error::InvalidInput(format!(
                "{} line {}: invalid JSON: {}",
                path.display(),
                idx + 1,
                e
            ))
        })?;
        if !v.is_object() {
            return Err(Error::InvalidInput(format!(
                "{} line {}: each record must be a JSON object",
                path.display(),
                idx + 1
            )));
        }
        f(idx + 1, v)?;
    }
    Ok(())
}

impl Client {
    pub async fn workers(&self) -> Result<WorkerList> {
        get(self, Req::get("/v1/workers")).await
    }

    pub async fn register_worker(
        &self,
        registration: &WorkerRegistration,
    ) -> Result<RegisteredWorker> {
        get(self, Req::post("/v1/workers").json(body(registration)?)).await
    }

    pub async fn revoke_worker(&self, id: &str) -> Result<()> {
        check_path_param("worker id", id)?;
        self.t()
            .send(&Req::new(
                Method::DELETE,
                format!("/v1/workers/{}", seg(id)),
            ))
            .await
            .map(drop)
    }

    /// Hash a file, create an upload ticket and stream the bytes to it.
    pub async fn upload_file(&self, path: &Path) -> Result<UploadTicket> {
        self.upload_file_for(path, "dataset_import").await
    }

    /// [`Client::upload_file`] for a `purpose` (`dataset_import`, `artifact_import`, or `environment_bundle`).
    async fn upload_file_for(&self, path: &Path, purpose: &str) -> Result<UploadTicket> {
        self.stage_file(path, purpose, None, None).await
    }

    async fn stage_file(
        &self,
        path: &Path,
        purpose: &str,
        owner: Option<&str>,
        checkpoint_sha256: Option<&str>,
    ) -> Result<UploadTicket> {
        let meta = std::fs::metadata(path).map_err(|e| Error::io(path, e))?;
        if !meta.is_file() {
            return Err(Error::InvalidInput(format!(
                "{} is not a regular file",
                path.display()
            )));
        }
        if meta.len() == 0 {
            return Err(Error::InvalidInput(format!("{} is empty", path.display())));
        }
        let p = path.to_path_buf();
        let sha = tokio::task::spawn_blocking(move || sha256_file(&p))
            .await
            .map_err(|e| Error::InvalidInput(format!("hashing failed: {}", e)))??;
        if checkpoint_sha256.is_some_and(|digest| digest != sha) {
            return Err(Error::InvalidInput(
                "Checkpoint changed before backup".into(),
            ));
        }
        let filename = path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_else(|| "upload".into());
        let mut request =
            json!({"purpose":purpose,"filename":filename,"size_bytes":meta.len(),"sha256":sha});
        if let Some(identity) = owner {
            request["execution_identity"] = json!(identity);
        }
        let mut ticket_request = Req::post("/v1/uploads").json(request);
        // Keep the body compatible with older servers that reject unknown fields.
        if checkpoint_sha256.is_some() {
            ticket_request
                .headers
                .push(("x-grad-device-checkpoint".into(), "1".into()));
        }
        let ticket: UploadTicket = self.t().json(ticket_request).await?;
        if ticket.upload_id != sha && owner.is_some() {
            return Err(Error::InvalidInput(
                "Unexpected device upload digest".into(),
            ));
        }
        let absolute = ticket.url.starts_with("http://") || ticket.url.starts_with("https://");
        let mut req = Req::new(Method::PUT, ticket.url.clone());
        req.absolute = absolute;
        if !absolute && !ticket.url.starts_with('/') {
            req.path = format!("/{}", ticket.url);
        }
        // The upload URL carries its own signature; never send the bearer token to it.
        req.auth = false;
        req.accept = None;
        req.deadline = Deadline::Streaming;
        req.body = Body::File {
            path: path.to_path_buf(),
            len: meta.len(),
        };
        for (k, v) in &ticket.headers {
            req.headers.push((k.to_ascii_lowercase(), v.clone()));
        }
        self.t().send(&req).await?;
        Ok(ticket)
    }
}

/// SHA-256 of a file, streamed.
pub fn sha256_file(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| Error::io(path, e))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| Error::io(path, e))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

/// Options for [`Artifacts::upload`].
#[derive(Debug, Clone, Default)]
pub struct ArtifactUploadOptions {
    /// The catalog base model the files were trained on (required).
    pub base: String,
    /// `peft_lora` (default), `merged_safetensors`, `cartridge`, `encoder_safetensors`,
    /// `router_bundle`, `decision_bundle` or `reward_bundle`.
    pub format: Option<String>,
    /// Artifact name (default: the file or directory name).
    pub name: Option<String>,
    pub idempotency_key: Option<String>,
}

/// Options for [`Artifacts::from_hf`].
#[derive(Debug, Clone, Default)]
pub struct ArtifactHfOptions {
    /// The catalog base model the weights were trained on (required).
    pub base: String,
    pub format: Option<String>,
    /// Artifact name (default: the repo's name).
    pub name: Option<String>,
    /// Branch, tag or commit (or pass `hf://owner/name@revision`).
    pub revision: Option<String>,
    /// The huggingface integration whose token reads gated or private repos (default: the
    /// workspace's only one; with none, public access).
    pub integration: Option<String>,
    pub idempotency_key: Option<String>,
}

/// `(repo, revision)` of `hf://owner/name[@revision]` (or `owner/name`).
pub fn parse_hf_uri(uri: &str, revision: Option<&str>) -> Result<(String, Option<String>)> {
    let trimmed = uri.trim();
    let rest = trimmed.strip_prefix("hf://").unwrap_or(trimmed);
    let (repo, pinned) = match rest.split_once('@') {
        Some((r, p)) => (r, Some(p)),
        None => (rest, None),
    };
    let segment_ok = |s: &str| {
        s.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c))
    };
    let parts: Vec<&str> = repo.split('/').collect();
    let valid = (1..=2).contains(&parts.len())
        && parts.iter().all(|p| segment_ok(p))
        && !repo.contains("..")
        && pinned.is_none_or(|p| !p.is_empty() && !p.contains(['@', ' ']));
    if !valid {
        return Err(Error::InvalidInput(format!(
            "'{}' is not a Hugging Face repo: use hf://owner/name or hf://owner/name@revision",
            uri
        )));
    }
    if let (Some(p), Some(r)) = (pinned, revision) {
        if p != r {
            return Err(Error::InvalidInput(format!(
                "'{}' pins revision '{}', but revision '{}' was passed too",
                uri, p, r
            )));
        }
    }
    Ok((repo.to_string(), pinned.or(revision).map(str::to_string)))
}

/// An upload's default name: its file or directory name as a slug.
pub fn artifact_name(path: &Path) -> String {
    let mut base = path
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_default();
    for suffix in [".grad.tar.gz", ".tar.gz", ".tgz", ".tar"] {
        if let Some(stripped) = base.strip_suffix(suffix) {
            base = stripped.to_string();
            break;
        }
    }
    let mut slug = String::new();
    for c in base.to_lowercase().chars() {
        if c.is_ascii_alphanumeric() || "._-".contains(c) {
            slug.push(c);
        } else if !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let slug: String = slug
        .trim_start_matches(['-', '.', '_'])
        .chars()
        .take(64)
        .collect();
    let slug = slug.trim_end_matches(['-', '.', '_']);
    if slug.is_empty() {
        "upload".into()
    } else {
        slug.to_string()
    }
}

fn is_archive(path: &Path) -> bool {
    let name = path.to_string_lossy();
    name.ends_with(".tar.gz") || name.ends_with(".tgz") || name.ends_with(".tar")
}

/// The file to upload for `path`: a `.tar`/`.tar.gz` as is, else a gzip tar of
/// the directory's regular files (sorted, relative paths) or of the single file,
/// in a temporary directory the returned guard removes.
fn pack_artifact(path: &Path) -> Result<(PathBuf, Option<TempDir>)> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| Error::io(path, e))?;
    if meta.is_file() && is_archive(path) {
        return Ok((path.to_path_buf(), None));
    }
    let (root, names) = if meta.is_dir() {
        let mut names = Vec::new();
        collect_files(path, path, &mut names)?;
        if names.is_empty() {
            return Err(Error::InvalidInput(format!(
                "{} has no files to upload",
                path.display()
            )));
        }
        names.sort();
        (path.to_path_buf(), names)
    } else if meta.is_file() {
        let name = path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_default();
        (
            path.parent().map(Path::to_path_buf).unwrap_or_default(),
            vec![name],
        )
    } else {
        return Err(Error::InvalidInput(format!(
            "{} is not a file or directory",
            path.display()
        )));
    };
    let tmp = TempDir::new_in(&std::env::temp_dir(), "grad-upload")?;
    let out = tmp.path.join("upload.tar.gz");
    let file = std::fs::File::create(&out).map_err(|e| Error::io(&out, e))?;
    let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(
        file,
        flate2::Compression::default(),
    ));
    for name in &names {
        let src = root.join(name);
        let mut f = std::fs::File::open(&src).map_err(|e| Error::io(&src, e))?;
        let len = f.metadata().map_err(|e| Error::io(&src, e))?.len();
        let mut header = tar::Header::new_gnu();
        header.set_size(len);
        header.set_mode(0o644);
        header.set_mtime(0);
        header.set_entry_type(tar::EntryType::Regular);
        tar.append_data(&mut header, name, &mut f)
            .map_err(|e| Error::io(&src, e))?;
    }
    tar.into_inner()
        .and_then(|gz| gz.finish())
        .map_err(|e| Error::io(&out, e))?;
    Ok((out, Some(tmp)))
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<()> {
    for entry in std::fs::read_dir(dir).map_err(|e| Error::io(dir, e))? {
        let entry = entry.map_err(|e| Error::io(dir, e))?;
        let path = entry.path();
        let kind = entry.file_type().map_err(|e| Error::io(&path, e))?;
        if kind.is_symlink() {
            return Err(Error::InvalidInput(format!(
                "refusing to upload symlink {}; copy the file instead",
                path.display()
            )));
        }
        if kind.is_dir() {
            collect_files(root, &path, out)?;
        } else if kind.is_file() {
            let rel = path.strip_prefix(root).unwrap_or(&path);
            out.push(
                rel.components()
                    .map(|c| c.as_os_str().to_string_lossy())
                    .collect::<Vec<_>>()
                    .join("/"),
            );
        }
    }
    Ok(())
}

impl Imports<'_> {
    pub async fn get(&self, id: &str) -> Result<ImportJob> {
        check_path_param("import id", id)?;
        get(self.c, Req::get(format!("/v1/imports/{}", seg(id)))).await
    }

    /// Import jobs matching `f`, newest first (one page).
    pub async fn list(&self, f: &ImportFilter, p: &ListParams) -> Result<Page<ImportJob>> {
        get(
            self.c,
            Req::get("/v1/imports").query(f.query()).query(p.query()),
        )
        .await
    }

    /// Every import job matching `f`, newest first (all pages, bounded).
    pub async fn list_all(&self, f: &ImportFilter) -> Result<Vec<ImportJob>> {
        collect_all(self.c, "/v1/imports", LIST_IMPORTS_LIMIT_MAX, f.query()).await
    }

    /// Poll until the job completes; a failed job is [`Error::ImportFailed`].
    pub async fn wait(&self, id: &str, opts: &WaitOptions) -> Result<ImportJob> {
        let mut poll = Poller::new(opts);
        let mut status = String::from("unknown");
        loop {
            match poll
                .read("import", id, &status, poll.client(self.c).imports().get(id))
                .await
            {
                Ok(job) => match job.status {
                    ImportStatus::Completed => {
                        // Its version is readable once the dataset's fold job has run.
                        if let Some(version) = job.dataset_version {
                            poll.delay = opts.interval;
                            self.c
                                .datasets()
                                .poll_ready(
                                    &job.dataset,
                                    version,
                                    poll,
                                    ("import", id, "completed"),
                                )
                                .await?;
                        }
                        return Ok(job);
                    }
                    ImportStatus::Failed => return Err(Error::ImportFailed(Box::new(job))),
                    _ => {
                        status = job.status.as_str().to_owned();
                    }
                },
                Err(e) => poll.on_error(e)?,
            }
            poll.sleep().await;
        }
    }
}

fn finish_run(run: Run) -> Result<Run> {
    if run.status == RunStatus::Completed {
        Ok(run)
    } else {
        Err(Error::RunFailed(Box::new(run)))
    }
}

/// A plan with the optional wire values that the typed response defaults to zero.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PlanWithRawFields {
    pub plan: PlanRunResponse,
    pub estimated_cost_usd: Option<f64>,
    pub split_seed: Option<i64>,
    pub existing_split_seed: Option<i64>,
}

impl<'de> serde::Deserialize<'de> for PlanWithRawFields {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let response = Value::deserialize(deserializer)?;
        Ok(Self {
            plan: PlanRunResponse::deserialize(&response).map_err(serde::de::Error::custom)?,
            estimated_cost_usd: response["estimated_cost_usd"].as_f64(),
            split_seed: response["resolved_config"]["split"]["seed"].as_i64(),
            existing_split_seed: response["existing_run_config"]["split"]["seed"].as_i64(),
        })
    }
}

/// A run with the wire values needed to interpret partial status responses.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RunWithRawConfig {
    pub run: Run,
    /// True when the server marked the submission as an idempotent replay.
    pub replayed: bool,
    /// False only when a poll had to carry forward the last known status.
    pub status_reported: bool,
    /// True if the response supplied `artifact_id`, including an explicit null.
    pub artifact_id_reported: bool,
    /// True if the response supplied `error`, including an explicit null.
    pub error_reported: bool,
    /// True if the named selection metric was supplied, including an explicit null.
    pub metric_value_reported: bool,
    /// Selected checkpoint, without defaulting an omitted step to zero.
    pub selected_step: Option<i64>,
    /// Saved configuration before applying SDK defaults or removing placeholders.
    pub raw_config: Value,
    /// The reported cost, including an explicit zero. Omitted or null costs are unknown.
    pub reported_cost_usd: Option<f64>,
}

// A partial status response can use null where the generated decoder
// expects a required field. Treat those placeholders like omissions in
// the typed view only. Leave free-form recipe parameters intact.
fn omit_config_placeholders(value: &mut Value) {
    match value {
        Value::Object(fields) => fields.retain(|key, field| {
            if !matches!(key.as_str(), "recipe_params" | "betas") {
                omit_config_placeholders(field);
            }
            !field.is_null()
        }),
        // The raw view retains every slot. The typed lists of objects
        // cannot represent a missing entry. Betas above are positional.
        Value::Array(items) => items.retain_mut(|item| {
            omit_config_placeholders(item);
            !item.is_null()
        }),
        _ => {}
    }
}

impl<'de> serde::Deserialize<'de> for RunWithRawConfig {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let RunPoll(response) = RunPoll::deserialize(deserializer)?;
        if !response.status_reported {
            return Err(serde::de::Error::custom("missing or invalid run status"));
        }
        Ok(response)
    }
}

// Only the polling path has a previous status to use for a partial response.
struct RunPoll(RunWithRawConfig);

impl<'de> serde::Deserialize<'de> for RunPoll {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let mut response = Value::deserialize(deserializer)?;
        // The generated model defaults missing fields to an empty ID and a
        // queued status. Neither is evidence of an accepted, pollable run.
        let id = response["id"].as_str().unwrap_or_default();
        if id.trim().is_empty() || check_path_param("run id", id).is_err() {
            return Err(serde::de::Error::custom("missing or invalid run id"));
        }
        let status_reported = match &response["status"] {
            Value::Null => false,
            Value::String(status) => !status.trim().is_empty(),
            _ => return Err(serde::de::Error::custom("invalid run status")),
        };
        let artifact_id_reported = response.get("artifact_id").is_some();
        let error_reported = response.get("error").is_some();
        let report = &response["eval_report"];
        let metric_value_reported = report["metric_name"]
            .as_str()
            .is_some_and(|name| report.get(name).is_some());
        let selected_step = report["selected_step"].as_i64();
        let reported_cost_usd = response["cost_usd"].as_f64();
        let run = Run::deserialize(&response);
        let config = response
            .as_object_mut()
            .and_then(|fields| fields.remove("resolved_config"))
            .unwrap_or_default();
        let run = match run {
            Ok(run) => run,
            Err(err) => {
                // Progress fields such as cost_usd can also be placeholders.
                let fields = response
                    .as_object_mut()
                    .ok_or_else(|| serde::de::Error::custom(err))?;
                fields.retain(|_, value| !value.is_null());
                if !config.is_null() {
                    let mut typed = config.clone();
                    omit_config_placeholders(&mut typed);
                    response["resolved_config"] = typed;
                }
                Run::deserialize(&response).map_err(serde::de::Error::custom)?
            }
        };
        Ok(Self(RunWithRawConfig {
            run,
            replayed: false,
            status_reported,
            artifact_id_reported,
            error_reported,
            metric_value_reported,
            selected_step,
            raw_config: config,
            reported_cost_usd,
        }))
    }
}

impl Runs<'_> {
    /// Save a hashed recovery archive in the run owner’s workspace.
    pub async fn save_device_checkpoint(
        &self,
        id: &str,
        identity: &str,
        step: i64,
        path: &Path,
        expected: &str,
    ) -> Result<Checkpoint> {
        let ticket = self
            .c
            .stage_file(path, "artifact_import", Some(identity), Some(expected))
            .await?;
        if ticket.upload_id != expected {
            return Err(Error::InvalidInput(
                "Checkpoint changed during backup".into(),
            ));
        }
        let input = DeviceCheckpointRequest {
            run_id: id.to_owned(),
            execution_identity: identity.to_owned(),
            upload_id: ticket.upload_id,
            step,
        };
        get(
            self.c,
            Req::post("/v1/device-runs/checkpoint").json(body(&input)?),
        )
        .await
    }

    pub async fn save_device_model(
        &self,
        id: &str,
        identity: &str,
        path: &Path,
    ) -> Result<ArtifactImport> {
        let ticket = self
            .c
            .stage_file(path, "artifact_import", Some(identity), None)
            .await?;
        let req = DeviceModelRequest {
            run_id: id.to_owned(),
            execution_identity: identity.to_owned(),
            upload_id: ticket.upload_id,
        };
        get(self.c, Req::post("/v1/device-runs/model").json(body(&req)?)).await
    }

    /// Append local progress. Replaying a batch returns the durable cursor.
    pub async fn report_device(&self, report: &DeviceRunReport) -> Result<DeviceRunAck> {
        get(self.c, Req::post("/v1/device-runs").json(json!(report))).await
    }

    /// Dry-run a recipe at zero cost.
    pub async fn plan(&self, req: &PlanRunRequest) -> Result<PlanRunResponse> {
        get(self.c, Req::post("/v1/runs/plan").json(body(req)?)).await
    }

    /// Plan without reserving the key. Use the same options and body as
    /// [`Self::create`] to check for a previously accepted run. Keep explicit
    /// zeroes distinct from omitted cost and split seed fields.
    pub async fn plan_with_raw_fields(
        &self,
        req: &PlanRunRequest,
        opts: &CreateOptions,
    ) -> Result<PlanWithRawFields> {
        get(
            self.c,
            Req::post("/v1/runs/plan")
                .key(opts.idempotency_key.as_deref())
                .json(body(req)?),
        )
        .await
    }

    /// Create and enqueue a run. Pass your own `idempotency_key` to retry the
    /// call (even from another process) without starting a second run. The
    /// returned run's `warnings` holds the plan's warnings, such as another
    /// queued or running run with the same name (names aren't unique).
    pub async fn create(&self, req: &PlanRunRequest, opts: &CreateOptions) -> Result<Run> {
        get(self.c, Self::create_request(req, opts)?).await
    }

    /// Create a run and retain the saved configuration exactly as returned.
    /// Use this when an omitted field must be distinguished from an explicit
    /// zero or another default supplied by the typed decoder.
    pub async fn create_with_raw_config(
        &self,
        req: &PlanRunRequest,
        opts: &CreateOptions,
    ) -> Result<RunWithRawConfig> {
        let (mut response, replayed): (RunWithRawConfig, _) = self
            .c
            .t()
            .json_with_metadata(Self::create_request(req, opts)?, |headers| {
                headers
                    .get("idempotent-replayed")
                    .is_some_and(|value| value.as_bytes().eq_ignore_ascii_case(b"true"))
            })
            .await?;
        response.replayed = replayed;
        Ok(response)
    }

    fn create_request(req: &PlanRunRequest, opts: &CreateOptions) -> Result<Req> {
        Ok(Req::post("/v1/runs")
            .key(opts.idempotency_key.as_deref())
            .json(body(req)?))
    }

    pub async fn create_on_worker(
        &self,
        worker: &str,
        req: &PlanRunRequest,
        opts: &CreateOptions,
    ) -> Result<Run> {
        check_path_param("worker id", worker)?;
        get(
            self.c,
            Req::post(format!("/v1/workers/{}/runs", seg(worker)))
                .key(opts.idempotency_key.as_deref())
                .json(body(req)?),
        )
        .await
    }

    pub async fn get(&self, id: &str) -> Result<Run> {
        self.get_as(id).await
    }

    /// Fetch a run and the saved fields returned by this response, using the
    /// same representation as [`Self::create_with_raw_config`].
    pub async fn get_with_raw_config(&self, id: &str) -> Result<RunWithRawConfig> {
        self.get_as(id).await
    }

    /// Poll an already accepted run by its exact ID. Missing, null or blank status fields
    /// preserve `previous` and set `status_reported` to false. Callers should
    /// bound consecutive incomplete polls just as they bound transient errors.
    pub async fn poll_with_raw_config(
        &self,
        id: &str,
        previous: &RunStatus,
    ) -> Result<RunWithRawConfig> {
        let RunPoll(mut response) = self.get_as(id).await?;
        if response.run.id != id {
            return Err(Error::RunMismatch {
                expected: id.to_owned(),
                actual: response.run.id,
            });
        }
        if !response.status_reported {
            response.run.status.clone_from(previous);
        }
        Ok(response)
    }

    async fn get_as<T: DeserializeOwned>(&self, id: &str) -> Result<T> {
        check_path_param("run id", id)?;
        get(self.c, Req::get(format!("/v1/runs/{}", seg(id)))).await
    }

    /// Runs matching `f`, newest first (one page).
    pub async fn list(&self, f: &RunFilter, p: &ListParams) -> Result<Page<Run>> {
        self.list_in_project(f, p, None).await
    }

    pub async fn list_in_project(
        &self,
        f: &RunFilter,
        p: &ListParams,
        project_id: Option<&str>,
    ) -> Result<Page<Run>> {
        get(
            self.c,
            Req::get("/v1/runs")
                .opt_param("project_id", project_id)
                .query(f.query())
                .query(p.query()),
        )
        .await
    }

    /// Every run matching `f`, newest first (all pages, bounded).
    pub async fn list_all(&self, f: &RunFilter) -> Result<Vec<Run>> {
        collect_all(self.c, "/v1/runs", LIST_RUNS_LIMIT_MAX, f.query()).await
    }

    /// Runs per status, optionally of the runs `search` matches (names
    /// containing it, any case, or the exact id).
    pub async fn counts(&self, search: Option<&str>) -> Result<RunCounts> {
        get(self.c, Req::get("/v1/runs/counts").opt_param("q", search)).await
    }

    /// Find the newest run with this `name` (runs are addressed by id on the wire).
    /// The server narrows the walk to names containing `name`.
    pub async fn find_by_name(&self, name: &str) -> Result<Option<Run>> {
        let by_name = RunFilter {
            search: Some(name.to_string()),
            ..RunFilter::default()
        };
        let mut cursor: Option<String> = None;
        let mut trail = CursorTrail::new("/v1/runs");
        loop {
            if trail.pages() >= MAX_COLLECT_PAGES {
                return Err(trail.limit_error());
            }
            let page = self
                .list(
                    &by_name,
                    &ListParams {
                        limit: Some(LIST_RUNS_LIMIT_MAX),
                        cursor: cursor.clone(),
                    },
                )
                .await?;
            let n = page.data.len();
            if let Some(r) = page.data.into_iter().find(|r| r.name == name) {
                return Ok(Some(r));
            }
            match trail.advance(cursor.as_deref(), n, page.next_cursor.as_deref())? {
                Some(next) => cursor = Some(next),
                None => return Ok(None),
            }
        }
    }

    pub async fn cancel(&self, id: &str) -> Result<Run> {
        check_path_param("run id", id)?;
        get(self.c, Req::post(format!("/v1/runs/{}/cancel", seg(id)))).await
    }

    /// Resume from the latest checkpoint, optionally with a raised cost cap.
    pub async fn resume(&self, id: &str, max_cost_usd: Option<f64>) -> Result<Run> {
        check_path_param("run id", id)?;
        let b = match max_cost_usd {
            Some(c) => json!({ "max_cost_usd": c }),
            None => json!({}),
        };
        get(
            self.c,
            Req::post(format!("/v1/runs/{}/resume", seg(id))).json(b),
        )
        .await
    }

    pub async fn metrics(&self, id: &str, q: &MetricsQuery) -> Result<MetricsPage> {
        check_path_param("run id", id)?;
        get(
            self.c,
            Req::get(format!("/v1/runs/{}/metrics", seg(id)))
                .opt_param("cursor", q.cursor.clone())
                .opt_param("after_step", q.after_step)
                .opt_param("limit", q.limit),
        )
        .await
    }

    pub async fn checkpoints(&self, id: &str, p: &ListParams) -> Result<Page<Checkpoint>> {
        check_path_param("run id", id)?;
        get(
            self.c,
            Req::get(format!("/v1/runs/{}/checkpoints", seg(id))).query(p.query()),
        )
        .await
    }

    /// Every unexpired checkpoint of a run (all pages, bounded).
    pub async fn checkpoints_all(&self, id: &str) -> Result<Vec<Checkpoint>> {
        check_path_param("run id", id)?;
        let path = format!("/v1/runs/{}/checkpoints", seg(id));
        collect_all(self.c, &path, LIST_RUN_CHECKPOINTS_LIMIT_MAX, vec![]).await
    }

    /// A finished router or decision run's held-out examples with predictions (at most 500;
    /// empty for runs that recorded none).
    pub async fn examples(&self, id: &str, filter: &ExamplesFilter) -> Result<Vec<RunExample>> {
        check_path_param("run id", id)?;
        let path = format!("/v1/runs/{}/examples", seg(id));
        collect_all(self.c, &path, LIST_RUN_EXAMPLES_LIMIT_MAX, filter.query()).await
    }

    /// One page of held-out examples, with availability and the total matching the filter.
    pub async fn examples_page(
        &self,
        id: &str,
        filter: &ExamplesFilter,
        page: &ListParams,
    ) -> Result<RunExamplesPage> {
        check_path_param("run id", id)?;
        get(
            self.c,
            Req::get(format!("/v1/runs/{}/examples", seg(id)))
                .query(filter.query())
                .query(page.query()),
        )
        .await
    }

    /// The run's lifecycle events (phase, metric, checkpoint, attempt, warning,
    /// log, completed). With `follow` they stream live over SSE, reconnecting
    /// with `Last-Event-ID` (never repeating an event) until `completed`;
    /// without, the stream pages the events recorded so far.
    ///
    /// ```no_run
    /// # async fn f(c: &grad::Client) -> grad::Result<()> {
    /// let mut events = c.runs().events("run_123", true);
    /// while let Some(ev) = events.next().await {
    ///     match ev? {
    ///         grad::RunEvent::Phase(p) => println!("{}", p.phase.as_str()),
    ///         grad::RunEvent::Attempt(a) => println!("{}", a.message),
    ///         _ => {}
    ///     }
    /// }
    /// # Ok(()) }
    /// ```
    pub fn events(&self, id: &str, follow: bool) -> RunEventStream {
        RunEventStream::new(self.c.t().clone(), id.to_string(), follow)
    }

    /// One JSON page of the run's events.
    pub async fn events_page(
        &self,
        id: &str,
        cursor: Option<String>,
        limit: Option<i64>,
    ) -> Result<RunEventsPage> {
        check_path_param("run id", id)?;
        get(
            self.c,
            Req::get(format!("/v1/runs/{}/events", seg(id)))
                .opt_param("cursor", cursor)
                .opt_param("limit", limit),
        )
        .await
    }

    /// Wait for a run while calling `on_event` with every lifecycle event
    /// (follows the event stream; the timeout in `opts` applies).
    /// `completed` returns the run; other terminal statuses return
    /// [`Error::RunFailed`].
    pub async fn wait_with_events(
        &self,
        id: &str,
        opts: &WaitOptions,
        mut on_event: impl FnMut(&RunEvent),
    ) -> Result<Run> {
        check_path_param("run id", id)?;
        let mut poll = Poller::new(opts);
        let mut stream = self.events(id, true);
        let mut snapshot = Run::default();
        let mut status = String::from("unknown");
        loop {
            let next = poll
                .read("run", id, &status, async { Ok(stream.next().await) })
                .await?;
            match next {
                Some(Ok(ev)) => {
                    on_event(&ev);
                    match ev {
                        RunEvent::Phase(_) => {
                            ev.apply(&mut snapshot);
                            status = snapshot.status.as_str().to_owned();
                        }
                        RunEvent::Completed(done) if done.run.status.is_terminal() => {
                            return finish_run(done.run)
                        }
                        RunEvent::Completed(done) => {
                            status = done.run.status.as_str().to_owned();
                            break;
                        }
                        _ => (),
                    }
                }
                Some(Err(e)) => return Err(e),
                None => break,
            }
        }
        drop(stream);
        self.poll_run(id, poll, status).await
    }

    /// Poll until terminal. `completed` returns the run; `failed`, `cancelled`
    /// `stopped_budget` and `stopped_balance` return [`Error::RunFailed`] carrying the run.
    pub async fn wait(&self, id: &str, opts: &WaitOptions) -> Result<Run> {
        self.poll_run(id, Poller::new(opts), String::from("unknown"))
            .await
    }

    async fn poll_run(&self, id: &str, mut poll: Poller, mut status: String) -> Result<Run> {
        loop {
            match poll
                .read("run", id, &status, poll.client(self.c).runs().get(id))
                .await
            {
                Ok(run) if run.status.is_terminal() => return finish_run(run),
                Ok(run) => {
                    status = run.status.as_str().to_owned();
                }
                Err(e) => poll.on_error(e)?,
            }
            poll.sleep().await;
        }
    }
}

/// Changes to an active checkpoint's TTL and/or user metadata (`PATCH /v1/checkpoints/{id}`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CheckpointUpdate {
    /// `Some(Some(secs))` sets a new TTL (300–7776000 s from now); `Some(None)` makes the
    /// checkpoint permanent (`ttl_s: null`); `None` leaves the current TTL unchanged.
    pub ttl_s: Option<Option<u32>>,
    /// Replacement user metadata JSON object when `Some`.
    pub metadata: Option<serde_json::Map<String, Value>>,
}

impl Checkpoints<'_> {
    /// Recover a local run into a new directory, verifying the archive before installation.
    pub async fn restore(&self, id: &str, dest: &Path) -> Result<DownloadedArtifact> {
        self.c
            .artifacts()
            .download_from("device-checkpoints", id, &DownloadOptions::extract(dest))
            .await
    }

    /// Get an active checkpoint by id.
    pub async fn get(&self, id: &str) -> Result<Checkpoint> {
        check_path_param("checkpoint id", id)?;
        get(self.c, Req::get(format!("/v1/checkpoints/{}", seg(id)))).await
    }

    /// Copy a checkpoint into a new immutable artifact.
    pub async fn promote(&self, id: &str, name: Option<&str>) -> Result<Artifact> {
        check_path_param("checkpoint id", id)?;
        let b = match name {
            Some(n) => json!({ "name": n }),
            None => json!({}),
        };
        get(
            self.c,
            Req::post(format!("/v1/checkpoints/{}/promote", seg(id))).json(b),
        )
        .await
    }

    /// Update an active checkpoint's TTL (or make it permanent) and/or user metadata.
    pub async fn update(&self, id: &str, update: &CheckpointUpdate) -> Result<Checkpoint> {
        check_path_param("checkpoint id", id)?;
        let mut m = serde_json::Map::new();
        if let Some(ttl) = update.ttl_s {
            m.insert(
                "ttl_s".into(),
                match ttl {
                    Some(secs) => json!(secs),
                    None => Value::Null,
                },
            );
        }
        if let Some(meta) = &update.metadata {
            m.insert("metadata".into(), Value::Object(meta.clone()));
        }
        if m.is_empty() {
            return Err(Error::InvalidInput(
                "CheckpointUpdate needs at least one of ttl_s or metadata".into(),
            ));
        }
        get(
            self.c,
            Req::new(
                reqwest::Method::PATCH,
                format!("/v1/checkpoints/{}", seg(id)),
            )
            .json(Value::Object(m)),
        )
        .await
    }
}

impl Artifacts<'_> {
    /// Artifacts matching `f`, newest first (one page).
    pub async fn list(&self, f: &ArtifactFilter, p: &ListParams) -> Result<Page<Artifact>> {
        get(
            self.c,
            Req::get("/v1/artifacts").query(f.query()).query(p.query()),
        )
        .await
    }

    /// Every artifact matching `f`, newest first (all pages, bounded).
    pub async fn list_all(&self, f: &ArtifactFilter) -> Result<Vec<Artifact>> {
        collect_all(self.c, "/v1/artifacts", LIST_ARTIFACTS_LIMIT_MAX, f.query()).await
    }

    /// Get by id, `name@version` or `name@latest`.
    pub async fn get(&self, reference: &str) -> Result<Artifact> {
        check_path_param("artifact reference", reference)?;
        get(
            self.c,
            Req::get(format!("/v1/artifacts/{}", seg(reference))),
        )
        .await
    }

    /// A presigned URL of the artifact's bundle (valid 15 minutes): download it
    /// straight from storage, without holding it in memory, and verify `sha256`.
    pub async fn download_url(&self, reference: &str) -> Result<ArtifactDownloadUrl> {
        check_path_param("artifact reference", reference)?;
        get(
            self.c,
            Req::get(format!("/v1/artifacts/{}/download-url", seg(reference))),
        )
        .await
    }

    /// Register local weights (a directory, a file or a `.tar.gz`) as an
    /// artifact: the files go up through a presigned PUT and an import worker
    /// checks them against the format spec and `opts.base` (for `peft_lora`:
    /// the adapter config, base model and revision, target modules and every
    /// tensor shape). [`Artifacts::wait_import`] returns the artifact.
    pub async fn upload(
        &self,
        path: &Path,
        opts: &ArtifactUploadOptions,
    ) -> Result<ArtifactImport> {
        let name = match &opts.name {
            Some(n) => n.clone(),
            None => artifact_name(path),
        };
        let (packed, _tmp) = pack_artifact(path)?;
        let ticket = self.c.upload_file_for(&packed, "artifact_import").await?;
        self.create_import(
            &CreateArtifactImportRequest {
                source: ArtifactImportSource {
                    kind: ArtifactImportSourceKind::Upload,
                    upload_id: Some(ticket.upload_id),
                    ..Default::default()
                },
                base_model: opts.base.clone(),
                format: Some(ImportableArtifactFormat::from(
                    opts.format.as_deref().unwrap_or("peft_lora"),
                )),
                name: Some(name),
            },
            &CreateOptions {
                idempotency_key: opts.idempotency_key.clone(),
            },
        )
        .await
    }

    /// Import weights from the Hugging Face Hub (`hf://owner/name[@revision]`),
    /// pinned to the commit the revision resolves to; the same checks as
    /// [`Artifacts::upload`].
    pub async fn from_hf(&self, uri: &str, opts: &ArtifactHfOptions) -> Result<ArtifactImport> {
        let (repo, revision) = parse_hf_uri(uri, opts.revision.as_deref())?;
        self.create_import(
            &CreateArtifactImportRequest {
                source: ArtifactImportSource {
                    kind: ArtifactImportSourceKind::Hf,
                    repo: Some(repo),
                    revision,
                    integration: opts.integration.clone(),
                    ..Default::default()
                },
                base_model: opts.base.clone(),
                format: Some(ImportableArtifactFormat::from(
                    opts.format.as_deref().unwrap_or("peft_lora"),
                )),
                name: opts.name.clone(),
            },
            &CreateOptions {
                idempotency_key: opts.idempotency_key.clone(),
            },
        )
        .await
    }

    /// `POST /v1/artifact-imports`.
    pub async fn create_import(
        &self,
        req: &CreateArtifactImportRequest,
        opts: &CreateOptions,
    ) -> Result<ArtifactImport> {
        get(
            self.c,
            Req::post("/v1/artifact-imports")
                .key(opts.idempotency_key.as_deref())
                .json(body(req)?),
        )
        .await
    }

    /// An upload or HF import.
    pub async fn get_import(&self, id: &str) -> Result<ArtifactImport> {
        check_path_param("artifact import id", id)?;
        get(
            self.c,
            Req::get(format!("/v1/artifact-imports/{}", seg(id))),
        )
        .await
    }

    /// Artifact import jobs, newest first (one page).
    pub async fn list_imports(
        &self,
        status: Option<&str>,
        p: &ListParams,
    ) -> Result<Page<ArtifactImport>> {
        let mut q = p.query();
        if let Some(s) = status {
            q.push(("status".into(), s.into()));
        }
        get(self.c, Req::get("/v1/artifact-imports").query(q)).await
    }

    /// Poll an upload or HF import until it finishes and return its artifact; a
    /// failure is [`Error::ArtifactImportFailed`].
    pub async fn wait_import(&self, id: &str, opts: &WaitOptions) -> Result<Artifact> {
        let mut poll = Poller::new(opts);
        let mut status = String::from("unknown");
        loop {
            match poll
                .read(
                    "artifact import",
                    id,
                    &status,
                    poll.client(self.c).artifacts().get_import(id),
                )
                .await
            {
                Ok(job) => match (&job.status, &job.artifact_id) {
                    (ArtifactImportStatus::Completed, Some(artifact)) => loop {
                        match poll
                            .read("artifact import", id, "completed", self.get(artifact))
                            .await
                        {
                            Ok(result) => return Ok(result),
                            Err(e) => poll.on_error(e)?,
                        }
                        poll.sleep().await;
                    },
                    (ArtifactImportStatus::Completed | ArtifactImportStatus::Failed, _) => {
                        return Err(Error::ArtifactImportFailed(Box::new(job)))
                    }
                    _ => {
                        status = job.status.as_str().to_owned();
                    }
                },
                Err(e) => poll.on_error(e)?,
            }
            poll.sleep().await;
        }
    }

    /// Download, verify and extract (or keep) an artifact bundle.
    pub async fn download(
        &self,
        reference: &str,
        opts: &DownloadOptions,
    ) -> Result<DownloadedArtifact> {
        self.download_from("artifacts", reference, opts).await
    }

    async fn download_from(
        &self,
        resource: &str,
        reference: &str,
        opts: &DownloadOptions,
    ) -> Result<DownloadedArtifact> {
        check_path_param("artifact reference", reference)?;
        if opts.extract_to.is_none() && opts.archive_to.is_none() {
            return Err(Error::InvalidInput(
                "choose an output directory or an archive path".into(),
            ));
        }
        if let Some(dir) = &opts.extract_to {
            if let Ok(cwd) = std::env::current_dir() {
                download::refuse_holding_cwd(dir, &cwd)?;
            }
            if dir.exists() && !opts.overwrite {
                let non_empty = !dir.is_dir()
                    || std::fs::read_dir(dir)
                        .map_err(|e| Error::io(dir, e))?
                        .next()
                        .is_some();
                if non_empty {
                    return Err(Error::InvalidInput(format!(
                        "{} already exists and is not an empty directory; choose a new --output directory or pass --force",
                        dir.display()
                    )));
                }
            }
        }
        if let Some(a) = &opts.archive_to {
            if a.exists() && !opts.overwrite {
                return Err(Error::InvalidInput(format!(
                    "{} already exists; pass --force to replace it",
                    a.display()
                )));
            }
        }
        let tmp_parent: PathBuf = opts
            .archive_to
            .as_deref()
            .or(opts.extract_to.as_deref())
            .map(download::parent_dir)
            .unwrap_or_else(|| PathBuf::from("."));
        let mut attempt = 0;
        let (tmp, sha, size) = loop {
            match self.fetch_bundle(resource, reference, &tmp_parent).await {
                Ok(x) => break x,
                Err(e) if e.is_transient() && attempt < self.c.t().max_retries => {
                    tokio::time::sleep(util::backoff(
                        attempt,
                        self.c.t().retry_base,
                        Duration::from_secs(8),
                    ))
                    .await;
                    attempt += 1;
                }
                Err(e) => return Err(e),
            }
        };
        let mut out = DownloadedArtifact {
            reference: reference.to_string(),
            sha256: sha,
            size_bytes: size,
            directory: None,
            archive: None,
            files: Default::default(),
            manifest: Map::new(),
        };
        if let Some(dest) = &opts.extract_to {
            let dest = dest.clone();
            let archive = tmp.path.clone();
            let limits = opts.limits;
            let overwrite = opts.overwrite;
            let (manifest, files) = tokio::task::spawn_blocking(move || -> Result<_> {
                let mut staging = TempDir::new_in(&download::parent_dir(&dest), "grad-extract")?;
                let res = download::extract_bundle(&archive, &staging.path, limits)?;
                download::install_dir(&staging.path, &dest, overwrite)?;
                staging.disarm();
                Ok(res)
            })
            .await
            .map_err(|e| Error::InvalidInput(format!("extraction failed: {}", e)))??;
            out.manifest = manifest;
            out.files = files;
            out.directory = Some(opts.extract_to.clone().unwrap());
        }
        if let Some(a) = &opts.archive_to {
            tmp.persist(a, opts.overwrite)?;
            out.archive = Some(a.clone());
        }
        Ok(out)
    }

    async fn fetch_bundle(
        &self,
        resource: &str,
        reference: &str,
        dir: &Path,
    ) -> Result<(TempFile, String, u64)> {
        use sha2::{Digest, Sha256};
        use std::io::Write;
        let mut req = Req::get(format!("/v1/{resource}/{}/download", seg(reference)));
        req.accept = Some("application/octet-stream");
        req.deadline = Deadline::Streaming;
        let mut resp = self.c.t().send(&req).await?;
        let url = resp.url().to_string();
        let expected = resp
            .headers()
            .get("x-artifact-sha256")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| util::is_sha256_hex(s))
            .ok_or_else(|| Error::Decode {
                method: "GET".into(),
                url: url.clone(),
                message: "the response has no valid X-Artifact-Sha256 header; refusing an unverifiable download".into(),
            })?;
        let expected_len = resp.content_length();
        let mut tmp = TempFile::new_in(dir, "grad-download")?;
        let mut hasher = Sha256::new();
        let mut size: u64 = 0;
        loop {
            let chunk = resp.chunk().await.map_err(|e| {
                if e.is_timeout() {
                    Error::Timeout {
                        method: "GET".into(),
                        url: url.clone(),
                        after: None,
                    }
                } else {
                    Error::Connection {
                        method: "GET".into(),
                        url: url.clone(),
                        cause: format!("download interrupted after {} bytes: {}", size, e),
                    }
                }
            })?;
            let Some(chunk) = chunk else { break };
            hasher.update(&chunk);
            size += chunk.len() as u64;
            tmp.file
                .as_mut()
                .expect("open")
                .write_all(&chunk)
                .map_err(|e| Error::io(&tmp.path, e))?;
        }
        if let Some(n) = expected_len {
            if n != size {
                return Err(Error::Checksum {
                    what: format!("artifact {} size", reference),
                    expected: format!("{} bytes", n),
                    actual: format!("{} bytes", size),
                });
            }
        }
        let actual = hex::encode(hasher.finalize());
        if actual != expected {
            return Err(Error::Checksum {
                what: format!("artifact {}", reference),
                expected,
                actual,
            });
        }
        if let Some(f) = tmp.file.as_mut() {
            f.sync_all().map_err(|e| Error::io(&tmp.path, e))?;
        }
        Ok((tmp, actual, size))
    }
}

impl Evals<'_> {
    /// Estimate tasks, model and judge calls and cost at zero cost.
    pub async fn plan(&self, req: &PlanEvalRequest) -> Result<PlanEvalResponse> {
        get(self.c, Req::post("/v1/evals/plan").json(body(req)?)).await
    }

    /// Queue an eval (billed; `total_cost_usd` on the result).
    pub async fn create(&self, req: &PlanEvalRequest, opts: &CreateOptions) -> Result<EvalRun> {
        get(
            self.c,
            Req::post("/v1/evals")
                .key(opts.idempotency_key.as_deref())
                .json(body(req)?),
        )
        .await
    }

    pub async fn get(&self, id: &str) -> Result<EvalRun> {
        check_path_param("eval id", id)?;
        get(self.c, Req::get(format!("/v1/evals/{}", seg(id)))).await
    }

    /// Evals matching `f`, newest first (one page).
    pub async fn list(&self, f: &EvalFilter, p: &ListParams) -> Result<Page<EvalRun>> {
        get(
            self.c,
            Req::get("/v1/evals").query(f.query()).query(p.query()),
        )
        .await
    }

    /// Every eval matching `f`, newest first (all pages, bounded).
    pub async fn list_all(&self, f: &EvalFilter) -> Result<Vec<EvalRun>> {
        collect_all(self.c, "/v1/evals", LIST_EVALS_LIMIT_MAX, f.query()).await
    }

    pub async fn cancel(&self, id: &str) -> Result<EvalRun> {
        check_path_param("eval id", id)?;
        get(self.c, Req::post(format!("/v1/evals/{}/cancel", seg(id)))).await
    }

    pub async fn results(
        &self,
        id: &str,
        model: Option<&str>,
        p: &ListParams,
    ) -> Result<Page<EvalTaskOutcome>> {
        check_path_param("eval id", id)?;
        get(
            self.c,
            Req::get(format!("/v1/evals/{}/results", seg(id)))
                .query(p.query())
                .opt_param("model", model.map(str::to_string)),
        )
        .await
    }

    pub async fn failures(
        &self,
        id: &str,
        model: Option<&str>,
        threshold: Option<f64>,
        p: &ListParams,
    ) -> Result<Page<EvalTaskOutcome>> {
        check_path_param("eval id", id)?;
        get(
            self.c,
            Req::get(format!("/v1/evals/{}/failures", seg(id)))
                .query(p.query())
                .opt_param("model", model.map(str::to_string))
                .opt_param("threshold", threshold),
        )
        .await
    }

    pub async fn outputs(
        &self,
        id: &str,
        model: Option<&str>,
        missing_scorer: Option<&str>,
        p: &ListParams,
    ) -> Result<Page<EvalOutput>> {
        check_path_param("eval id", id)?;
        get(
            self.c,
            Req::get(format!("/v1/evals/{}/outputs", seg(id)))
                .query(p.query())
                .opt_param("model", model.map(str::to_string))
                .opt_param("missing_scorer", missing_scorer.map(str::to_string)),
        )
        .await
    }

    /// Lightweight output keys (`fields=key`) for resuming an `env`-mode eval.
    pub async fn output_keys(
        &self,
        id: &str,
        model: Option<&str>,
        p: &ListParams,
    ) -> Result<Page<EvalOutput>> {
        check_path_param("eval id", id)?;
        get(
            self.c,
            Req::get(format!("/v1/evals/{}/outputs", seg(id)))
                .query(p.query())
                .param("fields", "key")
                .opt_param("model", model.map(str::to_string)),
        )
        .await
    }

    /// Post client-side rollout outputs for an `env`-mode eval, 256 per request.
    /// Returns the last response with `accepted` summed over every request.
    pub async fn post_outputs(
        &self,
        id: &str,
        outputs: &[ClientEvalOutputInput],
    ) -> Result<PostEvalOutputsResponse> {
        check_path_param("eval id", id)?;
        let mut last: Option<PostEvalOutputsResponse> = None;
        let mut accepted = 0;
        for chunk in outputs.chunks(256) {
            let res: PostEvalOutputsResponse = get(
                self.c,
                Req::post(format!("/v1/evals/{}/outputs", seg(id)))
                    .json(json!({ "outputs": chunk })),
            )
            .await?;
            accepted += res.accepted;
            last = Some(res);
        }
        let mut last = last
            .ok_or_else(|| Error::InvalidInput("post_outputs needs at least one output".into()))?;
        last.accepted = accepted;
        Ok(last)
    }

    /// Finalize an `env`-mode eval once all expected outputs are posted (or queue it for judging).
    pub async fn complete(&self, id: &str) -> Result<EvalRun> {
        check_path_param("eval id", id)?;
        get(
            self.c,
            Req::post(format!("/v1/evals/{}/complete", seg(id))).json(json!({})),
        )
        .await
    }

    /// Every task outcome of an eval, optionally one model's (all pages, bounded).
    pub async fn results_all(&self, id: &str, model: Option<&str>) -> Result<Vec<EvalTaskOutcome>> {
        check_path_param("eval id", id)?;
        let extra = model
            .map(|m| vec![("model".to_string(), m.to_string())])
            .unwrap_or_default();
        let path = format!("/v1/evals/{}/results", seg(id));
        collect_all(self.c, &path, LIST_EVAL_RESULTS_LIMIT_MAX, extra).await
    }

    /// Every failing task of an eval, below `threshold` (all pages, bounded).
    pub async fn failures_all(
        &self,
        id: &str,
        model: Option<&str>,
        threshold: Option<f64>,
    ) -> Result<Vec<EvalTaskOutcome>> {
        check_path_param("eval id", id)?;
        let mut extra = model
            .map(|m| vec![("model".to_string(), m.to_string())])
            .unwrap_or_default();
        if let Some(t) = threshold {
            extra.push(("threshold".to_string(), t.to_string()));
        }
        let path = format!("/v1/evals/{}/failures", seg(id));
        collect_all(self.c, &path, LIST_EVAL_FAILURES_LIMIT_MAX, extra).await
    }

    /// Every generated output of an eval, optionally one model's (all pages, bounded).
    pub async fn outputs_all(&self, id: &str, model: Option<&str>) -> Result<Vec<EvalOutput>> {
        check_path_param("eval id", id)?;
        let extra = model
            .map(|m| vec![("model".to_string(), m.to_string())])
            .unwrap_or_default();
        let path = format!("/v1/evals/{}/outputs", seg(id));
        collect_all(self.c, &path, LIST_EVAL_OUTPUTS_LIMIT_MAX, extra).await
    }

    /// Post scores 1,000 per request; the last response, with `accepted`
    /// summed over every request. An empty `scores` is [`Error::InvalidInput`].
    pub async fn post_scores(
        &self,
        id: &str,
        scores: &[LocalScore],
    ) -> Result<PostEvalScoresResponse> {
        check_path_param("eval id", id)?;
        let mut last: Option<PostEvalScoresResponse> = None;
        let mut accepted = 0;
        for chunk in scores.chunks(SCORES_PER_REQUEST) {
            let res: PostEvalScoresResponse = get(
                self.c,
                Req::post(format!("/v1/evals/{}/scores", seg(id))).json(json!({ "scores": chunk })),
            )
            .await?;
            accepted += res.accepted;
            last = Some(res);
        }
        let mut last =
            last.ok_or_else(|| Error::InvalidInput("post_scores needs at least one score".into()))?;
        last.accepted = accepted;
        Ok(last)
    }

    /// Poll until terminal, calling `on_progress` on every poll.
    /// `failed`/`cancelled` return [`Error::EvalFailed`].
    pub async fn wait(
        &self,
        id: &str,
        opts: &WaitOptions,
        mut on_progress: impl FnMut(&EvalRun),
    ) -> Result<EvalRun> {
        let mut poll = Poller::new(opts);
        let mut status = String::from("unknown");
        loop {
            match poll
                .read("eval", id, &status, poll.client(self.c).evals().get(id))
                .await
            {
                Ok(ev) => {
                    on_progress(&ev);
                    match ev.status {
                        EvalStatus::Completed => return Ok(ev),
                        EvalStatus::Failed | EvalStatus::Cancelled => {
                            return Err(Error::EvalFailed(Box::new(ev)))
                        }
                        _ => {
                            status = ev.status.as_str().to_owned();
                        }
                    }
                }
                Err(e) => poll.on_error(e)?,
            }
            poll.sleep().await;
        }
    }
}

/// Trainers: LoRAs a client drives op by op (docs/TRAINER_API.md). These are the read
/// and close calls; `create`, `resume` and `session` (crate::trainer) drive one.
impl Trainers<'_> {
    pub async fn get(&self, id: &str) -> Result<Trainer> {
        check_path_param("trainer id", id)?;
        get(self.c, Req::get(format!("/v1/trainers/{}", seg(id)))).await
    }

    /// Trainers whose name contains `search` (any case) or whose id is exactly it,
    /// newest first (one page).
    pub async fn list(&self, search: Option<&str>, p: &ListParams) -> Result<Page<Trainer>> {
        self.list_in_project(search, p, None).await
    }

    pub async fn list_in_project(
        &self,
        search: Option<&str>,
        p: &ListParams,
        project_id: Option<&str>,
    ) -> Result<Page<Trainer>> {
        get(
            self.c,
            Req::get("/v1/trainers")
                .opt_param("project_id", project_id)
                .opt_param("q", search)
                .query(p.query()),
        )
        .await
    }

    /// Every trainer `search` matches, newest first (all pages, bounded).
    pub async fn list_all(&self, search: Option<&str>) -> Result<Vec<Trainer>> {
        let q = search
            .map(|s| vec![("q".to_string(), s.to_string())])
            .unwrap_or_default();
        collect_all(self.c, "/v1/trainers", LIST_TRAINERS_LIMIT_MAX, q).await
    }

    /// A trainer's ops, newest first (one page).
    pub async fn ops(&self, id: &str, p: &ListParams) -> Result<Page<TrainerOp>> {
        check_path_param("trainer id", id)?;
        get(
            self.c,
            Req::get(format!("/v1/trainers/{}/ops", seg(id))).query(p.query()),
        )
        .await
    }

    /// Close (idempotent): run the ops already submitted, or fail them with
    /// `abort`, save the final state as a checkpoint and release the GPU.
    pub async fn close(&self, id: &str, abort: bool) -> Result<Trainer> {
        check_path_param("trainer id", id)?;
        get(
            self.c,
            Req::post(format!("/v1/trainers/{}/close", seg(id))).json(json!({ "abort": abort })),
        )
        .await
    }

    /// Pending and live snapshots of a trainer, oldest first.
    pub async fn snapshots(&self, id: &str) -> Result<Vec<Snapshot>> {
        check_path_param("trainer id", id)?;
        #[derive(serde::Deserialize)]
        struct Wrap {
            data: Vec<Snapshot>,
        }
        let w: Wrap = get(
            self.c,
            Req::get(format!("/v1/trainers/{}/snapshots", seg(id))),
        )
        .await?;
        Ok(w.data)
    }

    /// Release one snapshot by sequence number (idempotent).
    pub async fn release_snapshot(&self, id: &str, seq: i64) -> Result<Snapshot> {
        check_path_param("trainer id", id)?;
        get(
            self.c,
            Req::new(
                reqwest::Method::DELETE,
                format!("/v1/trainers/{}/snapshots/{}", seg(id), seq),
            ),
        )
        .await
    }

    /// Log client-side scalar metrics (e.g. `mean_reward`, `mean_turns`) for `step`.
    pub async fn log_metrics(
        &self,
        id: &str,
        step: i64,
        metrics: &BTreeMap<String, f64>,
        timestamp: Option<&str>,
    ) -> Result<TrainerMetricPoint> {
        check_path_param("trainer id", id)?;
        let mut body = json!({ "step": step, "metrics": metrics });
        if let Some(ts) = timestamp {
            body["timestamp"] = json!(ts);
        }
        get(
            self.c,
            Req::post(format!("/v1/trainers/{}/metrics", seg(id))).json(body),
        )
        .await
    }
}

/// Content-addressed multimodal media (`POST /v1/media`, `GET /v1/media/{id}`).
#[derive(Clone, Copy)]
pub struct Media<'c> {
    pub(crate) c: &'c Client,
}

impl Media<'_> {
    /// Uploads an inline base64-encoded image or WAV audio payload and returns its deduplicated [`MediaObject`].
    pub async fn upload(&self, req: &UploadMediaRequest) -> Result<MediaObject> {
        let body = serde_json::to_value(req).map_err(crate::enc)?;
        get(self.c, Req::post("/v1/media").json(body)).await
    }

    /// Sniffs (or validates) raw PNG/JPEG/WebP/WAV bytes and uploads them to `POST /v1/media`.
    pub async fn upload_bytes(&self, bytes: &[u8], mime: Option<&str>) -> Result<MediaObject> {
        let (kind, resolved, b64) = crate::trainer::prepare_media_upload(bytes, mime)?;
        self.upload(&UploadMediaRequest {
            kind,
            mime: resolved,
            data: b64,
        })
        .await
    }

    /// Fetches metadata for an uploaded media object (`med_...`).
    pub async fn get(&self, id: &str) -> Result<MediaObject> {
        check_path_param("media id", id)?;
        get(self.c, Req::get(format!("/v1/media/{}", seg(id)))).await
    }
}

/// Filters for [`Environments::list`].
#[derive(Debug, Clone, Default)]
pub struct EnvironmentFilter {
    pub name: Option<String>,
    pub q: Option<String>,
}

impl EnvironmentFilter {
    fn query(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        if let Some(n) = &self.name {
            out.push(("name".into(), n.clone()));
        }
        if let Some(q) = &self.q {
            out.push(("q".into(), q.clone()));
        }
        out
    }
}

/// Versioned Harbor and sandbox environments (`POST/GET/DELETE /v1/environments`).
#[derive(Clone, Copy)]
pub struct Environments<'c> {
    pub(crate) c: &'c Client,
}

impl Environments<'_> {
    /// Register a new environment bundle (`POST /v1/environments`).
    pub async fn create(&self, req: &CreateEnvironmentRequest) -> Result<Environment> {
        let body = serde_json::to_value(req).map_err(crate::enc)?;
        get(self.c, Req::post("/v1/environments").json(body)).await
    }

    /// Pack a local environment directory (or `.tar.gz`), upload it via a presigned
    /// `environment_bundle` upload ticket, and register it (`POST /v1/environments`).
    pub async fn push(
        &self,
        path: &Path,
        name: &str,
        version: Option<String>,
        format: Option<EnvironmentFormat>,
        default_spec: Option<std::collections::BTreeMap<String, Value>>,
    ) -> Result<Environment> {
        let raw = pack_environment_dir(path)?;
        let tmp = TempDir::new_in(&std::env::temp_dir(), "grad-env-upload")?;
        let bundle_path = tmp.path.join(format!("{name}.tar.gz"));
        std::fs::write(&bundle_path, &raw).map_err(|e| Error::io(&bundle_path, e))?;
        let ticket = self
            .c
            .upload_file_for(&bundle_path, "environment_bundle")
            .await?;
        self.create(&CreateEnvironmentRequest {
            name: name.to_string(),
            version,
            format,
            upload_id: Some(ticket.upload_id),
            bundle_tar_gz_b64: None,
            default_spec,
        })
        .await
    }

    /// List registered environments, newest first (one page).
    pub async fn list(&self, f: &EnvironmentFilter, p: &ListParams) -> Result<Page<Environment>> {
        get(
            self.c,
            Req::get("/v1/environments")
                .query(f.query())
                .query(p.query()),
        )
        .await
    }

    /// Every registered environment matching `f`, newest first (all pages, bounded).
    pub async fn list_all(&self, f: &EnvironmentFilter) -> Result<Vec<Environment>> {
        collect_all(
            self.c,
            "/v1/environments",
            LIST_ENVIRONMENTS_LIMIT_MAX,
            f.query(),
        )
        .await
    }

    /// Fetch an environment by `env_...` id, `name@version`, or `name@latest`.
    pub async fn get(&self, reference: &str, include_bundle_url: bool) -> Result<Environment> {
        check_path_param("environment reference", reference)?;
        let mut req = Req::get(format!("/v1/environments/{}", seg(reference)));
        if include_bundle_url {
            req = req.param("include_bundle_url", "true");
        }
        get(self.c, req).await
    }

    /// Soft-delete an environment by id or `name@version`.
    pub async fn delete(&self, reference: &str) -> Result<DeleteEnvironmentResponse> {
        check_path_param("environment reference", reference)?;
        get(
            self.c,
            Req::new(
                Method::DELETE,
                format!("/v1/environments/{}", seg(reference)),
            ),
        )
        .await
    }
}

const ENV_SKIP_DIRS: &[&str] = &[
    ".git",
    "__pycache__",
    ".venv",
    ".pytest_cache",
    "node_modules",
    ".mypy_cache",
    ".aws",
    ".ssh",
];

fn is_sensitive_env_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower == ".env" || (lower.starts_with(".env.") && lower != ".env.example") {
        return true;
    }
    if lower.ends_with(".pem") || lower.ends_with(".key") {
        return true;
    }
    if lower.starts_with("id_rsa") || lower.starts_with("id_ed25519") {
        return true;
    }
    false
}

const MAX_ENV_BUNDLE_BYTES: usize = 64 * 1024 * 1024;
const MAX_ENV_UNPACK_BYTES: u64 = 256 * 1024 * 1024;

/// Parsed `.dockerignore` rule set supporting comments, `!` negation, `*`, `?`, `**` and bracket classes.
#[derive(Debug, Clone, Default)]
struct DockerIgnore {
    rules: Vec<DockerIgnoreRule>,
}

#[derive(Debug, Clone)]
struct DockerIgnoreRule {
    negated: bool,
    pattern: regex_lite::Regex,
    dir_only: bool,
}

impl DockerIgnore {
    fn from_file(path: &Path) -> Result<Self> {
        match std::fs::metadata(path) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => {
                return Err(Error::InvalidInput(
                    "Expected a regular .dockerignore file".into(),
                ))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            // A plain file named "environment" has no nested ignore file.
            Err(_) if path.ancestors().skip(1).any(Path::is_file) => return Ok(Self::default()),
            Err(e) => return Err(Error::io(path, e)),
        }
        let bytes = std::fs::read(path).map_err(|e| Error::io(path, e))?;
        Self::from_text(&String::from_utf8_lossy(&bytes))
    }

    fn from_text(text: &str) -> Result<Self> {
        let mut rules = Vec::new();
        for (index, raw_line) in text.lines().enumerate() {
            let mut line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let negated = if let Some(rest) = line.strip_prefix('!') {
                line = rest.trim();
                true
            } else {
                false
            };
            if line.is_empty() {
                continue;
            }
            let dir_only = line.ends_with('/');
            let cleaned = normalize_ignore_pattern(line);
            if cleaned.is_empty() || cleaned == "." {
                continue;
            }
            let pattern = compile_ignore_pattern(&cleaned).map_err(|_| {
                Error::InvalidInput(format!(
                    "Invalid .dockerignore pattern on line {}",
                    index + 1
                ))
            })?;
            rules.push(DockerIgnoreRule {
                negated,
                pattern,
                dir_only,
            });
        }
        Ok(Self { rules })
    }

    fn has_negations(&self) -> bool {
        self.rules.iter().any(|r| r.negated)
    }

    fn is_ignored(&self, rel_posix: &str, is_dir: bool) -> bool {
        let norm = rel_posix.trim_matches('/');
        if norm.is_empty() || norm == "." {
            return false;
        }
        let mut ignored = false;
        for rule in &self.rules {
            if rule.dir_only && !is_dir && !norm.contains('/') {
                continue;
            }
            if rule.pattern.is_match(norm) {
                ignored = !rule.negated;
            }
        }
        ignored
    }
}

fn normalize_ignore_pattern(raw: &str) -> String {
    let mut parts = Vec::new();
    for seg in raw.trim_matches('/').split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." && parts.last().is_some_and(|p| *p != "..") {
            parts.pop();
        } else {
            parts.push(seg);
        }
    }
    parts.join("/")
}

// Match grad.sandboxes.base._compile_dockerignore_pattern, including
// directory prefixes, ** across path separators and negated character classes.
fn compile_ignore_pattern(pattern: &str) -> Result<regex_lite::Regex, regex_lite::Error> {
    let mut expr = String::from("^");
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '*' if chars.next_if_eq(&'*').is_some() => {
                if chars.next_if_eq(&'/').is_some() {
                    expr.push_str("(?:.+/)?");
                } else {
                    expr.push_str(".*");
                }
            }
            '*' => expr.push_str("[^/]*"),
            '?' => expr.push_str("[^/]"),
            '[' if chars.clone().any(|c| c == ']') => {
                expr.push('[');
                if chars.next_if_eq(&'!').is_some() {
                    expr.push('^');
                }
                while let Some(c) = chars.next() {
                    // In a Unix glob, an escaped ']' is a class member.
                    if c == '\\' && cfg!(unix) {
                        if let Some(escaped) = chars.next() {
                            expr.push_str(&regex_lite::escape(&escaped.to_string()));
                            continue;
                        }
                    }
                    if c == '[' || c == '\\' {
                        expr.push('\\');
                    }
                    expr.push(c);
                    if c == ']' {
                        break;
                    }
                }
            }
            literal => expr.push_str(&regex_lite::escape(&literal.to_string())),
        }
    }
    expr.push_str("(?:/.*)?$");
    regex_lite::Regex::new(&expr)
}

/// Safely pack a local environment directory (or read an existing `.tar.gz`) into a deterministic
/// `.tar.gz` byte buffer, honoring `.dockerignore` and default exclusions, preserving executable
/// file permissions, rejecting escaping symlinks, and capping compressed size at 64 MiB.
pub fn pack_environment_dir(path: &Path) -> Result<Vec<u8>> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| Error::io(path, e))?;
    if meta.is_file() {
        let name = path.to_string_lossy();
        if !name.ends_with(".tar.gz") && !name.ends_with(".tgz") {
            return Err(Error::InvalidInput(format!(
                "{} is a file but not a .tar.gz archive",
                path.display()
            )));
        }
        let raw = std::fs::read(path).map_err(|e| Error::io(path, e))?;
        if raw.len() > MAX_ENV_BUNDLE_BYTES {
            return Err(Error::InvalidInput(format!(
                "environment bundle {} exceeds {} bytes",
                path.display(),
                MAX_ENV_BUNDLE_BYTES
            )));
        }
        return Ok(raw);
    }
    if !meta.is_dir() {
        return Err(Error::InvalidInput(format!(
            "{} is not a file or directory",
            path.display()
        )));
    }

    let root = std::fs::canonicalize(path).map_err(|e| Error::io(path, e))?;
    let root_ignore = DockerIgnore::from_file(&root.join(".dockerignore"))?;
    let env_ignore = DockerIgnore::from_file(&root.join("environment/.dockerignore"))?;
    let mut files = Vec::new();
    collect_env_files(&root, &root, &root_ignore, &env_ignore, &mut files)?;
    if files.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{} contains no files to pack",
            path.display()
        )));
    }
    files.sort();

    let mut buf = Vec::new();
    {
        let gz = flate2::write::GzEncoder::new(&mut buf, flate2::Compression::default());
        let mut tar = tar::Builder::new(gz);
        for rel in &files {
            let src = root.join(rel);
            let mut f = std::fs::File::open(&src).map_err(|e| Error::io(&src, e))?;
            let meta = f.metadata().map_err(|e| Error::io(&src, e))?;
            let len = meta.len();
            let mut header = tar::Header::new_gnu();
            header.set_size(len);
            #[cfg(unix)]
            let is_exec = {
                use std::os::unix::fs::PermissionsExt;
                (meta.permissions().mode() & 0o111) != 0
            };
            #[cfg(not(unix))]
            let is_exec = false;
            let mode = if is_exec || rel.ends_with(".sh") {
                0o755
            } else {
                0o644
            };
            header.set_mode(mode);
            header.set_mtime(0);
            header.set_entry_type(tar::EntryType::Regular);
            tar.append_data(&mut header, rel, &mut f)
                .map_err(|e| Error::io(&src, e))?;
        }
        tar.into_inner()
            .and_then(|gz| gz.finish())
            .map_err(|e| Error::io(path, e))?;
    }
    if buf.len() > MAX_ENV_BUNDLE_BYTES {
        return Err(Error::InvalidInput(format!(
            "packed environment bundle ({} bytes) exceeds {} byte limit",
            buf.len(),
            MAX_ENV_BUNDLE_BYTES
        )));
    }
    Ok(buf)
}

/// Safely unpack a gzipped environment bundle `.tar.gz` into `dest`, rejecting path traversal,
/// absolute paths, unsafe links, and archives exceeding safety limits.
pub fn unpack_environment_bundle(raw: &[u8], dest: &Path) -> Result<()> {
    use std::io::Read;

    if raw.len() > MAX_ENV_BUNDLE_BYTES {
        return Err(Error::InvalidInput(format!(
            "environment bundle ({} bytes) exceeds {} byte limit",
            raw.len(),
            MAX_ENV_BUNDLE_BYTES
        )));
    }
    std::fs::create_dir_all(dest).map_err(|e| Error::io(dest, e))?;
    let dest_root = std::fs::canonicalize(dest).map_err(|e| Error::io(dest, e))?;

    let gz = flate2::read::GzDecoder::new(raw);
    let mut archive = tar::Archive::new(gz);
    let entries = archive.entries().map_err(|e| Error::io(dest, e))?;
    let mut total_bytes: u64 = 0;

    for entry_res in entries {
        let mut entry = entry_res.map_err(|e| Error::io(dest, e))?;
        let entry_path = entry.path().map_err(|e| Error::io(dest, e))?.into_owned();
        if entry_path.is_absolute() {
            return Err(Error::InvalidInput(format!(
                "archive entry '{}' uses an absolute path",
                entry_path.display()
            )));
        }
        let mut clean = std::path::PathBuf::new();
        for comp in entry_path.components() {
            match comp {
                std::path::Component::Normal(p) => clean.push(p),
                std::path::Component::CurDir => {}
                _ => {
                    return Err(Error::InvalidInput(format!(
                        "archive entry '{}' escapes destination",
                        entry_path.display()
                    )));
                }
            }
        }
        if clean.as_os_str().is_empty() {
            continue;
        }
        let out_path = dest_root.join(&clean);
        let entry_type = entry.header().entry_type();
        if entry_type.is_dir() {
            std::fs::create_dir_all(&out_path).map_err(|e| Error::io(&out_path, e))?;
            continue;
        }
        if !entry_type.is_file() {
            continue;
        }

        let size = entry.header().size().map_err(|e| Error::io(dest, e))?;
        total_bytes = total_bytes.saturating_add(size);
        if total_bytes > MAX_ENV_UNPACK_BYTES {
            return Err(Error::InvalidInput(format!(
                "decompressed environment bundle exceeds {} bytes",
                MAX_ENV_UNPACK_BYTES
            )));
        }
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| Error::io(parent, e))?;
        }
        let mut content = Vec::with_capacity(size.min(1024 * 1024) as usize);
        entry
            .read_to_end(&mut content)
            .map_err(|e| Error::io(&out_path, e))?;
        std::fs::write(&out_path, &content).map_err(|e| Error::io(&out_path, e))?;
        #[cfg(unix)]
        if let Ok(mode) = entry.header().mode() {
            use std::os::unix::fs::PermissionsExt;
            let _ =
                std::fs::set_permissions(&out_path, std::fs::Permissions::from_mode(mode & 0o777));
        }
    }
    Ok(())
}

fn is_dockerignored(
    rel_posix: &str,
    is_dir: bool,
    root_ignore: &DockerIgnore,
    env_ignore: &DockerIgnore,
) -> bool {
    if root_ignore.is_ignored(rel_posix, is_dir) {
        return true;
    }
    if let Some(sub) = rel_posix.strip_prefix("environment/") {
        if env_ignore.is_ignored(sub, is_dir) {
            return true;
        }
    }
    false
}

fn collect_env_files(
    root: &Path,
    dir: &Path,
    root_ignore: &DockerIgnore,
    env_ignore: &DockerIgnore,
    out: &mut Vec<String>,
) -> Result<()> {
    let has_negations = root_ignore.has_negations() || env_ignore.has_negations();
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| Error::io(dir, e))?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| Error::io(dir, e))?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let path = entry.path();
        let kind = entry.file_type().map_err(|e| Error::io(&path, e))?;
        if kind.is_dir() && ENV_SKIP_DIRS.contains(&name_str.as_ref()) {
            continue;
        }
        if !kind.is_dir() && is_sensitive_env_file(&name_str) {
            continue;
        }
        let rel = path.strip_prefix(root).unwrap_or(&path);
        let rel_posix = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        if kind.is_symlink() {
            let resolved = std::fs::canonicalize(&path).map_err(|_| {
                Error::InvalidInput(format!(
                    "symlink {} cannot be resolved safely inside {}",
                    path.display(),
                    root.display()
                ))
            })?;
            if !resolved.starts_with(root) {
                return Err(Error::InvalidInput(format!(
                    "symlink {} escapes environment root {}",
                    path.display(),
                    root.display()
                )));
            }
            if resolved.is_file() && !is_dockerignored(&rel_posix, false, root_ignore, env_ignore) {
                out.push(rel_posix);
            }
            continue;
        }
        if kind.is_dir() {
            if !has_negations && is_dockerignored(&rel_posix, true, root_ignore, env_ignore) {
                continue;
            }
            collect_env_files(root, &path, root_ignore, env_ignore, out)?;
        } else if kind.is_file() {
            if is_dockerignored(&rel_posix, false, root_ignore, env_ignore) {
                continue;
            }
            out.push(rel_posix);
        }
    }
    Ok(())
}

#[cfg(test)]
mod env_bundle_tests {
    use super::*;

    #[test]
    fn ignore_classes_and_recursive_globs_match_python_archives() {
        let rules =
            DockerIgnore::from_text("*.txt\n!keep[12].txt\n**/run[!0-3].log\nout**.tmp\n").unwrap();
        for (path, ignored) in [
            ("keep1.txt", false),
            ("keep2.txt", false),
            ("keep3.txt", true),
            ("run1.log", false),
            ("sub/run4.log", true),
            ("out/nested/file.tmp", true),
        ] {
            assert_eq!(rules.is_ignored(path, false), ignored, "{path}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn escaped_closing_bracket_is_a_literal_class_member() {
        let rules = DockerIgnore::from_text(r"artifact[\]].txt").unwrap();
        assert!(rules.is_ignored("artifact].txt", false));
        assert!(!rules.is_ignored("artifact1.txt", false));
    }

    #[test]
    fn invalid_dockerignore_negations_cannot_silently_drop_files() {
        for rule in ["!keep[]1].txt", "!keep[z-a].txt"] {
            let error = DockerIgnore::from_text(&format!("*.txt\n{rule}")).unwrap_err();
            assert!(error.to_string().contains("line 2"));
        }
    }

    #[test]
    fn pack_and_unpack_honor_dockerignore_preserve_exec_mode_and_reject_traversal() {
        let tmp = std::env::temp_dir().join(format!(
            "grad-sdk-bundle-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let src = tmp.join("src");
        std::fs::create_dir_all(&src).unwrap();
        // A regular file named environment cannot contain a nested .dockerignore.
        std::fs::write(src.join("environment"), "notes").unwrap();
        pack_environment_dir(&src).unwrap();
        assert!(
            DockerIgnore::from_file(&src.join("environment/sub/.dockerignore"))
                .unwrap()
                .rules
                .is_empty()
        );
        std::fs::remove_file(src.join("environment")).unwrap();
        std::fs::create_dir_all(src.join("environment/bin")).unwrap();
        std::fs::create_dir_all(src.join("environment/ignored_sub")).unwrap();
        std::fs::write(
            src.join(".dockerignore"),
            "*.log\nenvironment/ignored_sub/\n!keep.log\n",
        )
        .unwrap();
        std::fs::write(src.join("task.toml"), "[metadata]\nname = \"demo\"\n").unwrap();
        std::fs::write(src.join("environment/Dockerfile"), "FROM alpine\n").unwrap();
        std::fs::write(src.join("drop.log"), "drop").unwrap();
        std::fs::write(src.join("keep.log"), "keep").unwrap();
        std::fs::write(src.join("environment/ignored_sub/nope.txt"), "nope").unwrap();
        std::fs::write(src.join(".env"), "SECRET=1").unwrap();
        let tool_path = src.join("environment/bin/run-tool");
        std::fs::write(&tool_path, "#!/bin/sh\necho ok\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tool_path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let packed = pack_environment_dir(&src).unwrap();
        let out_dir = tmp.join("unpacked");
        unpack_environment_bundle(&packed, &out_dir).unwrap();

        assert!(out_dir.join("task.toml").is_file());
        assert!(out_dir.join("keep.log").is_file());
        assert!(!out_dir.join("drop.log").exists());
        assert!(!out_dir.join("environment/ignored_sub/nope.txt").exists());
        assert!(!out_dir.join(".env").exists());
        assert!(out_dir.join("environment/bin/run-tool").is_file());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(out_dir.join("environment/bin/run-tool"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0, "expected +x preserved on non-.sh file");
        }

        // Verify path-traversal archive is rejected cleanly.
        let mut raw_tar = Vec::new();
        {
            let gz = flate2::write::GzEncoder::new(&mut raw_tar, flate2::Compression::default());
            let mut tar = tar::Builder::new(gz);
            let mut header = tar::Header::new_gnu();
            header.set_size(4);
            header.set_mode(0o644);
            header.set_cksum();
            // Write raw header bytes directly via append_data on a relative path, then tamper is unnecessary:
            // use tar crate's low-level append with an absolute path check.
            let _ = tar.append_data(&mut header, "ok.txt", &b"good"[..]);
            tar.finish().unwrap();
        }
        // Build a malicious tar containing `../evil.txt` in raw header bytes.
        let mut evil_tar = vec![0u8; 1024 + 512];
        evil_tar[..11].copy_from_slice(b"../evil.txt");
        evil_tar[100..107].copy_from_slice(b"0000644");
        evil_tar[108..115].copy_from_slice(b"0000000");
        evil_tar[116..123].copy_from_slice(b"0000000");
        evil_tar[124..135].copy_from_slice(b"00000000004");
        evil_tar[136..147].copy_from_slice(b"00000000000");
        evil_tar[148..156].copy_from_slice(b"        ");
        evil_tar[156] = b'0';
        let cksum: u32 = evil_tar[..512].iter().map(|&b| b as u32).sum();
        let cksum_str = format!("{:06o}\0 ", cksum);
        evil_tar[148..156].copy_from_slice(cksum_str.as_bytes());
        evil_tar[512..516].copy_from_slice(b"boom");

        let mut evil_gz = Vec::new();
        {
            use std::io::Write;
            let mut enc =
                flate2::write::GzEncoder::new(&mut evil_gz, flate2::Compression::default());
            enc.write_all(&evil_tar).unwrap();
            enc.finish().unwrap();
        }
        let evil_dir = tmp.join("evil");
        let err = unpack_environment_bundle(&evil_gz, &evil_dir).unwrap_err();
        assert!(err.to_string().contains("escapes"), "{}", err);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
