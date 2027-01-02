#[path = "dataset_views.rs"]
pub(crate) mod views;

use axum::{
    extract::{Path, Query, RawQuery, State},
    http::{HeaderMap, StatusCode},
    Extension, Json,
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use grad_store::{Store, StoreError};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::{
    common::{check_slug, idempotency, List},
    error::{Problem, Result},
    AppState, Principal,
};

pub(crate) fn start_recovery(store: Store) -> tokio_util::task::AbortOnDropHandle<()> {
    tokio_util::task::AbortOnDropHandle::new(tokio::spawn(async move {
        loop {
            if let Err(e) = store.recover_pending_datasets().await {
                eprintln!("Could not finish pending dataset folds ({e}). Retrying in 30 seconds.");
            }
            crate::evals::recover_scores(&store).await;
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
        }
    }))
}

pub(super) async fn list(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(query): Query<List>,
) -> Result<Json<Value>> {
    Ok(crate::console::Resource::Dataset.json(
        state
            .store
            .datasets(user.require("datasets:read")?, &query.query()?)
            .await?,
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NewDataset {
    pub(super) name: String,
    #[serde(default)]
    pub(super) metadata: Map<String, Value>,
}

pub(super) async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    raw: axum::body::Bytes,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    let ws = user.require("datasets:write")?;
    let body: NewDataset = serde_json::from_slice(&raw)
        .map_err(|_| Problem::invalid("Expected dataset name and optional metadata."))?;
    check_slug(&body.name)?;
    state.require_non_canary(ws, &body.name)?;
    let key = idempotency(&headers)?;
    let path = query.map(|q| format!("?{q}")).unwrap_or_default();
    let digest = hex::encode(
        Sha256::new()
            .chain_update(format!("POST /v1/datasets{path}\n"))
            .chain_update(&raw)
            .finalize(),
    );
    let (dataset, replayed) = state
        .store
        .create_dataset_once(
            ws,
            &body.name,
            &Value::Object(body.metadata),
            key.map(|key| (key, digest.as_str())),
        )
        .await?;
    Ok((
        StatusCode::CREATED,
        crate::common::replay_headers(replayed),
        crate::console::Resource::Dataset.json(dataset),
    ))
}

fn missing(name: &str) -> Problem {
    Problem::missing("dataset", "dataset_not_found", name)
}

pub(super) async fn get(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
) -> Result<Json<Value>> {
    let ws = user.require("datasets:read")?;
    check_slug(&name)?;
    Ok(crate::console::Resource::Dataset.json(
        state
            .store
            .dataset(ws, &name)
            .await?
            .ok_or_else(|| missing(&name))?,
    ))
}

#[derive(Deserialize)]
pub(super) struct Records {
    pub(super) version: Option<u64>,
    pub(super) id: Option<String>,
    pub(super) cursor: Option<String>,
    pub(super) limit: Option<usize>,
    #[serde(default)]
    pub(super) include_raw: bool,
}

/// The same cursor and projection rules apply to both stores. An old offset-only
/// cursor remains readable during upgrades. New cursors identify the snapshot.
pub(crate) struct RecordPage {
    pub version: Option<u64>,
    pub id: Option<String>,
    pub start: usize,
    pub limit: usize,
    dataset_id: Option<String>,
    include_raw: bool,
}

impl Records {
    pub(crate) fn page(self) -> Result<RecordPage> {
        if self.id.is_some() && self.cursor.is_some() {
            return Err(Problem::invalid("Pass either id or cursor, not both."));
        }
        let limit = self.limit.unwrap_or(100).min(1000);
        if limit == 0 {
            return Err(Problem::invalid("limit must be positive."));
        }
        let mut page = RecordPage {
            version: self.version,
            id: self.id,
            start: 0,
            limit,
            dataset_id: None,
            include_raw: self.include_raw,
        };
        if let Some(cursor) = self.cursor {
            if cursor.len() > 512 {
                return Err(StoreError::InvalidCursor.into());
            }
            let raw = URL_SAFE_NO_PAD
                .decode(&cursor)
                .map_err(|_| StoreError::InvalidCursor)?;
            if let Ok((id, version, offset)) = serde_json::from_slice::<(String, u64, usize)>(&raw)
            {
                if page.version.is_some_and(|v| v != version) {
                    return Err(StoreError::InvalidCursor.into());
                }
                page.dataset_id = Some(id);
                page.version = Some(version);
                page.start = offset;
            } else {
                page.start = crate::common::position(Some(&cursor))?;
            }
        }
        Ok(page)
    }
}

impl RecordPage {
    pub fn slice_snapshot(
        &self,
        name: &str,
        id: &str,
        version: u64,
        mut rows: Vec<Value>,
    ) -> Result<Json<Value>> {
        if let Some(filter) = &self.id {
            rows.retain(|r| r["id"] == *filter);
        }
        let total = rows.len();
        self.response(
            name,
            id,
            version,
            total,
            rows.into_iter().skip(self.start).take(self.limit).collect(),
        )
    }

    pub fn response(
        &self,
        name: &str,
        id: &str,
        version: u64,
        total: usize,
        mut rows: Vec<Value>,
    ) -> Result<Json<Value>> {
        if self.dataset_id.as_deref().is_some_and(|d| d != id) {
            return Err(StoreError::InvalidCursor.into());
        }
        if !self.include_raw {
            for record in &mut rows {
                if let Some(fields) = record.as_object_mut() {
                    fields.remove("raw");
                }
            }
        }
        let next = self.start.saturating_add(rows.len());
        let cursor =
            (next < total).then(|| URL_SAFE_NO_PAD.encode(json!([id, version, next]).to_string()));
        Ok(Json(
            json!({"dataset":name,"version":version,"total":total,"data":rows,"next_cursor":cursor}),
        ))
    }
}

pub(super) async fn records(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    Query(q): Query<Records>,
) -> Result<crate::access_audit::Page> {
    let ws = user.require("datasets:read")?;
    check_slug(&name)?;
    let page = q.page()?;
    // Reserve capacity after resolving the name, before the shared snapshot limit.
    let mut _canary_read = None;
    let dataset = state
        .store
        .page_records_with(ws, &name, page.version, |resolved| {
            let (store, canary) = state.dataset_store(&user, resolved)?;
            if let Some(canary) = canary {
                _canary_read = Some(
                    canary
                        .reads
                        .try_acquire()
                        .map_err(|_| StoreError::Unavailable)?,
                );
            }
            Ok(store)
        })
        .await?
        .ok_or_else(|| missing(&name))?;
    let result =
        page.slice_snapshot(&dataset.name, &dataset.id, dataset.version, dataset.records)?;
    Ok(crate::access_audit::page(result, "data"))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Push {
    pub(super) records: Option<Vec<Value>>,
    pub(super) upload_id: Option<String>,
    pub(super) format: Option<String>,
    #[serde(default)]
    pub(super) metadata: Map<String, Value>,
}

pub(super) fn push_response(
    dataset: Value,
    replayed: bool,
) -> (StatusCode, HeaderMap, Json<Value>) {
    let status = if dataset["version"] != dataset["ready_version"] {
        StatusCode::ACCEPTED
    } else {
        StatusCode::OK
    };
    (
        status,
        crate::common::replay_headers(replayed),
        crate::console::Resource::Dataset.json(dataset),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct TrainingInput {
    sha256: String,
    commit: bool,
}

pub(super) async fn training_input(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(body): Json<TrainingInput>,
) -> Result<Json<Value>> {
    let ws = user.require("datasets:write")?;
    let sha = &body.sha256;
    crate::uploads::staging(ws, sha)?;
    let mut existing = state.store.training_input(ws, sha, None).await?;
    if existing.is_none() && body.commit {
        let rows = crate::uploads::read_records(&state, ws, sha, Some("jsonl")).await?;
        let mut records = validate(rows).await?;
        // Match the planner's fallback split key when the file has no IDs.
        let mut ids = std::collections::HashSet::with_capacity(records.len());
        for (i, row) in records.iter_mut().enumerate() {
            if row.get("id").is_none() {
                row["id"] = json!(format!("row:{i}"));
            }
            if !ids.insert(
                row["id"]
                    .as_str()
                    .ok_or_else(|| Problem::invalid("Expected a record ID."))?,
            ) {
                return Err(Problem::invalid("Duplicate record ID in training input."));
            }
        }
        existing = state.store.training_input(ws, sha, Some(&records)).await?;
    }
    Ok(Json(match existing {
        Some(dataset) => json!({"upload_required":false,"dataset":dataset}),
        None => json!({"upload_required":true}),
    }))
}

pub(super) async fn push(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    raw: axum::body::Bytes,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    let ws = user.require("datasets:write")?;
    check_slug(&name)?;
    let key = idempotency(&headers)?;
    if state.is_canary_id(ws, &name).await? {
        return Err(Problem::invalid("Push records using the dataset name."));
    }
    let digest = key.map(|_| {
        let suffix = query
            .filter(|s| !s.is_empty())
            .map(|s| format!("?{s}"))
            .unwrap_or_default();
        hex::encode(
            Sha256::new()
                .chain_update(format!("POST /v1/datasets/{name}/records{suffix}\n"))
                .chain_update(&raw)
                .finalize(),
        )
    });
    let (store, enrollment) = state.dataset_store(&user, &name)?;
    let canary = enrollment.is_some();
    // Canary retries also need the store's locked history check.
    if let (false, Some((key, digest))) = (canary, key.zip(digest.as_deref())) {
        if let Some(dataset) = state.store.replay_push(ws, &name, key, digest).await? {
            return Ok(push_response(dataset, true));
        }
    }
    let Json(body) = Json::<Push>::from_bytes(&raw)
        .map_err(|_| Problem::invalid("Expected dataset records or an upload."))?;
    validate_dataset_rubric(&body.metadata)?;
    let records = match (body.records, body.upload_id, body.format.as_deref()) {
        (Some(records), None, None) if records.len() <= 50_000 => records,
        (None, Some(_), _) if canary => {
            return Err(Problem::invalid("This dataset requires inline records."));
        }
        (None, Some(sha), fmt @ (None | Some("jsonl" | "jsonl.gz"))) => {
            crate::uploads::read_records(&state, ws, &sha, fmt).await?
        }
        _ => {
            return Err(Problem::invalid(
                "Provide 1 to 50,000 inline records or a staged JSONL upload.",
            ))
        }
    };
    let records = validate(records).await?;
    let metadata = Value::Object(body.metadata);
    let identity = (key, digest.as_deref());
    let (dataset, replayed) = match enrollment {
        Some(canary) => {
            store
                .push_canary_batch(ws, &name, &records, metadata, identity, canary.enroll)
                .await?
        }
        None => {
            store
                .push_batch(ws, &name, &records, metadata, identity)
                .await?
        }
    };
    Ok(push_response(dataset, replayed))
}

pub(crate) async fn validate(records: Vec<Value>) -> Result<Vec<Value>> {
    validate_with(records, |_| {}).await
}

pub(crate) fn validate_record(record: &mut Value) -> std::result::Result<(), String> {
    if let Some(scores) = record.get_mut("scores").and_then(Value::as_object_mut) {
        for score in scores.values_mut() {
            if let Some(boolean) = score.as_bool() {
                *score = Value::from(u8::from(boolean));
            }
        }
    }
    grad_core::validate_record(record)
}

pub(crate) async fn validate_with(
    mut records: Vec<Value>,
    normalize: fn(&mut Value),
) -> Result<Vec<Value>> {
    if records.is_empty() || records.len() > 200_000 {
        return Err(Problem::invalid("Provide 1 to 200,000 records."));
    }
    tokio::task::spawn_blocking(move || {
        for (i, record) in records.iter_mut().enumerate() {
            normalize(record);
            validate_record(record)
                .map_err(|detail| Problem::invalid(format!("Record {}: {detail}", i + 1)))?;
        }
        Ok(records)
    })
    .await
    .map_err(|_| Problem::internal())?
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Import {
    #[serde(default)]
    metadata: Map<String, Value>,
    connector: Option<String>,
    source: Value,
}

pub(crate) fn validate_import_metadata(metadata: &Map<String, Value>) -> Result<()> {
    for key in ["view", "benchmark"] {
        if metadata.contains_key(key) {
            return Err(Problem::invalid(format!(
                "Dataset metadata field '{key}' is managed by Grad. Remove it from the import."
            )));
        }
    }
    validate_dataset_rubric(metadata)
}

pub(crate) fn validate_dataset_rubric(metadata: &Map<String, Value>) -> Result<()> {
    if let Some(rubric) = metadata.get("rubric") {
        let mut items = rubric
            .as_array()
            .cloned()
            .ok_or_else(|| Problem::invalid("Expected a list of rubric items."))?;
        crate::evals::plan::rubric(&mut items)?;
    }
    Ok(())
}

pub(super) async fn import(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    headers: HeaderMap,
    Json(body): Json<Import>,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    let ws = user.require("datasets:write")?;
    check_slug(&name)?;
    state.require_non_canary(ws, &name)?;
    let connector = body.connector.as_deref().unwrap_or("auto");
    let key = idempotency(&headers)?;
    if !matches!(
        connector,
        "auto"
            | "grad_trajectories"
            | "openai_chat"
            | "gradiated"
            | "otel"
            | "langfuse"
            | "posthog"
            | "braintrust"
            | "langsmith"
    ) {
        return Err(Problem::invalid("Unknown connector."));
    }
    if state.is_canary_id(ws, &name).await? {
        return Err(Problem::invalid("This dataset requires inline records."));
    }
    let mut source = body.source;
    let upload = match source["kind"].as_str() {
        Some("upload") => {
            let sha = source["upload_id"]
                .as_str()
                .ok_or_else(|| Problem::invalid("Expected an upload_id."))?;
            let key = crate::uploads::staging(ws, sha)?;
            source = json!({"kind":"upload","sha256":sha,"format":source["format"].as_str().unwrap_or("auto")});
            Some(key)
        }
        Some("hf") => {
            validate_repo(&source)?;
            crate::sources::bind_hf(&state.store, ws, &mut source).await?;
            if source.get("split").is_none() {
                source["split"] = json!("train");
            }
            if source.get("columns").is_none() {
                source["columns"] = json!({});
            }
            None
        }
        Some("benchmark") => {
            let name = source["benchmark"]
                .as_str()
                .ok_or_else(|| Problem::invalid("Expected benchmark name."))?;
            let mut selected = grad_store::benchmark(name)
                .ok_or_else(|| Problem::invalid("Unknown benchmark."))?;
            if let Some(v) = source.get("limit") {
                let limit = v
                    .as_u64()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| Problem::invalid("Expected a positive record limit."))?;
                selected["limit"] = json!(limit);
            }
            source = selected;
            None
        }
        _ => return Err(Problem::invalid("Invalid import source.")),
    };
    let mut payload = json!({"source":source,"upload_key":upload,"dataset":name,"dataset_id":null,"connector":connector,
        "imported_count":0,"dropped_count":0,"detected_scores":[],"drop_reasons":[],"dataset_version":null});
    if !body.metadata.is_empty() {
        payload["dataset_metadata"] = Value::Object(body.metadata);
        payload["dataset_metadata"].sort_all_objects();
    }
    if let Some(key) = key {
        if let Some(job) = state.store.replay_dataset_import(ws, key, &payload).await? {
            return Ok((
                StatusCode::ACCEPTED,
                crate::common::replay_headers(true),
                Json(job),
            ));
        }
    }
    if let Some(metadata) = payload["dataset_metadata"].as_object() {
        validate_import_metadata(metadata)?;
    }
    let mut inline = None;
    if let Some(upload) = upload {
        // Only workerless local stores need an inline fallback.
        if matches!(state.store.objects()?, grad_store::Objects::Local(_))
            && matches!(connector, "auto" | "grad_trajectories" | "openai_chat")
            && !state
                .worker_auth
                .has_importer(&state.workers, state.cloud.is_some())
        {
            let sha = source["sha256"].as_str().ok_or_else(Problem::internal)?;
            let records =
                crate::uploads::read_records(&state, ws, sha, source["format"].as_str()).await?;
            inline = Some(validate(records).await?);
        }
        payload["source"]["size_bytes"] = json!(state.store.objects()?.head(&upload).await?);
    }
    let (job, replayed) = state
        .store
        .import_dataset(ws, payload, key, inline.as_deref())
        .await?;
    Ok((
        StatusCode::ACCEPTED,
        crate::common::replay_headers(replayed),
        Json(job),
    ))
}

#[derive(Deserialize)]
pub(super) struct ImportQuery {
    dataset: Option<String>,
    limit: Option<u32>,
    status: Option<String>,
    cursor: Option<String>,
}

pub(super) async fn imports(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(query): Query<ImportQuery>,
) -> Result<Json<Value>> {
    let ws = user.require("datasets:read")?;
    if let Some(name) = &query.dataset {
        check_slug(name)?;
    }
    let filter = List {
        q: query.dataset,
        limit: query.limit,
        status: query.status,
        cursor: query.cursor,
        ..List::default()
    }
    .query()?;
    if filter
        .status
        .iter()
        .any(|v| !matches!(v.as_str(), "queued" | "running" | "completed" | "failed"))
    {
        return Err(Problem::invalid("Unknown import status."));
    }
    Ok(Json(state.store.imports(ws, &filter).await?))
}

pub(super) async fn get_import(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    Ok(Json(
        state
            .store
            .import_record(user.require("datasets:read")?, &id, false)
            .await?
            .ok_or_else(|| Problem::missing("import", "import_not_found", &id))?,
    ))
}

pub(crate) fn routes() -> axum::Router<crate::AppState> {
    use crate::{artifacts, uploads};
    use axum::routing::{get as read, post};
    axum::Router::new()
        .route(
            "/environments",
            read(crate::environments::list).post(crate::environments::create),
        )
        .route(
            "/environments/{id}",
            read(crate::environments::get).delete(crate::environments::delete),
        )
        .route("/media", post(crate::media::upload))
        .route("/media/{id}", read(crate::media::get))
        .route("/uploads", post(uploads::ticket))
        .route("/datasets", read(list).post(create))
        .route("/datasets/{name}", read(get).delete(views::delete))
        .route("/datasets/{name}/versions", read(views::versions))
        .route("/datasets/{name}/render", post(views::render))
        .route("/datasets/{name}/filter", post(views::filter))
        .route("/datasets/{name}/exports", post(views::export))
        .route("/datasets/{name}/exports/{id}", read(views::get_export))
        .route("/datasets/{name}/records", read(records).post(push))
        .route("/datasets/{name}/imports", post(import))
        .route("/imports", read(imports))
        .route("/imports/{id}", read(get_import))
        .route(
            "/artifact-imports",
            read(artifacts::imports).post(artifacts::create_import),
        )
        .route("/artifact-imports/{id}", read(artifacts::get_import))
        .route("/artifacts", read(artifacts::list))
        .route("/artifacts/{reference}", read(artifacts::get))
        .route(
            "/artifacts/{reference}/download-url",
            read(artifacts::download_url),
        )
        .route("/artifacts/{reference}/download", read(artifacts::download))
}

pub(crate) fn internal() -> axum::Router<AppState> {
    axum::Router::new().route(
        "/trainer-jobs/{id}/parts",
        axum::routing::post(register_part),
    )
}
async fn register_part(
    State(s): State<AppState>,
    Extension(w): Extension<crate::auth::Worker>,
    Path(id): Path<String>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    w.require("import")?;
    if !body.is_object() {
        return Err(Problem::invalid("Expected part metadata."));
    }
    body["worker_key"] = json!(w.key);
    Ok(Json(s.store.import_part(&id, &body).await.map_err(
        |err| match err {
            StoreError::InvalidRecord => {
                Problem::invalid("Invalid dataset part metadata or Parquet file.")
            }
            other => Problem::from(other),
        },
    )?))
}
pub(crate) async fn claim_import(s: &AppState, req: &Value) -> Result<Option<Value>> {
    let Some(mut job) = s.store.claim_import(req).await? else {
        return Ok(None);
    };
    if let Err(error) = prepare_import(s, &mut job).await {
        // A missing binding or staged file must not strand an import lease.
        let mut outcome = json!({"worker_key":req["worker_key"],"worker_id":req["worker_id"],"attempt":job["attempt"],
            "error":"Unable to prepare this import. Check the source, integration and staged uploads.",
            "error_code":"source_unavailable","status":"failed"});
        if error.status.is_server_error() {
            outcome["status"] = json!("abandoned");
        }
        s.store
            .import_complete(job["id"].as_str().ok_or_else(Problem::internal)?, &outcome)
            .await?;
        if error.status.is_server_error() {
            return Err(error);
        }
        return Ok(None);
    }
    Ok(Some(job))
}

async fn prepare_import(s: &AppState, job: &mut Value) -> Result<()> {
    let field = if job["artifact_import"].is_object() {
        "artifact_import"
    } else {
        "import"
    };
    let spec = &mut job[field];
    if spec["source"]["kind"] == "upload" {
        if spec["source"]["sha256"].is_null() {
            spec["source"]["sha256"] = spec["source"]["upload_id"].clone();
        }
        let key = crate::uploads::staging(
            spec["workspace_id"]
                .as_str()
                .ok_or_else(Problem::internal)?,
            spec["source"]["sha256"]
                .as_str()
                .ok_or_else(Problem::internal)?,
        )?;
        spec["source"]["download_url"] = json!(crate::uploads::get_url(s, &key).await?);
        spec["source"]["size_bytes"] = json!(s.store.objects()?.head(&key).await?);
    }
    crate::sources::resolve_claim(s, spec).await?;
    Ok(())
}
pub(crate) async fn dataset_plan(
    s: &AppState,
    ws: &str,
    id: &str,
    version: u64,
    labels: Option<&str>,
) -> Result<Value> {
    let mut plan = match labels {
        Some(label_id) => s.store.label_plan(ws, id, version, label_id).await?,
        None => s.store.dataset_plan(ws, id, version).await?,
    };
    for field in ["base", "deltas"] {
        if let Some(links) = plan[field].as_array_mut() {
            sign_links(s, links).await?;
        }
    }
    Ok(plan)
}

/// Replaces each link's storage `key` with a download `url`.
pub(crate) async fn sign_links(s: &AppState, links: &mut [Value]) -> Result<()> {
    for link in links {
        let key = link
            .as_object_mut()
            .and_then(|l| l.remove("key"))
            .ok_or_else(Problem::internal)?;
        link["url"] =
            json!(crate::uploads::get_url(s, key.as_str().ok_or_else(Problem::internal)?).await?);
    }
    Ok(())
}

/// A fold's inputs stay readable for a week, as in v0.4.2: a worker downloads
/// a large chunk's changes one file after another.
pub(crate) const FOLD_INPUT_SECONDS: u64 = 7 * 24 * 3600;

pub(crate) async fn sign_fold_links(s: &AppState, plan: &mut Value, fields: &[&str]) -> Result<()> {
    // Check once per response, even when a claim includes several input lists.
    let mut prepared = None;
    for &field in fields {
        let links = plan[field].as_array_mut().ok_or_else(Problem::internal)?;
        if links.is_empty() {
            continue;
        }
        let signer = match &prepared {
            Some(signer) => signer,
            None => prepared.insert(crate::uploads::prepare_fold_links(s).await?),
        };
        for link in links {
            let key = link
                .as_object_mut()
                .and_then(|l| l.remove("key"))
                .ok_or_else(Problem::internal)?;
            link["url"] = json!(
                signer
                    .url(
                        s,
                        key.as_str().ok_or_else(Problem::internal)?,
                        FOLD_INPUT_SECONDS
                    )
                    .await?
            );
        }
    }
    Ok(())
}

pub(crate) fn validate_repo(source: &Value) -> Result<&str> {
    let repo = source["repo"]
        .as_str()
        .ok_or_else(|| Problem::invalid("Expected a repository ID."))?;
    let valid = |text: &str| {
        text.as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
            && !text.contains("..")
            && text
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
    };
    if repo.len() > 200
        || repo.split('/').count() > 2
        || !repo.split('/').all(valid)
        || source.get("revision").is_some_and(|r| {
            !r.as_str()
                .is_some_and(|s| s.len() <= 128 && s.split('/').all(valid))
        })
        || source.as_object().is_none_or(|m| {
            m.keys().any(|k| {
                !matches!(
                    k.as_str(),
                    "kind"
                        | "repo"
                        | "revision"
                        | "integration"
                        | "split"
                        | "config"
                        | "columns"
                        | "metadata_columns"
                        | "keep_extra_metadata"
                        | "limit"
                )
            })
        })
    {
        return Err(Problem::invalid(
            "Invalid repository, revision or source options.",
        ));
    }
    Ok(repo)
}
