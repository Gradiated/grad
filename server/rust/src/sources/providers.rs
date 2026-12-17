use super::*;
use crate::{
    auth::Worker,
    common::{check_slug, cursor, idempotency, position, List},
    uploads, Principal,
};
use axum::{
    extract::{Path, Query, State},
    http::{header, HeaderMap, StatusCode},
    routing::{get, post},
    Extension, Json, Router,
};
use futures_util::TryStreamExt;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/sources", get(list))
        .route("/datasets/{name}/sources", post(create))
        .route("/sources/{id}", get(one).patch(update).delete(remove))
        .route("/sources/{id}/sync", post(sync))
}
pub(super) fn internal() -> Router<AppState> {
    Router::new()
        .route("/trainer-jobs/{id}/source-page", post(source_page))
        .route("/trainer-jobs/{id}/source-records", post(source_records))
}

fn gateway_traces_enabled() -> bool {
    std::env::var("AUTH_MODE").as_deref() == Ok("cloud")
        && matches!(
            std::env::var("GRAD_CLOUD_TRACES_ENABLED").as_deref(),
            Ok("true" | "1")
        )
}
fn unavailable() -> Problem {
    Problem::new(
        StatusCode::NOT_IMPLEMENTED,
        "source_unavailable",
        "Source unavailable",
        "This server is not connected to the trace gateway.",
    )
}
fn validation(code: &str, detail: &str) -> Problem {
    Problem::new(
        StatusCode::UNPROCESSABLE_ENTITY,
        code,
        "Validation failed",
        detail,
    )
}

fn invalid() -> Problem {
    Problem::invalid("Invalid source provider, filter or schedule.")
}
fn allowed(value: &Value, keys: &[&str]) -> Result<()> {
    if value
        .as_object()
        .is_none_or(|obj| obj.keys().any(|k| !keys.contains(&k.as_str())))
    {
        return Err(invalid());
    }
    Ok(())
}
fn time(v: &Value) -> Result<OffsetDateTime> {
    OffsetDateTime::parse(v.as_str().ok_or_else(invalid)?, &Rfc3339).map_err(|_| invalid())
}
fn limits(body: &Value, creating: bool) -> Result<()> {
    allowed(
        body,
        &[
            "sample_rate",
            "max_records_per_sync",
            "max_records_per_day",
            "schedule",
            "version_interval",
            if creating { "provider" } else { "filters" },
        ],
    )?;
    if body
        .get("sample_rate")
        .is_some_and(|v| !v.as_f64().is_some_and(|x| x > 0.0 && x <= 1.0))
        || body
            .get("version_interval")
            .is_some_and(|v| !v.as_u64().is_some_and(|n| n <= 604800))
        || ["max_records_per_sync", "max_records_per_day"]
            .iter()
            .any(|k| {
                !body[k].is_null()
                    && !body[k]
                        .as_u64()
                        .is_some_and(|n| (1..=1_000_000_000).contains(&n))
            })
    {
        return Err(invalid());
    }
    if !body["schedule"].is_null() {
        let bad_schedule = || {
            validation(
                "invalid_schedule",
                "Expected a five-field UTC cron schedule.",
            )
        };
        grad_store::sources::next_fire(body["schedule"].as_str().ok_or_else(bad_schedule)?)
            .map_err(|_| bad_schedule())?;
    }
    Ok(())
}
fn filters(kind: &str, values: &mut Value) -> Result<()> {
    let bad_value = || validation("source_filter_invalid", "Invalid source filter value.");
    let unknown = || {
        validation(
            "source_filter_unsupported",
            "The source provider does not support this filter.",
        )
    };
    for (key, v) in values.as_object_mut().ok_or_else(bad_value)? {
        match key.as_str() {
            "tags" | "environment" | "model" | "version" | "release" | "name" | "user_id"
            | "session_id" | "models" | "tasks" | "versions" => {
                if matches!(key.as_str(), "models" | "tasks" | "versions") && kind != "gradiated" {
                    return Err(unknown());
                }
                if !v.is_array() {
                    *v = Value::Array(vec![v.take()]);
                }
                let list = v.as_array_mut().unwrap();
                if !(1..=100).contains(&list.len()) {
                    return Err(bad_value());
                }
                for scalar in list {
                    if scalar.is_number() || scalar.is_boolean() {
                        *scalar = json!(scalar.to_string());
                    }
                    if !scalar
                        .as_str()
                        .is_some_and(|s| (1..=500).contains(&s.len()))
                    {
                        return Err(bad_value());
                    }
                }
            }
            "metadata"
                if v.as_object().is_some_and(|o| {
                    o.len() <= 20
                        && o.iter().all(|(k, x)| {
                            (1..=200).contains(&k.len())
                                && !(kind == "langfuse" && k.contains(','))
                                && (x.is_number()
                                    || x.is_boolean()
                                    || x.as_str().is_some_and(|s| s.len() <= 500))
                        })
                }) => {}
            "min_score"
                if v.is_number()
                    || v.as_object().is_some_and(|o| {
                        !o.is_empty()
                            && o.iter()
                                .all(|(k, x)| (1..=160).contains(&k.len()) && x.is_number())
                    }) => {}
            "from" | "to" => {
                time(v).map_err(|_| bad_value())?;
            }
            "has_feedback" if v.is_boolean() => {}
            "filter"
                if kind == "langsmith"
                    && v.as_str().is_some_and(|s| (1..=4000).contains(&s.len())) => {}
            "metadata" | "has_feedback" | "min_score" => return Err(bad_value()),
            "filter" if kind == "langsmith" => return Err(bad_value()),
            _ => return Err(unknown()),
        }
    }
    if let (Some(a), Some(b)) = (values.get("from"), values.get("to")) {
        if time(a)? >= time(b)? {
            return Err(bad_value());
        }
    }
    Ok(())
}
#[derive(Deserialize)]
struct Pages {
    dataset: Option<String>,
    limit: Option<u32>,
    cursor: Option<String>,
}
async fn list(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(p): Query<Pages>,
) -> Result<Json<Value>> {
    if let Some(name) = &p.dataset {
        check_slug(name)?;
    }
    let q = List {
        cursor: p.cursor,
        limit: p.limit,
        ..Default::default()
    }
    .query()?;
    Ok(Json(
        s.store
            .sources(user.require("sources:read")?, p.dataset.as_deref(), &q)
            .await?,
    ))
}
async fn one(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    Ok(Json(
        s.store.source(user.require("sources:read")?, &id).await?,
    ))
}
async fn create(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    headers: HeaderMap,
    Json(mut input): Json<Value>,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    let ws = user.require("sources:write")?;
    check_slug(&name)?;
    limits(&input, true)?;
    let p = &mut input["provider"];
    allowed(p, &["kind", "integration", "project", "filters"])?;
    if p.get("kind").is_some_and(|k| !k.is_string()) {
        return Err(invalid());
    }
    let mut binding = None;
    let kind = match p["kind"].as_str() {
        Some(k) => k.to_owned(),
        None if p["integration"].is_string() => {
            let integration =
                integrations::pick(&s.store, ws, None, &p["integration"], true).await?;
            let k = integration["provider"]
                .as_str()
                .ok_or_else(invalid)?
                .to_owned();
            binding = Some(integration);
            k
        }
        None => {
            return Err(validation(
                "source_provider_required",
                "Specify a provider or a named integration.",
            ))
        }
    };
    if !matches!(
        kind.as_str(),
        "langfuse" | "langsmith" | "braintrust" | "posthog" | "gradiated"
    ) {
        return Err(validation(
            "source_provider_unsupported",
            "This provider does not support source syncs.",
        ));
    }
    if p.get("filters").is_none() {
        p["filters"] = json!({});
    }
    filters(&kind, &mut p["filters"])?;
    if kind == "gradiated" {
        if !gateway_traces_enabled() {
            return Err(unavailable());
        }
        if p.get("integration").is_some() {
            return Err(validation(
                "source_integration_unsupported",
                "Gateway traces use the current workspace and take no integration.",
            ));
        }
    } else {
        let project = p["project"].as_str();
        if matches!(kind.as_str(), "braintrust" | "posthog") && project.is_none_or(str::is_empty) {
            return Err(validation(
                "source_project_required",
                "Select the project to sync from this provider.",
            ));
        }
        if (!p["project"].is_null() && project.is_none_or(|s| !(1..=200).contains(&s.len())))
            || (kind == "posthog"
                && !project
                    .unwrap_or_default()
                    .bytes()
                    .all(|b| b.is_ascii_digit()))
        {
            return Err(validation(
                "source_project_invalid",
                "Invalid project identifier for this provider.",
            ));
        }
        let record = match binding {
            Some(record) => record,
            None => integrations::pick(&s.store, ws, Some(&kind), &p["integration"], true).await?,
        };
        p["kind"] = record["provider"].clone();
        p["integration"] = record["name"].clone();
        p["integration_id"] = record["id"].clone();
    }
    let (value, replayed) = s
        .store
        .add_source(ws, &name, &input, idempotency(&headers)?)
        .await?;
    let mut result = HeaderMap::new();
    if replayed {
        result.insert(
            "idempotent-replayed",
            header::HeaderValue::from_static("true"),
        );
    }
    Ok((StatusCode::CREATED, result, Json(value)))
}
async fn update(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    let ws = user.require("sources:write")?;
    limits(&body, false)?;
    if let Some(v) = body.get_mut("filters") {
        let current = s.store.source(ws, &id).await?;
        filters(current["provider"]["kind"].as_str().ok_or_else(invalid)?, v)?;
    }
    Ok(Json(s.store.patch_source(ws, &id, &body).await?))
}
async fn remove(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    s.store
        .delete_source(user.require("sources:write")?, &id)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn staged(s: &AppState, ws: &str, file: &Value, manifest: bool) -> Result<(String, u64)> {
    if !file["key"]
        .as_str()
        .is_some_and(|v| (1..=1024).contains(&v.len()))
    {
        return Err(invalid());
    }
    let id = file["upload_id"].as_str().ok_or_else(invalid)?;
    let key = uploads::staging(ws, id)?;
    let n = s.store.objects()?.head(&key).await?;
    if manifest && n > 65536 {
        return Err(Problem::invalid("Manifest exceeds 64 KiB."));
    }
    Ok((key, n))
}
async fn sync(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    body: Option<Json<Value>>,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    let ws = user.require("sources:write")?;
    let options = body.map(|b| b.0).unwrap_or_else(|| json!({}));
    allowed(&options, &["full", "from", "to", "replay", "manifest"])?;
    for key in ["full", "replay"] {
        if options.get(key).is_some_and(|v| !v.is_boolean()) {
            return Err(invalid());
        }
    }
    let current = s.store.source(ws, &id).await?;
    let provider = &current["provider"]["kind"];
    let range = options.get("from").is_some() || options.get("to").is_some();
    let explicit = [
        options["full"] == true,
        options["replay"] == true,
        range,
        options.get("manifest").is_some(),
    ];
    if explicit.iter().filter(|x| **x).count() > 1 {
        return Err(Problem::invalid("Choose a single sync mode."));
    }
    if range
        && (provider == "braintrust"
            || provider == "gradiated"
            || time(&options["from"])? >= time(&options["to"])?)
    {
        return Err(invalid());
    }
    if provider == "gradiated" && !gateway_traces_enabled() {
        return Err(unavailable());
    }
    if let Some(m) = options.get("manifest") {
        if provider != "langfuse" {
            return Err(invalid());
        }
        allowed(m, &["key", "upload_id", "files"])?;
        staged(&s, ws, m, true).await?;
        let mut keys = BTreeSet::new();
        for f in m["files"]
            .as_array()
            .filter(|files| files.len() <= 16)
            .ok_or_else(invalid)?
        {
            allowed(f, &["key", "upload_id"])?;
            staged(&s, ws, f, false).await?;
            if !keys.insert(f["key"].as_str()) {
                return Err(invalid());
            }
        }
    }
    let job = s.store.sync_source(ws, &id, options).await?;
    let mut headers = HeaderMap::new();
    if let Some(seconds) = job["sync_request"]["retry_after_seconds"].as_u64() {
        headers.insert(header::RETRY_AFTER, seconds.into());
    }
    Ok((StatusCode::ACCEPTED, headers, Json(job)))
}

async fn link(s: &AppState, ws: &str, file: &mut Value, manifest: bool) -> Result<()> {
    let (key, n) = staged(s, ws, file, manifest).await?;
    let mut data = s.store.objects()?.stream(&key).await?;
    let mut hash = Sha256::new();
    while let Some(bytes) = data.try_next().await.map_err(|_| Problem::unavailable())? {
        hash.update(bytes);
    }
    if file["upload_id"] != hex::encode(hash.finalize()) {
        return Err(Problem::invalid(
            "Staged content does not match the requested digest.",
        ));
    }
    file["download_url"] = json!(uploads::get_url(s, &key).await?);
    file["size_bytes"] = json!(n);
    Ok(())
}
pub(super) async fn resolve(s: &AppState, ws: &str, job: &Value) -> Result<Value> {
    let mut spec = s
        .store
        .source_worker_spec(ws, job["id"].as_str().ok_or_else(invalid)?)
        .await?;
    let id = spec
        .as_object_mut()
        .unwrap()
        .remove("integration_id")
        .unwrap_or(Value::Null);
    spec.as_object_mut().unwrap().remove("dataset_id");
    spec["host"] = Value::Null;
    spec["secret"] = Value::Null;
    if spec["replay"] != true && spec["provider"] != "gradiated" {
        let record = integrations::resolve(
            &s.store,
            ws,
            id.as_str().ok_or_else(invalid)?,
            spec["provider"].as_str().ok_or_else(invalid)?,
            "source sync",
        )
        .await?;
        spec["host"] = json!(record.host);
        if let Some(m) = spec.get_mut("manifest") {
            if let Some(obj) = m.as_object_mut() {
                obj.remove("verified");
            }
            link(s, ws, m, true).await?;
            for f in m["files"].as_array_mut().ok_or_else(invalid)? {
                link(s, ws, f, false).await?;
            }
        } else {
            spec["secret"] = json!(record.value);
        }
    }
    Ok(spec)
}
async fn leased(
    s: &AppState,
    worker: Worker,
    id: &str,
    req: &mut Value,
) -> Result<(String, Value)> {
    worker.require("import")?;
    if !req.is_object() {
        return Err(invalid());
    }
    req["worker_key"] = json!(worker.key);
    let ws = s.store.import_lease(id, req).await?;
    let spec = s.store.source_worker_spec(&ws, id).await?;
    Ok((ws, spec))
}
async fn source_page(
    State(s): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut req): Json<Value>,
) -> Result<Json<Value>> {
    let (ws, spec) = leased(&s, worker, &id, &mut req).await?;
    if spec["provider"] != "gradiated" || !gateway_traces_enabled() {
        return Err(unavailable());
    }
    if !req["cursor"].is_null() && !req["cursor"].as_str().is_some_and(|v| v.len() <= 4096) {
        return Err(invalid());
    }
    let mut filter = json!({});
    for k in ["models", "tasks", "versions"] {
        if let Some(v) = spec["filters"].get(k) {
            filter[k] = v.clone();
        }
    }
    let body = json!({"workspace_id":ws,"filter":filter,"cursor":req["cursor"],"limit":500});
    let v = crate::cloud::request(
        reqwest::Method::POST,
        "/api/internal/v1/training/traces:pull",
        Some(&body),
    )
    .await?;
    if !v["records"].is_array() || !v["has_more"].is_boolean() {
        return Err(unavailable());
    }
    Ok(Json(
        json!({"records":v["records"],"cursor":v["cursor"],"has_more":v["has_more"]}),
    ))
}
async fn source_records(
    State(s): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut req): Json<Value>,
) -> Result<Json<Value>> {
    let (ws, spec) = leased(&s, worker, &id, &mut req).await?;
    let version = req["version"].as_u64().ok_or_else(invalid)?;
    let replay = req
        .get("replay_version")
        .map(|v| v.as_u64().ok_or_else(invalid))
        .transpose()?;
    let ids = req["ids"]
        .as_array()
        .filter(|x| x.len() <= 256)
        .ok_or_else(invalid)?
        .iter()
        .map(|x| {
            x.as_str()
                .filter(|v| (1..=2048).contains(&v.len()))
                .ok_or_else(invalid)
        })
        .collect::<Result<BTreeSet<_>>>()?;
    let meta = req["metadata_only"] == true;
    if replay.is_some_and(|v| v > version || spec["replay"] != true || !ids.is_empty() || meta) {
        return Err(invalid());
    }
    let rows = s
        .store
        .source_records(
            &ws,
            &id,
            replay.unwrap_or(version),
            replay.is_none().then_some(&ids),
        )
        .await
        .map_err(|e| match e {
            StoreError::Conflict => Problem::new(
                StatusCode::CONFLICT,
                "source_dataset_version_changed",
                "Dataset version changed",
                "Retry against the latest version.",
            ),
            _ => e.into(),
        })?;
    let (mut records, next) = if replay.is_some() {
        let start = position(req["cursor"].as_str())?;
        let end = start.saturating_add(256).min(rows.len());
        (
            rows.get(start..end).ok_or_else(invalid)?.to_vec(),
            (end < rows.len()).then(|| cursor(end as u64)),
        )
    } else {
        (
            rows.into_iter()
                .filter(|r| r["id"].as_str().is_some_and(|id| ids.contains(id)))
                .collect(),
            None,
        )
    };
    if meta {
        for row in &mut records {
            if let Some(o) = row.as_object_mut() {
                o.remove("raw");
            }
        }
    }
    Ok(Json(json!({"records":records,"cursor":next})))
}
