use std::collections::BTreeSet;

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    Extension, Json,
};
use grad_store::{Store, StoreError};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;

use crate::{
    common::{check_slug, cursor, idempotency, position, List},
    error::{Problem, Result},
    tickets::timestamp,
    AppState, Principal,
};

pub(super) async fn list(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(query): Query<List>,
) -> Result<Json<Value>> {
    Ok(Json(
        state
            .store
            .datasets(user.require("datasets:read")?, &query.query()?)
            .await?,
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NewDataset {
    name: String,
    #[serde(default)]
    metadata: Map<String, Value>,
}

pub(super) async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(body): Json<NewDataset>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("datasets:write")?;
    check_slug(&body.name)?;
    let dataset = state
        .store
        .create_dataset(ws, &body.name, &Value::Object(body.metadata))
        .await?;
    Ok((StatusCode::CREATED, Json(dataset)))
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
    Ok(Json(
        state
            .store
            .dataset(ws, &name)
            .await?
            .ok_or_else(|| missing(&name))?,
    ))
}

#[derive(Deserialize)]
pub(super) struct Records {
    version: Option<u64>,
    id: Option<String>,
    cursor: Option<String>,
    limit: Option<usize>,
    #[serde(default)]
    include_raw: bool,
}

pub(super) async fn records(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    Query(q): Query<Records>,
) -> Result<Json<Value>> {
    let ws = user.require("datasets:read")?;
    check_slug(&name)?;
    if q.id.is_some() && q.cursor.is_some() {
        return Err(Problem::invalid("Pass either id or cursor, not both."));
    }
    let start = position(q.cursor.as_deref())?;
    let limit = q.limit.unwrap_or(100).min(1000);
    if limit == 0 {
        return Err(Problem::invalid("limit must be positive."));
    }
    let dataset = state
        .store
        .dataset_records(ws, &name, q.version)
        .await?
        .ok_or_else(|| missing(&name))?;
    let mut records = dataset.records;
    if let Some(id) = q.id {
        records.retain(|record| record["id"] == id);
    }
    let total = records.len();
    let mut page: Vec<_> = records.into_iter().skip(start).take(limit).collect();
    if !q.include_raw {
        for record in &mut page {
            if let Some(fields) = record.as_object_mut() {
                fields.remove("raw");
            }
        }
    }
    let next = start.saturating_add(page.len());
    Ok(Json(
        json!({"dataset":dataset.name,"version":dataset.version,"total":total,"data":page,
        "next_cursor":(next<total).then(||cursor(next as u64))}),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Push {
    records: Option<Vec<Value>>,
    upload_id: Option<String>,
    format: Option<String>,
    #[serde(default)]
    metadata: Map<String, Value>,
}

pub(super) async fn push(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    headers: HeaderMap,
    Json(body): Json<Push>,
) -> Result<Json<Value>> {
    let ws = user.require("datasets:write")?;
    check_slug(&name)?;
    let key = idempotency(&headers)?;
    let records = match (body.records, body.upload_id, body.format.as_deref()) {
        (Some(records), None, None) if records.len() <= 50_000 => records,
        (None, Some(sha), fmt @ (None | Some("jsonl" | "jsonl.gz"))) => {
            state.uploads.read(ws, &sha, fmt).await?
        }
        _ => {
            return Err(Problem::invalid(
                "Provide 1 to 50,000 inline records or a staged JSONL upload.",
            ))
        }
    };
    let records = validate(records).await?;
    ensure_dataset(&state.store, ws, &name, body.metadata).await?;
    Ok(Json(
        state.store.append_records(ws, &name, &records, key).await?,
    ))
}

async fn validate(mut records: Vec<Value>) -> Result<Vec<Value>> {
    if records.is_empty() || records.len() > 200_000 {
        return Err(Problem::invalid("Provide 1 to 200,000 records."));
    }
    tokio::task::spawn_blocking(move || {
        for (i, record) in records.iter_mut().enumerate() {
            if let Some(scores) = record.get_mut("scores").and_then(Value::as_object_mut) {
                for score in scores.values_mut() {
                    if let Some(boolean) = score.as_bool() {
                        *score = Value::from(u8::from(boolean));
                    }
                }
            }
            grad_core::validate_record(record)
                .map_err(|detail| Problem::invalid(format!("Record {}: {detail}", i + 1)))?;
        }
        Ok(records)
    })
    .await
    .map_err(|_| Problem::internal())?
}

async fn ensure_dataset(
    store: &Store,
    ws: &str,
    name: &str,
    metadata: Map<String, Value>,
) -> Result<()> {
    if store.dataset(ws, name).await?.is_some() {
        if !metadata.is_empty() {
            return Err(Problem::unsupported(
                "Metadata updates on existing datasets are unavailable.",
            ));
        }
        return Ok(());
    }
    let empty = metadata.is_empty();
    match store
        .create_dataset(ws, name, &Value::Object(metadata))
        .await
    {
        Ok(_) => Ok(()),
        // A concurrent implicit create won the race.
        Err(StoreError::Conflict) if empty => Ok(()),
        Err(e) => Err(e.into()),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Import {
    connector: Option<String>,
    source: Value,
}

pub(super) async fn import(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    Json(body): Json<Import>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("datasets:write")?;
    check_slug(&name)?;
    let connector = body.connector.as_deref().unwrap_or("auto");
    if body.source["kind"] != "upload"
        || !matches!(
            connector,
            "auto" | "grad_trajectories" | "openai_chat" | "gradiated"
        )
    {
        return Err(Problem::unsupported(
            "Import a local file containing Grad or chat records.",
        ));
    }
    let sha = body.source["upload_id"]
        .as_str()
        .ok_or_else(|| Problem::invalid("An upload_id is required."))?;
    let format = body.source["format"].as_str().unwrap_or("auto");
    let digest = hex::encode(Sha256::digest(
        serde_json::to_vec(&(ws, &name, sha)).unwrap(),
    ));
    let id = format!("imp_{}", &digest[..24]);
    if let Some(existing) = state.store.import(ws, &id).await? {
        return Ok((StatusCode::ACCEPTED, Json(existing)));
    }
    let records = validate(state.uploads.read(ws, sha, Some(format)).await?).await?;
    let scores: BTreeSet<_> = records
        .iter()
        .filter_map(|row| row["scores"].as_object())
        .flat_map(|s| s.keys())
        .collect();
    ensure_dataset(&state.store, ws, &name, Map::new()).await?;
    let dataset = state
        .store
        .append_records(ws, &name, &records, Some(&id))
        .await?;
    let now = timestamp(OffsetDateTime::now_utc())?;
    let job = json!({
        "id":id,"workspace_id":ws,"dataset":name,"status":"completed",
        "source":{"kind":"upload","sha256":sha,"format":format},"connector":connector,
        "attempt":1,"imported_count":records.len(),"dropped_count":0,"detected_scores":scores,"drop_reasons":[],
        "dataset_version":dataset["version"],"error":null,"created_at":now,"updated_at":now,
    });
    state.store.save_import(ws, &job).await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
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
            .import(user.require("datasets:read")?, &id)
            .await?
            .ok_or_else(|| Problem::missing("import", "import_not_found", &id))?,
    ))
}
