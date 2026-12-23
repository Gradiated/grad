//! Run the same view operations over an immutable SQLite snapshot.
use super::{datasets, store, Workspace};
use crate::{
    common::check_slug,
    datasets::views::{render_records, Export, Filter},
    error::{Problem, Result},
};
use axum::{
    body::Body,
    extract::{Path, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use grad_store::{DatasetRecords, Objects, StoreError};
use serde_json::{json, Value};

pub(super) fn routes() -> Router<Workspace> {
    Router::new()
        .route("/datasets/{name}/render", post(render))
        .route("/datasets/{name}/filter", post(filter))
        .route("/datasets/{name}/exports", post(export))
        .route("/datasets/{name}/exports/{id}", get(get_export))
}

async fn read(s: &Workspace, name: String, version: Option<u64>) -> Result<DatasetRecords> {
    check_slug(&name)?;
    s.db.transaction(move |db| {
        let data = datasets::dataset(db, &name)?;
        let latest = data["version"].as_u64().ok_or_else(Problem::internal)?;
        let version = version.unwrap_or(latest);
        if version > latest {
            return Err(Problem::missing("dataset", "dataset_not_found", &name));
        }
        Ok(DatasetRecords {
            id: data["id"].as_str().ok_or_else(Problem::internal)?.into(),
            records: datasets::snapshot(db, &name, version)?,
            name,
            version,
        })
    })
    .await
}

async fn render(
    State(s): State<Workspace>,
    Path(name): Path<String>,
    Json(body): Json<Value>,
) -> Result<Json<Value>> {
    let ds = read(&s, name, None).await?;
    let catalog = grad_core::Catalog::configured(true, None).map_err(|_| Problem::internal())?;
    render_records(ds, body, &catalog, &catalog.public())
}

async fn filter(
    State(s): State<Workspace>,
    Path(name): Path<String>,
    Json(body): Json<Value>,
) -> Result<(StatusCode, Json<Value>)> {
    let input = Filter::parse(&body)?;
    let ds = read(&s, name, input.version).await?;
    let (target, view, rows) = tokio::task::spawn_blocking(move || input.apply(ds, body))
        .await
        .map_err(|_| Problem::internal())??;
    s.db.transaction(move |db| {
        let exists: bool = db.query_row(
            "SELECT EXISTS(SELECT 1 FROM datasets WHERE name=?)",
            [&target],
            |r| r.get(0),
        )?;
        if exists {
            let existing = datasets::dataset(db, &target)?;
            if existing["metadata"]["view"] != view {
                return Err(StoreError::Conflict.into());
            }
            return Ok((StatusCode::OK, Json(existing)));
        }
        let saved = datasets::append(db, &target, json!({"view":view}), rows, None)?;
        Ok((StatusCode::CREATED, Json(saved)))
    })
    .await
}

fn files(s: &Workspace) -> Objects {
    Objects::local(s.root.join("exports"))
}

async fn export(
    State(s): State<Workspace>,
    Path(name): Path<String>,
    Json(options): Json<Export>,
) -> Result<(StatusCode, Json<Value>)> {
    let format = options.format.as_deref().unwrap_or("jsonl");
    if !matches!(format, "jsonl" | "parquet") {
        return Err(Problem::invalid("Expected jsonl or parquet."));
    }
    let ds = read(&s, name, options.version).await?;
    let count = ds.records.len();
    let data = grad_store::encode_export(ds.records, format, options.include_raw).await?;
    let id = store::id("djob");
    let now = store::now();
    let manifest = json!({"id":id,"dataset":ds.name,"version":ds.version,"format":format,
        "include_raw":options.include_raw,"status":"completed","created_at":now,"finished_at":now,"error":null,
        "files":[{"rows":count,"bytes":data.len()}]});
    let storage = files(&s);
    storage.put(&id, data).await?;
    storage
        .put(&format!("{id}.json"), manifest.to_string().into_bytes())
        .await?;
    Ok((StatusCode::ACCEPTED, grant(&s, manifest)?))
}

fn grant(s: &Workspace, mut manifest: Value) -> Result<Json<Value>> {
    let id = manifest["id"].as_str().ok_or_else(Problem::internal)?;
    let (token, _) = s.exports.issue(id.to_owned())?;
    manifest["files"][0]["url"] = json!(format!("{}/exports/{token}", s.origin));
    Ok(Json(manifest))
}

async fn get_export(
    State(s): State<Workspace>,
    Path((name, id)): Path<(String, String)>,
) -> Result<Json<Value>> {
    let missing = || Problem::missing("export", "export_not_found", &id);
    if !id
        .strip_prefix("djob_")
        .is_some_and(|suffix| suffix.len() == 24 && suffix.bytes().all(|c| c.is_ascii_hexdigit()))
    {
        return Err(missing());
    }
    let bytes = files(&s)
        .get(&format!("{id}.json"))
        .await
        .map_err(|_| missing())?;
    let manifest: Value = serde_json::from_slice(&bytes).map_err(|_| Problem::internal())?;
    if manifest["dataset"] != name || manifest["id"] != id {
        return Err(missing());
    }
    grant(&s, manifest)
}

pub(super) async fn receive(State(s): State<Workspace>, Path(token): Path<String>) -> Result<Body> {
    let id = s.exports.resolve(&token)?;
    Ok(Body::from_stream(files(&s).stream(&id).await?))
}
