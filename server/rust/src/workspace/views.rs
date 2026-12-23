//! Run the same view operations over an immutable SQLite snapshot.
use super::{datasets, store, Workspace};
use crate::{
    common::{check_slug, replay_headers},
    datasets::views::{render_records, Export, Filter},
    error::{Problem, Result},
};
use axum::{
    body::Body,
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use grad_store::{DatasetRecords, Objects, StoreError};
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::Duration;

pub(super) const EXPORT_RETENTION: Duration = Duration::from_secs(24 * 3600);
pub(super) const DOWNLOAD_LIFETIME: Duration = Duration::from_secs(3600);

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
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    body.sort_all_objects();
    let identity = store::Identity::new(&headers, &format!("export:{name}"), &body)?;
    // Bound snapshot memory and avoid encoding a second full copy for a
    // concurrent retry. Ordinary workspace reads and writes stay independent.
    let _guard = s.export_lock.lock().await;
    if let Some(saved) = s.db.replay(&identity).await? {
        return Ok((
            StatusCode::ACCEPTED,
            replay_headers(true),
            grant(&s, saved).await?,
        ));
    }
    let options: Export = serde_json::from_value(body)
        .map_err(|_| Problem::invalid("Invalid dataset export options."))?;
    let format = options.format.as_deref().unwrap_or("jsonl");
    if !matches!(format, "jsonl" | "parquet") {
        return Err(Problem::invalid("Expected jsonl or parquet."));
    }
    let ds = read(&s, name, options.version).await?;
    let count = ds.records.len();
    let data = grad_store::encode_export(ds.records, format, options.include_raw).await?;
    let id = store::id("djob");
    let now = store::now();
    let manifest = json!({"id":id,"dataset":ds.name,"dataset_id":ds.id,"version":ds.version,"format":format,
        "include_raw":options.include_raw,"status":"completed","created_at":now,"finished_at":now,"error":null,
        "files":[{"rows":count,"bytes":data.len()}]});
    let storage = files(&s);
    storage.put(&id, data).await?;
    storage
        .put(&format!("{id}.json"), manifest.to_string().into_bytes())
        .await?;
    let (saved, replayed) = s.db.write(identity, move |_| Ok(manifest)).await?;
    Ok((
        StatusCode::ACCEPTED,
        replay_headers(replayed),
        grant(&s, saved).await?,
    ))
}

// Both the stored manifest and issued tickets refer to one dataset incarnation.
// A name can be reused while a download URL or an idempotency key is still live.
#[derive(Clone, Deserialize)]
pub(super) struct ExportFile {
    id: String,
    dataset: String,
    dataset_id: String,
}

impl ExportFile {
    async fn check(&self, s: &Workspace) -> Result<()> {
        let name = self.dataset.clone();
        let dataset_id = self.dataset_id.clone();
        s.db.transaction(move |db| {
            let original: bool = db.query_row(
                "SELECT EXISTS(SELECT 1 FROM datasets WHERE name=?1 AND body->>'id'=?2)",
                [&name, &dataset_id],
                |r| r.get(0),
            )?;
            if !original {
                return Err(Problem::new(
                    StatusCode::GONE,
                    "dataset_deleted",
                    "Dataset deleted",
                    "The original dataset was deleted. Create a new export.",
                ));
            }
            Ok(())
        })
        .await
    }
}

async fn grant(s: &Workspace, mut manifest: Value) -> Result<Json<Value>> {
    // A name alone cannot identify the original dataset after deletion.
    if manifest.get("dataset_id").is_none() {
        return Err(Problem::new(
            StatusCode::GONE,
            "export_expired",
            "Export expired",
            "The original dataset cannot be verified. Create a new export.",
        ));
    }
    let file = ExportFile::deserialize(&manifest).map_err(|_| Problem::internal())?;
    file.check(s).await?;
    manifest
        .as_object_mut()
        .ok_or_else(Problem::internal)?
        .remove("dataset_id");
    let created = time::OffsetDateTime::parse(
        manifest["created_at"]
            .as_str()
            .ok_or_else(Problem::internal)?,
        &time::format_description::well_known::Rfc3339,
    )
    .map_err(|_| Problem::internal())?;
    // Cleanup leaves an extra hour for the last download grant.
    if time::OffsetDateTime::now_utc() >= created + EXPORT_RETENTION {
        return Err(Problem::new(
            StatusCode::GONE,
            "export_expired",
            "Export expired",
            "Create a new export.",
        ));
    }
    let (token, _) = s.exports.issue_for(file, DOWNLOAD_LIFETIME)?;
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
    grant(&s, manifest).await
}

pub(super) async fn receive(State(s): State<Workspace>, Path(token): Path<String>) -> Result<Body> {
    let file = s.exports.resolve(&token)?;
    file.check(&s).await?;
    Ok(Body::from_stream(files(&s).stream(&file.id).await?))
}
