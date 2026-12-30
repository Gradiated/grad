use super::{
    store::{self, Identity},
    Workspace,
};
use crate::{
    common::{self, List},
    datasets::{self, NewDataset, Push, Records},
    error::{Problem, Result},
    uploads::Upload,
};
use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub(super) fn routes() -> Router<Workspace> {
    Router::new()
        .route("/uploads", post(ticket))
        .route("/datasets", get(index).post(create))
        .route("/datasets/{name}", get(show).delete(remove))
        .route("/datasets/{name}/records", get(records).post(push))
        .route("/datasets/{name}/versions", get(versions))
        .route("/datasets/{name}/imports", post(import))
        .route("/imports", get(imports))
        .route("/imports/{id}", get(import_job))
}

async fn ticket(
    State(s): State<Workspace>,
    Json(req): Json<Upload>,
) -> Result<(StatusCode, Json<Value>)> {
    let (ticket, sha) = req.dataset_ticket("local")?;
    let (token, expires) = s.tickets.issue(ticket)?;
    Ok((
        StatusCode::CREATED,
        Json(
            json!({"method":"PUT","upload_id":sha,"url":format!("/uploads/{token}"),"expires_at":expires,"headers":{}}),
        ),
    ))
}

pub(super) async fn receive(
    State(s): State<Workspace>,
    Path(token): Path<String>,
    body: Body,
) -> Result<StatusCode> {
    let ticket = s.tickets.resolve(&token)?;
    let temp = s.uploads.stream(&ticket, body).await?;
    let _guard = s.staging.lock().await;
    s.uploads.publish(ticket, temp).await?;
    Ok(StatusCode::OK)
}

pub(super) async fn cleanup(s: &Workspace) {
    use std::time::Duration;
    loop {
        {
            // Serialize expiry with atomic publication of a new upload of the
            // same digest. Streaming and decoding stay outside this lock.
            let _guard = s.staging.lock().await;
            if let Err(e) = s
                .uploads
                .expire("local", Duration::from_secs(24 * 3600))
                .await
            {
                eprintln!("Cannot clean up local uploads. {e}");
            }
        }
        if let Err(e) = crate::uploads::Uploads::expire_files(
            &s.root.join("exports"),
            super::views::EXPORT_RETENTION + super::views::DOWNLOAD_LIFETIME,
            |name| name.starts_with("djob_"),
        )
        .await
        {
            eprintln!("Cannot clean up local exports. {e}");
        }
        tokio::time::sleep(Duration::from_secs(3600)).await;
    }
}

async fn index(State(s): State<Workspace>, Query(q): Query<List>) -> Result<Json<Value>> {
    s.db.transaction(move |db| store::list(db, "datasets", q).map(Json))
        .await
}

fn missing(name: &str) -> Problem {
    Problem::missing("dataset", "dataset_not_found", name)
}

pub(super) fn dataset(db: &Connection, name: &str) -> Result<Value> {
    db.query_row("SELECT body FROM datasets WHERE name=?", [name], |r| {
        r.get(0)
    })
    .optional()?
    .ok_or_else(|| missing(name))
}

async fn show(State(s): State<Workspace>, Path(name): Path<String>) -> Result<Json<Value>> {
    s.db.transaction(move |db| dataset(db, &name).map(Json))
        .await
}

fn insert(db: &Connection, name: &str, metadata: Value) -> Result<bool> {
    let now = store::now();
    let data = json!({
        "id":store::id("ds"),"workspace_id":"local","name":name,"version":0,
        "ready_version":0,"record_count":0,"metadata":metadata,"created_at":now,"updated_at":now
    });
    Ok(db.execute(
        "INSERT OR IGNORE INTO datasets VALUES(?,?)",
        params![name, data],
    )? == 1)
}

async fn create(
    State(s): State<Workspace>,
    headers: HeaderMap,
    Json(req): Json<NewDataset>,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    common::check_slug(&req.name)?;
    let identity = Identity::new(&headers, "dataset", &json!([req.name, req.metadata]))?;
    let (data, replayed) =
        s.db.write(identity, move |db| {
            if !insert(db, &req.name, req.metadata.into())? {
                return Err(Problem::new(
                    StatusCode::CONFLICT,
                    "dataset_exists",
                    "Dataset exists",
                    "Use another dataset name.",
                ));
            }
            dataset(db, &req.name)
        })
        .await?;
    Ok((
        StatusCode::CREATED,
        common::replay_headers(replayed),
        Json(data),
    ))
}

async fn remove(State(s): State<Workspace>, Path(name): Path<String>) -> Result<StatusCode> {
    s.db.transaction(move |db| {
        if db.query_row(
            "SELECT EXISTS(SELECT 1 FROM runs r JOIN datasets d ON d.body->>'id'=r.body->>'dataset_id' WHERE d.name=?)",
            [&name],
            |r| r.get::<_, bool>(0),
        )? {
            return Err(Problem::new(
                StatusCode::CONFLICT,
                "conflict",
                "Dataset in use",
                "A run references this dataset. Keep it for replay or choose a new dataset name.",
            ));
        }
        // Retain the key and digest. A late retry must not write to a
        // replacement dataset that happens to have the same name.
        db.execute(
            "UPDATE requests SET response='null' WHERE response->>'id' IN (
                SELECT id FROM imports WHERE body->>'dataset'=?1
                UNION ALL SELECT body->>'id' FROM datasets WHERE name=?1
             )",
            [&name],
        )?;
        let imports = db.execute("DELETE FROM imports WHERE body->>'dataset'=?", [&name])?;
        if db.execute("DELETE FROM datasets WHERE name=?", [&name])? == 0 && imports == 0 {
            return Err(missing(&name));
        }
        Ok(StatusCode::NO_CONTENT)
    })
    .await
}

pub(super) fn snapshot(db: &Connection, name: &str, version: u64) -> Result<Vec<Value>> {
    let mut statement =
        db.prepare("SELECT body FROM records WHERE dataset=? AND version<=? ORDER BY rowid")?;
    let rows = statement
        .query_map(params![name, version as i64], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    Ok(grad_store::merge_records(rows))
}

async fn records(
    State(s): State<Workspace>,
    Path(name): Path<String>,
    Query(q): Query<Records>,
) -> Result<Json<Value>> {
    let page = q.page()?;
    s.db.transaction(move |db| record_page(db, &name, page))
        .await
}

fn record_page(db: &Connection, name: &str, page: datasets::RecordPage) -> Result<Json<Value>> {
    let data = dataset(db, name)?;
    let id = data["id"].as_str().ok_or_else(Problem::internal)?;
    let latest = data["version"].as_u64().ok_or_else(Problem::internal)?;
    let version = page.version.unwrap_or(latest);
    if version > latest {
        return Err(missing(name));
    }
    // Each input yields at most one visible row. Equal counts prove no
    // overlay, replacement or hidden record must be folded across pages.
    let count: Option<i64> = db
        .query_row(
            "SELECT body->>'record_count' FROM versions WHERE dataset=? AND version=?",
            params![name, version as i64],
            |r| r.get(0),
        )
        .optional()?
        .flatten();
    let physical: i64 = db.query_row(
        "SELECT count(*) FROM records WHERE dataset=? AND version<=?",
        params![name, version as i64],
        |r| r.get(0),
    )?;
    if count != Some(physical) || page.id.is_some() {
        return page.slice_snapshot(name, id, version, snapshot(db, name, version)?);
    }
    let mut stmt = db.prepare(
        "SELECT body FROM records WHERE dataset=? AND version<=?
         ORDER BY version,rowid LIMIT ? OFFSET ?",
    )?;
    let rows = stmt
        .query_map(
            params![
                name,
                version as i64,
                page.limit as i64,
                page.start.min(physical as usize) as i64
            ],
            |r| r.get(0),
        )?
        .collect::<rusqlite::Result<_>>()?;
    page.response(
        name,
        id,
        version,
        physical as usize,
        grad_store::merge_records(rows),
    )
}

async fn versions(
    State(s): State<Workspace>,
    Path(name): Path<String>,
    Query(q): Query<List>,
) -> Result<Json<Value>> {
    s.db.transaction(move |db| {
        dataset(db, &name)?;
        let mut stmt =
            db.prepare("SELECT body FROM versions WHERE dataset=? ORDER BY version DESC")?;
        let rows = stmt
            .query_map([name], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?;
        store::page(
            rows,
            common::position(q.cursor.as_deref())?,
            q.limit.unwrap_or(50).min(200) as usize,
        )
        .map(Json)
    })
    .await
}

fn merge_metadata(data: &mut Value, metadata: Value) -> Result<()> {
    if let Value::Object(fields) = metadata {
        if !fields.is_empty() {
            data["metadata"]
                .as_object_mut()
                .ok_or_else(Problem::internal)?
                .extend(fields);
            data["updated_at"] = store::now().into();
        }
    }
    Ok(())
}

pub(super) fn append(
    db: &Connection,
    name: &str,
    metadata: Value,
    rows: Vec<Value>,
    job: Option<&str>,
) -> Result<Value> {
    publish(db, name, metadata, rows, job).map(|(data, _)| data)
}

pub(super) fn publish(
    db: &Connection,
    name: &str,
    metadata: Value,
    rows: Vec<Value>,
    job: Option<&str>,
) -> Result<(Value, Option<u64>)> {
    insert(db, name, json!({}))?;
    let mut data = dataset(db, name)?;
    merge_metadata(&mut data, metadata)?;
    let digest = hex::encode(Sha256::digest(
        serde_json::to_vec(&rows).map_err(|_| Problem::internal())?,
    ));
    if db.query_row(
        "SELECT EXISTS(SELECT 1 FROM versions WHERE dataset=? AND digest=? AND version=?)",
        params![name, digest, data["version"]],
        |r| r.get::<_, bool>(0),
    )? {
        db.execute(
            "UPDATE datasets SET body=? WHERE name=?",
            params![data, name],
        )?;
        return Ok((data, None));
    }
    let version = data["version"].as_u64().ok_or_else(Problem::internal)? + 1;
    let mut stmt = db.prepare("INSERT INTO records VALUES(?,?,?)")?;
    for (i, mut row) in rows.into_iter().enumerate() {
        if row.get("id").is_none() {
            let hash = hex::encode(Sha256::digest(format!("{digest}:{i}")));
            row["id"] = json!(format!("rec_{}", &hash[..16]));
        }
        stmt.execute(params![name, version as i64, row])?;
    }
    let count = snapshot(db, name, version)?.len() as u64;
    let now = store::now();
    let kind = if job.is_some() { "import" } else { "push" };
    let summary = json!({
        "version":version,"state":"ready","created_at":now,"ready_at":now,
        "record_count":count,"record_count_exact":true,"kind":kind,"job_id":job
    });
    db.execute(
        "INSERT INTO versions VALUES(?,?,?,?)",
        params![name, version as i64, digest, summary],
    )?;
    data["version"] = version.into();
    data["ready_version"] = version.into();
    data["record_count"] = count.into();
    data["updated_at"] = now.into();
    db.execute(
        "UPDATE datasets SET body=? WHERE name=?",
        params![data, name],
    )?;
    Ok((data, Some(version)))
}

async fn push(
    State(s): State<Workspace>,
    Path(name): Path<String>,
    headers: HeaderMap,
    Json(req): Json<Push>,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    common::check_slug(&name)?;
    let scope = format!("push:{name}");
    let (rows, identity) = match (req.records, req.upload_id, req.format.as_deref()) {
        (Some(rows), None, None) => {
            if !(1..=50_000).contains(&rows.len()) {
                return Err(Problem::invalid(
                    "Provide 1 to 50,000 inline records or a staged JSONL upload.",
                ));
            }
            let rows = datasets::validate(rows).await?;
            let identity = Identity::new(&headers, &scope, &(&rows, &req.metadata))?;
            (rows, identity)
        }
        (None, Some(sha), format) => {
            let identity = Identity::new(&headers, &scope, &(&sha, format, &req.metadata))?;
            if let Some(data) = s.db.replay(&identity).await? {
                return Ok(datasets::push_response(data, true));
            }
            let rows = s.uploads.read("local", &sha, format).await?;
            (datasets::validate(rows).await?, identity)
        }
        _ => return Err(Problem::invalid("Expected dataset records or an upload.")),
    };
    s.db.write(identity, move |db| {
        datasets::validate_dataset_rubric(&req.metadata)?;
        append(db, &name, req.metadata.into(), rows, None)
    })
    .await
    .map(|(data, replayed)| datasets::push_response(data, replayed))
}

async fn import(
    State(s): State<Workspace>,
    Path(name): Path<String>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    common::check_slug(&name)?;
    let scope = format!("import:{name}");
    let mut canonical = body.clone();
    canonical.sort_all_objects();
    let identity = Identity::new(&headers, &scope, &canonical)?;
    let replay = match s.db.replay(&identity).await {
        // Existing workspaces hashed the request in its original key order.
        Err(err) if err.code() == "idempotency_key_reused" => {
            s.db.replay(&Identity::new(&headers, &scope, &body)?)
                .await?
        }
        result => result?,
    };
    if let Some(job) = replay {
        return Ok((
            StatusCode::ACCEPTED,
            common::replay_headers(true),
            Json(job),
        ));
    }
    let metadata = body.get("metadata").cloned().unwrap_or_else(|| json!({}));
    datasets::validate_import_metadata(
        metadata
            .as_object()
            .ok_or_else(|| Problem::invalid("Expected dataset metadata to be an object."))?,
    )?;
    let source = &body["source"];
    let auto =
        matches!(body.get("connector"), None | Some(Value::Null)) || body["connector"] == "auto";
    if auto && source["kind"] == "hf" {
        let (job, replayed) =
            super::hf::enqueue(&s.db, identity, name, source.clone(), metadata).await?;
        s.imports.notify_one();
        return Ok((
            StatusCode::ACCEPTED,
            common::replay_headers(replayed),
            Json(job),
        ));
    }
    if source["kind"] != "upload" || !auto {
        return Err(Problem::unsupported(
            "Use automatic file or public Hugging Face imports locally. Other connectors require a hosted server.",
        ));
    }
    let sha = source["upload_id"].as_str().ok_or_else(|| {
        Problem::unsupported("Import a local file or use a hosted server for connected imports.")
    })?;
    let rows = datasets::validate_with(
        s.uploads
            .read("local", sha, source["format"].as_str())
            .await?,
        super::formats::normalize,
    )
    .await?;
    let (result, replayed) =
        s.db.write(identity, move |db| {
            let existing = db
                .query_row(
                    "SELECT i.body FROM imports i JOIN datasets d ON d.name=i.body->>'dataset'
             WHERE d.name=? AND i.body->>'dataset_id'=d.body->>'id'
             AND json_extract(i.body,'$.source.upload_id')=?",
                    params![name, body["source"]["upload_id"].as_str()],
                    |row| row.get::<_, Value>(0),
                )
                .optional()?;
            if let Some(job) = existing {
                let mut data = dataset(db, &name)?;
                merge_metadata(&mut data, metadata)?;
                db.execute(
                    "UPDATE datasets SET body=? WHERE name=?",
                    params![data, name],
                )?;
                return Ok(job);
            }
            let id = store::id("imp");
            let now = store::now();
            let count = rows.len();
            let data = append(db, &name, metadata, rows, Some(&id))?;
            let job = json!({
                "id":id,"workspace_id":"local","dataset":name,"dataset_id":data["id"],
                "status":"completed","source":body["source"],"connector":"auto",
                "attempt":1,"imported_count":count,"dropped_count":0,"detected_scores":[],
                "drop_reasons":[],"dataset_version":data["version"],
                "error":null,"created_at":now,"updated_at":now
            });
            db.execute("INSERT INTO imports VALUES(?,?)", params![id, job])?;
            Ok(job)
        })
        .await?;
    Ok((
        StatusCode::ACCEPTED,
        common::replay_headers(replayed),
        Json(result),
    ))
}

async fn imports(State(s): State<Workspace>, Query(q): Query<List>) -> Result<Json<Value>> {
    s.db.transaction(move |db| store::list(db, "imports", q).map(Json))
        .await
}

async fn import_job(State(s): State<Workspace>, Path(id): Path<String>) -> Result<Json<Value>> {
    s.db.transaction(move |db| {
        db.query_row("SELECT body FROM imports WHERE id=?", [&id], |r| r.get(0))
            .optional()?
            .map(Json)
            .ok_or_else(|| Problem::missing("import", "import_not_found", &id))
    })
    .await
}
