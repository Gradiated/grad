//! Public Hub imports use the same reader as hosted Grad. Queue before starting
//! Python so a cold runtime install cannot outlive the client's POST timeout.
use super::{datasets, formats, jobs::queue_transaction, store, Workspace};
use crate::{
    datasets::{validate_record, validate_repo},
    error::{Problem, Result},
    executor::Trainer,
    uploads,
};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use std::{process::Stdio, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
};

pub(super) async fn enqueue(
    db: &store::Store,
    identity: store::Identity,
    name: String,
    mut source: Value,
    metadata: Value,
) -> Result<(Value, bool)> {
    validate_repo(&source)?;
    if source.get("integration").is_some() {
        return Err(Problem::unsupported(
            "Local imports support public Hugging Face datasets only. Use a hosted server for integrations.",
        ));
    }
    if source
        .get("limit")
        .is_some_and(|v| !matches!(v.as_u64(), Some(1..=10_000_000)))
    {
        return Err(Problem::invalid(
            "Expected a positive record limit up to 10,000,000.",
        ));
    }
    for (field, max) in [("split", 64), ("config", 128)] {
        if source
            .get(field)
            .is_some_and(|v| !v.as_str().is_some_and(|s| (1..=max).contains(&s.len())))
        {
            return Err(Problem::invalid(format!("Invalid Hugging Face {field}.")));
        }
    }
    const TARGETS: &[&str] = &[
        "messages",
        "system",
        "prompt",
        "completion",
        "input",
        "output",
        "chosen",
        "rejected",
        "answer",
        "expected_output",
        "tools",
        "query",
        "positive",
        "negatives",
        "scores",
        "label",
        "id",
        "group_id",
        "session_id",
    ];
    for field in ["columns", "metadata_columns"] {
        if source.get(field).is_some_and(|v| {
            !v.as_object().is_some_and(|m| {
                m.iter().all(|(key, value)| {
                    (field != "columns" || TARGETS.contains(&key.as_str())) && value.is_string()
                })
            })
        }) {
            return Err(Problem::invalid(format!("Invalid Hugging Face {field}.")));
        }
    }
    if source
        .get("keep_extra_metadata")
        .is_some_and(|v| !v.is_boolean())
    {
        return Err(Problem::invalid("Expected a boolean keep_extra_metadata."));
    }
    if source.get("split").is_none() {
        source["split"] = json!("train");
    }
    db.write(identity, move |db| {
        let id = store::id("imp");
        let now = store::now();
        let job = json!({
            "id":id,"workspace_id":"local","dataset":name,"dataset_metadata":metadata,
            "status":"queued","source":source,"connector":"auto",
            "attempt":0,"imported_count":0,"dropped_count":0,"detected_scores":[],
            "drop_reasons":[],"dataset_version":null,"error":null,"created_at":now,"updated_at":now
        });
        db.execute("INSERT INTO imports VALUES(?,?)", params![id, job])?;
        Ok(job)
    })
    .await
}

// One reader at a time. A restart can safely repeat an interrupted read:
// the version and the completed job are committed in the same transaction.
fn claim(db: &Connection) -> Result<Option<(String, Value)>> {
    Ok(db
        .query_row(
            "UPDATE imports SET body=json_set(body, '$.status', 'running',
             '$.attempt', json_extract(body, '$.attempt')+1, '$.updated_at', ?1)
         WHERE id=(
             SELECT id FROM imports WHERE json_extract(body, '$.source.kind')='hf'
             AND body->>'status' IN ('queued','running') ORDER BY rowid LIMIT 1
         ) RETURNING id, body",
            [store::now()],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?)
}

pub(super) async fn work(s: &Workspace) {
    loop {
        let Some((id, job)) = queue_transaction(&s.db, claim).await else {
            s.imports.notified().await;
            continue;
        };
        let result = tokio::time::timeout(Duration::from_secs(3600), read(s, &job["source"]))
            .await
            .unwrap_or_else(|_| Err(Problem::invalid("Hugging Face import timed out.")));
        let job_id = id.clone();
        let result = match result {
            Ok(rows) => {
                s.db.transaction(move |db| complete(db, &job_id, job, rows))
                    .await
            }
            Err(error) => Err(error),
        };
        if let Err(error) = result {
            queue_transaction(&s.db, move |db| {
                db.execute(
                    "UPDATE imports SET body=json_set(body, '$.status', 'failed',
                         '$.error', ?1, '$.updated_at', ?2) WHERE id=?3",
                    params![error.detail(), store::now(), id],
                )?;
                Ok(())
            })
            .await;
        }
    }
}

struct ImportRows {
    records: Vec<Value>,
    dropped: usize,
    reasons: Vec<String>,
}

fn complete(db: &Connection, id: &str, mut job: Value, batch: ImportRows) -> Result<()> {
    // Deleting a dataset also deletes its imports. Don't recreate it on late completion.
    if !db.query_row(
        "SELECT EXISTS(SELECT 1 FROM imports WHERE id=?)",
        [id],
        |row| row.get::<_, bool>(0),
    )? {
        return Ok(());
    }
    let metadata = job
        .as_object_mut()
        .and_then(|job| job.remove("dataset_metadata"))
        .ok_or_else(Problem::internal)?;
    let rows = batch.records;
    job["dropped_count"] = json!(batch.dropped);
    job["drop_reasons"] = json!(batch.reasons);
    if rows.is_empty() {
        job["status"] = json!("failed");
        job["error"] = json!("No usable Hugging Face records found.");
        job["updated_at"] = json!(store::now());
        db.execute("UPDATE imports SET body=? WHERE id=?", params![job, id])?;
        return Ok(());
    }
    let count = rows.len();
    let scores = rows
        .iter()
        .filter_map(|row| row["scores"].as_object())
        .flat_map(|scores| scores.keys())
        .collect::<std::collections::BTreeSet<_>>();
    job["detected_scores"] = json!(scores);
    let (data, version) = datasets::publish(
        db,
        job["dataset"].as_str().ok_or_else(Problem::internal)?,
        metadata,
        rows,
        Some(id),
    )?;
    job["dataset_id"] = data["id"].clone();
    job["dataset_version"] = json!(version);
    job["imported_count"] = json!(if version.is_some() { count } else { 0 });
    job["status"] = json!("completed");
    job["updated_at"] = json!(store::now());
    db.execute("UPDATE imports SET body=? WHERE id=?", params![job, id])?;
    Ok(())
}

async fn read(s: &Workspace, source: &Value) -> Result<ImportRows> {
    if ["GRAD_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"]
        .iter()
        .any(|key| {
            std::env::var(key).is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            })
        })
    {
        return Err(Problem::invalid(
            "Hugging Face imports require network access. Offline mode is on.",
        ));
    }
    let cache = s
        .root
        .parent()
        .ok_or_else(Problem::internal)?
        .join("runtime");
    let cmd = tokio::task::spawn_blocking(move || grad_runtime::hf_import_command(&cache))
        .await
        .map_err(|_| Problem::internal())?
        .map_err(|e| Problem::invalid(format!("Cannot prepare the Hugging Face reader: {e}")))?;
    let mut cmd = Command::from(cmd);
    #[cfg(unix)]
    cmd.process_group(0);
    let failed = |_: std::io::Error| {
        Problem::invalid("Cannot run the Hugging Face reader. Check the workspace log.")
    };
    let mut reader = Trainer(
        cmd.kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(failed)?,
    );
    let mut input = reader.0.stdin.take().unwrap();
    input
        .write_all(source.to_string().as_bytes())
        .await
        .map_err(failed)?;
    drop(input);
    let mut bytes = Vec::new();
    reader
        .0
        .stdout
        .take()
        .unwrap()
        .take(uploads::MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .await
        .map_err(failed)?;
    if bytes.len() as u64 > uploads::MAX_BYTES {
        return Err(Problem::invalid(
            "Local imports support up to 128 MiB. Use --limit to import fewer records.",
        ));
    }
    if !reader.0.wait().await.map_err(failed)?.success() {
        let detail = diagnostic(&bytes, b"ERROR ");
        return Err(Problem::invalid(detail.unwrap_or_else(|| {
            "Hugging Face import failed. Check the public dataset, split and workspace log.".into()
        })));
    }
    decode_import(bytes).await
}

/// The reader's last line, when it is tagged `ERROR ` or `WARNING ` instead of holding a row.
fn diagnostic(bytes: &[u8], tag: &[u8]) -> Option<String> {
    let line = bytes
        .split(|&b| b == b'\n')
        .rfind(|line| !line.is_empty())?;
    serde_json::from_slice(line.strip_prefix(tag)?).ok()
}

async fn decode_import(mut bytes: Vec<u8>) -> Result<ImportRows> {
    tokio::task::spawn_blocking(move || {
        let mut reasons = Vec::new();
        if let Some(warning) = diagnostic(&bytes, b"WARNING ") {
            let rows = bytes.trim_ascii_end().iter().rposition(|&b| b == b'\n');
            bytes.truncate(rows.map_or(0, |end| end + 1));
            reasons.push(warning);
        }
        let mut records = uploads::decode(bytes, "jsonl")?;
        let mut dropped = 0;
        for (index, row) in records.iter_mut().enumerate() {
            if let Some(reason) = row.as_str() {
                dropped += 1;
                if reasons.len() < 100 {
                    reasons.push(reason.to_owned());
                }
                continue;
            }
            formats::normalize(row);
            validate_record(row).map_err(|detail| {
                Problem::invalid(format!("Hugging Face row {index}: {detail}"))
            })?;
        }
        records.retain(|row| !row.is_string());
        Ok(ImportRows {
            records,
            dropped,
            reasons,
        })
    })
    .await
    .map_err(|_| Problem::internal())?
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderMap;

    #[test]
    fn only_a_tagged_fatal_diagnostic_explains_a_reader_failure() {
        assert_eq!(diagnostic(br#""row 0: no_messages""#, b"ERROR "), None);
        assert_eq!(
            diagnostic(br#"ERROR "row 1: cannot encode""#, b"ERROR ").as_deref(),
            Some("row 1: cannot encode")
        );
    }

    #[tokio::test]
    async fn validation_uses_the_original_zero_based_hub_row() {
        let payload = br#""row 0: no_messages"
"row 1: no_messages"
{"prompt":"Hi","group_id":[]}
"#;
        let error = decode_import(payload.to_vec()).await.err().unwrap();
        assert!(error.detail().contains("Hugging Face row 2:"));
    }

    #[tokio::test]
    async fn a_tagged_warning_is_reported_without_dropping_a_row() {
        let payload = br#"{"prompt":"Hi"}
"row 1: no_messages"
WARNING "ignored columns: 'context'"
"#;
        let batch = decode_import(payload.to_vec()).await.unwrap();
        assert_eq!(batch.records, [json!({"prompt":"Hi"})]);
        assert_eq!(batch.dropped, 1);
        assert_eq!(
            batch.reasons,
            ["ignored columns: 'context'", "row 1: no_messages"]
        );
    }

    #[tokio::test]
    async fn all_skipped_rows_keep_bounded_diagnostics_without_publishing() {
        let dir = tempfile::tempdir().unwrap();
        let db = store::Store::open(dir.path()).unwrap();
        let batch = decode_import(b"\"row: no_messages\"\n".repeat(101))
            .await
            .unwrap();
        db.transaction(move |db| {
            let job = json!({"dataset":"empty","dataset_metadata":{}});
            db.execute("INSERT INTO imports VALUES('empty',?)", [&job])?;
            complete(db, "empty", job, batch)?;
            let result: Value =
                db.query_row("SELECT body FROM imports WHERE id='empty'", [], |r| {
                    r.get(0)
                })?;
            assert_eq!(result["status"], "failed");
            assert_eq!(result["dropped_count"], 101);
            assert_eq!(result["drop_reasons"].as_array().unwrap().len(), 100);
            assert_eq!(
                db.query_row("SELECT COUNT(*) FROM datasets", [], |r| r.get::<_, i64>(0))?,
                0
            );
            Ok(())
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn interrupted_import_resumes_and_commits_one_version() {
        let dir = tempfile::tempdir().unwrap();
        let db = store::Store::open(dir.path()).unwrap();
        let source = json!({"kind":"hf","repo":"org/chat","limit":1});
        let mut headers = HeaderMap::new();
        headers.insert("idempotency-key", "test-hf".parse().unwrap());
        let submit = || {
            enqueue(
                &db,
                store::Identity::new(&headers, "import:chat", &source).unwrap(),
                "chat".into(),
                source.clone(),
                json!({"origin":"test"}),
            )
        };
        let (queued, replayed) = submit().await.unwrap();
        assert!(!replayed);
        assert_eq!(queued["status"], "queued");
        assert_eq!(queued["source"]["split"], "train");
        let (id, _) = db.transaction(claim).await.unwrap().unwrap();
        let (again, job) = db.transaction(claim).await.unwrap().unwrap();
        assert_eq!(again, id);
        assert_eq!(job["attempt"], 2);
        let payload = br#"{"prompt":"Hi","completion":"Hello","scores":{"label":1}}
"row 1: grad_trajectories:no_messages"
"#;
        let rows = decode_import(payload.to_vec()).await.unwrap();
        let repeated_rows = decode_import(payload.to_vec()).await.unwrap();
        db.transaction(move |db| {
            complete(db, &id, job.clone(), rows)?;
            let result = |id: &str| {
                db.query_row("SELECT body FROM imports WHERE id=?", [id], |r| {
                    r.get::<_, Value>(0)
                })
            };
            let first = result(&id)?;
            assert_eq!(first["detected_scores"], json!(["label"]));
            assert_eq!(first["imported_count"], 1);
            assert_eq!(first["dataset_version"], 1);
            assert_eq!(first["dropped_count"], 1);
            assert_eq!(
                first["drop_reasons"],
                json!(["row 1: grad_trajectories:no_messages"])
            );

            let mut next = job;
            next["id"] = json!("second");
            db.execute("INSERT INTO imports VALUES('second',?)", [&next])?;
            complete(db, "second", next, repeated_rows)?;
            let repeated = result("second")?;
            assert_eq!(repeated["imported_count"], 0);
            assert_eq!(repeated["dataset_version"], Value::Null);
            Ok(())
        })
        .await
        .unwrap();
        assert!(submit().await.unwrap().1);
        assert!(db.transaction(claim).await.unwrap().is_none());
        let data = db
            .transaction(|db| datasets::dataset(db, "chat"))
            .await
            .unwrap();
        assert_eq!(data["ready_version"], 1);
        assert_eq!(data["record_count"], 1);
        assert_eq!(data["metadata"]["origin"], "test");
    }
}
