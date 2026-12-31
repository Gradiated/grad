//! Single-device FIFO. Only the directory owner can claim work. Notifications
//! are hints; SQLite is authoritative across shutdowns and cancellations.
use super::{datasets, runs, store, Workspace};
use crate::error::{Problem, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use std::process::Stdio;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::Command,
};

// Retry only the failed transaction. In particular, keep the completed
// trainer result until SQLite commits both the artifact and the run.
pub(super) async fn queue_transaction<T: Send + 'static>(
    store: &store::Store,
    operation: impl FnOnce(&Connection) -> Result<T> + Clone + Send + 'static,
) -> T {
    loop {
        match store.transaction(operation.clone()).await {
            Ok(value) => return value,
            Err(error) => {
                eprintln!(
                    "Local training queue paused. Retrying in 5s. {}",
                    error.detail()
                );
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            }
        }
    }
}

pub(super) async fn work(s: &Workspace) {
    // Don't silently repeat optimizer steps after a crash. Unclaimed runs
    // are still queued and will pin the same version on the next launch.
    queue_transaction(&s.db, |db| {
        db.execute(
            "UPDATE runs SET body=json_set(body,'$.status','failed','$.phase',NULL,'$.phase_since',NULL,
            '$.error','Local trainer interrupted.','$.finished_at',?1,'$.updated_at',?1)
            WHERE body->>'status'='running'",
            [store::now()],
        )?;
        Ok(())
    })
    .await;
    loop {
        let next = queue_transaction(&s.db, claim).await;
        let Some((id, run)) = next else {
            s.wake.notified().await;
            continue;
        };
        let result = run_until_cancelled(s, &id, run).await;
        queue_transaction(&s.db, move |db| finish(db, &id, result)).await;
    }
}

fn claim(db: &Connection) -> Result<Option<(String, Value)>> {
    let Some(mut run) = db
        .query_row(
            "SELECT body FROM runs WHERE body->>'status'='queued' ORDER BY rowid LIMIT 1",
            [],
            |row| row.get::<_, Value>(0),
        )
        .optional()?
    else {
        return Ok(None);
    };
    let id = run["id"].as_str().ok_or_else(Problem::internal)?.to_owned();
    // Include jobs queued before the workspace marker was introduced.
    run["local_workspace"] = true.into();
    run["status"] = "running".into();
    run["phase"] = "starting".into();
    run["phase_since"] = store::now().into();
    run["attempt"] = 1.into();
    runs::save(db, &id, &mut run)?;
    runs::event(db, &id, json!({"type":"phase","phase":"starting","step":0}))?;
    Ok(Some((id, run)))
}

async fn run_until_cancelled(s: &Workspace, id: &str, run: Value) -> Result<Value> {
    let cancelled = async {
        loop {
            s.wake.notified().await;
            let id = id.to_owned();
            if queue_transaction(&s.db, move |db| {
                Ok(runs::find(db, &id)?["status"] != "running")
            })
            .await
            {
                return;
            }
        }
    };
    tokio::select! {
        result = execute(s, id, run) => result,
        _ = cancelled => Err(Problem::invalid("Cancelled")),
    }
}

async fn execute(s: &Workspace, id: &str, run: Value) -> Result<Value> {
    let name = run["dataset_name"]
        .as_str()
        .ok_or_else(Problem::internal)?
        .to_owned();
    let version = run["dataset_version"]
        .as_u64()
        .ok_or_else(Problem::internal)?;
    let records =
        s.db.transaction(move |db| datasets::snapshot(db, &name, version))
            .await?;
    let dir = s.root.join("runs").join(id);
    let path = dir.join("records.json");
    let config = &run["resolved_config"];
    let request = json!({"action":"execute","run_id":id,"directory":dir,"records_path":path,"config":config,"report_result":true});
    let _snapshot = tokio::task::spawn_blocking(move || -> std::io::Result<_> {
        std::fs::create_dir_all(&dir)?;
        let file = std::fs::File::create_new(&path)?;
        let snapshot = tempfile::TempPath::try_from_path(path)?;
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer(&mut writer, &records)?;
        std::io::Write::flush(&mut writer)?;
        Ok(snapshot)
    })
    .await
    .map_err(|_| Problem::internal())?
    .map_err(|_| Problem::invalid("Cannot prepare the local trainer."))?;
    // Keep the write end alive until this future completes or is dropped.
    // The supervisor must survive the API long enough to reap the trainer.
    let mut supervisor = Command::new(s.supervisor.as_ref());
    // Group signals (including terminal Ctrl+C) must not kill the supervisor
    // before it sees the pipe close and reaps the trainer's process group.
    #[cfg(unix)]
    supervisor.process_group(0);
    let mut child = supervisor
        .arg("local-trainer")
        .env("GRAD_STORAGE_DIR", s.root.as_ref())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|_| Problem::invalid("Cannot launch the trainer supervisor. Run `grad ui --stop` to restart the workspace with the installed Grad version."))?;
    let mut owner = child.stdin.take().ok_or_else(Problem::internal)?;
    owner
        .write_all(format!("{request}\n").as_bytes())
        .await
        .map_err(|_| Problem::internal())?;
    let mut stdout = BufReader::new(child.stdout.take().ok_or_else(Problem::internal)?).lines();
    let mut result = None;
    while let Some(line) = stdout.next_line().await.map_err(|_| Problem::internal())? {
        let mut item: Value =
            serde_json::from_str(&line).map_err(|_| Problem::invalid("Invalid trainer output."))?;
        if let Some(value) = item.get_mut("result") {
            result = Some(value.take());
            continue;
        }
        let id = id.to_owned();
        let step = item["step"].as_u64().ok_or_else(Problem::internal)?;
        let running = queue_transaction(&s.db, move |db| {
            let mut run = runs::find(db, &id)?;
            if run["status"] != "running" {
                return Ok(false);
            }
            item["attempt"] = 1.into();
            item["timestamp"] = store::now().into();
            item["cost_usd"] = 0.into();
            runs::event(db, &id, json!({"type":"metric","step":step,"metric":item}))?;
            item["seq"] = db.last_insert_rowid().into();
            run["current_step"] = step.into();
            run["tokens_processed"] = item["tokens"].as_u64().unwrap_or_default().into();
            run["latest_metric"] = item;
            if run["phase"] != "training" {
                run["phase"] = "training".into();
                run["phase_since"] = store::now().into();
            }
            runs::save(db, &id, &mut run)?;
            Ok(true)
        })
        .await;
        if !running {
            return Err(Problem::invalid("Cancelled"));
        }
    }
    let status = child.wait().await.map_err(|_| Problem::internal())?;
    if !status.success() {
        return Err(Problem::invalid(format!(
            "Local trainer exited ({status}). Check the workspace log."
        )));
    }
    let mut result = result.ok_or_else(|| Problem::invalid("Trainer produced no bundle."))?;
    result["size_bytes"] =
        tokio::fs::metadata(s.root.join("runs").join(id).join("artifact.grad.tar.gz"))
            .await
            .map_err(|_| Problem::internal())?
            .len()
            .into();
    Ok(result)
}

fn finish(db: &Connection, id: &str, result: Result<Value>) -> Result<()> {
    let mut run = runs::find(db, id)?;
    if run["status"] != "running" {
        return Ok(());
    }
    let now = store::now();
    match result {
        Ok(bundle) => {
            let name = run["name"].as_str().ok_or_else(Problem::internal)?;
            let n = db.query_row(
                "SELECT count(*)+1 FROM artifacts WHERE body->>'name'=?",
                [name],
                |r| r.get::<_, i64>(0),
            )?;
            let version = format!("{}-{n}", &now[..10]);
            let artifact = format!("{name}@{version}");
            let data = json!({
                "id":artifact,"workspace_id":"local","name":name,"version":version,"run_id":id,
                "base_model":run["resolved_config"]["model"],"recipe_kind":run["recipe_kind"],
                "format":bundle["format"],"sha256":bundle["sha256"],"size_bytes":bundle["size_bytes"],
                "manifest":bundle["manifest"],"eval_report":bundle["eval_report"],"created_at":now,
                "provenance":{"source":"run","run_id":id,"project_id":run["project_id"]}
            });
            db.execute(
                "INSERT INTO artifacts VALUES(?,?,?)",
                params![artifact, id, data],
            )?;
            run["artifact_id"] = artifact.into();
            run["status"] = "completed".into();
            run["eval_report"] = bundle["eval_report"].clone();
        }
        Err(error) => {
            run["status"] = "failed".into();
            run["error"] = error.detail().into();
        }
    }
    run["phase"] = Value::Null;
    run["finished_at"] = now.into();
    runs::save(db, id, &mut run)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    #[tokio::test]
    async fn failed_commit_retries_the_completed_result() {
        let root = tempfile::tempdir().unwrap();
        let db = store::Store::open(root.path()).unwrap();
        db.transaction(|db| {
            db.execute(
                "INSERT INTO runs VALUES('run_test',?)",
                [json!({"id":"run_test","name":"tiny","status":"running"})],
            )?;
            Ok(())
        })
        .await
        .unwrap();

        let first = Arc::new(AtomicBool::new(true));
        let result = Ok(json!({"sha256":"completed"}));
        let commit = queue_transaction(&db, move |db| {
            finish(db, "run_test", result)?;
            // Roll back the first attempt after both writes.
            if first.swap(false, Ordering::Relaxed) {
                return Err(Problem::internal());
            }
            Ok(())
        });
        tokio::time::timeout(std::time::Duration::from_secs(15), commit)
            .await
            .unwrap();
        db.transaction(|db| {
            let run = runs::find(db, "run_test")?;
            assert_eq!(run["status"], "completed");
            let bundle: Value =
                db.query_row("SELECT body FROM artifacts WHERE run='run_test'", [], |r| {
                    r.get(0)
                })?;
            assert_eq!(bundle["id"], run["artifact_id"]);
            assert_eq!(bundle["sha256"], "completed");
            Ok(())
        })
        .await
        .unwrap();
    }
}
