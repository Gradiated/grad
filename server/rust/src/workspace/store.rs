//! One connection owned by this machine's workspace. Transactions contain
//! only synchronous SQLite work. Neither HTTP nor training holds a DB lock.
use crate::{
    common,
    error::{Problem, Result},
};
use axum::http::HeaderMap;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    sync::{Arc, Mutex},
};

#[derive(Clone)]
pub(super) struct Store(Arc<Mutex<Connection>>);

impl From<rusqlite::Error> for Problem {
    fn from(error: rusqlite::Error) -> Self {
        use axum::http::StatusCode;
        use rusqlite::ErrorCode::*;
        match error.sqlite_error_code() {
            Some(DatabaseBusy | DatabaseLocked) => Self::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "workspace_busy",
                "Workspace busy",
                "SQLite is locked. Finish other writes and retry.",
            )
            .retry_after(Some(1)),
            Some(DiskFull) => Self::new(
                StatusCode::INSUFFICIENT_STORAGE,
                "workspace_full",
                "Workspace storage full",
                "Free disk space or increase the workspace quota and retry.",
            ),
            Some(SystemIoFailure) => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "workspace_io",
                "Workspace I/O error",
                "Check available storage, file limits and filesystem permissions.",
            ),
            _ => Self::internal(),
        }
    }
}

impl Store {
    pub fn open(root: &Path) -> Result<Self> {
        let mut db = Connection::open(root.join("workspace.sqlite3"))?;
        db.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA foreign_keys=ON;",
        )?;
        let tx = db.transaction()?;
        let version = tx.pragma_query_value(None, "user_version", |row| row.get::<_, u32>(0))?;
        let migrations = [
            include_str!("schema.sql"),
            include_str!("restore_versions.sql"),
        ];
        let pending = migrations
            .get(version as usize..)
            .ok_or_else(|| Problem::unsupported("This workspace needs a newer Grad version."))?;
        for migration in pending {
            tx.execute_batch(migration)?;
        }
        tx.commit()?;
        Ok(Self(Arc::new(Mutex::new(db))))
    }

    pub async fn transaction<T: Send + 'static>(
        &self,
        work: impl FnOnce(&Connection) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let db = self.0.clone();
        tokio::task::spawn_blocking(move || {
            let mut db = db.lock().map_err(|_| Problem::internal())?;
            let tx = db.transaction()?;
            let result = work(&tx)?;
            tx.commit()?;
            Ok(result)
        })
        .await
        .map_err(|_| Problem::internal())?
    }

    // Staged inputs may expire after commit. Check before reading them, then
    // check again in write() to serialize concurrent submissions of one key.
    pub async fn replay(&self, identity: &Identity) -> Result<Option<Value>> {
        let Some((key, digest)) = identity.0.clone() else {
            return Ok(None);
        };
        self.transaction(move |db| replay(db, &key, &digest)).await
    }

    pub async fn write(
        &self,
        identity: Identity,
        work: impl FnOnce(&Connection) -> Result<Value> + Send + 'static,
    ) -> Result<(Value, bool)> {
        self.transaction(move |db| identity.write(db, work)).await
    }
}

fn replay(db: &Connection, key: &str, digest: &str) -> Result<Option<Value>> {
    let saved = db
        .query_row(
            "SELECT digest,response FROM requests WHERE key=?1",
            [key],
            |r| Ok((r.get::<_, String>(0)?, r.get(1)?)),
        )
        .optional()?;
    match saved {
        None => Ok(None),
        Some((original, Value::Null)) if original == digest => {
            Err(grad_store::StoreError::DatasetDeleted.into())
        }
        Some((original, value)) if original == digest => Ok(Some(value)),
        Some(_) => Err(grad_store::StoreError::IdempotencyReused.into()),
    }
}

pub(super) struct Identity(Option<(String, String)>);
impl Identity {
    pub fn new(headers: &HeaderMap, scope: &str, body: &impl serde::Serialize) -> Result<Self> {
        let Some(key) = common::idempotency(headers)? else {
            return Ok(Self(None));
        };
        let mut digest = Sha256::new().chain_update(scope).chain_update([0]);
        serde_json::to_writer(&mut digest, body).map_err(|_| Problem::internal())?;
        Ok(Self(Some((key.to_owned(), hex::encode(digest.finalize())))))
    }

    pub fn replay(&self, db: &Connection) -> Result<Option<Value>> {
        match &self.0 {
            Some((key, digest)) => replay(db, key, digest),
            None => Ok(None),
        }
    }

    // Called inside a Store transaction so the caller can also read the
    // current state of a replayed resource before releasing the connection.
    pub fn write(
        self,
        db: &Connection,
        work: impl FnOnce(&Connection) -> Result<Value>,
    ) -> Result<(Value, bool)> {
        let Some((key, digest)) = self.0 else {
            return Ok((work(db)?, false));
        };
        if let Some(value) = replay(db, &key, &digest)? {
            return Ok((value, true));
        }
        let value = work(db)?;
        db.execute(
            "INSERT INTO requests VALUES(?,?,?)",
            params![key, digest, value],
        )?;
        Ok((value, false))
    }
}

pub(super) fn id(prefix: &str) -> String {
    format!(
        "{prefix}_{}",
        &uuid::Uuid::new_v4().simple().to_string()[..24]
    )
}

pub(super) fn now() -> String {
    time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .expect("current time")
}

pub(super) fn page(data: Vec<Value>, offset: usize, limit: usize) -> Result<Value> {
    if limit == 0 {
        return Err(Problem::invalid("limit must be positive."));
    }
    let total = data.len();
    let end = offset.saturating_add(limit);
    Ok(
        json!({"data":data.into_iter().skip(offset).take(limit).collect::<Vec<_>>(),
        "next_cursor":(end<total).then(||common::cursor(end as u64)), "total":total}),
    )
}

pub(super) fn list(db: &Connection, table: &'static str, query: common::List) -> Result<Value> {
    let name = query.name.clone();
    let dataset = query.dataset.clone().filter(|_| table == "imports");
    let filter = query.run_query()?;
    let limit = filter.limit as usize;
    if limit == 0 {
        return Err(Problem::invalid("limit must be positive."));
    }
    let offset = common::position(filter.cursor.as_deref())?;
    let mut statement = db.prepare(&format!(
        "SELECT body FROM {table}
         WHERE (?1 IS NULL OR body->>'project_id'=?1)
         AND (?2='[]' OR body->>'status' IN (SELECT value FROM json_each(?2)))
         AND (?3='' OR instr(lower(body->>'name'),?3) OR body->>'id'=?3)
         AND (?4 IS NULL OR body->>'name'=?4)
         AND (?5 IS NULL OR body->>'dataset'=?5)
         ORDER BY rowid DESC LIMIT ?6 OFFSET ?7"
    ))?;
    let args = params![
        filter.project_id,
        json!(filter.status),
        filter.q.unwrap_or_default().to_lowercase(),
        name,
        dataset,
        filter.limit + 1,
        i64::try_from(offset).map_err(|_| grad_store::StoreError::InvalidCursor)?
    ];
    let mut data = statement
        .query_map(args, |r| r.get::<_, Value>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let next = (data.len() > limit).then(|| common::cursor((offset + limit) as u64));
    data.truncate(limit);
    Ok(json!({"data":data,"next_cursor":next}))
}

// A local database belongs to exactly one authenticated workspace.
impl crate::projects::Projects for Store {
    async fn list(&self, _ws: &str, name: Option<&str>) -> Result<Vec<Value>> {
        let name = name.map(str::to_owned);
        self.transaction(move |db| {
            let mut query = db.prepare(
                "SELECT id,name FROM projects WHERE ?1 IS NULL OR name=?1 ORDER BY name",
            )?;
            let rows = query
                .query_map([name], |r| {
                    Ok(json!({"id":r.get::<_,String>(0)?,"name":r.get::<_,String>(1)?}))
                })?
                .collect::<rusqlite::Result<_>>()?;
            Ok(rows)
        })
        .await
    }
    async fn create(&self, _ws: &str, name: &str) -> Result<Option<Value>> {
        let name = name.to_owned();
        self.transaction(move |db| {
            let id = id("prj");
            let inserted = db.execute(
                "INSERT OR IGNORE INTO projects VALUES(?,?)",
                params![id, name],
            )?;
            Ok((inserted == 1).then(|| json!({"id":id,"name":name})))
        })
        .await
    }
    async fn move_run(&self, _ws: &str, run: &str, project: &str) -> Result<bool> {
        let args = [project.to_owned(), run.to_owned()];
        self.transaction(move |db| {
            let rows = db.execute(
                "UPDATE runs SET body=json_set(body,'$.project_id',?) WHERE id=?",
                args,
            )?;
            Ok(rows == 1)
        })
        .await
    }
}
