use std::{collections::HashSet, time::Duration};

use crate::{Store, StoreError};
use deadpool_postgres::{
    tokio_postgres::{error::SqlState, Client as PgClient, Error},
    Client,
};

struct Migration {
    version: &'static str,
    name: &'static str,
    sql: &'static str,
}

const MIGRATIONS: &[Migration] = include!(concat!(env!("OUT_DIR"), "/migrations.rs"));
// The exact lock and tracking table used by the existing grad-server replicas.
const MIGRATION_LOCK_KEY: i64 = 7_241_903_118;

impl Store {
    pub async fn pending_migrations(&self) -> Result<Vec<&'static str>, StoreError> {
        let client = self.client().await?;
        let exists: bool = client
            .query_one(
                "SELECT to_regclass('grad_schema_migrations') IS NOT NULL",
                &[],
            )
            .await?
            .try_get(0)?;
        let applied = if exists {
            versions(&client).await?
        } else {
            HashSet::new()
        };
        Ok(MIGRATIONS
            .iter()
            .map(|m| m.version)
            .filter(|v| !applied.contains(*v))
            .collect())
    }

    pub async fn migrate(&self) -> Result<Vec<&'static str>, StoreError> {
        // Detach this session from the pool. Dropping it, even on cancellation,
        // releases the advisory lock and discards all timeout overrides.
        let mut client = Client::take(self.client().await?);
        client.batch_execute(
            "SET statement_timeout = 0; SET idle_in_transaction_session_timeout = 0; SET lock_timeout = 0"
        ).await?;
        // A blocking SELECT would hold a snapshot while waiting for the
        // migrator, which must itself wait for old snapshots during CREATE
        // INDEX CONCURRENTLY. Release the snapshot between attempts.
        while !client
            .query_one("SELECT pg_try_advisory_lock($1)", &[&MIGRATION_LOCK_KEY])
            .await?
            .try_get::<_, bool>(0)?
        {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        client.batch_execute(
            "SET lock_timeout = 5000;
             CREATE TABLE IF NOT EXISTS grad_schema_migrations (
                version TEXT PRIMARY KEY, name TEXT NOT NULL, applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
             )"
        ).await?;
        let applied = versions(&client).await?;
        let mut ran = Vec::new();
        for migration in MIGRATIONS.iter().filter(|m| !applied.contains(m.version)) {
            for attempt in 1..=12 {
                match apply_one(&mut client, migration).await {
                    Ok(()) => break,
                    Err(e) if attempt < 12 && e.code() == Some(&SqlState::LOCK_NOT_AVAILABLE) => {
                        tokio::time::sleep(Duration::from_millis((250u64 << attempt).min(10_000)))
                            .await;
                    }
                    Err(e) => {
                        return Err(StoreError::Migration {
                            name: migration.name,
                            code: e.code().map_or("connection", |c| c.code()).to_owned(),
                        })
                    }
                }
            }
            ran.push(migration.version);
        }
        Ok(ran)
    }
}

async fn versions(client: &PgClient) -> Result<HashSet<String>, Error> {
    client
        .query("SELECT version FROM grad_schema_migrations", &[])
        .await?
        .into_iter()
        .map(|row| row.try_get(0))
        .collect()
}

async fn apply_one(client: &mut PgClient, migration: &Migration) -> Result<(), Error> {
    // A concurrent index build cannot run inside a transaction. The session
    // advisory lock still serializes migrations. A cancelled build can leave
    // an invalid index, and a crash before recording success can leave a valid one.
    let concurrent = migration.version == "0035";
    if concurrent {
        if client
            .query_opt(
                "SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid
             WHERE c.relname='grad_jobs_dataset_fold_history_idx'
               AND i.indrelid='grad_jobs'::regclass AND NOT i.indisvalid",
                &[],
            )
            .await?
            .is_some()
        {
            client
                .batch_execute("DROP INDEX CONCURRENTLY grad_jobs_dataset_fold_history_idx")
                .await?;
        }
        client.batch_execute(migration.sql).await?;
    }
    let tx = client.transaction().await?;
    if !concurrent {
        tx.batch_execute(migration.sql).await?;
    }
    tx.execute(
        "INSERT INTO grad_schema_migrations(version,name) VALUES ($1,$2)",
        &[&migration.version, &migration.name],
    )
    .await?;
    tx.commit().await
}
