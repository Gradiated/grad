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
        client
            .query_one("SELECT pg_advisory_lock($1)", &[&MIGRATION_LOCK_KEY])
            .await?;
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
    let tx = client.transaction().await?;
    tx.batch_execute(migration.sql).await?;
    tx.execute(
        "INSERT INTO grad_schema_migrations(version,name) VALUES ($1,$2)",
        &[&migration.version, &migration.name],
    )
    .await?;
    tx.commit().await
}
