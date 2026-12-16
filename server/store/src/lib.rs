//! The shared PostgreSQL schema, for both managed and user-supplied databases.
pub mod billing;
pub mod checkpoints;
pub mod control;
mod environments;
mod ephemeral;
pub use ephemeral::Updates;
pub mod evals;
pub mod internal;
mod limits;
mod maintenance;
pub use maintenance::{JobPolicy, Sweep};
mod media;
pub mod metrics;
mod placement;
pub use limits::QueueLimits;
pub use placement::{WorkerCapabilities, WorkerClaim};
mod objects;
pub mod queue;
mod segments;
pub mod sources;
pub mod trainers;
pub use segments::{decode as decode_segment, decode_fold_segment, parquet_rows, FoldOverlay};
mod imports;
pub use imports::benchmark;
pub use objects::{workspace_key, Objects, SignedUpload};
mod artifacts;
mod blobs;
mod connection;
mod datasets;
mod events;
mod jobs;
mod migrations;
mod page;
mod runs;

pub use datasets::DatasetRecords;
use deadpool_postgres::{tokio_postgres, Client, Pool};
pub use jobs::Claim;
pub use page::RunQuery;
use serde_json::Value;
use std::path::PathBuf;
use thiserror::Error;

/// No connection strings, SQL parameter values or server error details in diagnostics.
#[derive(Debug, Error)]
pub enum StoreError {
    #[error("invalid PostgreSQL connection settings")]
    Configuration,
    #[error("cannot load PostgreSQL TLS certificates")]
    Tls,
    #[error("invalid Valkey connection settings")]
    ValkeyConfiguration,
    #[error("Valkey connection unavailable")]
    Valkey,
    #[error("PostgreSQL connection unavailable")]
    Unavailable,
    #[error("PostgreSQL query failed (SQLSTATE {0})")]
    Query(String),
    #[error("migration {name} failed (SQLSTATE {code})")]
    Migration { name: &'static str, code: String },
    #[error("the database has pending migrations")]
    PendingMigrations,
    #[error("the pagination cursor is malformed")]
    InvalidCursor,
    #[error("invalid run list filter")]
    InvalidFilter,
    #[error("the requested resource does not exist")]
    NotFound,
    #[error("workspace queue limit reached ({limit})")]
    QueueLimit { limit: i32 },
    #[error("the dataset changed while the provider sync ran")]
    SourceDatasetChanged,
    #[error("the source no longer owns this sync")]
    SourceRemoved,
    #[error("the operation conflicts with current state")]
    Conflict,
    #[error("idempotency key already used with a different request")]
    IdempotencyReused,
    #[error("unsupported storage operation")]
    Unsupported,
    #[error("local blob storage unavailable or corrupt")]
    Storage,
    #[error("unexpected Grad database record")]
    InvalidRecord,
}

impl From<tokio_postgres::Error> for StoreError {
    fn from(error: tokio_postgres::Error) -> Self {
        match error.code() {
            Some(code) => Self::Query(code.code().to_owned()),
            None if error.is_closed() => Self::Unavailable,
            None => Self::InvalidRecord,
        }
    }
}

#[derive(Clone)]
pub struct Store {
    pool: Pool,
    signer_slots: std::sync::Arc<tokio::sync::Semaphore>,
    policy: JobPolicy,
    limits: QueueLimits,
    legacy_models: Vec<String>,
    rejections: limits::Rejections,
    presence: placement::WorkerPresence,
    chunks: trainers::Chunks,
    redis: Option<(redis::Client, redis::aio::ConnectionManager)>,
    updates: tokio::sync::broadcast::Sender<std::sync::Arc<str>>,
    blob_dir: Option<PathBuf>,
    objects: Option<Objects>,
    /// Where maintenance's next batches start: pending datasets, unclaimed folds.
    fold_cursor: std::sync::Arc<std::sync::Mutex<(String, String)>>,
}

pub struct WorkspaceKey {
    pub name: String,
    pub workspace_id: String,
    pub scopes: Vec<String>,
}

impl Store {
    pub fn connect_lazy(url: &str) -> Result<Self, StoreError> {
        Self::from_pool(connection::pool(url, 10, None)?)
    }

    /// Dedicated Cloud lookup pool. Never use this for jobs or transfers.
    pub fn connect_auth_lazy(url: &str, max_size: usize) -> Result<Self, StoreError> {
        if !(1..=10).contains(&max_size) {
            return Err(StoreError::Configuration);
        }
        // Bound backend work even if the request or the socket disappears.
        Self::from_pool(connection::pool(url, max_size, Some(2500))?)
    }

    fn from_pool(pool: Pool) -> Result<Self, StoreError> {
        // Leave capacity for health checks and ordinary requests even when
        // all transfer queries are waiting on stalled database connections.
        let slots = pool.status().max_size.saturating_sub(2).max(1);
        Ok(Self {
            pool,
            signer_slots: std::sync::Arc::new(tokio::sync::Semaphore::new(slots)),
            policy: JobPolicy::default(),
            limits: QueueLimits::default(),
            legacy_models: vec!["test/tiny-qwen3".into()],
            rejections: Default::default(),
            presence: Default::default(),
            chunks: Default::default(),
            redis: None,
            updates: tokio::sync::broadcast::Sender::new(256),
            blob_dir: None,
            objects: None,
            fold_cursor: Default::default(),
        })
    }

    pub fn with_blob_dir(mut self, directory: impl Into<PathBuf>) -> Self {
        self.blob_dir = Some(directory.into());
        self.objects = self.blob_dir.clone().map(Objects::local);
        self
    }

    pub async fn connect(url: &str) -> Result<Self, StoreError> {
        let store = Self::connect_lazy(url)?;
        store.health().await?;
        Ok(store)
    }

    pub async fn client(&self) -> Result<Client, StoreError> {
        self.pool.get().await.map_err(|_| StoreError::Unavailable)
    }

    /// Bound a Cloud auth lookup after checkout. Dropping a query future
    /// alone leaves the driver executing it on the pooled connection.
    pub async fn auth_query_opt(
        &self,
        sql: &str,
        params: &[&(dyn tokio_postgres::types::ToSql + Sync)],
    ) -> Result<Option<tokio_postgres::Row>, StoreError> {
        struct Lookup(Option<Client>);
        impl Drop for Lookup {
            fn drop(&mut self) {
                // Timeout or caller cancellation: detach the connection and
                // abort its driver instead of returning a busy socket.
                if let Some(client) = self.0.take() {
                    drop(Client::take(client));
                }
            }
        }

        let mut lookup = Lookup(Some(self.client().await?));
        let client = lookup.0.as_ref().expect("checked out auth client");
        let row = tokio::time::timeout(
            std::time::Duration::from_secs(3),
            client.query_opt(sql, params),
        )
        .await
        .map_err(|_| StoreError::Unavailable)?
        .map_err(|_| StoreError::Unavailable)?;
        drop(lookup.0.take());
        Ok(row)
    }

    /// Readiness follows durable storage. A Valkey outage degrades live
    /// streams and notifications, but PostgreSQL-backed routes can still serve.
    pub async fn health(&self) -> Result<(), StoreError> {
        self.client().await?.simple_query("SELECT 1").await?;
        Ok(())
    }

    pub async fn ready(&self) -> Result<(), StoreError> {
        if self.pending_migrations().await?.is_empty() {
            Ok(())
        } else {
            Err(StoreError::PendingMigrations)
        }
    }

    pub async fn key_by_hash(&self, hex_sha256: &str) -> Result<Option<WorkspaceKey>, StoreError> {
        let row = self.client().await?.query_opt(
            "SELECT name, workspace_id, scopes FROM grad_api_keys WHERE key_hash = $1 AND revoked_at IS NULL",
            &[&hex_sha256],
        ).await?;
        row.map(|row| {
            Ok(WorkspaceKey {
                name: row.try_get("name")?,
                workspace_id: row.try_get("workspace_id")?,
                scopes: serde_json::from_value(row.try_get("scopes")?)
                    .map_err(|_| StoreError::InvalidRecord)?,
            })
        })
        .transpose()
    }
}

fn new_id(prefix: &str) -> String {
    format!("{prefix}_{:.24}", uuid::Uuid::new_v4().simple().to_string())
}

fn text<'a>(value: &'a Value, field: &str) -> Result<&'a str, StoreError> {
    value[field].as_str().ok_or(StoreError::InvalidRecord)
}

#[cfg(test)]
mod tests;
