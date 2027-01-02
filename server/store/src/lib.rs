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
mod purge;
mod retention;
pub use maintenance::{JobPolicy, Sweep};
mod media;
pub mod metrics;
mod placement;
pub use limits::QueueLimits;
pub use placement::{WorkerCapabilities, WorkerClaim};
mod objects;
mod outcomes;
pub mod queue;
mod segments;
pub mod sources;
mod timing;
pub mod trainers;
pub mod workspace_objects;
pub use segments::{
    decode as decode_segment, decode_fold_segment, merge as merge_records, parquet_rows,
    FoldOverlay,
};
mod imports;
pub use imports::benchmark;
pub use objects::{workspace_key, Objects, SignedUpload};
mod artifacts;
mod blobs;
mod connection;
mod datasets;
pub mod db;
pub mod device;
mod events;
mod jobs;
mod migrations;
mod page;
mod projects;
mod registered;
mod runs;

pub use datasets::{encode_export, DatasetRecords};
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
    #[error("select a project before creating a run or trainer")]
    ProjectRequired,
    #[error("invalid run list filter")]
    InvalidFilter,
    #[error("expected a non-negative integer for tokens_processed")]
    InvalidTokenCount,
    #[error("the requested resource does not exist")]
    NotFound,
    #[error("a recovery checkpoint already exists for this step")]
    CheckpointExists,
    #[error("the recovery checkpoint for this step has expired")]
    CheckpointExpired,
    #[error("workspace queue limit reached ({limit})")]
    QueueLimit { limit: i32 },
    #[error("the dataset changed while the provider sync ran")]
    SourceDatasetChanged,
    #[error("the source no longer owns this sync")]
    SourceRemoved,
    #[error("the original dataset was deleted")]
    DatasetDeleted,
    #[error("the dataset reference no longer matches the pinned ID")]
    DatasetSnapshotMismatch,
    #[error("dataset publication is pending")]
    DatasetBusy,
    #[error("encrypted dataset exceeds inline write limits")]
    EncryptedAppendTooLarge,
    #[error("Encrypted model writes and inline downloads are limited to 64 MiB per artifact or checkpoint.")]
    EncryptedModelTooLarge,
    #[error("Staged encrypted model downloads are limited to 512 MiB per artifact or checkpoint.")]
    StagedDownloadTooLarge,
    #[error("The staged model upload does not match its expected size or digest.")]
    InvalidModelUpload,
    #[error("encrypted dataset history exceeded the read budget")]
    EncryptedHistoryBudget,
    #[error("operation unavailable for encrypted dataset parts")]
    EncryptedDataset,
    #[error("dataset exceeds preview limits")]
    PreviewTooLarge,
    #[error("the operation conflicts with current state")]
    Conflict,
    #[error("idempotency key already used with a different request")]
    IdempotencyReused,
    #[error("unsupported storage operation")]
    Unsupported,
    #[error("local blob storage unavailable or corrupt")]
    Storage,
    #[error("missing or corrupt dataset part")]
    InvalidPart,
    #[error("unexpected Grad database record")]
    InvalidRecord,
}

impl From<tokio_postgres::Error> for StoreError {
    fn from(error: tokio_postgres::Error) -> Self {
        match error.code() {
            Some(code) if code.code() == "GR001" => Self::ProjectRequired,
            Some(code) => Self::Query(code.code().to_owned()),
            None if error.is_closed() => Self::Unavailable,
            None => Self::InvalidRecord,
        }
    }
}

#[derive(Clone)]
pub struct Store {
    pool: Pool,
    intent_pool: Option<Pool>,
    dataset_read_slots: std::sync::Arc<tokio::sync::Semaphore>,
    signer_slots: std::sync::Arc<tokio::sync::Semaphore>,
    media_slots: std::sync::Arc<tokio::sync::Semaphore>,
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
    encrypt_model_writes: bool,
    staging_slots: std::sync::Arc<tokio::sync::Semaphore>,
    workspace_objects: Option<std::sync::Arc<dyn workspace_objects::WorkspaceObjects>>,
    queue_version_purge: bool,
    /// Where maintenance's next batches start: pending datasets, unclaimed folds.
    fold_cursor: std::sync::Arc<std::sync::Mutex<(String, String)>>,
}

pub struct WorkspaceKey {
    pub id: String,
    pub name: String,
    pub workspace_id: String,
    pub scopes: Vec<String>,
}

impl Store {
    pub fn connect_lazy(url: &str) -> Result<Self, StoreError> {
        let (pool, intents) = connection::store_pools(url)?;
        let mut store = Self::from_pool(pool)?;
        store.intent_pool = Some(intents);
        Ok(store)
    }

    /// Dedicated Cloud lookup pool. Never use this for jobs or transfers.
    pub fn connect_auth_lazy(url: &str, max_size: usize) -> Result<Self, StoreError> {
        if !(1..=10).contains(&max_size) {
            return Err(StoreError::Configuration);
        }
        Self::from_pool(connection::pool(url, max_size)?)
    }

    fn from_pool(pool: Pool) -> Result<Self, StoreError> {
        // Leave capacity for health checks and ordinary requests even when
        // all transfer queries are waiting on stalled database connections.
        let capacity = pool.status().max_size;
        let slots = capacity.saturating_sub(2).max(1);
        Ok(Self {
            pool,
            dataset_read_slots: std::sync::Arc::new(tokio::sync::Semaphore::new(capacity)),
            intent_pool: None,
            signer_slots: std::sync::Arc::new(tokio::sync::Semaphore::new(slots)),
            // Limit uploads to half the transfer budget, leaving signers
            // capacity even while every admitted upload is stalled.
            media_slots: std::sync::Arc::new(tokio::sync::Semaphore::new((slots / 2).max(1))),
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
            encrypt_model_writes: false,
            staging_slots: workspace_objects::staging_slots(),
            workspace_objects: None,
            queue_version_purge: false,
            fold_cursor: Default::default(),
        })
    }

    pub fn with_blob_dir(mut self, directory: impl Into<PathBuf>) -> Self {
        self.blob_dir = Some(directory.into());
        self.objects = self.blob_dir.clone().map(Objects::local);
        self.queue_version_purge = false;
        self
    }

    pub async fn connect(url: &str) -> Result<Self, StoreError> {
        let store = Self::connect_lazy(url)?;
        store.health().await?;
        Ok(store)
    }

    /// A session whose queries reach grad_db_query_* metrics.
    pub async fn db(&self) -> Result<db::Client, StoreError> {
        db::checkout(&self.pool)
            .await
            .map_err(|_| StoreError::Unavailable)
    }

    /// A session outside the query metrics, for migrations, which detach it
    /// from the pool, and the Cloud auth lookup, whose database isn't grad's:
    /// the TypeScript server counted neither. Everything else uses
    /// [`Store::db`].
    pub async fn client(&self) -> Result<Client, StoreError> {
        self.pool.get().await.map_err(|_| StoreError::Unavailable)
    }

    /// Checkout before spawning so cancelled waiters never enqueue background work.
    /// Once started, the task owns the slot through transaction cleanup even if
    /// the HTTP request is cancelled.
    pub async fn auth_query_opt<T, const N: usize>(
        &self,
        sql: String,
        params: [T; N],
    ) -> Result<Option<tokio_postgres::Row>, StoreError>
    where
        T: tokio_postgres::types::ToSql + Sync + Send + 'static,
    {
        self.auth_query_with_deadline(sql, params, std::time::Duration::from_secs(3))
            .await
    }

    async fn auth_query_with_deadline<T, const N: usize>(
        &self,
        sql: String,
        params: [T; N],
        deadline: std::time::Duration,
    ) -> Result<Option<tokio_postgres::Row>, StoreError>
    where
        T: tokio_postgres::types::ToSql + Sync + Send + 'static,
    {
        let client = self.client().await?;
        tokio::spawn(async move {
            let mut reusable = false;
            let lookup = async {
                // Install both limits in the BEGIN round trip. If the socket
                // disappears before ROLLBACK, PostgreSQL releases idle locks.
                client
                    .batch_execute(
                        "BEGIN; SET LOCAL idle_in_transaction_session_timeout = '3s';
                     SET LOCAL statement_timeout = '2500ms'",
                    )
                    .await?;
                let args = params
                    .each_ref()
                    .map(|p| p as &(dyn tokio_postgres::types::ToSql + Sync));
                let result = client.query_opt(&sql, &args).await;
                // Preserve query errors even if cleanup also fails.
                let cleanup = client.batch_execute("ROLLBACK").await;
                reusable = cleanup.is_ok();
                let row = result?;
                cleanup?;
                Ok::<_, tokio_postgres::Error>(row)
            };
            let result = tokio::time::timeout(deadline, lookup).await;
            if !reusable {
                drop(Client::take(client));
            }
            match result {
                Ok(Ok(row)) => Ok(row),
                Ok(Err(err)) => {
                    let code = err.code().map_or("transport", |code| code.code());
                    eprintln!("Cloud auth lookup failed ({code})");
                    Err(StoreError::Unavailable)
                }
                Err(_) => {
                    eprintln!("Cloud auth lookup deadline exceeded");
                    Err(StoreError::Unavailable)
                }
            }
        })
        .await
        .map_err(|_| StoreError::Unavailable)?
    }

    /// Readiness follows durable storage. A Valkey outage degrades live
    /// streams and notifications, but PostgreSQL-backed routes can still serve.
    pub async fn health(&self) -> Result<(), StoreError> {
        self.db().await?.simple_query("SELECT 1").await?;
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
        let row = self.db().await?.query_opt(
            "SELECT id, name, workspace_id, scopes FROM grad_api_keys WHERE key_hash = $1 AND revoked_at IS NULL",
            &[&hex_sha256],
        ).await?;
        row.map(|row| {
            Ok(WorkspaceKey {
                id: row.try_get("id")?,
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
