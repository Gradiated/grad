//! The shared PostgreSQL schema, for both managed and user-supplied databases.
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
    #[error("the operation conflicts with current state")]
    Conflict,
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
    blob_dir: Option<PathBuf>,
}

pub struct WorkspaceKey {
    pub workspace_id: String,
    pub scopes: Vec<String>,
}

impl Store {
    pub fn connect_lazy(url: &str) -> Result<Self, StoreError> {
        Ok(Self {
            pool: connection::pool(url)?,
            blob_dir: None,
        })
    }

    pub fn with_blob_dir(mut self, directory: impl Into<PathBuf>) -> Self {
        self.blob_dir = Some(directory.into());
        self
    }

    pub async fn connect(url: &str) -> Result<Self, StoreError> {
        let store = Self::connect_lazy(url)?;
        store.health().await?;
        Ok(store)
    }

    async fn client(&self) -> Result<Client, StoreError> {
        self.pool.get().await.map_err(|_| StoreError::Unavailable)
    }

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
            "SELECT workspace_id, scopes FROM grad_api_keys WHERE key_hash = $1 AND revoked_at IS NULL",
            &[&hex_sha256],
        ).await?;
        row.map(|row| {
            Ok(WorkspaceKey {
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
