//! Queue admission and fair claims. Use the same two-key advisory lock classes
//! as the previous API so rolling upgrades serialize writers across versions.
use crate::{db::Transaction, Store, StoreError};
use deadpool_postgres::tokio_postgres::types::ToSql;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

pub(crate) type Rejections = Arc<Mutex<BTreeMap<&'static str, u64>>>;

#[derive(Clone, Copy)]
pub struct QueueLimits {
    pub queued: i32,
    pub train: i32,
    pub import: i32,
    pub eval: i32,
    pub trainer: i32,
}

impl Default for QueueLimits {
    fn default() -> Self {
        Self {
            queued: 500,
            train: 8,
            import: 8,
            eval: 8,
            trainer: 8,
        }
    }
}

impl QueueLimits {
    pub(crate) fn running(self) -> Value {
        json!({"train":self.train,"import":self.import,"eval":self.eval,"trainer":self.trainer,
            "dataset":self.import})
    }
}

pub(crate) enum Pool<'a> {
    Train(&'a crate::WorkerCapabilities),
    LocalTrain,
    Import,
    Eval,
    Trainer(&'a crate::WorkerCapabilities),
    /// Dataset folds run on the import workers, with a per-workspace cap of
    /// the same size as imports' (counted separately).
    Dataset(&'a [String]),
}

impl Store {
    pub fn with_legacy_models(mut self, models: &str) -> Self {
        self.legacy_models = models
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        self
    }

    pub fn with_queue_limits(mut self, limits: QueueLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Check only a new insertion, never an idempotent replay. The pending
    /// insert(s) are visible here and roll back together on refusal. Trainer
    /// sessions require a free slot but don't consume a batch queue slot.
    pub(crate) async fn check_admission(
        &self,
        tx: &Transaction<'_>,
        ws: &str,
        kind: &'static str,
    ) -> Result<(), StoreError> {
        self.check_queue(tx, ws, kind, None).await
    }

    /// Offline machines can wait indefinitely. Bound their backlog per owner
    /// without consuming the shared workspace queue.
    pub(crate) async fn check_queue(
        &self,
        tx: &Transaction<'_>,
        ws: &str,
        kind: &'static str,
        private_owner: Option<&str>,
    ) -> Result<(), StoreError> {
        tx.query_one(
            "SELECT pg_advisory_xact_lock(72419031, hashtext($1))",
            &[&ws],
        )
        .await?;
        // A separate statement gets a fresh snapshot after waiting for the lock.
        let queued: i64 = tx
            .query_one(
                "SELECT count(*) FROM grad_jobs WHERE workspace_id=$1
             AND kind IN ('train','import','eval') AND status='queued'
             AND (kind<>'train' OR NOT (payload ? 'encrypted_resume'))
             AND CASE WHEN payload->>'executor'='registered' THEN payload->>'owner'
                      WHEN kind='import' THEN payload->>'private_owner'
                 END IS NOT DISTINCT FROM $2::text",
                &[&ws, &private_owner],
            )
            .await?
            .get(0);
        if queued + i64::from(kind == "trainer") > i64::from(self.limits.queued) {
            if let Ok(mut counts) = self.rejections.lock() {
                *counts.entry(kind).or_default() += 1;
            }
            return Err(StoreError::QueueLimit {
                limit: self.limits.queued,
            });
        }
        Ok(())
    }

    /// Keep the kind lock until the caller commits its lease. It makes both
    /// the cap and the fair-share ordering exact under concurrent claims.
    pub(crate) async fn candidate(
        &self,
        tx: &Transaction<'_>,
        pool: Pool<'_>,
    ) -> Result<Option<String>, StoreError> {
        let local = matches!(pool, Pool::LocalTrain);
        let skipped: &[String] = match pool {
            Pool::Dataset(ids) => ids,
            _ => &[],
        };
        let (kind, cap, worker) = match pool {
            Pool::Train(worker) => ("train", self.limits.train, Some(worker)),
            Pool::Trainer(worker) => ("trainer", self.limits.trainer, Some(worker)),
            Pool::LocalTrain => ("train", self.limits.train, None),
            Pool::Import => ("import", self.limits.import, None),
            Pool::Eval => ("eval", self.limits.eval, None),
            Pool::Dataset(_) => ("dataset", self.limits.import, None),
        };
        let recipes = worker.and_then(|w| w.recipes.as_deref());
        let models = worker.and_then(|w| w.models.as_deref());
        let memory = worker.and_then(|w| {
            if w.cpu && kind == "trainer" {
                Some(4.)
            } else {
                w.memory_gb
            }
        });
        let gpus = if worker.is_some_and(|w| w.fallback) {
            self.compatible_gpus(kind).await
        } else {
            json!([])
        };
        // A poll with no eligible work (including a saturated workspace)
        // must never wait for the claim lock. Re-evaluate the exact same
        // predicates with a fresh snapshot after acquiring it.
        const LOCK: &str = concat!(
            "SELECT pg_advisory_xact_lock(72419032, hashtext($1)) WHERE EXISTS (",
            include_str!("candidate.sql"),
            ")"
        );
        const PICK: &str = concat!(
            include_str!("candidate.sql"),
            " FOR UPDATE OF j SKIP LOCKED"
        );
        let encoder_trainer = worker.is_some_and(|w| w.encoder_trainer);
        let params: &[&(dyn ToSql + Sync)] = &[
            &kind,
            &cap,
            &recipes,
            &memory,
            &local,
            &models,
            &gpus,
            &encoder_trainer,
            &skipped,
        ];
        // After skipping a busy fold this transaction already holds the kind lock.
        if skipped.is_empty() && tx.query_opt(LOCK, params).await?.is_none() {
            return Ok(None);
        }
        let row = tx.query_opt(PICK, params).await?;
        Ok(row.map(|r| r.try_get(0)).transpose()?)
    }
}
