//! Queue admission and fair claims. Use the same two-key advisory lock classes
//! as the previous API so rolling upgrades serialize writers across versions.
use crate::{Store, StoreError};
use deadpool_postgres::tokio_postgres::{types::ToSql, Transaction};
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
        json!({"train":self.train,"import":self.import,"eval":self.eval,"trainer":self.trainer})
    }
}

pub(crate) enum Pool<'a> {
    Train {
        portable_models: Option<&'a [String]>,
        recipes: Option<&'a [String]>,
        memory: Option<f64>,
        fallback: bool,
    },
    LocalTrain,
    Import,
    Eval,
    Trainer {
        memory: Option<f64>,
        fallback: bool,
    },
}

impl Store {
    pub fn with_portable_models(mut self, models: &str) -> Self {
        self.portable_models = models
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
        tx.query_one(
            "SELECT pg_advisory_xact_lock(72419031, hashtext($1))",
            &[&ws],
        )
        .await?;
        // A separate statement gets a fresh snapshot after waiting for the lock.
        let queued: i64 = tx
            .query_one(
                "SELECT count(*) FROM grad_jobs WHERE workspace_id=$1
             AND kind IN ('train','import','eval') AND status='queued'",
                &[&ws],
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
        let portable_models = match pool {
            Pool::Train {
                portable_models, ..
            } => portable_models,
            _ => None,
        };
        let (kind, cap, recipes, memory) = match pool {
            Pool::Train {
                recipes, memory, ..
            } => ("train", self.limits.train, recipes, memory),
            Pool::LocalTrain => ("train", self.limits.train, None, None),
            Pool::Import => ("import", self.limits.import, None, None),
            Pool::Eval => ("eval", self.limits.eval, None, None),
            Pool::Trainer { memory, .. } => ("trainer", self.limits.trainer, None, memory),
        };
        let gpus = match pool {
            Pool::Train { fallback: true, .. } | Pool::Trainer { fallback: true, .. } => {
                self.compatible_gpus(kind)
            }
            _ => json!([]),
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
        let params: &[&(dyn ToSql + Sync)] = &[
            &kind,
            &cap,
            &recipes,
            &memory,
            &local,
            &portable_models,
            &gpus,
        ];
        if tx.query_opt(LOCK, params).await?.is_none() {
            return Ok(None);
        }
        let row = tx.query_opt(PICK, params).await?;
        Ok(row.map(|r| r.try_get(0)).transpose()?)
    }
}
