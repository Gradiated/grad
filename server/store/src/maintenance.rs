use crate::db::Transaction;
use crate::{Objects, Store, StoreError};
use futures_util::StreamExt;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub struct JobPolicy {
    pub max_attempts: i32,
    pub max_preemptions: i32,
    pub event_days: i32,
    pub orphan_days: i32,
}

impl Default for JobPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 10,
            max_preemptions: 20,
            event_days: 90,
            orphan_days: 7,
        }
    }
}

impl Store {
    pub fn with_job_policy(mut self, policy: JobPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub async fn maintain_jobs(&self) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        // A crashed GPU may be the last worker in its pool. Recover even
        // when there is no peer to poll for the next job.
        let tx = client.transaction().await?;
        let done = self.recover_training_leases(&tx).await?;
        crate::outcomes::commit(tx, done).await?;
        client
            .execute(
                "DELETE FROM grad_job_events WHERE seq IN (
                SELECT seq FROM grad_job_events WHERE created_at < now() - make_interval(days => $1)
                ORDER BY created_at,seq LIMIT 5000 FOR UPDATE SKIP LOCKED
            )",
                &[&self.policy.event_days],
            )
            .await?;
        client
            .execute(
                "WITH expired AS (
                    UPDATE grad_jobs SET worker_id=NULL,worker_key=NULL,lease_expires_at=NULL
                    WHERE id IN (SELECT id FROM grad_jobs WHERE kind='train' AND status='cancelled'
                        AND lease_expires_at<=now() LIMIT 500 FOR UPDATE SKIP LOCKED)
                    RETURNING id
                )
                UPDATE grad_runs SET billed_tokens=billed_tokens+attempt_tokens,attempt_tokens=0
                WHERE id IN (SELECT id FROM expired)",
                &[],
            )
            .await?;
        Ok(())
    }
}

/// Keep one listing open between ticks. Repeatedly listing just the first page
/// would permanently hide orphans behind long-lived releases.
#[derive(Default)]
pub struct Sweep {
    listing: Option<crate::objects::Listing>,
    next_pass: Option<Instant>,
}

fn digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())
}

fn dataset_file(file: &str) -> bool {
    file.strip_suffix(".parquet")
        .or_else(|| file.strip_suffix(".jsonl.gz"))
        .is_some_and(digest)
}

pub(crate) fn owned_key(key: &str) -> bool {
    let parts: Vec<_> = key.split('/').collect();
    let sha = match parts.as_slice() {
        ["artifacts" | "uploads" | "media", ws, sha] if !ws.is_empty() => sha,
        ["ws", ws, "jobs", id, attempt, sha]
            if !ws.is_empty() && !id.is_empty() && attempt.parse::<u32>().is_ok() =>
        {
            sha
        }
        ["ws", ws, "datasets", dataset, file] | ["ws", ws, "datasets", dataset, "plans", file]
            if !ws.is_empty() && !dataset.is_empty() =>
        {
            return dataset_file(file);
        }
        ["evals", ws, id, "trajectories", file] if !ws.is_empty() && !id.is_empty() => {
            file.strip_suffix(".json").unwrap_or("")
        }
        _ => return false,
    };
    digest(sha)
}

pub(crate) async fn protect_blob(tx: &Transaction<'_>, key: &str) -> Result<(), StoreError> {
    tx.query_one(
        "SELECT pg_advisory_xact_lock_shared(hashtextextended($1,0))",
        &[&format!("blob:{key}")],
    )
    .await?;
    Ok(())
}

impl Store {
    async fn clean_content(&self, objects: &Objects) -> Result<(), StoreError> {
        // Queue the bytes atomically with the checkpoint tombstone. Give newly
        // expired checkpoints their own budget alongside the oldest pending work.
        let pending = self
            .db()
            .await?
            .query(
                "WITH expired AS (
                   UPDATE grad_artifacts SET expired_at=now() WHERE (workspace_id,id) IN
                   (SELECT workspace_id,id FROM grad_artifacts WHERE kind='checkpoint'
                    AND expired_at IS NULL AND expires_at<=now() ORDER BY expires_at
                    LIMIT 64 FOR UPDATE SKIP LOCKED) RETURNING storage_key
                 ), encrypted AS (
                   -- Keep the exact version for trusted reconciliation, never the legacy collector.
                   INSERT INTO grad_content_cleanup(key,queued_at)
                   SELECT DISTINCT storage_key,'infinity'::timestamptz FROM expired
                   WHERE starts_with(storage_key,'/encrypted/') ORDER BY storage_key
                   ON CONFLICT (key) DO NOTHING
                 ), checkpoints AS (
                   INSERT INTO grad_content_cleanup(key)
                   -- One-slash keys are reserved for legacy local dataset parts.
                   SELECT DISTINCT storage_key FROM expired WHERE storage_key LIKE '%/%/%'
                     AND NOT starts_with(storage_key,'/')
                   ORDER BY storage_key
                   ON CONFLICT (key) DO UPDATE SET orphan_before=NULL,missing_since=NULL
                   RETURNING key,queued_at
                 )
                 SELECT key FROM checkpoints WHERE queued_at<=now()
                 UNION (SELECT key FROM grad_content_cleanup WHERE queued_at<=now()
                        ORDER BY queued_at LIMIT 64)",
                &[],
            )
            .await?;
        let legacy = self.blob_dir.clone().map(Objects::local);
        for row in pending {
            let key: &str = row.get(0);
            let result = if owned_key(key) {
                self.collect_blob(objects, key, None).await
            } else if key
                .split_once('/')
                .is_some_and(|(ws, file)| digest(ws) && dataset_file(file))
            {
                // Local dataset parts still live under blob_dir after switching to S3.
                match &legacy {
                    Some(local) => self.collect_blob(local, key, None).await,
                    None => Err(StoreError::Storage),
                }
            } else {
                self.db()
                    .await?
                    .execute("DELETE FROM grad_content_cleanup WHERE key=$1", &[&key])
                    .await?;
                continue;
            };
            if let Err(error) = result {
                self.db().await?.execute("UPDATE grad_content_cleanup SET queued_at=now()+interval '5 minutes' WHERE key=$1",&[&key]).await?;
                eprintln!(
                    "Content cleanup will retry (key SHA-256 {}): {error}",
                    crate::blobs::hash(key)
                );
            }
        }
        Ok(())
    }

    pub async fn sweep_objects(&self, sweep: &mut Sweep) -> Result<(), StoreError> {
        let objects = self.objects()?;
        self.clean_content(objects).await?;
        if sweep.next_pass.is_some_and(|at| at > Instant::now()) {
            return Ok(());
        }
        if sweep.listing.is_none() {
            sweep.listing =
                Some(objects.list(&["uploads", "ws", "artifacts", "evals", "media"])?);
        }
        let cutoff = time::OffsetDateTime::now_utc().unix_timestamp()
            - i64::from(self.policy.orphan_days) * 86400;
        for _ in 0..128 {
            match sweep.listing.as_mut().unwrap().next().await {
                Some(Ok(meta)) => {
                    let key = meta.location.as_ref();
                    if meta.last_modified.timestamp() < cutoff && owned_key(key) {
                        self.collect_blob(objects, key, Some(cutoff)).await?;
                    }
                }
                Some(Err(_)) => {
                    sweep.listing = None;
                    return Err(StoreError::Storage);
                }
                None => {
                    sweep.listing = None;
                    sweep.next_pass = Some(Instant::now() + Duration::from_secs(3600));
                    break;
                }
            }
        }
        Ok(())
    }

    pub(super) async fn collect_blob(
        &self,
        objects: &Objects,
        key: &str,
        before: Option<i64>,
    ) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let locked: bool = tx
            .query_one(
                "SELECT pg_try_advisory_xact_lock(hashtextextended($1,0))",
                &[&format!("blob:{key}")],
            )
            .await?
            .try_get(0)?;
        if !locked {
            return Ok(());
        }
        // A visible orphan may be a queued file on a remounted disk.
        // Lock only an existing entry so a concurrent enqueue survives.
        let pending = tx
            .query_opt(
                "SELECT orphan_before,purge_bucket FROM grad_content_cleanup WHERE key=$1 FOR UPDATE",
                &[&key],
            )
            .await?;
        let queued = pending.is_some();
        let replay = pending
            .as_ref()
            .and_then(|row| row.get::<_, Option<i64>>(0));
        let bound_bucket = pending
            .as_ref()
            .and_then(|row| row.get::<_, Option<&str>>(1));
        let current_bucket = match objects {
            Objects::S3(s3) => Some(s3.bucket.as_str()),
            Objects::Local(_) => None,
        };
        // Never interpret a missing object in a different bucket as proof
        // of a successful delete. Legacy orphan intents have no known target.
        if (replay.is_some() || bound_bucket.is_some())
            && (bound_bucket.is_none() || bound_bucket != current_bucket)
        {
            // The live-object scan propagates errors. Defer this intent in
            // place so a configuration hold cannot interrupt unrelated work.
            tx.execute(
                "UPDATE grad_content_cleanup SET queued_at=now()+interval '5 minutes'
                 WHERE key=$1 AND queued_at<=now()",
                &[&key],
            )
            .await?;
            tx.commit().await?;
            eprintln!(
                "Content cleanup paused: check original bucket (key SHA-256 {})",
                crate::blobs::hash(key)
            );
            return Ok(());
        }
        if !queued && before.is_none() {
            return Ok(());
        }
        let referenced: bool = tx
            .query_one(include_str!("referenced.sql"), &[&key])
            .await?
            .try_get(0)?;
        if referenced && bound_bucket.is_some() {
            // Retire stale work only after confirming the referenced object
            // is live. A lost commit may still have left a delete marker.
            match objects.head_meta(key).await {
                Ok(_) => {
                    tx.execute("DELETE FROM grad_content_cleanup WHERE key=$1", &[&key])
                        .await?;
                    tx.commit().await?;
                    return Ok(());
                }
                Err(StoreError::NotFound) => (),
                Err(e) => return Err(e),
            }
            tx.execute(
                "UPDATE grad_content_cleanup SET queued_at=now()+interval '5 minutes' WHERE key=$1",
                &[&key],
            )
            .await?;
            tx.commit().await?;
            return Ok(());
        }
        if !referenced {
            // A new PUT may have reused the same digest while listing was in progress.
            let mut already_hidden = false;
            if let Some(cutoff) = replay.or(before) {
                match objects.head_meta(key).await {
                    Ok(meta) if meta.last_modified.timestamp() >= cutoff => {
                        if replay.is_some() {
                            tx.execute("DELETE FROM grad_content_cleanup WHERE key=$1", &[&key])
                                .await?;
                            tx.commit().await?;
                        }
                        return Ok(());
                    }
                    Ok(_) => (),
                    // A previous attempt may already have hidden the key.
                    Err(StoreError::NotFound) if replay.is_some() => already_hidden = true,
                    Err(StoreError::NotFound) => return Ok(()),
                    Err(e) => return Err(e),
                }
            }
            if let Some(bucket) = current_bucket {
                if bound_bucket.is_none()
                    && self.queue_version_purge
                    && crate::purge::eligible(&tx, key).await?
                {
                    // A delete marker hides the key from future scans. Bind
                    // both scan and explicit cleanup intents before S3 I/O.
                    if queued {
                        tx.execute(
                            "UPDATE grad_content_cleanup SET purge_bucket=$2 WHERE key=$1",
                            &[&key, &bucket],
                        )
                        .await?;
                    } else {
                        tx.execute(
                            "INSERT INTO grad_content_cleanup(key,orphan_before,purge_bucket)
                             VALUES ($1,$2,$3) ON CONFLICT (key) DO NOTHING",
                            &[&key, &before, &bucket],
                        )
                        .await?;
                    }
                    tx.commit().await?;
                    return Ok(());
                }
            }
            // Do not issue another unversioned delete after a lost response.
            // A fresh upload may already be replacing the missing key.
            let deletion = if already_hidden {
                Ok(())
            } else {
                objects.delete(key).await
            };
            match deletion {
                Ok(()) => (),
                Err(StoreError::NotFound) if before.is_some() => return Ok(()),
                Err(StoreError::NotFound)
                    if owned_key(key)
                        && matches!(objects, Objects::Local(root) if root.is_dir()) =>
                {
                    // A missing file can mean a lost commit or an unmounted disk.
                    // Retry for a full orphan window. After that, the regular
                    // scan covers this key even if the original disk returns later.
                    let retry = tx.execute(
                        "UPDATE grad_content_cleanup SET missing_since=coalesce(missing_since,now()),
                            queued_at=now()+interval '5 minutes'
                         WHERE key=$1 AND (missing_since IS NULL OR
                            missing_since > now()-make_interval(days => $2))",
                        &[&key, &self.policy.orphan_days],
                    ).await?;
                    if retry > 0 {
                        tx.commit().await?;
                        return Ok(());
                    }
                    eprintln!("Missing local file left to orphan scan, check GRAD_STORAGE_DIR (key SHA-256 {})", crate::blobs::hash(key));
                }
                // Legacy parts have no orphan scan. A missing S3 bucket
                // also needs a retry (S3 accepts deletes of absent keys).
                Err(e) => return Err(e),
            }
        }
        // Commit the handoff only after the ordinary deletion succeeded. A
        // rolled-back transaction must never authorize irreversible work.
        // The switch controls new permanent purges, not ordinary deletes
        // already bound to this bucket before the switch was turned off.
        if let Some(bucket) = bound_bucket {
            if self.queue_version_purge && crate::purge::eligible(&tx, key).await? {
                tx.execute(
                    "INSERT INTO grad_version_purge(key,bucket) VALUES ($1,$2)
                     ON CONFLICT (bucket,key) DO NOTHING",
                    &[&key, &bucket],
                )
                .await?;
            }
        }
        if queued {
            tx.execute("DELETE FROM grad_content_cleanup WHERE key=$1", &[&key])
                .await?;
        }
        tx.commit().await?;
        Ok(())
    }
}
