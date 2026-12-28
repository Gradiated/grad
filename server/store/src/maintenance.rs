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

fn owned_key(key: &str) -> bool {
    let parts: Vec<_> = key.split('/').collect();
    let sha = match parts.as_slice() {
        ["artifacts" | "uploads", ws, sha] if !ws.is_empty() => sha,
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
                 ), checkpoints AS (
                   INSERT INTO grad_content_cleanup(key)
                   -- One-slash keys are reserved for legacy local dataset parts.
                   SELECT DISTINCT storage_key FROM expired WHERE storage_key LIKE '%/%/%'
                   ORDER BY storage_key
                   ON CONFLICT (key) DO UPDATE SET queued_at=grad_content_cleanup.queued_at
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
            sweep.listing = Some(objects.list(&["uploads", "ws", "artifacts", "evals"])?);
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

    // Bind the primary volume only on seeing a real queued object. Commit
    // this evidence before unlink so a lost cleanup commit can be retried.
    async fn cleanup_marker(
        client: &mut crate::db::Client,
        objects: &Objects,
        key: &str,
    ) -> Result<Option<std::path::PathBuf>, StoreError> {
        let Objects::Local(root) = objects else {
            return Ok(None);
        };
        let marker = |id: String| root.join(format!(".grad-volume-{id}"));
        let select = "SELECT id::text FROM grad_local_cleanup_volume";
        if let Some(row) = client.query_opt(select, &[]).await? {
            return Ok(Some(marker(row.try_get(0)?)));
        }
        match objects.head(key).await {
            Err(StoreError::NotFound) => return Ok(None),
            Err(e) => return Err(e),
            Ok(_) => (),
        }

        let tx = client.transaction().await?;
        if let Some(row) = tx
            .query_opt(
                "INSERT INTO grad_local_cleanup_volume DEFAULT VALUES
                 ON CONFLICT DO NOTHING RETURNING id::text",
                &[],
            )
            .await?
        {
            let path = marker(row.try_get(0)?);
            tokio::fs::File::create_new(&path).await?.sync_all().await?;
            objects.head(key).await?;
            tx.commit().await?;
            return Ok(Some(path));
        }
        Ok(Some(marker(tx.query_one(select, &[]).await?.try_get(0)?)))
    }

    async fn collect_blob(
        &self,
        objects: &Objects,
        key: &str,
        before: Option<i64>,
    ) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let marker = if before.is_none() && owned_key(key) {
            Self::cleanup_marker(&mut client, objects, key).await?
        } else {
            None
        };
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
        // An orphan scan must not bypass a pending volume check or retry.
        // Returning without committing restores the claimed queue entry.
        let claimed = tx
            .execute("DELETE FROM grad_content_cleanup WHERE key=$1", &[&key])
            .await?;
        if before.is_some() && claimed > 0 {
            return Ok(());
        }
        if before.is_none() && claimed == 0 {
            return Ok(());
        }
        let referenced: bool = tx
            .query_one(include_str!("referenced.sql"), &[&key])
            .await?
            .try_get(0)?;
        if !referenced {
            // A new PUT may have reused the same digest while listing was in progress.
            if let Some(cutoff) = before {
                match objects.head_meta(key).await {
                    Ok(meta) if meta.last_modified.timestamp() >= cutoff => return Ok(()),
                    Ok(_) => (),
                    Err(StoreError::NotFound) => return Ok(()),
                    Err(e) => return Err(e),
                }
            }
            if let Some(path) = &marker {
                if !tokio::fs::metadata(path).await?.is_file() {
                    return Err(StoreError::Storage);
                }
            }
            match objects.delete(key).await {
                Ok(()) => (),
                Err(StoreError::NotFound) if matches!(objects, Objects::S3(_)) => (),
                Err(StoreError::NotFound) if before.is_some() => return Ok(()),
                Err(StoreError::NotFound) => {
                    let marker = marker.ok_or(StoreError::Storage)?;
                    if !tokio::fs::metadata(marker).await?.is_file()
                        || !matches!(objects.head(key).await, Err(StoreError::NotFound))
                    {
                        return Err(StoreError::Storage);
                    }
                }
                Err(e) => return Err(e),
            }
        }
        tx.commit().await?;
        Ok(())
    }
}
