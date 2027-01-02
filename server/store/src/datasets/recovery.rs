//! Pending versions wait for a worker's fold job (`folds.rs`). Queue one for
//! each dataset that has none, as v0.4.2's maintenance tick did. Only versions
//! that hold a part no fold reads (JSONL) are still merged here.
use crate::{
    outcomes::{self, Failure, Finished},
    segments, Store, StoreError,
};

impl Store {
    pub async fn recover_pending_datasets(&self) -> Result<(), StoreError> {
        self.retire_legacy_scans().await?;
        let client = self.db().await?;
        // A fold whose last attempt's lease expired fails here, not only when a
        // worker next polls, so its back-off starts and a new fold can follow.
        let expired = client
            .query(
                &format!(
                    "UPDATE grad_jobs SET status='failed',finished_at=now(),updated_at=now(),lease_expires_at=NULL,
                   worker_key=NULL,worker_id=NULL,last_error='Dataset worker lease expired'
                 WHERE kind='dataset' AND payload->>'op'='fold' AND status='running'
                   AND attempt>=max_attempts AND lease_expires_at<=now(){}",
                    outcomes::returning()
                ),
                &[],
            )
            .await?;
        Finished::read(&expired, Failure::AttemptsExhausted)?.record();
        // Datasets a fold can be queued for now, 100 a pass, taken in turn
        // from where the last pass stopped: ones that keep failing can't hold
        // back the rest. request_fold checks the same conditions.
        let (cursor, jobs) = self
            .fold_cursor
            .lock()
            .map(|c| c.clone())
            .unwrap_or_default();
        let ids = client
            .query(
                "SELECT v.dataset_id FROM grad_dataset_versions v JOIN grad_datasets d ON d.id=v.dataset_id
                 WHERE v.state='pending' AND v.dataset_id COLLATE \"C\">$1
                   AND NOT EXISTS (SELECT 1 FROM grad_jobs j WHERE j.kind='dataset'
                     AND j.status IN ('queued','running') AND j.payload->>'op'='fold'
                     AND j.payload->>'dataset_id'=v.dataset_id)
                   -- A view whose latest filter didn't complete has nothing to fold,
                   -- and must not fill the batch others need (v0.4.2's unfolded).
                   AND (NOT (d.metadata ? 'view') OR NOT EXISTS (
                     SELECT 1 FROM (SELECT j.status FROM grad_jobs j WHERE j.kind='dataset'
                       AND j.payload->>'op'='filter' AND j.payload->>'dataset_id'=v.dataset_id
                       ORDER BY j.created_at DESC,j.id COLLATE \"C\" DESC LIMIT 1) f
                     WHERE f.status<>'completed'))
                   -- A fold that keeps failing backs off (1 min, doubling, at most an hour).
                   AND NOT EXISTS (SELECT 1 FROM (SELECT count(*) AS n,max(j.finished_at) AS last FROM grad_jobs j
                     WHERE j.kind='dataset' AND j.payload->>'op'='fold' AND j.status='failed'
                       AND j.workspace_id=d.workspace_id AND j.payload->>'dataset_id'=v.dataset_id AND j.finished_at>coalesce(
                         (SELECT max(f.created_at) FROM grad_dataset_folds f WHERE f.dataset_id=v.dataset_id),
                         'epoch'::timestamptz)) b
                     WHERE b.n>0 AND b.last>now()-make_interval(secs=>least(60*power(2,least(b.n-1,6)),3600)))
                   -- A split dataset (a base of 4M rows or more) folds at most every 2 minutes.
                   AND NOT EXISTS (SELECT 1 FROM grad_dataset_folds f WHERE f.dataset_id=v.dataset_id
                     AND f.created_at>now()-interval '120 seconds' AND EXISTS (SELECT 1 FROM grad_dataset_folds b
                       WHERE b.dataset_id=v.dataset_id AND b.kind='base' AND b.rows>=4000000))
                 GROUP BY v.dataset_id ORDER BY v.dataset_id COLLATE \"C\" LIMIT 100",
                &[&cursor],
            )
            .await?;
        // A short batch reached the end: the next pass starts over.
        let next = match ids.last() {
            Some(last) if ids.len() == 100 => last.try_get::<_, String>(0)?,
            _ => String::new(),
        };
        if let Ok(mut c) = self.fold_cursor.lock() {
            c.0 = next;
        }
        // Folds nobody has claimed for 10 minutes, 100 a pass in turn: one no
        // fold can read (JSONL, say one an older writer queued) merges here,
        // and one with nothing left to fold (an inline publish made its head
        // ready) closes. Others wait for a worker.
        let unclaimed = client
            .query(
                "SELECT j.id,j.payload->>'dataset_id' FROM grad_jobs j WHERE j.kind='dataset' AND j.payload->>'op'='fold'
                   AND (j.status='queued' OR (j.status='running' AND j.lease_expires_at<=now()))
                   AND j.updated_at<now()-interval '10 minutes' AND j.payload->>'dataset_id' IS NOT NULL
                   AND j.id COLLATE \"C\">$1
                 ORDER BY j.id COLLATE \"C\" LIMIT 100",
                &[&jobs],
            )
            .await?;
        let next = match unclaimed.last() {
            Some(last) if unclaimed.len() == 100 => last.try_get::<_, String>(0)?,
            _ => String::new(),
        };
        if let Ok(mut c) = self.fold_cursor.lock() {
            c.1 = next;
        }
        drop(client);
        let mut result = Ok(());
        for row in ids {
            // A missing object in one dataset must not stall the others.
            if let Err(e) = self.fold_pending(row.try_get(0)?).await {
                result = Err(e);
            }
        }
        for row in unclaimed {
            if let Err(e) = self
                .settle_unclaimed(row.try_get(0)?, row.try_get(1)?)
                .await
            {
                result = Err(e);
            }
        }
        result
    }

    async fn settle_unclaimed(&self, job: &str, id: &str) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        // The job first, as a claim locks it: a worker claiming it meanwhile
        // takes it, and this pass leaves it alone.
        let unclaimed = tx
            .query_opt(
                "SELECT workspace_id FROM grad_jobs WHERE id=$1 AND kind='dataset'
                   AND payload->>'op'='fold' AND payload->>'dataset_id'=$2
                   AND (status='queued' OR (status='running' AND lease_expires_at<=now()))
                 FOR UPDATE SKIP LOCKED",
                &[&job, &id],
            )
            .await?;
        let Some(row) = unclaimed else {
            return Ok(());
        };
        if let Some((_, closed)) =
            super::folds::finish_unowned_fold(&tx, job, row.try_get(0)?, id).await?
        {
            return outcomes::commit(tx, closed).await;
        }
        if self.fold_blocked(&tx, id).await? {
            tx.commit().await?;
            drop(client);
            return self.recover_dataset(id).await;
        }
        let mut done = Finished::default();
        if self.fold_input(&tx, id).await?.is_none() {
            let completed = tx.query(
                &format!("UPDATE grad_jobs SET status='completed',finished_at=now(),updated_at=now(),worker_id=NULL,
                   lease_expires_at=NULL,last_error=NULL
                 WHERE id=$1 AND kind='dataset' AND (status='queued' OR (status='running' AND lease_expires_at<=now())){}",
                 outcomes::returning()),
                &[&job],
            )
            .await?;
            done = Finished::read(&completed, Failure::JobError)?;
        }
        outcomes::commit(tx, done).await
    }

    async fn fold_pending(&self, id: &str) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let queued = self.request_fold(&tx, id, false).await?;
        let blocked = !queued && self.fold_blocked(&tx, id).await?;
        tx.commit().await?;
        drop(client);
        if blocked {
            return self.recover_dataset(id).await;
        }
        Ok(())
    }

    /// The native server runs these operations inline. An old worker may
    /// still finish its lease during a rolling upgrade. Once it expires,
    /// make the failure visible and free only empty filter placeholders.
    async fn retire_legacy_scans(&self) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let failed = tx.query(
            &format!("UPDATE grad_jobs SET status='failed',finished_at=now(),updated_at=now(),
                worker_id=NULL,worker_key=NULL,lease_expires_at=NULL,
                last_error='Dataset operation interrupted by a server upgrade. Retry the request.'
             WHERE kind='dataset' AND payload->>'op' IN ('filter','export')
               AND (status='queued' OR (status='running' AND coalesce(lease_expires_at<=now(),true)))
             RETURNING workspace_id,payload->>'dataset_id',payload->>'op',{}", outcomes::columns("grad_jobs")), &[]).await?;
        let done = Finished::read(&failed, Failure::JobError)?;
        for job in failed {
            if job.try_get::<_, &str>(2)? != "filter" {
                continue;
            }
            // The previous writer reserved version 1 without writing parts.
            // A successful filter publishes its matches (even zero) at version 2.
            tx.execute(
                "DELETE FROM grad_datasets d WHERE d.workspace_id=$1 AND d.id=$2 AND d.metadata ? 'view'
                   AND d.version=1 AND d.ready_version=0 AND d.record_count=0
                   AND EXISTS (SELECT FROM grad_dataset_versions v WHERE v.dataset_id=d.id AND v.version=1 AND v.state='pending')
                   AND NOT EXISTS (SELECT FROM grad_dataset_parts p WHERE p.dataset_id=d.id)
                   AND NOT EXISTS (SELECT FROM grad_dataset_folds f WHERE f.dataset_id=d.id)
                   AND NOT EXISTS (SELECT FROM grad_sources s WHERE s.dataset_id=d.id)
                   AND NOT EXISTS (SELECT FROM grad_runs r WHERE r.dataset_id=d.id)
                   AND NOT EXISTS (SELECT FROM grad_evals e WHERE e.dataset_id=d.id)
                   AND NOT EXISTS (SELECT FROM grad_jobs j WHERE j.payload->>'dataset_id'=d.id
                      AND j.kind IN ('import','dataset') AND j.status IN ('queued','running'))",
                &[&job.try_get::<_,&str>(0)?,&job.try_get::<_,Option<&str>>(1)?]).await?;
        }
        outcomes::commit(tx, done).await
    }

    /// Merges a dataset's pending JSONL versions in memory, as 0.5.0 did.
    async fn recover_dataset(&self, id: &str) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let fold = tx
            .query_opt(
                "SELECT id, status='running' AND coalesce(lease_expires_at>now(),false) AS leased
               FROM grad_jobs WHERE kind='dataset' AND payload->>'op'='fold'
                 AND status IN ('queued','running') AND payload->>'dataset_id'=$1 FOR UPDATE",
                &[&id],
            )
            .await?;
        if fold
            .as_ref()
            .is_some_and(|job| job.get::<_, bool>("leased"))
        {
            return Ok(());
        }

        // A filter creates its destination version before producing any parts.
        // Never publish that placeholder as an empty dataset.
        let Some(row) = tx
            .query_opt(
                "SELECT workspace_id,version,ready_version FROM grad_datasets d WHERE id=$1
               AND (NOT (metadata ? 'view') OR coalesce((
                 SELECT status='completed' FROM grad_jobs
                 WHERE kind='dataset' AND payload->>'op'='filter' AND payload->>'dataset_id'=d.id
                 ORDER BY created_at DESC,id COLLATE \"C\" DESC LIMIT 1),true))
             FOR UPDATE SKIP LOCKED",
                &[&id],
            )
            .await?
        else {
            return Ok(());
        };
        let version: i32 = row.try_get("version")?;
        if version > row.try_get::<_, i32>("ready_version")? {
            // The head may have changed since fold_pending released its transaction.
            // A reset can remove the last JSONL input. Leave its worker job alone.
            if !self.fold_blocked(&tx, id).await? {
                return Ok(());
            }
            let records = self
                .load_parts(&tx, row.try_get("workspace_id")?, id, version)
                .await?;
            let count = tokio::task::spawn_blocking(move || segments::merge(records).len() as i64)
                .await
                .map_err(|_| StoreError::Storage)?;
            let n = tx
                .execute(
                    "UPDATE grad_dataset_versions SET state='ready',ready_at=now(),record_count=$3
                 WHERE dataset_id=$1 AND version=$2 AND state='pending'",
                    &[&id, &version, &count],
                )
                .await?;
            if n != 1 {
                return Err(StoreError::Conflict);
            }
            tx.execute(
                "UPDATE grad_datasets d SET ready_version=$2,record_count=$3,
                   updated_at=now(), metadata=d.metadata || coalesce(v.import_metadata,'{}')
                 FROM grad_dataset_versions v WHERE d.id=$1 AND v.dataset_id=d.id AND v.version=$2",
                &[&id, &version, &count],
            )
            .await?;
        }
        super::folds::supersede_covered(&tx, id).await?;
        let mut done = Finished::default();
        if let Some(job) = fold {
            let completed = tx
                .query(
                    &format!(
                        "UPDATE grad_jobs SET status='completed',finished_at=now(),updated_at=now(),
                 worker_id=NULL,worker_key=NULL,lease_expires_at=NULL,last_error=NULL WHERE id=$1{}",
                        outcomes::returning()
                    ),
                    &[&job.try_get::<_, &str>("id")?],
                )
                .await?;
            done = Finished::read(&completed, Failure::JobError)?;
        }
        outcomes::commit(tx, done).await
    }
}
