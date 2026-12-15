//! Older writers leave versions pending until a fold job merges their parts.
//! Native readers merge those same parts directly. Publish their count and
//! retire obsolete folds, including leases that expire after the cutover.
use crate::{segments, Store, StoreError};

impl Store {
    pub async fn recover_pending_datasets(&self) -> Result<(), StoreError> {
        self.retire_legacy_scans().await?;
        let ids = self
            .client()
            .await?
            .query(
                "SELECT dataset_id FROM grad_dataset_versions WHERE state='pending'
             UNION SELECT payload->>'dataset_id' FROM grad_jobs
                WHERE kind='dataset' AND payload->>'op'='fold'
                  AND status IN ('queued','running') AND payload->>'dataset_id' IS NOT NULL",
                &[],
            )
            .await?;
        let mut result = Ok(());
        for row in ids {
            // A missing object in one dataset must not stall the others.
            if let Err(e) = self.recover_dataset(row.try_get(0)?).await {
                result = Err(e);
            }
        }
        result
    }

    /// The native server runs these operations inline. An old worker may
    /// still finish its lease during a rolling upgrade. Once it expires,
    /// make the failure visible and free only empty filter placeholders.
    async fn retire_legacy_scans(&self) -> Result<(), StoreError> {
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        let failed = tx.query(
            "UPDATE grad_jobs SET status='failed',finished_at=now(),updated_at=now(),
                worker_id=NULL,worker_key=NULL,lease_expires_at=NULL,
                last_error='Dataset operation interrupted by a server upgrade. Retry the request.'
             WHERE kind='dataset' AND payload->>'op' IN ('filter','export')
               AND (status='queued' OR (status='running' AND coalesce(lease_expires_at<=now(),true)))
             RETURNING workspace_id,payload->>'dataset_id',payload->>'op'", &[]).await?;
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
        tx.commit().await?;
        Ok(())
    }

    async fn recover_dataset(&self, id: &str) -> Result<(), StoreError> {
        let mut client = self.client().await?;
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
                "UPDATE grad_datasets SET ready_version=$2,record_count=$3 WHERE id=$1",
                &[&id, &version, &count],
            )
            .await?;
        }
        tx.execute(
            "UPDATE grad_dataset_versions SET state='superseded'
             WHERE dataset_id=$1 AND version<$2 AND state='pending'",
            &[&id, &version],
        )
        .await?;
        if let Some(job) = fold {
            tx.execute(
                "UPDATE grad_jobs SET status='completed',finished_at=now(),updated_at=now(),
                 worker_id=NULL,worker_key=NULL,lease_expires_at=NULL,last_error=NULL WHERE id=$1",
                &[&job.try_get::<_, &str>("id")?],
            )
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }
}
