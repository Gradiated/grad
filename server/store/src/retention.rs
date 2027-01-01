use crate::{db::Transaction, Store, StoreError};

impl Store {
    pub async fn next_retention_workspace(
        &self,
        after: &str,
    ) -> Result<Option<String>, StoreError> {
        let row=self.db().await?.query_opt(
            "SELECT workspace_id FROM (
             (SELECT workspace_id FROM grad_datasets WHERE workspace_id>$1 ORDER BY workspace_id LIMIT 1)
             UNION ALL
             (SELECT workspace_id FROM grad_media WHERE workspace_id>$1 ORDER BY workspace_id LIMIT 1)
             UNION ALL
             (SELECT workspace_id FROM grad_jobs WHERE workspace_id>$1 AND kind IN ('eval','train') ORDER BY workspace_id LIMIT 1)
             ) w ORDER BY workspace_id LIMIT 1", &[&after]).await?;
        Ok(row.map(|r| r.get(0)))
    }

    pub async fn expire_content(&self, ws: &str, days: i32) -> Result<(), StoreError> {
        if !(7..=365).contains(&days) {
            return Err(StoreError::Configuration);
        }
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        tx.execute(
            "UPDATE grad_artifacts a SET expires_at=now() FROM grad_jobs j
            WHERE a.workspace_id=$1 AND a.run_id=j.id AND j.workspace_id=$1
            AND a.kind='checkpoint' AND NOT a.best AND NOT a.final
            AND a.expired_at IS NULL AND a.expires_at>now()
            AND j.status='completed' AND j.finished_at<=now()-make_interval(days=>$2)
            AND NOT EXISTS (
                SELECT FROM grad_evals e JOIN grad_jobs eval USING(id)
                WHERE e.run_id=a.run_id AND e.models->>0=a.id
                  AND eval.workspace_id=a.workspace_id AND eval.finished_at IS NULL
            )",
            &[&ws, &days],
        )
        .await?;
        let evals = tx
            .query(
                "SELECT e.id FROM grad_evals e JOIN grad_jobs j USING(id)
             WHERE j.workspace_id=$1 AND j.kind='eval' AND NOT e.outputs_expired
               AND j.finished_at<=now()-make_interval(days=>$2)
               AND NOT EXISTS (SELECT FROM grad_active_eval_inputs WHERE workspace_id=$1 AND eval_id=e.id)
             ORDER BY j.finished_at LIMIT 16 FOR UPDATE OF e SKIP LOCKED",
                &[&ws, &days],
            )
            .await?;
        for row in evals {
            let id: &str = row.get(0);
            tx.execute(include_str!("expire_evals.sql"), &[&id, &ws])
                .await?;
        }
        crate::media::expire(&tx, ws, days, self.queue_version_purge).await?;
        let candidates = tx
            .query(include_str!("expired_datasets.sql"), &[&ws, &days])
            .await?;
        for row in candidates {
            self.remove_dataset(&tx, ws, row.get(0), Some(days)).await?;
        }
        tx.commit().await?;
        Ok(())
    }

    pub(crate) async fn remove_dataset(
        &self,
        tx: &Transaction<'_>,
        ws: &str,
        id: &str,
        days: Option<i32>,
    ) -> Result<bool, StoreError> {
        // Syncs lock their source before enqueueing. Skip busy sources and jobs,
        // then check consumers in a new statement so a just-committed import is visible.
        let locks = tx
            .query_one(
                "WITH consumers AS MATERIALIZED (
             SELECT DISTINCT id FROM grad_dataset_consumers WHERE workspace_id=$1 AND dataset_id=$2
           ), locked AS (
             SELECT j.id FROM grad_jobs j JOIN consumers USING(id) FOR UPDATE OF j SKIP LOCKED
           ), locked_sources AS (
             SELECT id FROM grad_sources WHERE workspace_id=$1 AND dataset_id=$2 FOR UPDATE SKIP LOCKED
           ) SELECT (SELECT count(*) FROM locked) = (SELECT count(*) FROM consumers)
             AND (SELECT count(*) FROM locked_sources) =
                 (SELECT count(*) FROM grad_sources WHERE workspace_id=$1 AND dataset_id=$2)",
                &[&ws, &id],
            )
            .await?;
        if !locks.get::<_, bool>(0) {
            return Ok(false);
        }
        let busy = tx
            .query_one(
                "SELECT EXISTS (SELECT FROM grad_dataset_consumers
              WHERE workspace_id=$1 AND dataset_id=$2 AND last_use>now()-make_interval(days=>$3))
           OR ($3>0 AND EXISTS (SELECT FROM grad_dataset_versions WHERE dataset_id=$2 AND state='pending'))",
                &[&ws, &id, &days.unwrap_or(0)],
            )
            .await?;
        if busy.get::<_, bool>(0) {
            return Ok(false);
        }
        if self.queue_version_purge && uuid::Uuid::parse_str(ws).is_ok() {
            crate::purge::record_deletion(tx, ws, id).await?;
        }
        // Preserve the immutable version for trusted cleanup. Legacy blob
        // maintenance selects only due entries and cannot delete these objects.
        tx.execute(
            "INSERT INTO grad_content_cleanup(key,queued_at)
             SELECT key,'infinity'::timestamptz FROM grad_dataset_parts
             WHERE dataset_id=$1 AND starts_with(key,'/encrypted/')
             ON CONFLICT (key) DO NOTHING",
            &[&id],
        )
        .await?;
        tx.execute("INSERT INTO grad_content_cleanup(key)
          SELECT CASE WHEN position('/' in key)=0 THEN $2||'/'||key ELSE key END
          FROM grad_dataset_parts WHERE dataset_id=$1 AND key IS NOT NULL AND NOT starts_with(key,'/encrypted/')
          UNION SELECT key FROM grad_dataset_fold_files f JOIN grad_dataset_folds d ON d.id=f.fold_id WHERE d.dataset_id=$1
          ON CONFLICT (key) DO UPDATE SET queued_at=now(),orphan_before=NULL,missing_since=NULL", &[&id,&crate::blobs::hash(ws)]).await?;
        tx.execute("UPDATE grad_jobs SET input_expired=true WHERE id IN (SELECT id FROM grad_runs WHERE dataset_id=$1)",&[&id]).await?;
        tx.execute("UPDATE grad_runs SET deleted_dataset_id=dataset_id,dataset_id=NULL WHERE dataset_id=$1",&[&id]).await?;
        tx.execute(
            "UPDATE grad_evals e SET dataset_id=NULL,writeback_superseded=EXISTS (
              SELECT FROM grad_dataset_versions v WHERE v.dataset_id=$1 AND v.version=e.scored_dataset_version
                AND v.version<>e.dataset_version AND v.state IN ('pending','superseded'))
             WHERE e.dataset_id=$1",
            &[&id],
        )
        .await?;
        // A scheduled or paused source must outlive its expired content. Rebind
        // it to a new empty dataset so old version IDs can never alias new rows.
        let replacement = crate::new_id("ds");
        if days.is_some() {
            tx.execute(
                "WITH dest AS (
                   INSERT INTO grad_datasets(id,workspace_id,name,created_at,updated_at)
                   SELECT $3,$1,$3,now(),now() WHERE EXISTS (
                     SELECT FROM grad_sources WHERE dataset_id=$2 AND workspace_id=$1)
                   RETURNING id
                 ) UPDATE grad_sources SET dataset_id=dest.id,pending_records=0,last_version_at=NULL
                   FROM dest WHERE dataset_id=$2 AND workspace_id=$1",
                &[&ws, &id, &replacement],
            )
            .await?;
        }
        tx.execute(
            "WITH removed AS (
               DELETE FROM grad_datasets WHERE id=$1 AND workspace_id=$2
               RETURNING name,metadata,created_at,idempotency_key,request_hash
             ) UPDATE grad_datasets SET name=removed.name,metadata=removed.metadata,
               created_at=removed.created_at,idempotency_key=removed.idempotency_key,
               request_hash=removed.request_hash FROM removed WHERE id=$3",
            &[&id, &ws, &replacement],
        )
        .await?;
        Ok(true)
    }
}
