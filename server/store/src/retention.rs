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
            AND j.finished_at<=now()-make_interval(days=>$2)",
            &[&ws, &days],
        )
        .await?;
        tx.execute("WITH removed AS (
            DELETE FROM grad_eval_outputs WHERE id IN (
              SELECT o.id FROM grad_eval_outputs o JOIN grad_jobs j ON j.id=o.eval_id
              WHERE j.workspace_id=$1 AND j.kind='eval' AND j.finished_at<=now()-make_interval(days=>$2)
              LIMIT 1000 FOR UPDATE OF o SKIP LOCKED)
            RETURNING trajectory_key)
            INSERT INTO grad_content_cleanup(key) SELECT trajectory_key FROM removed
            WHERE trajectory_key IS NOT NULL ON CONFLICT DO NOTHING", &[&ws,&days]).await?;
        let candidates=tx.query("SELECT d.id FROM grad_datasets d WHERE d.workspace_id=$1
          AND d.updated_at<=now()-make_interval(days=>$2)
          AND NOT EXISTS (SELECT FROM grad_runs r JOIN grad_jobs j USING(id)
            WHERE r.dataset_id=d.id AND (j.finished_at IS NULL OR j.finished_at>now()-make_interval(days=>$2)))
          AND NOT EXISTS (SELECT FROM grad_evals e JOIN grad_jobs j USING(id)
            WHERE e.dataset_id=d.id AND (j.finished_at IS NULL OR j.finished_at>now()-make_interval(days=>$2)))
          AND NOT EXISTS (SELECT FROM grad_jobs j WHERE j.workspace_id=$1 AND (j.finished_at IS NULL OR j.finished_at>now()-make_interval(days=>$2))
            AND (j.payload->>'dataset_id'=d.id OR j.payload#>>'{params,source_dataset_id}'=d.id))
          ORDER BY d.updated_at LIMIT 16 FOR UPDATE OF d SKIP LOCKED", &[&ws,&days]).await?;
        for row in candidates {
            Self::remove_dataset(&tx, ws, row.get(0), Some(days)).await?;
        }
        tx.commit().await?;
        Ok(())
    }

    pub(crate) async fn remove_dataset(
        tx: &Transaction<'_>,
        ws: &str,
        id: &str,
        days: Option<i32>,
    ) -> Result<bool, StoreError> {
        // Serialize with resume, then check again after acquiring the job locks.
        let jobs=tx.query("SELECT finished_at IS NULL OR finished_at>now()-make_interval(days=>$3)
          FROM grad_jobs WHERE workspace_id=$1 AND (id IN (SELECT id FROM grad_runs WHERE dataset_id=$2
          UNION ALL SELECT id FROM grad_evals WHERE dataset_id=$2)
          OR payload->>'dataset_id'=$2 OR payload#>>'{params,source_dataset_id}'=$2)
          FOR UPDATE", &[&ws,&id,&days.unwrap_or(0)]).await?;
        if jobs.iter().any(|r| r.get::<_, bool>(0)) {
            return Ok(false);
        }
        tx.execute("INSERT INTO grad_content_cleanup(key)
          SELECT key FROM grad_dataset_parts WHERE dataset_id=$1 AND key IS NOT NULL
          UNION SELECT key FROM grad_dataset_fold_files f JOIN grad_dataset_folds d ON d.id=f.fold_id WHERE d.dataset_id=$1
          ON CONFLICT DO NOTHING", &[&id]).await?;
        tx.execute("UPDATE grad_runs SET deleted_dataset_id=dataset_id,dataset_id=NULL WHERE dataset_id=$1",&[&id]).await?;
        tx.execute(
            "UPDATE grad_evals SET dataset_id=NULL WHERE dataset_id=$1",
            &[&id],
        )
        .await?;
        tx.execute(
            "DELETE FROM grad_datasets WHERE id=$1 AND workspace_id=$2",
            &[&id, &ws],
        )
        .await?;
        Ok(true)
    }
}
