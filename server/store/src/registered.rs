//! Private machines are addressed by immutable registration, never by a
//! user-supplied host name or by the worker ID in a claim request.
use crate::{
    new_id,
    outcomes::{self, Failure, Finished},
    Store, StoreError,
};
use serde_json::Value;

const VIEW: &str = "jsonb_build_object('id',id,'name',name,'workspace_id',workspace_id,'last_seen_at',last_seen_at,'created_at',created_at)";

impl Store {
    pub async fn register_worker(
        &self,
        ws: &str,
        owner: &str,
        name: &str,
        hash: &str,
    ) -> Result<Value, StoreError> {
        let row=self.db().await?.query_opt(&format!("INSERT INTO grad_registered_workers(id,workspace_id,owner,name,token_hash)
            VALUES($1,$2,$3,$4,$5) ON CONFLICT(token_hash) DO UPDATE SET name=excluded.name
            WHERE grad_registered_workers.workspace_id=excluded.workspace_id AND grad_registered_workers.owner=excluded.owner
            AND grad_registered_workers.name=excluded.name AND grad_registered_workers.revoked_at IS NULL
            RETURNING {VIEW}"), &[&new_id("wrk"),&ws,&owner,&name,&hash]).await.map_err(|e|if e.code()==Some(&crate::tokio_postgres::error::SqlState::UNIQUE_VIOLATION){StoreError::Conflict}else{e.into()})?.ok_or(StoreError::Conflict)?;
        Ok(row.try_get(0)?)
    }

    pub async fn registered_workers(
        &self,
        ws: &str,
        owner: &str,
    ) -> Result<Vec<Value>, StoreError> {
        // A long training run does not poll for new work. Its lease is
        // authoritative even if the last poll was hours ago.
        let query = format!(
            "SELECT {VIEW} || jsonb_build_object('active_run_id', (
                SELECT j.id FROM grad_jobs j
                WHERE j.workspace_id=w.workspace_id AND j.worker_key='registered:' || w.id
                  AND j.status='running' AND j.worker_id IS NOT NULL AND j.lease_expires_at > now()
                LIMIT 1
            )) FROM grad_registered_workers w
            WHERE workspace_id=$1 AND owner=$2 AND revoked_at IS NULL ORDER BY name"
        );
        self.db()
            .await?
            .query(&query, &[&ws, &owner])
            .await?
            .into_iter()
            .map(|r| Ok(r.try_get(0)?))
            .collect()
    }

    pub async fn revoke_worker(&self, ws: &str, owner: &str, id: &str) -> Result<(), StoreError> {
        let mut db = self.db().await?;
        let tx = db.transaction().await?;
        tx.execute("UPDATE grad_registered_workers SET revoked_at=now() WHERE id=$1 AND workspace_id=$2 AND owner=$3 AND revoked_at IS NULL",
            &[&id,&ws,&owner]).await?;
        let changed=tx.query(&format!("UPDATE grad_jobs SET status='cancelled',finished_at=now(),updated_at=now(),lease_expires_at=NULL
            WHERE workspace_id=$2 AND payload->>'executor'='registered' AND payload->>'assignment'=$1
            AND status IN ('queued','running') AND EXISTS(SELECT FROM grad_registered_workers
            WHERE id=$1 AND workspace_id=$2 AND owner=$3 AND revoked_at IS NOT NULL) RETURNING id, {}",outcomes::columns("grad_jobs")), &[&id,&ws,&owner]).await?;
        for row in &changed {
            crate::checkpoints::pin(&tx, row.try_get("id")?).await?;
        }
        outcomes::commit(tx, Finished::read(&changed, Failure::JobError)?).await
    }

    pub async fn registered_key(&self, hash: &str) -> Result<Option<String>, StoreError> {
        Ok(self
            .db()
            .await?
            .query_opt(
                "SELECT id FROM grad_registered_workers WHERE token_hash=$1 AND revoked_at IS NULL",
                &[&hash],
            )
            .await?
            .map(|row| row.get(0)))
    }
}

pub(crate) async fn candidate(
    tx: &crate::db::Transaction<'_>,
    id: &str,
) -> Result<Option<String>, StoreError> {
    // Serialize only this machine. A revoke either fences the new lease
    // or is already visible when this statement acquires the row.
    let Some(row)=tx.query_opt("UPDATE grad_registered_workers SET last_seen_at=now() WHERE id=$1 AND revoked_at IS NULL RETURNING workspace_id",&[&id]).await? else{return Ok(None)};
    let ws: &str = row.try_get(0)?;
    Ok(tx.query_opt("SELECT id FROM grad_jobs WHERE workspace_id=$1 AND kind='train'
        AND status='queued' AND NOT (payload ? 'encrypted_resume') AND payload->>'executor'='registered' AND payload->>'assignment'=$2
        AND NOT EXISTS (SELECT FROM grad_jobs active WHERE active.status='running' AND active.payload->>'assignment'=$2)
        ORDER BY created_at,id LIMIT 1 FOR UPDATE SKIP LOCKED", &[&ws,&id]).await?.map(|row|row.get(0)))
}
