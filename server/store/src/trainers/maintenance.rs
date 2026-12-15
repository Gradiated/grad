use super::*;

// A lost worker may have applied optimizer updates without saving. Fail its
// pending operations even if no replacement worker polls this job kind.
pub(super) async fn expire_leases(tx: &Transaction<'_>) -> Result<()> {
    let expired = tx
        .query(
            "SELECT j.id FROM grad_jobs j JOIN grad_trainers t USING (id)
         WHERE j.kind='trainer' AND j.status='running' AND j.lease_expires_at<=now()
         ORDER BY j.lease_expires_at LIMIT 16 FOR UPDATE OF j,t SKIP LOCKED",
            &[],
        )
        .await?;
    for row in expired {
        finish(tx, row.try_get(0)?, Some("Trainer worker lease expired.")).await?;
    }
    Ok(())
}

/// Perform bounded housekeeping without blocking work leased by another server.
/// User operations and worker mutations lock the trainer before its operations.
impl Store {
    pub async fn maintain_trainers(&self) -> Result<()> {
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        expire_leases(&tx).await?;
        let trainers=tx.query("SELECT t.id,j.status,t.close_seq IS NOT NULL,
            j.status='parked' AND coalesce(t.last_op_at,t.parked_at)<now()-interval '7 days'
            FROM grad_jobs j JOIN grad_trainers t USING(id)
            WHERE j.kind='trainer' AND j.status IN ('queued','parked','running') AND (
                (j.status='parked' AND coalesce(t.last_op_at,t.parked_at)<now()-interval '7 days') OR
                EXISTS(SELECT 1 FROM grad_trainer_ops o WHERE o.trainer_id=t.id AND o.lane='sample'
                    AND o.status='queued' AND o.deadline_at<=now()) OR
                EXISTS(SELECT 1 FROM grad_trainer_snapshots s WHERE s.trainer_id=t.id AND s.status='live'
                    AND coalesce(s.last_sample_at,s.created_at)+t.snapshot_ttl_s*interval '1 second'<now()
                    AND NOT EXISTS(SELECT 1 FROM grad_trainer_ops o WHERE o.trainer_id=t.id AND o.snapshot_seq=s.seq
                        AND o.status IN ('queued','running'))))
            ORDER BY j.updated_at LIMIT 100 FOR UPDATE OF j,t SKIP LOCKED",&[]).await?;
        for row in trainers {
            let id: &str = row.try_get(0)?;
            let status: &str = row.try_get(1)?;
            if row.try_get::<_, Option<bool>>(3)?.unwrap_or(false) {
                finish(&tx, id, None).await?;
                tx.execute("UPDATE grad_jobs SET last_error='Closed after 7 days without an operation.' WHERE id=$1",&[&id]).await?;
                continue;
            }
            ops::expire(&tx, id).await?;
            if status == "queued" && !worker::pending(&tx, id).await? {
                if row.try_get(2)? {
                    finish(&tx, id, None).await?;
                } else {
                    tx.execute("UPDATE grad_jobs j SET status='parked',updated_at=now() FROM grad_trainers t
                        WHERE j.id=$1 AND j.id=t.id AND t.parked_at IS NOT NULL",&[&id]).await?;
                }
            }
        }
        // Each external payload belongs to one operation. Keep loss summaries,
        // saved checkpoints, and artifact identifiers after per-token data expires.
        let removed=tx.query("WITH old AS (
                SELECT id,request_key,result_key,finished_at<now()-interval '24 hours' AS stale
                FROM grad_trainer_ops WHERE finished_at IS NOT NULL AND (
                    request_key IS NOT NULL OR request IS NOT NULL OR
                    (finished_at<now()-interval '24 hours' AND
                     (result_key IS NOT NULL OR (result IS NOT NULL AND type IN ('forward','sample','render')))))
                ORDER BY finished_at LIMIT 500 FOR UPDATE SKIP LOCKED
            ) UPDATE grad_trainer_ops o SET request=NULL, request_key=NULL,
                result_key=CASE WHEN NOT old.stale THEN o.result_key END,
                result=CASE WHEN NOT old.stale OR (old.result_key IS NULL AND o.type NOT IN ('forward','sample','render')) THEN o.result END,
                error=CASE WHEN old.stale AND (old.result_key IS NOT NULL OR
                    (o.result IS NOT NULL AND o.type IN ('forward','sample','render')))
                    THEN jsonb_build_object('code','result_expired','message','This result expired 24 hours after the operation finished.')
                    ELSE o.error END
            FROM old WHERE o.id=old.id RETURNING old.request_key,CASE WHEN old.stale THEN old.result_key END",&[]).await?;
        tx.execute("DELETE FROM grad_endpoint_grants WHERE token_hash IN (SELECT token_hash FROM grad_endpoint_grants
            WHERE expires_at<=now() LIMIT 500 FOR UPDATE SKIP LOCKED)",&[]).await?;
        tx.execute("DELETE FROM grad_endpoint_sessions WHERE (trainer_id,name) IN (SELECT trainer_id,name FROM grad_endpoint_sessions
            WHERE expires_at<=now() LIMIT 500 FOR UPDATE SKIP LOCKED)",&[]).await?;
        tx.execute("DELETE FROM grad_trainer_chunks WHERE (op_id,seq) IN (
            SELECT c.op_id,c.seq FROM grad_trainer_chunks c JOIN grad_trainer_ops o ON o.id=c.op_id
            WHERE c.created_at<now()-interval '15 minutes' AND o.finished_at<now()-interval '15 minutes'
            LIMIT 10000 FOR UPDATE OF c SKIP LOCKED)",&[]).await?;
        tx.commit().await?;
        drop(client);
        for row in removed {
            for col in 0..2 {
                if let Some(key) = row.try_get::<_, Option<&str>>(col)? {
                    self.objects()?.delete(key).await?;
                }
            }
        }
        Ok(())
    }
}
