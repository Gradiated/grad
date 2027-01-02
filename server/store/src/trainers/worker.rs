use super::*;

pub(super) fn int(body: &Value, field: &str) -> Result<i32> {
    body[field]
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .filter(|n| *n >= 0)
        .ok_or(StoreError::InvalidFilter)
}

pub(super) async fn leased(tx: &Transaction<'_>, id: &str, body: &Value) -> Result<String> {
    let worker = text(body, "worker_id")?;
    let key = text(body, "worker_key")?;
    let attempt = int(body, "attempt")?;
    let row = tx
        .query_opt(
            "SELECT j.workspace_id FROM grad_jobs j JOIN grad_trainers t USING(id)
        WHERE j.id=$1 AND j.worker_id=$2 AND j.worker_key=$3 AND j.attempt=$4 AND j.status='running'
          AND j.lease_expires_at>now() FOR UPDATE OF j,t",
            &[&id, &worker, &key, &attempt],
        )
        .await?
        .ok_or(StoreError::Conflict)?;
    Ok(row.try_get(0)?)
}

pub(super) async fn pending(tx: &Transaction<'_>, id: &str) -> Result<bool> {
    Ok(tx.query_opt("SELECT 1 FROM grad_trainer_ops WHERE trainer_id=$1 AND status IN ('queued','running') LIMIT 1",&[&id]).await?.is_some())
}

impl Store {
    pub async fn claim_trainer(&self, request: &crate::WorkerClaim<'_>) -> Result<Option<Value>> {
        if !request.capabilities.interactive {
            return Ok(None);
        }
        let (worker, key, seconds) = (request.worker, request.key, request.seconds);
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if !crate::internal::lock_claim(&tx, key).await? {
            return Ok(None);
        }
        let mut done = maintenance::expire_leases(&tx).await?;
        let held = crate::queue::held_job(&tx, "trainer", worker, key).await?;
        let replay = held.is_some();
        let (id, timed) = if let Some(id) = held {
            // A rejected replay must not roll back unrelated lease expirations.
            tx.control("SAVEPOINT replay_lease").await?;
            tx.execute(
                "UPDATE grad_jobs SET lease_seconds=$2,
                 lease_expires_at=now()+$2::int*interval '1 second',updated_at=now() WHERE id=$1",
                &[&id, &seconds],
            )
            .await?;
            (id, Timed::default())
        } else {
            let Some(id) = self
                .candidate(&tx, crate::limits::Pool::Trainer(&request.capabilities))
                .await?
            else {
                outcomes::commit(tx, done).await?;
                return Ok(None);
            };
            if tx
                .query_opt(
                    "SELECT FROM grad_trainers WHERE id=$1 AND ($2 OR task<>'embedding')
                     FOR UPDATE SKIP LOCKED",
                    &[&id, &request.capabilities.encoder_trainer],
                )
                .await?
                .is_none()
            {
                outcomes::commit(tx, done).await?;
                return Ok(None);
            }
            let claimed = tx.query_one(
                &format!("UPDATE grad_jobs SET worker_id=$2,worker_key=$3,attempt=attempt+1,status='running',lease_seconds=$4,
                 lease_expires_at=now()+$4::int*interval '1 second',updated_at=now() WHERE id=$1 RETURNING {}",
                 timing::columns("grad_jobs")),
                &[&id,&worker,&key,&seconds],
            ).await?;
            let timed = Timed::claim(&claimed)?;
            (id, timed)
        };
        let id = id.as_str();
        let row = tx.query_one(include_str!("claim.sql"), &[&id]).await?;
        let job: Value = row.try_get(0)?;
        let private = ["resume", "base"].iter().any(|&field| {
            job[field]["storage_key"]
                .as_str()
                .is_some_and(|k| k.starts_with('/'))
        });
        let downgraded = !request.capabilities.encoder_trainer
            && TrainerTask::from_trainer(&job["trainer"])? == TrainerTask::Embedding;
        if replay && (private || downgraded) {
            // Leave the active attempt and its original deadline intact.
            tx.control("ROLLBACK TO SAVEPOINT replay_lease").await?;
            outcomes::commit(tx, done).await?;
            return Ok(None);
        }
        let reason = if private {
            Some("The starting checkpoint or artifact cannot be delivered to a trainer worker.")
        } else if row.try_get::<_, bool>(1)? {
            Some("Starting checkpoint or artifact is unavailable.")
        } else {
            None
        };
        if let Some(reason) = reason {
            done.add(finish(&tx, id, Some(reason)).await?);
            outcomes::commit(tx, done).await?;
            timed.record();
            return Ok(None);
        }
        outcomes::commit(tx, done).await?;
        timed.record();
        Ok(Some(job))
    }

    pub async fn trainer_lease(&self, id: &str, request: &Value) -> Result<String> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let ws = leased(&tx, id, request).await?;
        tx.commit().await?;
        Ok(ws)
    }

    pub async fn trainer_heartbeat(&self, id: &str, request: &Value) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        leased(&tx, id, request).await?;
        let seconds = request
            .get("lease_seconds")
            .map(|_| int(request, "lease_seconds"))
            .transpose()?;
        if seconds.is_some_and(|s| !(30..=3600).contains(&s)) {
            return Err(StoreError::InvalidFilter);
        }
        let row=tx.query_one("UPDATE grad_jobs SET lease_seconds=coalesce($2,lease_seconds),
            lease_expires_at=now()+coalesce($2,lease_seconds)*interval '1 second',updated_at=now() WHERE id=$1
            RETURNING jsonb_build_object('lease_expires_at',lease_expires_at,'status',status,'stop_reason',NULL,'should_stop',false)",&[&id,&seconds]).await?;
        tx.commit().await?;
        Ok(row.try_get(0)?)
    }

    pub async fn trainer_ready(&self, id: &str, request: &Value) -> Result<()> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        leased(&tx, id, request).await?;
        let info = json!({"tokenizer_repo":request["tokenizer_repo"],"tokenizer_revision":request["tokenizer_revision"],
            "template_revision":request["template_revision"],"stop_token_ids":request["stop_token_ids"]});
        let limit = request
            .get("max_seq_len")
            .map(|_| int(request, "max_seq_len"))
            .transpose()?;
        tx.execute(
            "UPDATE grad_trainers SET parked_at=NULL,ready_attempt=$2,info=$3,ready_at=coalesce(ready_at,now()),
            max_seq_len=least(max_seq_len,$4) WHERE id=$1",
            &[&id, &int(request, "attempt")?, &info, &limit],
        )
        .await?;
        tx.commit().await?;
        Ok(())
    }

    pub async fn trainer_complete(&self, id: &str, request: &Value) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let ws = leased(&tx, id, request).await?;
        let t = lock(&tx, &ws, id).await?;
        // A shutdown can overtake a claim. Before ready, with no operation
        // taken on this attempt, the previous saved state is still current.
        // Once work starts only a checkpointed park can safely requeue it.
        let untouched = request["status"] == "abandoned"
            && request["reason"] == "compute_reclaimed"
            && t["ready_attempt"] != t["attempt"]
            && tx
                .query_opt(
                    "SELECT 1 FROM grad_trainer_ops WHERE trainer_id=$1 AND attempt=$2 LIMIT 1",
                    &[&id, &int(request, "attempt")?],
                )
                .await?
                .is_none();
        let closing = !t["close_seq"].is_null();
        if untouched {
            ops::expire(&tx, id).await?;
        }
        let busy = pending(&tx, id).await?;
        let closed = closing && !busy;
        let status = if untouched && !closed {
            // Keep parked_at through loading. If the waking request expired,
            // return to idle. A new session still needs its first ready reply.
            let status = if !busy && !t["parked_at"].is_null() {
                "parked"
            } else {
                "queued"
            };
            tx.execute(
                "UPDATE grad_jobs SET status=$2,worker_id=NULL,worker_key=NULL,
                    lease_expires_at=NULL,updated_at=now() WHERE id=$1",
                &[&id, &status],
            )
            .await?;
            tx.commit().await?;
            status
        } else {
            let error = match request["status"].as_str() {
                Some("completed") if closed => None,
                Some("abandoned") if untouched && closed => None,
                Some("failed" | "abandoned") => Some(
                    request["error"]
                        .as_str()
                        .unwrap_or("The trainer worker stopped without saving state."),
                ),
                _ => return Err(StoreError::Conflict),
            };
            let done = finish(&tx, id, error).await?;
            outcomes::commit(tx, done).await?;
            if error.is_none() {
                "completed"
            } else {
                "failed"
            }
        };
        drop(client);
        if untouched {
            self.notify(id).await;
        }
        let trainer = self.trainer(&ws, id).await?;
        Ok(
            json!({"job_id":id,"kind":"trainer","status":status,"trainer":trainer,"run":null,"artifact":null,"import":null,"eval":null}),
        )
    }

    pub async fn park_trainer(&self, id: &str, request: &Value) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let ws = leased(&tx, id, request).await?;
        let t = lock(&tx, &ws, id).await?;
        ops::expire(&tx, id).await?;
        let busy = pending(&tx, id).await?;
        if busy && request["draining"] != true {
            return Ok(json!({"parked":false}));
        }
        if t["mode"] != "sample"
            && (request["checkpoint_id"].is_null()
                || request["checkpoint_id"] != t["state_checkpoint_id"])
        {
            return Err(StoreError::InvalidFilter);
        }
        let mut done = Finished::default();
        if !busy && !t["close_seq"].is_null() {
            done = finish(&tx, id, None).await?;
        } else {
            tx.execute("UPDATE grad_trainer_ops SET status='queued',started_at=NULL,attempt=NULL WHERE trainer_id=$1 AND status='running'",&[&id]).await?;
            tx.execute("UPDATE grad_jobs SET status=$2,worker_id=NULL,worker_key=NULL,lease_expires_at=NULL,updated_at=now() WHERE id=$1",&[&id,&if busy {"queued"}else{"parked"}]).await?;
            tx.execute("UPDATE grad_trainers SET parked_at=now(),ready_ms=ready_ms+
               greatest(0,extract(epoch from now()-ready_at)*1000)::bigint,ready_at=NULL WHERE id=$1",&[&id]).await?;
        }
        outcomes::commit(tx, done).await?;
        Ok(json!({"parked":true}))
    }
}

const RUNNABLE: &str = "o.status='queued' AND (
 (o.lane='sample' AND o.deadline_at>now() AND EXISTS(SELECT 1 FROM grad_trainer_snapshots s
     WHERE s.trainer_id=o.trainer_id AND s.seq=o.snapshot_seq AND s.status='live')) OR
 (o.lane='train' AND o.type='sample' AND o.sample_key IS NOT NULL AND EXISTS(
     SELECT 1 FROM grad_trainers t WHERE t.id=o.trainer_id AND t.mode='sample')))";

// Prompts may contain escaped NULs, which JSON supports but JSONB rejects.
const WORK: &str = "json_build_object('id',id,'seq',seq,'type',type,'snapshot_seq',coalesce(snapshot_seq,0),
 'request',request,'request_key',request_key,'request_url',NULL,'media_ids',media_ids,'adapter_ref',adapter_ref)";

impl Store {
    pub async fn next_trainer_op(&self, id: &str, request: &Value) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let ws = leased(&tx, id, request).await?;
        let t = lock(&tx, &ws, id).await?;
        ops::expire(&tx, id).await?;
        let seq = int(request, "after_seq")?
            .checked_add(1)
            .ok_or(StoreError::InvalidFilter)?;
        let attempt = int(request, "attempt")?;
        let samples: i64 = tx
            .query_one(
                &format!(
                    "SELECT count(*) FROM grad_trainer_ops o WHERE o.trainer_id=$1 AND {RUNNABLE}"
                ),
                &[&id],
            )
            .await?
            .try_get(0)?;
        let op = if t["mode"] == "sample" && samples > 1 {
            None
        } else {
            tx.query_opt(&format!("UPDATE grad_trainer_ops SET status='running',started_at=coalesce(started_at,now()),attempt=$3
                WHERE trainer_id=$1 AND seq=$2 AND (status='queued' OR (status='running' AND attempt=$3)) RETURNING {WORK}"),
                &[&id,&seq,&attempt]).await?.map(|row|row.try_get::<_,Value>(0)).transpose()?
        };
        let close = op.is_none()
            && samples == 0
            && !t["close_seq"].is_null()
            && (i64::from(seq) > t["close_seq"].as_i64().unwrap_or_default()
                || !pending(&tx, id).await?);
        let snapshots:Value=tx.query_one("SELECT coalesce(jsonb_agg(seq ORDER BY seq),'[]'::jsonb) FROM grad_trainer_snapshots WHERE trainer_id=$1 AND status!='released'",&[&id]).await?.try_get(0)?;
        tx.commit().await?;
        Ok(json!({"op":op,"close":close,"samples":samples,"snapshots":snapshots}))
    }

    pub async fn trainer_samples(&self, id: &str, request: &Value) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        leased(&tx, id, request).await?;
        ops::expire(&tx, id).await?;
        let max = request["max_tokens"]
            .as_i64()
            .filter(|n| *n > 0)
            .ok_or(StoreError::InvalidFilter)?;
        let attempt = int(request, "attempt")?;
        let rows=tx.query(&format!("WITH eligible AS (
           SELECT o.* FROM grad_trainer_ops o WHERE trainer_id=$1 AND {RUNNABLE}
        ), head AS (SELECT * FROM eligible ORDER BY queue_order LIMIT 1), batch AS (
           SELECT e.id, e.id=h.id AS first, sum(e.max_tokens) OVER (ORDER BY e.queue_order) AS reserved
           FROM eligible e CROSS JOIN head h WHERE e.id=h.id OR
            (h.sample_key=e.sample_key AND h.lane=e.lane AND h.snapshot_seq IS NOT DISTINCT FROM e.snapshot_seq)
        ), taken AS (UPDATE grad_trainer_ops SET status='running',started_at=now(),attempt=$2
           WHERE id IN (SELECT id FROM batch WHERE first OR reserved<=$3::bigint)
           RETURNING {WORK} AS spec,queue_order)
        SELECT spec FROM taken ORDER BY queue_order"),&[&id,&attempt,&max]).await?;
        let ops = rows
            .into_iter()
            .map(|r| r.try_get::<_, Value>(0))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        tx.commit().await?;
        Ok(json!({"ops":ops}))
    }

    pub async fn trainer_media(&self, ws: &str, ids: &[String]) -> Result<Value> {
        let row=self.db().await?.query_one("SELECT coalesce(jsonb_object_agg(id,jsonb_build_object('storage_key',storage_key,'kind',kind)),'{}'::jsonb) FROM grad_media WHERE workspace_id=$1 AND id=ANY($2)",&[&ws,&ids]).await?;
        let items: Value = row.try_get(0)?;
        if ids.iter().any(|key| items.get(key).is_none()) {
            return Err(StoreError::NotFound);
        }
        Ok(items)
    }

    pub async fn trainer_adapter(
        &self,
        ws: &str,
        reference: &str,
        checkpoint: bool,
    ) -> Result<Value> {
        let kind = if checkpoint { "checkpoint" } else { "release" };
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT jsonb_build_object('storage_key',storage_key,'key',id,
             'base_model',base_model,'checkpoint_id',CASE WHEN kind='checkpoint' THEN id END,
             'format',CASE WHEN kind='checkpoint' AND trainer_id IS NOT NULL THEN 'trainer_state' ELSE format END),
             expired_at IS NOT NULL OR coalesce(expires_at<=now(),false)
             FROM grad_artifacts WHERE workspace_id=$1 AND id=$2 AND kind=$3",
                &[&ws, &reference, &kind],
            )
            .await?
            .ok_or(StoreError::NotFound)?;
        if row.try_get::<_, bool>(1)? {
            return Err(StoreError::Conflict);
        }
        let adapter: Value = row.try_get(0)?;
        if text(&adapter, "storage_key")?.starts_with('/') {
            return Err(StoreError::Unsupported);
        }
        Ok(adapter)
    }
}
