//! Interactive training. Every client submission, dequeue and worker mutation
//! takes the job and trainer locks in the same order. Attempts fence stale workers.
mod chunks;
pub(crate) use chunks::Chunks;
mod maintenance;
mod ops;
mod result;
mod session;
pub use session::{Conversation, Grant};
mod worker;

use crate::db::Transaction;
use serde_json::{json, Value};

use crate::{
    blobs::hash,
    new_id,
    outcomes::{self, Failure, Finished},
    text,
    timing::{self, Timed},
    Store, StoreError,
};

type Result<T> = std::result::Result<T, StoreError>;

/// Operation surface selected by the base model. The adapter describes which weights change.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TrainerTask {
    Language,
    Embedding,
}

impl TrainerTask {
    pub fn from_trainer(trainer: &Value) -> Result<Self> {
        match trainer["task"].as_str() {
            Some("language") => Ok(Self::Language),
            Some("embedding") => Ok(Self::Embedding),
            _ => Err(StoreError::InvalidFilter),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Language => "language",
            Self::Embedding => "embedding",
        }
    }
}

async fn lock(tx: &Transaction<'_>, ws: &str, id: &str) -> Result<Value> {
    let row = tx
        .query_opt(
            "SELECT to_jsonb(t)||jsonb_build_object('status',j.status,'attempt',j.attempt)
        FROM grad_jobs j JOIN grad_trainers t USING(id)
        WHERE j.workspace_id=$1 AND j.id=$2 FOR UPDATE OF j,t",
            &[&ws, &id],
        )
        .await?
        .ok_or(StoreError::NotFound)?;
    Ok(row.try_get(0)?)
}

async fn finish(tx: &Transaction<'_>, id: &str, failed: Option<&str>) -> Result<Finished> {
    let (last_error, error) = if let Some(reason) = failed {
        // Only a saved state can be resumed. The trainer may already have
        // applied later operations when the worker lost its lease.
        let row = tx.query_one(
            "SELECT a.id, coalesce(a.step,0), coalesce(a.trainer_seq,0), starts_with(a.storage_key,'/')
             FROM grad_trainers t JOIN grad_jobs j USING (id)
             LEFT JOIN grad_artifacts a ON a.id=t.state_checkpoint_id AND a.workspace_id=j.workspace_id
                 AND a.kind='checkpoint' AND a.expired_at IS NULL AND (a.expires_at IS NULL OR a.expires_at>now())
             WHERE t.id=$1",
            &[&id],
        ).await?;
        let checkpoint: Option<&str> = row.try_get(0)?;
        let step: i32 = row.try_get(1)?;
        let seq: i32 = row.try_get(2)?;
        let message = match checkpoint {
            Some(ckpt) if row.try_get::<_,bool>(3)? => format!("{reason} Saved checkpoint '{ckpt}' (step {step}) cannot currently be delivered to a trainer worker."),
            Some(ckpt) => format!("{reason} Resume from checkpoint '{ckpt}' (step {step}) using from_checkpoint. Operations after it were lost."),
            None => format!("{reason} No saved state is available. Create a new trainer."),
        };
        let error = json!({
            "code": "trainer_lost",
            "message": message,
            "checkpoint_id": checkpoint,
            "step": step,
            "last_applied_seq": seq,
        });
        (Some(message), error)
    } else {
        (
            None,
            json!({"code":"trainer_closed", "message":"The trainer was closed."}),
        )
    };
    let done = tx.query(&format!("UPDATE grad_jobs SET status=CASE WHEN $2::text IS NULL THEN 'completed' ELSE 'failed' END,
      last_error=$2, worker_id=NULL,worker_key=NULL,lease_expires_at=NULL,finished_at=now(),updated_at=now() WHERE id=$1{}",
      outcomes::returning()),&[&id,&last_error]).await?;
    let done = Finished::read(&done, Failure::JobError)?;
    tx.execute(
        "UPDATE grad_trainers SET close_seq=next_seq,closed_at=now(),ready_ms=ready_ms+
        greatest(0,extract(epoch from now()-ready_at)*1000)::bigint,ready_at=NULL WHERE id=$1",
        &[&id],
    )
    .await?;
    tx.execute("UPDATE grad_trainer_snapshots SET status='released',released_at=now() WHERE trainer_id=$1 AND status!='released'",&[&id]).await?;
    tx.execute("UPDATE grad_trainer_ops SET status='failed',finished_at=now(),error=$2 WHERE trainer_id=$1 AND status IN ('queued','running')",&[&id,&error]).await?;
    Ok(done)
}

impl Store {
    pub async fn trainer(&self, ws: &str, id: &str) -> Result<Value> {
        Ok(self.trainer_with_workspace(ws, id).await?.1)
    }

    /// Return the stored owner alongside the public trainer projection for internal reads.
    pub async fn trainer_with_workspace(&self, ws: &str, id: &str) -> Result<(String, Value)> {
        let sql = format!(
            "{} AND j.workspace_id=$1 AND j.id=$2",
            include_str!("../trainer.sql")
        );
        let client = self.db().await?;
        let row = client
            .query_opt(&sql, &[&ws, &id])
            .await?
            .ok_or(StoreError::NotFound)?;
        let mut trainer: Value = row.try_get(0)?;
        let owner: String = row.try_get(1)?;
        let mut points = client
            .query(
                "SELECT jsonb_build_object('step',step,'metrics',metrics,'timestamp',timestamp)
            FROM grad_trainer_metrics WHERE trainer_id=$1 ORDER BY seq DESC LIMIT 500",
                &[&id],
            )
            .await?
            .into_iter()
            .map(|row| row.try_get::<_, Value>(0))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        points.reverse();
        trainer["logged_metrics"] = Value::Array(points);
        Ok((owner, trainer))
    }

    pub async fn trainer_checkpoint(&self, ws: &str, id: &str) -> Result<Value> {
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT jsonb_build_object('model',base_model,'adapter',manifest->'adapter',
            'step',step,'from_artifact_id',manifest->'from_artifact_id'),
            expired_at IS NOT NULL OR coalesce(expires_at<=now(),false), starts_with(storage_key,'/') FROM grad_artifacts
            WHERE workspace_id=$1 AND id=$2 AND kind='checkpoint' AND trainer_id IS NOT NULL",
                &[&ws, &id],
            )
            .await?
            .ok_or(StoreError::NotFound)?;
        if row.try_get::<_, bool>(1)? {
            return Err(StoreError::Conflict);
        }
        if row.try_get::<_, bool>(2)? {
            return Err(StoreError::Unsupported);
        }
        Ok(row.try_get(0)?)
    }

    /// A retry with an implicit selection still identifies the original trainer
    /// after a move or the creation of a second project.
    pub async fn replay_trainer(
        &self,
        ws: &str,
        key: &str,
        input: &Value,
    ) -> Result<Option<Value>> {
        let row = self.db().await?.query_opt(
            "SELECT id, request_hash FROM grad_jobs WHERE workspace_id=$1 AND idempotency_key=$2 AND kind='trainer'",
            &[&ws,&key],
        ).await?;
        let Some(row) = row else { return Ok(None) };
        if row.get::<_, Option<&str>>(1) != Some(hash(input.to_string()).as_str()) {
            return Err(StoreError::Conflict);
        }
        self.trainer(ws, row.get(0)).await.map(Some)
    }

    pub async fn create_trainer(
        &self,
        ws: &str,
        input: &Value,
        task: TrainerTask,
        key: Option<&str>,
        project: Option<&str>,
    ) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let mut id = new_id("trn");
        let digest = hash(input.to_string());
        let memory = input["min_gpu_memory_gb"].as_f64();
        let created=tx.execute("INSERT INTO grad_jobs (id,workspace_id,kind,status,max_attempts,idempotency_key,request_hash,created_at,updated_at,min_gpu_memory_gb,project_id)
            VALUES ($1,$2,'trainer','queued',$6,$3,$4,now(),now(),$5,$7) ON CONFLICT(workspace_id,idempotency_key) DO NOTHING",
            &[&id,&ws,&key,&digest,&memory,&self.policy.max_attempts,&project]).await?;
        if created == 0 {
            id=tx.query_opt("SELECT id FROM grad_jobs WHERE workspace_id=$1 AND idempotency_key=$2 AND request_hash=$3 AND kind='trainer'",
                &[&ws,&key,&digest]).await?.ok_or(StoreError::Conflict)?.try_get(0)?;
        } else {
            self.check_admission(&tx, ws, "trainer").await?;
            tx.execute("INSERT INTO grad_trainers(id,name,model,mode,task,adapter,max_cost_usd,idle_timeout_s,
                autosave_every,max_seq_len,price_per_million_tokens,price_version,from_artifact_id,from_checkpoint_id,
                state_checkpoint_id,step,total_steps,max_snapshots,snapshot_ttl_s,checkpoint_ttl_s)
                SELECT $1,d->>'name',d->>'model',d->>'mode',$3,d->'adapter',(d->>'max_cost_usd')::float8,
                  (d->>'idle_timeout_s')::int,(d->>'autosave_every')::int,(d->>'max_seq_len')::int,
                  (d->>'price_per_million_tokens')::float8,d->>'price_version',d->>'from_artifact',d->>'from_checkpoint',
                  d->>'from_checkpoint',(d->>'step')::int,(d->>'total_steps')::int,(d->>'max_snapshots')::int,
                  (d->>'snapshot_ttl_s')::int,(d->>'checkpoint_ttl_s')::int FROM (SELECT $2::jsonb AS d) p",
                &[&id,input,&task.as_str()]).await?;
        }
        tx.commit().await?;
        drop(client);
        self.trainer(ws, &id).await
    }

    pub async fn log_trainer_metrics(
        &self,
        ws: &str,
        id: &str,
        step: i32,
        metrics: &Value,
        at: Option<&str>,
    ) -> Result<Value> {
        let row=self.db().await?.query_opt("INSERT INTO grad_trainer_metrics(trainer_id,step,metrics,timestamp)
            SELECT t.id,$3,$4,coalesce($5::text::timestamptz,now()) FROM grad_trainers t JOIN grad_jobs j USING(id)
            WHERE t.id=$2 AND j.workspace_id=$1 RETURNING jsonb_build_object('step',step,'metrics',metrics,'timestamp',timestamp)",
            &[&ws,&id,&step,metrics,&at]).await?.ok_or(StoreError::NotFound)?;
        Ok(row.try_get(0)?)
    }

    pub async fn close_trainer(&self, ws: &str, id: &str, abort: bool) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let t = lock(&tx, ws, id).await?;
        let mut done = Finished::default();
        if !matches!(t["status"].as_str(), Some("completed" | "failed")) {
            tx.execute(
                "UPDATE grad_trainers SET close_seq=next_seq WHERE id=$1",
                &[&id],
            )
            .await?;
            if abort {
                tx.execute("UPDATE grad_trainer_ops SET status='failed',finished_at=now(),
                 error=jsonb_build_object('code','trainer_closed','message','Trainer aborted before the op ran.')
                 WHERE trainer_id=$1 AND status='queued'",&[&id]).await?;
            }
            if t["status"]!="running" && tx.query_opt("SELECT 1 FROM grad_trainer_ops WHERE trainer_id=$1 AND status='queued' LIMIT 1",&[&id]).await?.is_none(){
                done = finish(&tx, id, None).await?;
            }
        }
        outcomes::commit(tx, done).await?;
        drop(client);
        self.trainer(ws, id).await
    }
}
pub use ops::{Operation, SubmitError};
