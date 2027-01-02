//! External worker leases. A worker id alone is never sufficient to mutate a job.
use crate::db::Transaction;
use crate::{
    events::event,
    new_id,
    objects::workspace_key,
    outcomes::{self, Failure, Finished},
    text,
    timing::{self, Timed},
    Claim, Store, StoreError,
};
use serde_json::{json, Value};

pub fn job_blob(ws: &str, id: &str, attempt: i32, sha256: &str) -> String {
    format!("ws/{}/jobs/{id}/{attempt}/{sha256}", workspace_key(ws))
}

fn integer(body: &Value, field: &str) -> Result<i32, StoreError> {
    body[field]
        .as_i64()
        .and_then(|i| i32::try_from(i).ok())
        .filter(|n| *n >= 0)
        .ok_or(StoreError::InvalidRecord)
}

/// claim.sql, taking the claim's timing columns in its lease `UPDATE`.
static CLAIM: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
    include_str!("claim.sql").replace("{claim_columns}", &timing::columns("grad_jobs"))
});

const LEASE: &str =
    "j.id=$1 AND j.worker_id=$2 AND j.worker_key=$3 AND j.attempt=$4 AND j.lease_expires_at>now()";
const ACTIVE: &str = "j.status='running'";

/// Older workers can omit the cumulative token count for the current attempt.
pub fn reported_tokens(request: &Value) -> Result<Option<i64>, StoreError> {
    request
        .get("tokens_processed")
        .map(|value| {
            value
                .as_i64()
                .filter(|n| *n >= 0)
                .ok_or(StoreError::InvalidTokenCount)
        })
        .transpose()
}

async fn record_reported_usage(
    tx: &Transaction<'_>,
    id: &str,
    request: &Value,
) -> Result<(), StoreError> {
    if let Some(tokens) = reported_tokens(request)? {
        crate::jobs::record_training_usage(tx, id, tokens).await?;
    }
    Ok(())
}

async fn fence(tx: &Transaction<'_>, id: &str, request: &Value) -> Result<(), StoreError> {
    let sql = format!("SELECT 1 FROM grad_jobs j WHERE {LEASE} AND {ACTIVE} FOR UPDATE");
    tx.query_opt(
        &sql,
        &[
            &id,
            &text(request, "worker_id")?,
            &text(request, "worker_key")?,
            &integer(request, "attempt")?,
        ],
    )
    .await?
    .ok_or(StoreError::Conflict)?;
    Ok(())
}

// A worker generates a fresh ID on every process start. Serialize retries
// across replicas before checking for an unacknowledged, still-active claim.
pub(crate) async fn held_job(
    tx: &Transaction<'_>,
    kind: &str,
    worker: &str,
    key: &str,
) -> Result<Option<String>, StoreError> {
    tx.query_one(
        "SELECT pg_advisory_xact_lock(72419033, hashtext($1))",
        &[&worker],
    )
    .await?;
    let row = tx
        .query_opt(
            "SELECT id FROM grad_jobs WHERE kind=$1 AND worker_id=$2 AND worker_key=$3
        AND status='running' AND lease_expires_at>now() ORDER BY created_at,id LIMIT 1 FOR UPDATE",
            &[&kind, &worker, &key],
        )
        .await?;
    Ok(row.map(|r| r.try_get(0)).transpose()?)
}

impl Store {
    pub async fn held_kind(
        &self,
        worker: &str,
        key: &str,
        kinds: &[String],
    ) -> Result<Option<String>, StoreError> {
        let row = self.db().await?.query_opt("SELECT kind FROM grad_jobs WHERE worker_id=$1 AND worker_key=$2
            AND kind=ANY($3) AND status='running' AND lease_expires_at>now() ORDER BY created_at,id LIMIT 1",
            &[&worker,&key,&kinds]).await?;
        Ok(row.map(|r| r.try_get(0)).transpose()?)
    }

    pub(crate) async fn recover_training_leases(
        &self,
        tx: &Transaction<'_>,
    ) -> Result<Finished, StoreError> {
        // A dead worker cannot hand its lease back. Use the same fenced transition
        // as a voluntary handoff so retries and terminal failures have a history.
        let mut done = Finished::default();
        for row in tx
            .query(
                "SELECT id FROM grad_jobs WHERE kind='train' AND status='running'
            AND lease_expires_at<=now() ORDER BY lease_expires_at LIMIT 16 FOR UPDATE SKIP LOCKED",
                &[],
            )
            .await?
        {
            done.add(
                interrupt(
                    tx,
                    self.policy.max_preemptions,
                    row.try_get(0)?,
                    Interruption::LeaseLost,
                )
                .await?,
            );
        }
        Ok(done)
    }

    pub async fn claim_training(
        &self,
        request: &crate::WorkerClaim<'_>,
    ) -> Result<Option<Value>, StoreError> {
        let (worker, key, seconds) = (request.worker, request.key, request.seconds);
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if !crate::internal::lock_claim(&tx, key).await? {
            return Ok(None);
        }
        let mut done = self.recover_training_leases(&tx).await?;
        let pool = crate::limits::Pool::Train(&request.capabilities);
        let held = held_job(&tx, "train", worker, key).await?;
        let replay = held.is_some();
        let id = match held {
            Some(id) => {
                // A replay skips candidate selection. Do not renew an encoder lease on downgrade.
                if !request.capabilities.encoder_trainer
                    && tx
                        .query_opt(
                            "SELECT FROM grad_runs WHERE id=$1 AND recipe_kind='embedding'",
                            &[&id],
                        )
                        .await?
                        .is_some()
                {
                    outcomes::commit(tx, done).await?;
                    return Ok(None);
                }
                id
            }
            None => {
                let candidate = match key.strip_prefix("registered:") {
                    Some(worker_id) => crate::registered::candidate(&tx, worker_id).await?,
                    None => self.candidate(&tx, pool).await?,
                };
                let Some(id) = candidate else {
                    outcomes::commit(tx, done).await?;
                    return Ok(None);
                };
                id
            }
        };
        // Undo only the attempted claim if the latest state cannot be delivered.
        // Keep unrelated lease recovery and the candidate row lock.
        tx.control("SAVEPOINT training_claim").await?;
        let row = tx
            .query_one(CLAIM.as_str(), &[&worker, &key, &seconds, &id, &replay])
            .await?;
        let mut job: Value = row.try_get(0)?;
        let timed = if replay {
            Timed::default()
        } else {
            Timed::claim(&row)?
        };
        // A private reference must never reach URL signing. Keep the newest
        // checkpoint intact instead of silently resuming at an older step.
        let base = &job["run"]["resolved_config"]["base_artifact"];
        if job["resume"]["storage_key"]
            .as_str()
            .is_some_and(|k| k.starts_with('/'))
        {
            tx.control("ROLLBACK TO SAVEPOINT training_claim").await?;
            if !replay {
                // A job requeued by an older replica may lack the hold.
                hold_for_checkpoint(&tx, &id).await?;
            }
            outcomes::commit(tx, done).await?;
            return Ok(None);
        }
        let reason = if !base.is_null() {
            let ws = text(&job["run"], "workspace_id")?;
            let sha = text(base, "sha256")?;
            let key = row
                .try_get::<_, Option<String>>(2)?
                .map(|key| self.resolve_artifact_key(ws, sha, key))
                .transpose();
            match key {
                Ok(Some(ref key)) => {
                    job["base"] = json!({"artifact_id":base["id"],"sha256":sha,"storage_key":key});
                    None
                }
                Ok(None) => Some("The starting artifact is missing or changed."),
                Err(StoreError::Unsupported) => {
                    Some("The starting artifact cannot be delivered to a training worker.")
                }
                Err(err) => return Err(err),
            }
        } else {
            None
        };
        if let Some(reason) = reason {
            crate::checkpoints::pin(&tx, &id).await?;
            let failed = tx
                .query(
                    &format!(
                        "UPDATE grad_jobs SET status='failed',finished_at=now(),updated_at=now(),
                   worker_id=NULL,worker_key=NULL,lease_expires_at=NULL,
                   last_error=$2 WHERE id=$1{}",
                        outcomes::returning()
                    ),
                    &[&id, &reason],
                )
                .await?;
            done.add(Finished::read(&failed, Failure::JobError)?);
            outcomes::commit(tx, done).await?;
            timed.record();
            return Ok(None);
        }
        let max_attempts: i32 = row.try_get(1)?;
        let attempt = integer(&job, "attempt")?;
        let resume = job["resume"]["step"].as_i64();
        let message = match resume {
            Some(step) => format!("Attempt {attempt} started, resuming from step {step}."),
            None => format!("Attempt {attempt} started."),
        };
        event(
            &tx,
            &id,
            attempt,
            "attempt",
            "started",
            0,
            &json!({"event":"started","reason":null,"step":null,"resume_step":resume,
                   "max_attempts":max_attempts,"message":message}),
        )
        .await?;
        event(
            &tx,
            &id,
            attempt,
            "phase",
            "starting",
            resume.unwrap_or(0) as i32,
            &json!({"phase":"starting","gpu":request.gpu}),
        )
        .await?;
        outcomes::commit(tx, done).await?;
        timed.record();
        Ok(Some(job))
    }

    pub async fn training_lease(&self, id: &str, request: &Value) -> Result<Claim, StoreError> {
        let worker = text(request, "worker_id")?;
        let attempt = integer(request, "attempt")?;
        let row=self.db().await?.query_opt(&format!("SELECT j.workspace_id,r.resolved_config,r.max_cost_usd,r.price_per_million_tokens
            FROM grad_jobs j JOIN grad_runs r USING(id) WHERE {LEASE} AND {ACTIVE}"),&[&id,&worker,&text(request,"worker_key")?,&attempt]).await?.ok_or(StoreError::Conflict)?;
        Ok(Claim {
            id: id.into(),
            workspace_id: row.try_get(0)?,
            attempt,
            config: row.try_get(1)?,
            max_cost_usd: row.try_get(2)?,
            price_per_million_tokens: row.try_get(3)?,
            worker_id: worker.into(),
            records: Vec::new(),
        })
    }

    pub async fn pinned_input(
        &self,
        id: &str,
        attempt: i32,
        key: &str,
    ) -> Result<(String, String, i32, Option<String>), StoreError> {
        let row=self.db().await?.query_opt("SELECT j.workspace_id,coalesce(r.dataset_id,e.dataset_id),coalesce(r.dataset_version,e.dataset_version),r.resolved_config->>'label_eval_id'
            FROM grad_jobs j LEFT JOIN grad_runs r USING(id) LEFT JOIN grad_evals e ON e.id=j.id
            WHERE j.id=$1 AND j.attempt=$2 AND j.worker_key=$3 AND j.status='running' AND j.lease_expires_at>now()",
            &[&id,&attempt,&key]).await?.ok_or(StoreError::Conflict)?;
        Ok((
            row.try_get(0)?,
            row.try_get(1)?,
            row.try_get(2)?,
            row.try_get(3)?,
        ))
    }

    pub async fn training_heartbeat(&self, id: &str, request: &Value) -> Result<Value, StoreError> {
        let seconds = request
            .get("lease_seconds")
            .map(|_| integer(request, "lease_seconds"))
            .transpose()?;
        // A cancelled worker may acknowledge the stop until its original deadline.
        // Never allow a heartbeat to extend that window or restart the job.
        let sql=format!("UPDATE grad_jobs j SET lease_seconds=coalesce($5,lease_seconds),
            lease_expires_at=CASE WHEN status='running' THEN now()+make_interval(secs=>coalesce($5::int,lease_seconds))
                ELSE lease_expires_at END, updated_at=now()
            WHERE {LEASE} AND status IN ('running','cancelled')
            RETURNING jsonb_build_object('status',status,'should_stop',status='cancelled',
                'stop_reason',CASE WHEN status='cancelled' THEN 'cancelled' END,'lease_expires_at',lease_expires_at)");
        let row = self
            .db()
            .await?
            .query_opt(
                &sql,
                &[
                    &id,
                    &text(request, "worker_id")?,
                    &text(request, "worker_key")?,
                    &integer(request, "attempt")?,
                    &seconds,
                ],
            )
            .await?;
        Ok(row.ok_or(StoreError::Conflict)?.get(0))
    }

    /// The only write permitted from a cancelled attempt is its final usage report.
    /// The row lock serializes it with cancellation, expiry, resume and duplicate delivery.
    pub async fn acknowledge_cancel(&self, id: &str, request: &Value) -> Result<Value, StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let ws: String = tx
            .query_opt(
                &format!(
                    "SELECT workspace_id FROM grad_jobs j WHERE {LEASE} AND kind='train'
                AND status='cancelled' FOR UPDATE"
                ),
                &[
                    &id,
                    &text(request, "worker_id")?,
                    &text(request, "worker_key")?,
                    &integer(request, "attempt")?,
                ],
            )
            .await?
            .ok_or(StoreError::Conflict)?
            .try_get(0)?;
        record_reported_usage(&tx, id, request).await?;
        tx.execute(
            "UPDATE grad_runs SET billed_tokens=billed_tokens+attempt_tokens,attempt_tokens=0 WHERE id=$1",
            &[&id],
        )
        .await?;
        tx.execute(
            "UPDATE grad_jobs SET worker_id=NULL,worker_key=NULL,lease_expires_at=NULL
                     WHERE id=$1",
            &[&id],
        )
        .await?;
        tx.commit().await?;
        drop(client);
        self.run(&ws, id).await?.ok_or(StoreError::NotFound)
    }

    pub async fn training_event(&self, id: &str, req: &Value) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        fence(&tx, id, req).await?;
        let step = if req["step"].is_null() {
            0
        } else {
            integer(req, "step")?
        };
        let kind = text(req, "type")?;
        let (key, payload) = match kind {
            "phase" => (
                format!("{}@{step}", text(req, "phase")?),
                json!({"phase":req["phase"]}),
            ),
            "warning" | "log" => (
                integer(req, "seq")?.to_string(),
                json!({"message":text(req,"message")?}),
            ),
            _ => return Err(StoreError::InvalidFilter),
        };
        event(
            &tx,
            id,
            integer(req, "attempt")?,
            kind,
            &key,
            step,
            &payload,
        )
        .await?;
        tx.commit().await?;
        drop(client);
        self.notify(id).await;
        Ok(())
    }

    pub async fn resume_training(
        &self,
        ws: &str,
        id: &str,
        budget: Option<f64>,
    ) -> Result<Value, StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let row=tx.query_opt("SELECT j.status,r.max_cost_usd,(r.billed_tokens+r.attempt_tokens)*r.price_per_million_tokens/1000000,
            NOT j.input_expired AND (r.resolved_config->>'label_eval_id' IS NULL OR EXISTS(
                SELECT FROM grad_jobs e JOIN grad_evals labels USING(id) WHERE e.id=r.resolved_config->>'label_eval_id' AND e.status='completed' AND e.workspace_id=j.workspace_id AND NOT labels.outputs_expired FOR SHARE OF labels))
          FROM grad_jobs j JOIN grad_runs r USING(id) WHERE j.workspace_id=$1 AND j.id=$2 AND coalesce(j.payload->>'executor','local')='local' FOR UPDATE",&[&ws,&id]).await?.ok_or(StoreError::NotFound)?;
        let status: &str = row.get(0);
        if !matches!(status, "running" | "queued") {
            let cap = budget.or(row.get(1));
            if status == "completed"
                || !row.try_get::<_, bool>(3)?
                || cap.is_some_and(|c| c <= row.get::<_, f64>(2))
            {
                return Err(StoreError::Conflict);
            }
            if tx
                .query_opt(
                    "SELECT starts_with(storage_key,'/') FROM grad_artifacts
                 WHERE run_id=$1 AND kind='checkpoint' AND expired_at IS NULL
                   AND (expires_at IS NULL OR expires_at>now())
                 ORDER BY step DESC,attempt DESC LIMIT 1",
                    &[&id],
                )
                .await?
                .is_some_and(|row| row.get::<_, bool>(0))
            {
                return Err(StoreError::Unsupported);
            }
            tx.execute("UPDATE grad_runs SET max_cost_usd=$2,billed_tokens=billed_tokens+attempt_tokens,attempt_tokens=0 WHERE id=$1",&[&id,&cap]).await?;
            tx.execute(&format!("UPDATE grad_jobs SET status='queued',worker_id=NULL,worker_key=NULL,lease_expires_at=NULL,finished_at=NULL,
                last_error=NULL,failed_attempts=0,preemptions=0,updated_at=now(),payload=(payload-'encrypted_resume')||{} WHERE id=$1",
                timing::CLAIMABLE),&[&id]).await?;
            self.check_admission(&tx, ws, "train").await?;
        }
        tx.commit().await?;
        drop(client);
        self.run(ws, id).await?.ok_or(StoreError::NotFound)
    }
    pub async fn record_checkpoint(
        &self,
        claim: &Claim,
        req: &Value,
        storage: &str,
        bytes: impl Into<Option<i64>>,
    ) -> Result<Value, StoreError> {
        let bytes = bytes.into();
        let step = integer(req, "step")?;
        let sha = text(req, "upload_id")?;
        let format = req["format"].as_str();
        let score = req["eval_score"].as_f64();
        let ttl = claim.config["checkpoint_ttl_days"]
            .as_i64()
            .unwrap_or(30)
            .clamp(1, 365) as i32;
        let metadata = req.get("metadata").cloned().unwrap_or(json!({}));
        let id = new_id("ckpt");
        let ws = &claim.workspace_id;
        let pending = if self.model_writer().is_some() {
            if !crate::maintenance::owned_key(storage)
                || storage != job_blob(ws, &claim.id, claim.attempt, sha)
            {
                return Err(StoreError::InvalidRecord);
            }
            if claim.worker_id != text(req, "worker_id")?
                || claim.attempt != integer(req, "attempt")?
            {
                return Err(StoreError::Conflict);
            }
            // Authorize before reading staging. A replay can skip both the read
            // and the upload, but the result is checked again after the fence.
            let row = self.db().await?.query_opt(
                &format!("SELECT EXISTS (SELECT FROM grad_artifacts a
                  WHERE a.workspace_id=j.workspace_id AND a.run_id=j.id AND a.attempt=j.attempt
                    AND a.step=$6 AND a.kind='checkpoint')
                  FROM grad_jobs j WHERE {LEASE} AND {ACTIVE} AND j.workspace_id=$5 AND j.kind='train'"),
                &[&claim.id, &claim.worker_id, &text(req, "worker_key")?, &claim.attempt, ws, &step],
            ).await?.ok_or(StoreError::Conflict)?;
            if row.try_get::<_, bool>(0)? {
                None
            } else {
                Some(
                    self.stage_model_upload(
                        ws,
                        crate::workspace_objects::ObjectKind::Checkpoint,
                        storage,
                        sha,
                        bytes,
                    )
                    .await?,
                )
            }
        } else {
            None
        };
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        fence(&tx, &claim.id, req).await?;
        let (storage, bytes) = if self.model_writer().is_some() {
            // now() is fixed at BEGIN, including time spent waiting for the job lock.
            let row = tx
                .query_opt(
                    "SELECT a.storage_key, a.sha256, a.size_bytes FROM grad_jobs j
                 LEFT JOIN grad_artifacts a ON a.workspace_id=j.workspace_id AND a.run_id=j.id
                  AND a.attempt=j.attempt AND a.step=$4 AND a.kind='checkpoint'
                 WHERE j.workspace_id=$1 AND j.id=$2 AND j.attempt=$3
                   AND j.lease_expires_at>clock_timestamp()",
                    &[ws, &claim.id, &claim.attempt, &step],
                )
                .await?
                .ok_or(StoreError::Conflict)?;
            if let Some(key) = row.try_get::<_, Option<String>>(0)? {
                if row.try_get::<_, &str>(1)? != sha {
                    return Err(StoreError::Conflict);
                }
                (key, row.try_get::<_, i64>(2)?)
            } else {
                let pending = pending.ok_or(StoreError::Conflict)?;
                let size = pending.bytes;
                (pending.publish(&tx).await?, size)
            }
        } else {
            (
                storage.to_owned(),
                bytes.ok_or(StoreError::InvalidModelUpload)?,
            )
        };
        let recipe = text(&claim.config, "recipe_kind")?;
        record_reported_usage(&tx, &claim.id, req).await?;
        let row=tx.query_opt("INSERT INTO grad_artifacts (workspace_id,id,kind,run_id,attempt,step,eval_score,base_model,recipe_kind,format,
            storage_key,sha256,size_bytes,manifest,created_at,expires_at)
            VALUES($1,$2,'checkpoint',$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,now(),now()+make_interval(days => $14))
            ON CONFLICT(run_id,attempt,step) WHERE kind='checkpoint' DO UPDATE SET step=excluded.step
              WHERE grad_artifacts.sha256=excluded.sha256 RETURNING id",
            &[&claim.workspace_id,&id,&claim.id,&claim.attempt,&step,&score,&text(&claim.config,"model")?,
               &recipe,&format,&storage,&sha,&bytes,&metadata,&ttl]).await?.ok_or(StoreError::Conflict)?;
        let ckpt: &str = row.get(0);
        // A retried registration returns the checkpoint already there. Retention can expire
        // a new one at once (below a resumed run's newer ones); the worker then gets a 409.
        let expired = crate::checkpoints::trim(&tx, &claim.id).await?;
        let counted = ckpt == id && !expired.iter().any(|e| e == ckpt);
        event(
            &tx,
            &claim.id,
            claim.attempt,
            "checkpoint",
            &step.to_string(),
            step,
            &json!({"checkpoint_id":ckpt,"eval_score":score,"format":format}),
        )
        .await?;
        tx.commit().await?;
        drop(client);
        if counted {
            crate::metrics::count_checkpoint(recipe, crate::metrics::checkpoint_reason(&metadata));
        }
        self.checkpoint(&claim.workspace_id, ckpt, None).await
    }

    /// Release a lease that could not be delivered to its worker.
    pub async fn interrupt_training_claim(
        &self,
        id: &str,
        request: &Value,
    ) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        fence(&tx, id, request).await?;
        let done = interrupt(
            &tx,
            self.policy.max_preemptions,
            id,
            Interruption::Preparation,
        )
        .await?;
        outcomes::commit(tx, done).await
    }

    pub async fn interrupt_training(&self, id: &str, request: &Value) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        fence(&tx, id, request).await?;
        let done = if request["status"] == "cancelled" {
            let cancelled = tx
                .query(
                    &format!(
                        "UPDATE grad_jobs SET status='cancelled',finished_at=now(),updated_at=now(),
                worker_id=NULL,worker_key=NULL,lease_expires_at=NULL WHERE id=$1{}",
                        outcomes::returning()
                    ),
                    &[&id],
                )
                .await?;
            crate::checkpoints::pin(&tx, id).await?;
            Finished::read(&cancelled, Failure::JobError)?
        } else {
            let reason = match request["reason"].as_str() {
                Some("compute_reclaimed")
                    if request["status"] == "abandoned" && request["unstarted"] == true =>
                {
                    Interruption::Unstarted
                }
                Some("compute_reclaimed") => Interruption::Reclaimed,
                Some("oom") => Interruption::OutOfMemory,
                Some("worker_error") | None => Interruption::WorkerError,
                _ => return Err(StoreError::InvalidRecord),
            };
            interrupt(&tx, self.policy.max_preemptions, id, reason).await?
        };
        outcomes::commit(tx, done).await
    }
}

impl Store {
    /// Avoid provisioning the local ML environment just to browse the dashboard.
    pub async fn needs_worker(&self) -> Result<bool, StoreError> {
        Ok(self.db().await?.query_one("SELECT EXISTS(SELECT 1 FROM grad_jobs WHERE kind IN ('train','trainer','import','dataset')
            AND payload->>'executor' IS DISTINCT FROM 'registered' AND waiting_on IS NULL AND NOT (payload ? 'encrypted_resume') AND (status='queued' OR (status='running' AND lease_expires_at<=now()))
            AND (kind<>'dataset' OR (payload->>'op'='fold' AND (payload->>'retry_at' IS NULL
              OR (payload->>'retry_at')::timestamptz<=now()) AND (status='queued' OR attempt<max_attempts))))",&[]).await?.get(0))
    }
}

// Only authenticated checkpoint delivery can lift this hold. Keep the
// job cancellable and the newest checkpoint pinned while it waits.
async fn hold_for_checkpoint(tx: &Transaction<'_>, id: &str) -> Result<(), StoreError> {
    crate::checkpoints::pin(tx, id).await?;
    tx.execute(
        "UPDATE grad_jobs SET payload=payload || jsonb_build_object('encrypted_resume',true),
         last_error='Waiting for secure delivery of the latest checkpoint.',updated_at=now()
         WHERE id=$1 AND status='queued'",
        &[&id],
    )
    .await?;
    Ok(())
}

#[derive(Clone, Copy)]
enum Interruption {
    Unstarted,
    Reclaimed,
    WorkerError,
    Preparation,
    OutOfMemory,
    LeaseLost,
}

// Caller holds the job row lock. Read the checkpoint after acquiring it so
// concurrent progress, checkpoint uploads and shutdown agree on the resume step.
async fn interrupt(
    tx: &Transaction<'_>,
    max_preemptions: i32,
    id: &str,
    reason: Interruption,
) -> Result<Finished, StoreError> {
    let unstarted = matches!(reason, Interruption::Unstarted);
    let (reason, description) = match reason {
        Interruption::Unstarted => ("compute_reclaimed", "Worker shut down before setup"),
        Interruption::Reclaimed => ("compute_reclaimed", "Compute was reclaimed"),
        Interruption::WorkerError => ("worker_error", "The worker stopped unexpectedly"),
        Interruption::Preparation => ("worker_error", "Unable to prepare the job for the worker"),
        Interruption::OutOfMemory => ("oom", "The worker ran out of memory"),
        Interruption::LeaseLost => ("lease_lost", "The worker lease expired"),
    };
    let row = tx.query_one(
        "SELECT j.attempt, j.max_attempts, j.failed_attempts, j.preemptions, r.current_step,
          latest.step,
          EXISTS(SELECT FROM grad_artifacts WHERE kind='checkpoint' AND run_id=j.id AND attempt=j.attempt
            AND expired_at IS NULL AND (expires_at IS NULL OR expires_at>now())), r.attempt_tokens,
          coalesce(latest.private,false)
         FROM grad_jobs j JOIN grad_runs r USING(id)
         LEFT JOIN LATERAL (SELECT step, starts_with(storage_key,'/') AS private
            FROM grad_artifacts WHERE kind='checkpoint' AND run_id=j.id
            AND expired_at IS NULL AND (expires_at IS NULL OR expires_at>now())
            ORDER BY step DESC,attempt DESC LIMIT 1) latest ON true WHERE j.id=$1", &[&id]).await?;
    let attempt: i32 = row.try_get(0)?;
    let max_attempts: i32 = row.try_get(1)?;
    let mut failures: i32 = row.try_get(2)?;
    let mut reclaims: i32 = row.try_get(3)?;
    let step: i32 = row.try_get(4)?;
    let resume: Option<i32> = row.try_get(5)?;
    if reason == "compute_reclaimed" {
        // Preserve the rolling limit across untouched claims. Older workers
        // and attempts with actual usage still count, even before step one.
        if row.try_get(6)? {
            reclaims = 0;
        } else if !unstarted || row.try_get::<_, i64>(7)? > 0 {
            reclaims += 1;
        }
    } else {
        failures += 1;
    }
    let failed = failures >= max_attempts || reclaims >= max_preemptions;
    let message = format!("{description} at step {step}.");
    let done = tx.query(&format!("UPDATE grad_jobs SET status=CASE WHEN $2 THEN 'failed' ELSE 'queued' END,
        failed_attempts=$3, preemptions=$4, finished_at=CASE WHEN $2 THEN now() END, updated_at=now(),
        last_error=$5,worker_id=NULL,worker_key=NULL,lease_expires_at=NULL WHERE id=$1{}", outcomes::returning()),
        &[&id,&failed,&failures,&reclaims,&message]).await?;
    let cause = if failures >= max_attempts {
        Failure::AttemptsExhausted
    } else {
        Failure::PreemptionsExhausted
    };
    let done = Finished::read(&done, cause)?;
    let mut payload = json!({"event":"interrupted","reason":reason,"step":step,"resume_step":resume,
        "max_attempts":max_attempts,"message":message});
    event(tx, id, attempt, "attempt", "interrupted", step, &payload).await?;
    event(
        tx,
        id,
        attempt,
        "warning",
        "interrupted",
        step,
        &json!({"step":step,"message":message}),
    )
    .await?;
    if failed {
        crate::checkpoints::pin(tx, id).await?;
        payload["event"] = json!("gave_up");
        payload["message"] = json!(format!("{message} No attempts remain."));
        event(tx, id, attempt, "attempt", "gave_up", step, &payload).await?;
    } else {
        if row.try_get(8)? {
            hold_for_checkpoint(tx, id).await?;
        }
        event(
            tx,
            id,
            attempt,
            "phase",
            "queued",
            step,
            &json!({"phase":"queued"}),
        )
        .await?;
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_train_claim_takes_the_timing_columns() {
        let template = include_str!("claim.sql");
        assert_eq!(template.matches("{claim_columns}").count(), 1);
        assert!(!super::CLAIM.contains(['{', '}']));
        assert!(super::CLAIM.contains(" AS claim_wait"));
    }
}
