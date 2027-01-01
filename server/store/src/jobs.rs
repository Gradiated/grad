//! Local training jobs. Every mutation after claim fences by both worker and
//! attempt. The worker never holds a database transaction while running Python.
use crate::db::Transaction;
use serde_json::{json, Value};
use std::{future::Future, path::Path, time::Duration};

use crate::{
    artifacts,
    blobs::hash,
    events::event,
    new_id,
    outcomes::{self, Failure, Finished},
    text, timing, DatasetRecords, Store, StoreError,
};

pub struct Claim {
    pub id: String,
    pub workspace_id: String,
    pub attempt: i32,
    pub config: Value,
    pub records: Vec<Value>,
    pub worker_id: String,
    pub max_cost_usd: Option<f64>,
    pub price_per_million_tokens: f64,
}

impl Claim {
    async fn lock(&self, tx: &Transaction<'_>) -> Result<Option<String>, StoreError> {
        let row = tx.query_opt("SELECT payload->>'owner' FROM grad_jobs WHERE id=$1 AND workspace_id=$2 AND worker_id=$3 AND attempt=$4
            AND status='running' AND lease_expires_at>now() FOR UPDATE",
            &[&self.id,&self.workspace_id,&self.worker_id,&self.attempt]).await?.ok_or(StoreError::Conflict)?;
        Ok(row.try_get(0)?)
    }
}

/// The caller holds the job lock. Late or repeated reports must neither
/// lower the attempt's token count nor bill the same work a second time.
pub(super) async fn record_training_usage(
    tx: &Transaction<'_>,
    id: &str,
    tokens: i64,
) -> Result<(), StoreError> {
    tx.execute(
        "UPDATE grad_runs SET attempt_tokens=greatest(attempt_tokens,$2) WHERE id=$1",
        &[&id, &tokens],
    )
    .await?;
    tx.execute(include_str!("training_usage.sql"), &[&id, &tokens])
        .await?;
    Ok(())
}

impl Store {
    pub async fn create_run(
        &self,
        workspace: &str,
        dataset: &DatasetRecords,
        plan: &Value,
        max_cost_usd: Option<f64>,
        idempotency_key: Option<&str>,
    ) -> Result<Value, StoreError> {
        self.create_run_with_labels(
            workspace,
            dataset,
            plan,
            max_cost_usd,
            idempotency_key,
            None,
        )
        .await
    }

    pub async fn create_run_with_labels(
        &self,
        workspace: &str,
        dataset: &DatasetRecords,
        plan: &Value,
        max_cost_usd: Option<f64>,
        idempotency_key: Option<&str>,
        labels: Option<&Value>,
    ) -> Result<Value, StoreError> {
        self.create_run_once(
            workspace,
            dataset,
            plan,
            max_cost_usd,
            (idempotency_key, None),
            labels,
        )
        .await
        .map(|(run, _)| run)
        .map_err(|error| match error {
            StoreError::IdempotencyReused => StoreError::Conflict,
            other => other,
        })
    }

    /// The original native server and in-process callers identify a run by
    /// its pinned plan. Do not include generated label eval IDs in this hash.
    pub fn resolved_run_hash(
        dataset: &DatasetRecords,
        plan: &Value,
        max_cost_usd: Option<f64>,
        labels: Option<&Value>,
    ) -> String {
        let config = &plan["resolved_config"];
        let mut identity = vec![
            json!(dataset.id),
            json!(dataset.version),
            config.clone(),
            json!(max_cost_usd),
        ];
        if let Some(labels) = labels {
            identity.push(json!([
                labels["models"],
                labels["rubric"],
                labels["max_tokens"]
            ]));
        }
        hash(json!(identity).to_string())
    }

    /// Unmarked native jobs can have either hash format. JSONB loses the
    /// original config's key order, so its serialization cannot prove which.
    /// Reject mismatched immutable fields before loading any dataset records.
    /// The caller still verifies the complete resolved hash, including the
    /// original request budget. Resume can set or replace a cap but cannot
    /// clear it, so a null cap rules out an originally budgeted request.
    pub async fn legacy_run_versions(
        &self,
        workspace: &str,
        key: &str,
        request: &Value,
    ) -> Result<Option<(u64, String)>, StoreError> {
        let recipe = &request["recipe"];
        let mut pinned = json!({
            "name": request["name"],
            "dataset": request["dataset"],
            "recipe_kind": recipe["kind"],
        });
        // Only compare options copied verbatim by the planner. Defaults and
        // inferred settings still need the exact original plan.
        for field in [
            "epochs",
            "schedule",
            "train_on",
            "thinking",
            "preserve_thinking",
            "select",
            "checkpoint_ttl_days",
        ] {
            if let Some(value) = recipe.get(field) {
                pinned[field] = value.clone();
            }
        }
        // Continuations resolve an artifact reference to its base model.
        if let Some(model) = recipe["model"].as_str().filter(|id| !id.contains('@')) {
            pinned["model"] = json!(model.trim().to_lowercase());
        }
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT r.dataset_version, r.resolved_config->>'rule_version'
             FROM grad_jobs j JOIN grad_runs r ON r.id=j.id
             WHERE j.workspace_id=$1 AND j.idempotency_key=$2 AND j.kind='train'
               AND j.payload->>'executor'='local' AND NOT (j.payload ? 'request_hash_format')
               AND r.resolved_config->>'rule_version' IS NOT NULL
               AND r.resolved_config @> $3 AND (NOT $4 OR r.max_cost_usd IS NOT NULL)",
                &[
                    &workspace,
                    &key,
                    &pinned,
                    &request["max_cost_usd"].is_number(),
                ],
            )
            .await?;
        row.map(|r| Ok((r.try_get::<_, i32>(0)? as u64, r.try_get(1)?)))
            .transpose()
    }

    /// Check the shared job namespace before resolving mutable dataset or pricing state.
    pub async fn replay_run(
        &self,
        workspace: &str,
        key: &str,
        fingerprint: &str,
    ) -> Result<Option<Value>, StoreError> {
        let row = self.db().await?.query_opt(
            "SELECT id,kind,request_hash FROM grad_jobs WHERE workspace_id=$1 AND idempotency_key=$2",
            &[&workspace, &key],
        ).await?;
        let Some(row) = row else {
            return Ok(None);
        };
        if row.try_get::<_, &str>("kind")? != "train"
            || row.try_get::<_, Option<&str>>("request_hash")? != Some(fingerprint)
        {
            return Err(StoreError::IdempotencyReused);
        }
        self.run(workspace, row.try_get("id")?).await
    }

    /// The unique workspace/key constraint chooses a winner when replicas race.
    pub async fn create_run_once(
        &self,
        workspace: &str,
        dataset: &DatasetRecords,
        plan: &Value,
        max_cost_usd: Option<f64>,
        (idempotency_key, http_hash): (Option<&str>, Option<&str>),
        labels: Option<&Value>,
    ) -> Result<(Value, bool), StoreError> {
        // A body mismatch on new HTTP jobs is final. Do not fetch a mutable
        // dataset, resolve integrations, or call billing just to reject it.
        let mut payload = json!({"executor":"local"});
        let fingerprint = match http_hash {
            Some(digest) => {
                payload["request_hash_format"] = json!("http");
                digest.to_owned()
            }
            None => Self::resolved_run_hash(dataset, plan, max_cost_usd, labels),
        };
        let config = &plan["resolved_config"];
        let name = text(config, "name")?;
        let kind = text(config, "recipe_kind")?;
        let steps = plan["estimated_steps"]
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .ok_or(StoreError::InvalidRecord)?;
        let price = plan["price_per_million_tokens"]
            .as_f64()
            .ok_or(StoreError::InvalidRecord)?;
        let memory = plan["min_gpu_memory_gb"].as_f64();
        let project = plan["project_id"].as_str();
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if let Some(worker) = plan["assignment"].as_str() {
            let owner = text(plan, "owner")?;
            let row=tx.query_opt("SELECT name FROM grad_registered_workers WHERE id=$1 AND workspace_id=$2 AND owner=$3 AND revoked_at IS NULL FOR SHARE",&[&worker,&workspace,&owner]).await?.ok_or(StoreError::NotFound)?;
            payload["executor"] = json!("registered");
            payload["assignment"] = json!(worker);
            payload["owner"] = json!(owner);
            payload["compute"] = json!(row.try_get::<_, String>(0)?);
            if kind != "sft" || price != 0.0 || labels.is_some() || max_cost_usd.is_some() {
                return Err(StoreError::InvalidRecord);
            }
        }
        let id = new_id("run");
        let inserted = tx.execute(
            "INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,idempotency_key,request_hash,created_at,updated_at,min_gpu_memory_gb,project_id)
            VALUES ($1,$2,'train','queued',$6,$7,$3,$4,now(),now(),$5,$8)
            ON CONFLICT (workspace_id, idempotency_key) DO NOTHING",
            &[&id,&workspace,&idempotency_key,&fingerprint,&memory,&self.policy.max_attempts,&payload,&project]).await?;
        if inserted == 0 {
            tx.rollback().await?;
            drop(client);
            let key = idempotency_key.ok_or(StoreError::InvalidRecord)?;
            let run = self
                .replay_run(workspace, key, &fingerprint)
                .await?
                .ok_or(StoreError::NotFound)?;
            return Ok((run, true));
        }
        {
            // Direct store callers can submit a pinned plan without resolving an alias.
            let base = &config["base_artifact"];
            if !base.is_null() {
                let sha = text(base, "sha256")?;
                let row = tx
                    .query_opt(
                        "SELECT storage_key FROM grad_artifacts WHERE workspace_id=$1
                     AND id=$2 AND kind='release' AND sha256=$3 FOR SHARE",
                        &[&workspace, &text(base, "id")?, &sha],
                    )
                    .await?
                    .ok_or(StoreError::NotFound)?;
                self.resolve_artifact_key(workspace, sha, row.try_get(0)?)?;
            }
            crate::datasets::lock_input(&tx, workspace, &dataset.id).await?;
            let mut config = config.clone();
            if let Some(spec) = labels {
                let (label_id, _) = self
                    .insert_eval(&tx, workspace, spec, None, &fingerprint)
                    .await?;
                tx.execute(
                    "UPDATE grad_jobs SET waiting_on=$2 WHERE id=$1",
                    &[&id, &label_id],
                )
                .await?;
                config["label_eval_id"] = json!(label_id);
            }
            self.check_queue(&tx, workspace, "train", payload["owner"].as_str())
                .await?;
            let created = tx.execute(
                "INSERT INTO grad_runs (id,name,dataset_id,dataset_name,dataset_version,recipe_kind,resolved_config,max_cost_usd,price_per_million_tokens,total_steps,price_version)
                 SELECT $1,$2,id,name,$4,$5,$6,$7,$8,$9,$11 FROM grad_datasets WHERE id=$3 AND workspace_id=$10 AND ready_version >= $4",
                &[&id,&name,&dataset.id,&(dataset.version as i32),&kind,&config,&max_cost_usd,&price,&steps,&workspace,&plan["price_version"].as_str()]).await?;
            if created != 1 {
                return Err(StoreError::NotFound);
            }
            event(
                &tx,
                &id,
                0,
                "phase",
                "queued@0",
                0,
                &json!({"phase":"queued"}),
            )
            .await?;
            if let Some(warnings) = plan["warnings"].as_array() {
                for (i, warning) in warnings.iter().enumerate() {
                    event(
                        &tx,
                        &id,
                        0,
                        "warning",
                        &format!("plan:{i}"),
                        0,
                        &json!({"message":warning}),
                    )
                    .await?;
                }
            }
        }
        tx.commit().await?;
        drop(client);
        let mut run = self
            .run(workspace, &id)
            .await?
            .ok_or(StoreError::NotFound)?;
        if let Some(warnings) = plan.get("warnings") {
            run["warnings"] = warnings.clone();
        }
        Ok((run, false))
    }

    pub async fn cancel_run(&self, workspace: &str, id: &str) -> Result<Option<Value>, StoreError> {
        self.cancel_owned_run(workspace, id, None).await
    }
    pub async fn cancel_owned_run(
        &self,
        workspace: &str,
        id: &str,
        owner: Option<&str>,
    ) -> Result<Option<Value>, StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let changed = tx.query(
            &format!("UPDATE grad_jobs SET status='cancelled',waiting_on=NULL,finished_at=now(),updated_at=now()
             WHERE workspace_id=$1 AND id=$2 AND kind='train' AND status IN ('queued','running')
             AND (coalesce(payload->>'executor','local')='local' OR (payload->>'executor'='registered' AND payload->>'owner'=$3)){}", outcomes::returning()),
            &[&workspace,&id,&owner]).await?;
        if !changed.is_empty() {
            crate::checkpoints::pin(&tx, id).await?;
        }
        outcomes::commit(tx, Finished::read(&changed, Failure::JobError)?).await?;
        drop(client);
        let run = self.run(workspace, id).await?;
        if run.as_ref().is_some_and(|r| r["status"] != "cancelled") {
            return Err(StoreError::Conflict);
        }
        if let Some(label_id) = run
            .as_ref()
            .and_then(|r| r["resolved_config"]["label_eval_id"].as_str())
        {
            match self.cancel_eval(workspace, label_id).await {
                Ok(()) | Err(StoreError::Conflict) => (),
                Err(error) => return Err(error),
            }
        }
        Ok(run)
    }

    pub async fn claim_run(&self, worker_id: &str) -> Result<Option<Claim>, StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let expired = tx.query(&format!("UPDATE grad_jobs SET status='failed',finished_at=now(),updated_at=now(),worker_id=NULL,
                lease_expires_at=NULL,last_error='Training worker lease expired'
            WHERE kind='train' AND payload->>'executor'='local' AND status='running' AND lease_expires_at<=now() AND attempt>=max_attempts{}",
            outcomes::returning()), &[]).await?;
        let expired = Finished::read(&expired, Failure::AttemptsExhausted)?;
        let Some(id) = self.candidate(&tx, crate::limits::Pool::LocalTrain).await? else {
            outcomes::commit(tx, expired).await?;
            return Ok(None);
        };
        let row = tx.query_one(
            &format!("UPDATE grad_jobs j SET status='running', worker_id=$1,attempt=attempt+1,lease_seconds=120,
                lease_expires_at=now()+interval '120 seconds', updated_at=now()
            FROM grad_runs r WHERE j.id=$2 AND r.id=j.id
            RETURNING j.id,j.workspace_id,j.attempt,r.resolved_config,r.dataset_id,r.dataset_version,
                CASE WHEN r.max_cost_usd IS NOT NULL THEN greatest(0,
                  r.max_cost_usd-(r.billed_tokens+r.attempt_tokens)*r.price_per_million_tokens/1000000) END,
                r.price_per_million_tokens,r.current_step,j.max_attempts,{}", timing::columns("j")),
            &[&worker_id, &id]).await?;
        let timed = timing::Timed::claim(&row)?;
        let mut claim = Claim {
            id: row.try_get(0)?,
            workspace_id: row.try_get(1)?,
            attempt: row.try_get(2)?,
            config: row.try_get(3)?,
            records: Vec::new(),
            worker_id: worker_id.to_owned(),
            max_cost_usd: row.try_get(6)?,
            price_per_million_tokens: row.try_get(7)?,
        };
        let dataset_id: &str = row.try_get(4)?;
        let version: i32 = row.try_get(5)?;
        if claim.attempt > 1 {
            let step: i32 = row.try_get(8)?;
            let max_attempts: i32 = row.try_get(9)?;
            event(&tx,&claim.id,claim.attempt-1,"attempt","interrupted",step,
                &json!({"event":"interrupted","reason":"lease_lost","step":step,"resume_step":0,
                    "max_attempts":max_attempts,"message":"Worker lease expired. Restarting training."})
            ).await?;
            tx.execute(
                "UPDATE grad_runs SET billed_tokens=billed_tokens+attempt_tokens,attempt_tokens=0,
                current_step=0, latest_metric=NULL WHERE id=$1",
                &[&claim.id],
            )
            .await?;
        }
        event(
            &tx,
            &claim.id,
            claim.attempt,
            "phase",
            "starting@0",
            0,
            &json!({"phase":"starting"}),
        )
        .await?;
        outcomes::commit(tx, expired).await?;
        timed.record();
        drop(client);
        if claim.max_cost_usd == Some(0.) {
            self.stop_budget(&claim).await?;
            return Ok(None);
        }
        let records = self
            .renew_while(&claim, async {
                if let Some(label_id) = claim.config["label_eval_id"].as_str() {
                    self.label_records(&claim.workspace_id, label_id).await
                } else {
                    self.dataset_records(&claim.workspace_id, dataset_id, Some(version as u64))
                        .await?
                        .map(|ds| ds.records)
                        .ok_or(StoreError::NotFound)
                }
            })
            .await;
        match records {
            Ok(records) => claim.records = records,
            Err(error) => {
                self.complete(&claim, Err("Unable to read the pinned dataset"))
                    .await?;
                return Err(error);
            }
        }
        Ok(Some(claim))
    }

    // Loading a large dataset or hashing an artifact can outlast the initial
    // lease. Never publish staged work from a cancelled or superseded attempt.
    async fn renew_while<T>(
        &self,
        claim: &Claim,
        work: impl Future<Output = Result<T, StoreError>>,
    ) -> Result<T, StoreError> {
        tokio::pin!(work);
        loop {
            tokio::select! {
                result = &mut work => return result,
                _ = tokio::time::sleep(Duration::from_secs(30)) => {
                    if !self.heartbeat(claim).await? {
                        return Err(StoreError::Conflict);
                    }
                }
            }
        }
    }

    pub async fn heartbeat(&self, claim: &Claim) -> Result<bool, StoreError> {
        let count = self.db().await?.execute("UPDATE grad_jobs SET lease_expires_at=now()+interval '120 seconds',updated_at=now()
            WHERE id=$1 AND workspace_id=$2 AND worker_id=$3 AND attempt=$4 AND status='running' AND lease_expires_at>now()",
            &[&claim.id,&claim.workspace_id,&claim.worker_id,&claim.attempt]).await?;
        Ok(count == 1)
    }

    pub async fn metric(&self, claim: &Claim, metric: &Value) -> Result<(), StoreError> {
        let step = metric["step"]
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .filter(|v| *v >= 0)
            .ok_or(StoreError::InvalidRecord)?;
        let tokens = metric["tokens"]
            .as_i64()
            .or_else(|| metric["tokens_processed"].as_i64())
            .unwrap_or_default();
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        claim.lock(&tx).await?;
        // A first metric implies training unless it arrived late, after export began.
        tx.execute(
            "INSERT INTO grad_job_events(job_id,attempt,type,key,step,payload,created_at)
             SELECT $1,$2,'phase','training',$3,$4,now()
             WHERE COALESCE((
                 SELECT payload->>'phase' FROM grad_job_events
                 WHERE job_id=$1 AND attempt=$2 AND type='phase' ORDER BY seq DESC LIMIT 1
             ), '') NOT IN ('uploading','completing')
             ON CONFLICT (job_id,attempt,type,key) DO NOTHING",
            &[
                &claim.id,
                &claim.attempt,
                &step,
                &json!({"phase":"training"}),
            ],
        )
        .await?;
        let seq = event(
            &tx,
            &claim.id,
            claim.attempt,
            "metric",
            &step.to_string(),
            step,
            metric,
        )
        .await?;
        if let Some(seq) = seq {
            let mut metric = metric.clone();
            metric["seq"] = seq.into();
            metric["attempt"] = claim.attempt.into();
            tx.execute("UPDATE grad_runs SET current_step=$2, attempt_tokens=greatest(attempt_tokens,$3),latest_metric=$4
                WHERE id=$1 AND current_step <= $2", &[&claim.id,&step,&tokens,&metric]).await?;
            // The job lock fences both retries and concurrent workers. Record only the
            // newly reported cumulative tokens for this attempt. Embedded runs are free.
            tx.execute(include_str!("training_usage.sql"), &[&claim.id, &tokens])
                .await?;
            tx.execute(
                "UPDATE grad_jobs SET updated_at=now() WHERE id=$1",
                &[&claim.id],
            )
            .await?;
        }
        tx.commit().await?;
        drop(client);
        self.notify(&claim.id).await;
        Ok(())
    }

    /// Completion reports cumulative usage including work since the last metric.
    /// The same job lock and high-water mark fence both paths, including retries.
    pub async fn flush_training_usage(&self, claim: &Claim, tokens: i64) -> Result<(), StoreError> {
        if tokens < 0 {
            return Err(StoreError::InvalidTokenCount);
        }
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        claim.lock(&tx).await?;
        record_training_usage(&tx, &claim.id, tokens).await?;
        tx.commit().await?;
        Ok(())
    }

    pub async fn stop_budget(&self, claim: &Claim) -> Result<(), StoreError> {
        self.stop_training(claim, false, None).await
    }

    pub async fn stop_training(
        &self,
        claim: &Claim,
        insufficient_balance: bool,
        bundle: Option<&Path>,
    ) -> Result<(), StoreError> {
        let (status, reason) = if insufficient_balance {
            (
                "stopped_balance",
                "Insufficient workspace balance. Top up before resuming the run.",
            )
        } else {
            ("stopped_budget", "Stopped at the training budget")
        };
        self.finish(claim, status, Some(reason), bundle, None).await
    }

    pub async fn complete(
        &self,
        claim: &Claim,
        outcome: Result<&Path, &str>,
    ) -> Result<(), StoreError> {
        self.complete_with_examples(claim, outcome, None).await
    }

    pub async fn complete_with_examples(
        &self,
        claim: &Claim,
        outcome: Result<&Path, &str>,
        examples: Option<&Value>,
    ) -> Result<(), StoreError> {
        match outcome {
            Ok(path) => match self
                .finish(claim, "completed", None, Some(path), examples)
                .await
            {
                Err(error @ (StoreError::InvalidRecord | StoreError::Storage)) => {
                    self.finish(
                        claim,
                        "failed",
                        Some("Unable to publish the training artifact"),
                        None,
                        None,
                    )
                    .await?;
                    Err(error)
                }
                result => result,
            },
            Err(error) => self.finish(claim, "failed", Some(error), None, None).await,
        }
    }

    /// Private workers supply untrusted bytes. Queue validation atomically
    /// with the terminal transition, so a crash cannot lose the result.
    pub async fn complete_private(
        &self,
        claim: &Claim,
        upload: &str,
        key: &str,
        bytes: u64,
    ) -> Result<(), StoreError> {
        if let Err(err) = self.check_model_upload_size(bytes) {
            return self
                .finish(claim, "failed", Some(&err.to_string()), None, None)
                .await;
        }
        let mut payload = crate::device::result_payload(
            &claim.id,
            text(&claim.config, "name")?,
            text(&claim.config, "model")?,
            upload,
            key,
            bytes,
        );
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let owner = claim.lock(&tx).await?.ok_or(StoreError::Conflict)?;
        // Managed importers validate the bytes, but the queue slot
        // belongs to the submitting owner, just like the original job.
        payload["private_owner"] = json!(owner);
        // This is the validation phase of an already admitted job. A
        // queued successor must never block completion of its predecessor.
        self.insert_import(&tx, &claim.workspace_id, &payload, None)
            .await?;
        let done = finish_attempt(&tx, claim, "completed", None).await?;
        outcomes::commit(tx, done).await?;
        drop(client);
        self.notify(&claim.id).await;
        Ok(())
    }

    async fn finish(
        &self,
        claim: &Claim,
        status: &str,
        error: Option<&str>,
        path: Option<&Path>,
        examples: Option<&Value>,
    ) -> Result<(), StoreError> {
        // A completed run needs its artifact. A budget or balance stop can
        // still be resumed without publishing its optional final bundle.
        let limit;
        let (status, error, path) =
            if let Some(path) = path.filter(|_| self.model_writer().is_some()) {
                match self.check_model_upload_size(tokio::fs::metadata(path).await?.len()) {
                    Ok(()) => (status, error, Some(path)),
                    Err(_) if status != "completed" => (status, error, None),
                    Err(err) => {
                        limit = err.to_string();
                        ("failed", Some(limit.as_str()), None)
                    }
                }
            } else {
                (status, error, path)
            };
        let mut bundle = match path {
            Some(path) => Some(
                self.renew_while(
                    claim,
                    self.stage_bundle(&claim.workspace_id, path.to_owned()),
                )
                .await?,
            ),
            None => None,
        };
        let mut pending = None;
        if let (Some((staged, _, _)), Some(_)) = (&bundle, self.model_writer()) {
            pending = Some(
                self.renew_while(claim, staged.stage_artifact(self, &claim.workspace_id))
                    .await?,
            );
        } else if let (Some((staged, _, _)), Some(path), Ok(objects @ crate::Objects::S3(_))) =
            (&mut bundle, path, self.objects())
        {
            let key = format!(
                "artifacts/{}/{}",
                crate::workspace_key(&claim.workspace_id),
                staged.meta.sha256
            );
            let size = u64::try_from(staged.meta.bytes).map_err(|_| StoreError::InvalidRecord)?;
            self.renew_while(
                claim,
                objects.put_file_verified(&key, path, size, &staged.meta.sha256),
            )
            .await?;
            staged.meta.key = key;
        }
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        claim.lock(&tx).await?;
        if let Some((blob, manifest, report)) = &mut bundle {
            if let Some(examples) = examples {
                tx.execute("INSERT INTO grad_run_examples (run_id,examples) VALUES ($1,$2) ON CONFLICT(run_id) DO UPDATE SET examples=excluded.examples",&[&claim.id,examples]).await?;
            }
            if let Some(object) = pending {
                blob.meta.key = object.publish(&tx).await?;
            } else if let Ok(objects @ crate::Objects::S3(_)) = self.objects() {
                crate::maintenance::protect_blob(&tx, &blob.meta.key).await?;
                objects.head(&blob.meta.key).await?;
            }
            let artifact = artifacts::register(&tx, claim, &blob.meta, manifest, report).await?;
            tx.execute(
                "UPDATE grad_runs SET artifact_id=$2,eval_report=$3 WHERE id=$1",
                &[&claim.id, &artifact, report],
            )
            .await?;
        }
        let done = finish_attempt(&tx, claim, status, error).await?;
        if let Some((staged, _, _)) = bundle.filter(|_| {
            self.model_writer().is_none() && !matches!(self.objects(), Ok(crate::Objects::S3(_)))
        }) {
            staged.publish()?;
        }
        outcomes::commit(tx, done).await?;
        drop(client);
        self.notify(&claim.id).await;
        Ok(())
    }
}

async fn finish_attempt(
    tx: &Transaction<'_>,
    claim: &Claim,
    status: &str,
    error: Option<&str>,
) -> Result<Finished, StoreError> {
    tx.execute("UPDATE grad_runs SET billed_tokens=billed_tokens+attempt_tokens,attempt_tokens=0 WHERE id=$1",&[&claim.id]).await?;
    let done = tx.query(&format!("UPDATE grad_jobs SET status=$2,finished_at=now(),updated_at=now(),worker_id=NULL,lease_expires_at=NULL,last_error=$3 WHERE id=$1{}",
            outcomes::returning()), &[&claim.id,&status,&error]).await?;
    let done = Finished::read(&done, Failure::JobError)?;
    crate::checkpoints::pin(tx, &claim.id).await?;
    Ok(done)
}
