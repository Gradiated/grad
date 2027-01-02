//! Reports append observations to a run. There is deliberately no claim,
//! billing, retry or scheduling operation in this write path.
use crate::{
    events::event,
    workspace_objects::{ModelDownload, ObjectKind},
    Store, StoreError,
};
use serde_json::{json, Value};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceCheckpoint {
    pub execution_identity: String,
    pub run_id: String,
    pub upload_id: String,
    pub step: i32,
}

pub struct DeviceReport<'a> {
    pub id: &'a str,
    pub identity: &'a str,
    pub project: Option<&'a str>,
    pub config: &'a Value,
    pub digest: &'a str,
    pub steps: i32,
    pub offset: i64,
    pub metrics: &'a [Value],
    pub status: &'a str,
}

// Older clients and servers rounded some decimals on each JSON reload.
// Compare only continuous settings with tolerance. Keep the original config
// immutable and require exact identifiers, counts, seeds and field presence.
fn same_config(mut stored: Value, incoming: &Value) -> bool {
    for path in [
        "/lr",
        "/warmup",
        "/split/eval_fraction",
        "/optimizer/weight_decay",
        "/optimizer/grad_clip",
        "/optimizer/betas/0",
        "/optimizer/betas/1",
    ] {
        if let (Some(a), Some(b)) = (stored.pointer_mut(path), incoming.pointer(path)) {
            if a.is_number()
                && b.is_number()
                && grad_core::same_report_float(a.as_f64(), b.as_f64())
            {
                *a = b.clone();
            }
        }
    }
    &stored == incoming
}

// Both report and upload hold the job row lock. Whichever commits last
// pins the newest usable recovery point, even when a later upload failed.
async fn pin_device_checkpoint(
    tx: &crate::db::Transaction<'_>,
    run: &str,
) -> Result<(), StoreError> {
    tx.execute(
        "WITH latest AS (
            SELECT id FROM grad_artifacts
            WHERE run_id=$1 AND kind='checkpoint' AND expired_at IS NULL
              AND (expires_at IS NULL OR expires_at>now())
            ORDER BY step DESC LIMIT 1
        )
        UPDATE grad_artifacts a
        SET final = a.id=latest.id,
            device_pin_expires_at = CASE WHEN a.id=latest.id THEN a.expires_at END,
            expires_at = CASE WHEN a.id<>latest.id THEN coalesce(a.device_pin_expires_at,a.expires_at) END
        FROM latest
        WHERE a.run_id=$1 AND a.kind='checkpoint' AND a.final<>(a.id=latest.id)",
        &[&run],
    ).await?;
    Ok(())
}

impl Store {
    pub async fn report_device(
        &self,
        ws: &str,
        report: DeviceReport<'_>,
    ) -> Result<Value, StoreError> {
        let DeviceReport {
            id,
            identity,
            project,
            config,
            digest,
            steps,
            offset,
            metrics,
            status,
        } = report;
        let name = crate::text(config, "name")?;
        let mut db = self.db().await?;
        let tx = db.transaction().await?;
        let state = json!({"executor":"device","owner":identity,"input":digest,"offset":0,"project":project,"cancel":false});
        // Only the first delivery resolves a project name. Retries stay
        // attached to the original ID even if the project is renamed.
        if offset == 0
            && tx
                .query_opt("SELECT 1 FROM grad_jobs WHERE id=$1", &[&id])
                .await?
                .is_none()
        {
            let project_id: Option<String> = match project {
                Some(name) => Some(
                    tx.query_opt(
                        "SELECT id FROM grad_projects WHERE workspace_id=$1 AND name=$2",
                        &[&ws, &name],
                    )
                    .await?
                    .ok_or(StoreError::NotFound)?
                    .get(0),
                ),
                None => None,
            };
            let created=tx.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,attempt,max_attempts,payload,created_at,updated_at,project_id)
                 VALUES($1,$2,'train','running',1,1,$3,now(),now(),$4) ON CONFLICT(id) DO NOTHING",&[&id,&ws,&state,&project_id]).await?;
            if created == 1 {
                tx.execute("INSERT INTO grad_runs(id,name,dataset_name,dataset_version,recipe_kind,resolved_config,price_per_million_tokens,total_steps)
                    VALUES ($1,$2,'local',0,'sft',$3,0,$4)",&[&id,&name,&config,&steps]).await?;
                event(
                    &tx,
                    id,
                    1,
                    "phase",
                    "training",
                    0,
                    &json!({"phase":"training"}),
                )
                .await?;
            }
        }
        let row = tx
            .query_opt(
                "SELECT j.payload,j.status,j.project_id,to_jsonb(now()),r.current_step,
                      CASE WHEN r.resolved_config <> $4 THEN r.resolved_config END
               FROM grad_jobs j JOIN grad_runs r USING(id)
               WHERE j.id=$1 AND j.workspace_id=$2 AND j.payload->>'executor'='device'
                 AND j.payload->>'owner'=$3 AND r.total_steps>=$5 FOR UPDATE",
                &[&id, &ws, &identity, &config, &steps],
            )
            .await?
            .ok_or(StoreError::Conflict)?;
        let payload: Value = row.get(0);
        let current: &str = row.get(1);
        let project_id: &str = row.get(2);
        let timestamp: Value = row.get(3);
        let mut step: i32 = row.get(4);
        let mut cursor = payload["offset"].as_i64().ok_or(StoreError::Conflict)?;
        if row
            .get::<_, Option<Value>>(5)
            .is_some_and(|stored| !same_config(stored, config))
            || payload["input"] != digest
            || payload["project"] != state["project"]
            || offset > cursor
            || (current != "running"
                && (current != status || offset + metrics.len() as i64 > cursor))
        {
            return Err(StoreError::Conflict);
        }
        // A second machine can import the same run between a cursor probe
        // and this write. Check overlapping observations under the job lock
        // before accepting any new suffix or closing the run.
        if offset < cursor && !metrics.is_empty() {
            let overlap = (cursor - offset).min(metrics.len() as i64);
            let rows = tx
                .query(
                    "SELECT n - 1, e.payload FROM generate_series(1::bigint, $2) AS n
                 JOIN grad_job_events e ON e.job_id=$1 AND e.attempt=1 AND e.type='metric'
                    AND e.key=($3::bigint + n)::text",
                    &[&id, &overlap, &offset],
                )
                .await?;
            for row in rows {
                let saved: Value = row.get(1);
                let incoming = &metrics[row.get::<_, i64>(0) as usize];
                if saved["step"] != incoming["step"]
                    || saved["tokens"] != incoming["tokens"]
                    || ["loss", "lr", "eval_loss", "tokens_per_sec"]
                        .iter()
                        .any(|key| {
                            !grad_core::same_report_float(
                                saved[key].as_f64(),
                                incoming[key].as_f64(),
                            )
                        })
                {
                    return Err(StoreError::Conflict);
                }
            }
        }
        // A lost response can leave the journal behind the server. Apply
        // only the missing suffix, even if the retry also closes the run.
        if current == "running" && offset + metrics.len() as i64 >= cursor {
            for metric in metrics.iter().skip((cursor - offset) as usize) {
                let mut point = metric.clone();
                let next = point["step"]
                    .as_i64()
                    .and_then(|i| i32::try_from(i).ok())
                    .ok_or(StoreError::InvalidRecord)?;
                if next < 0 {
                    return Err(StoreError::InvalidRecord);
                }
                // An OOM retry may resume from an earlier checkpoint. The
                // journal cursor, not the optimizer step, orders deliveries.
                step = step.max(next);
                point["timestamp"] = timestamp.clone();
                point["cost_usd"] = json!(0.0);
                cursor += 1;
                let seq = event(&tx, id, 1, "metric", &cursor.to_string(), next, &point)
                    .await?
                    .ok_or(StoreError::Conflict)?;
                if cursor == offset + metrics.len() as i64 {
                    point["seq"] = seq.into();
                    point["attempt"] = 1.into();
                    let tokens = point["tokens"].as_i64().ok_or(StoreError::InvalidRecord)?;
                    tx.execute("UPDATE grad_runs SET current_step=$2,total_steps=greatest(total_steps,$2),attempt_tokens=greatest(attempt_tokens,$3),latest_metric=$4 WHERE id=$1",&[&id,&step,&tokens,&point]).await?;
                }
            }
            tx.execute("UPDATE grad_jobs SET status=$2,payload=jsonb_set(payload,'{offset}',to_jsonb($3::bigint)),
                updated_at=now(),finished_at=CASE WHEN $2='running' THEN NULL ELSE now() END WHERE id=$1",&[&id,&status,&cursor]).await?;
            if status != "running" {
                pin_device_checkpoint(&tx, id).await?;
            }
        }
        tx.commit().await?;
        Ok(json!({"offset":cursor,"cancel_requested":payload["cancel"],"project_id":project_id}))
    }

    pub async fn request_device_cancel(
        &self,
        ws: &str,
        id: &str,
        identity: &str,
    ) -> Result<bool, StoreError> {
        let changed=self.db().await?.execute("UPDATE grad_jobs SET payload=jsonb_set(payload,'{cancel}','true')
            WHERE workspace_id=$1 AND id=$2 AND payload->>'executor'='device' AND payload->>'owner'=$3 AND status='running'",
            &[&ws,&id,&identity]).await?;
        Ok(changed == 1)
    }
}

impl Store {
    pub async fn save_device_model(
        &self,
        ws: &str,
        identity: &str,
        id: &str,
        upload: &str,
        key: &str,
        bytes: u64,
    ) -> Result<Value, StoreError> {
        let row=self.db().await?.query_opt("SELECT r.name,r.resolved_config->>'model' FROM grad_runs r JOIN grad_jobs j USING(id)
            WHERE j.id=$1 AND j.workspace_id=$2 AND j.payload->>'owner'=$3 AND j.payload->>'executor'='device'
            AND j.status='completed' AND r.recipe_kind='sft' AND r.resolved_config #>> '{adapter,kind}'='lora'",
            &[&id,&ws,&identity]).await?.ok_or(StoreError::NotFound)?;
        let name: &str = row.try_get(0)?;
        let model: &str = row.try_get(1)?;
        let payload = result_payload(id, name, model, upload, key, bytes);
        self.queue_import(ws, &payload, Some(&format!("device-result-{id}")))
            .await
    }
}

pub(crate) fn result_payload(
    id: &str,
    name: &str,
    model: &str,
    upload: &str,
    key: &str,
    bytes: u64,
) -> Value {
    json!({"upload_key":key,"device_run":id,"artifact":{"name":name,"format":"peft_lora","base_model":model,
            "source":{"kind":"upload","upload_id":upload,"size_bytes":bytes},"artifact_id":null,"error_code":null,
            "provenance":{"source":"run","run_id":id}}})
}

impl Store {
    /// Device checkpoints are opaque, owner-only recovery bytes. They are
    /// never promoted, scheduled, or interpreted by a managed trainer.
    pub async fn save_device_checkpoint(
        &self,
        ws: &str,
        checkpoint: DeviceCheckpoint,
        staged: &str,
    ) -> Result<Value, StoreError> {
        let DeviceCheckpoint {
            execution_identity: owner,
            run_id: run,
            upload_id: sha,
            step,
        } = checkpoint;
        let row=self.db().await?.query_opt("SELECT r.resolved_config->>'model',r.resolved_config->>'checkpoint_ttl_days'
            FROM grad_jobs j JOIN grad_runs r USING(id) WHERE j.workspace_id=$1 AND j.id=$2
            AND j.payload->>'executor'='device' AND j.payload->>'owner'=$3 AND $4::int BETWEEN 1 AND r.total_steps",
            &[&ws,&run,&owner,&step]).await?.ok_or(StoreError::NotFound)?;
        let model: &str = row.try_get(0)?;
        let ttl: i32 = row
            .try_get::<_, Option<&str>>(1)?
            .and_then(|v| v.parse().ok())
            .unwrap_or(30);
        let digest: [u8; 32] = hex::decode(&sha)
            .map_err(|_| StoreError::InvalidRecord)?
            .try_into()
            .map_err(|_| StoreError::InvalidRecord)?;
        if self.model_writer().is_some() {
            let previous = self.db().await?.query_opt(
                "SELECT id,sha256,expired_at IS NOT NULL OR coalesce(expires_at<=now(),false)
                 FROM grad_artifacts WHERE workspace_id=$1 AND run_id=$2 AND attempt=1 AND step=$3 AND kind='checkpoint'",
                &[&ws,&run,&step],
            ).await?;
            if let Some(existing) = previous {
                if existing.try_get::<_, bool>(2)? {
                    return Err(StoreError::CheckpointExpired);
                }
                if existing.try_get::<_, &str>(1)? != sha {
                    return Err(StoreError::CheckpointExists);
                }
                return self
                    .checkpoint(ws, existing.try_get(0)?, None)
                    .await
                    .map_err(|e| match e {
                        StoreError::Conflict => StoreError::CheckpointExpired,
                        other => other,
                    });
            }
        }
        let objects = self.objects()?;
        let (key, size, pending) = if self.model_writer().is_some() {
            if staged != format!("uploads/{}/{sha}", crate::workspace_key(ws)) {
                return Err(StoreError::InvalidRecord);
            }
            let object = self
                .stage_model_upload(ws, ObjectKind::Checkpoint, staged, &sha, None)
                .await?;
            (object.key().to_owned(), object.bytes, Some(object))
        } else {
            let size = objects.head(staged).await?;
            let key = crate::queue::job_blob(ws, &run, 1, &sha);
            objects.copy(staged, &key).await?;
            objects.verify_release(&key, &digest, size).await?;
            (key, size as i64, None)
        };
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if pending.is_none() {
            crate::maintenance::protect_blob(&tx, &key).await?;
            objects.head(&key).await?;
        }
        let state = tx
            .query_one(
                "SELECT status FROM grad_jobs WHERE id=$1 FOR UPDATE",
                &[&run],
            )
            .await?;
        let row=tx.query_opt("INSERT INTO grad_artifacts (workspace_id,id,kind,run_id,attempt,step,base_model,recipe_kind,storage_key,sha256,size_bytes,manifest,created_at,expires_at)
            VALUES($1,$2,'checkpoint',$3,1,$4,$5,'sft',$6,$7,$8,'{}',now(),now()+make_interval(days=>$9))
            ON CONFLICT(run_id,attempt,step) WHERE kind='checkpoint' DO UPDATE SET step=excluded.step
              RETURNING id,sha256,expired_at IS NOT NULL OR coalesce(expires_at<=now(),false),storage_key",
            &[&ws,&crate::new_id("ckpt"),&run,&step,&model,&key,&sha,&size,&ttl.clamp(1,365)]).await?.ok_or(StoreError::Conflict)?;
        // Only a live checkpoint can acknowledge a duplicate step. An
        // expired row must never tell the CLI to discard recovery bytes.
        if row.try_get::<_, bool>(2)? {
            return Err(StoreError::CheckpointExpired);
        }
        if row.try_get::<_, &str>(1)? != sha {
            return Err(StoreError::CheckpointExists);
        }
        if let Some(object) = pending {
            object.publish_if_stored(&tx, row.try_get(3)?).await?;
        }
        let id: &str = row.try_get(0)?;
        if state.try_get::<_, &str>(0)? == "running" {
            crate::checkpoints::trim(&tx, &run).await?;
        } else {
            pin_device_checkpoint(&tx, &run).await?;
        }
        tx.commit().await?;
        drop(client);
        // Retention may have expired this step during the commit.
        self.checkpoint(ws, id, None)
            .await
            .map_err(|error| match error {
                StoreError::Conflict => StoreError::CheckpointExpired,
                other => other,
            })
    }

    pub async fn device_checkpoint(
        &self,
        ws: &str,
        owner: &str,
        id: &str,
    ) -> Result<(Value, ModelDownload), StoreError> {
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT a.storage_key, a.sha256, a.size_bytes FROM grad_artifacts a JOIN grad_jobs j ON j.id=a.run_id
           WHERE a.workspace_id=$1 AND a.id=$2 AND a.kind='checkpoint' AND j.workspace_id=$1
           AND j.payload->>'owner'=$3 AND j.payload->>'executor'='device'",
                &[&ws, &id, &owner],
            )
            .await?
            .ok_or(StoreError::NotFound)?;
        let meta = self.checkpoint(ws, id, None).await?;
        let key: String = row.try_get(0)?;
        let source = if key.starts_with('/') {
            crate::workspace_objects::model_filename("recovery", id)?;
            let sha: &str = row.try_get(1)?;
            let size: i64 = row.try_get(2)?;
            if meta["sha256"].as_str() != Some(sha) || meta["size_bytes"].as_i64() != Some(size) {
                return Err(StoreError::Storage);
            }
            self.download_model(ws, ObjectKind::Checkpoint, &key, sha, size)
                .await?
        } else {
            ModelDownload::Legacy(key)
        };
        Ok((meta, source))
    }
}
