use super::{
    worker::{int, leased},
    *,
};
use crate::workspace_objects::{ObjectKind, PendingObject};
use futures_util::TryStreamExt;
use sha2::{Digest, Sha256};

// The Python engine tracks all metrics as floats. The SDK wire contract
// requires integral token counts in both inline results and stored payloads.
fn normalize_loss_counts(metrics: &mut Value) -> Result<()> {
    for name in ["tokens", "trained_tokens", "truncated"] {
        let Some(count) = metrics.get_mut(name) else {
            continue;
        };
        if count.is_u64() {
            continue;
        }
        let value = count
            .as_f64()
            .filter(|n| n.fract() == 0. && (0.0..=9_007_199_254_740_991.0).contains(n))
            .ok_or(StoreError::InvalidFilter)?;
        *count = Value::from(value as u64);
    }
    Ok(())
}

struct Blob {
    key: String,
    pending: Option<PendingObject>,
    sha: String,
    size: i64,
}

impl Store {
    async fn trainer_upload(
        &self,
        workspace: &str,
        id: &str,
        request: &Value,
        kind: ObjectKind,
    ) -> Result<Blob> {
        let sha = text(request, "upload_id")?;
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(StoreError::InvalidFilter);
        }
        let key = crate::queue::job_blob(workspace, id, int(request, "attempt")?, sha);
        if self.model_writer().is_some() {
            if kind == ObjectKind::Checkpoint {
                if let Some(row) = self.db().await?.query_opt(
                    "SELECT storage_key,sha256,size_bytes,coalesce(manifest->>'reason'='close',false)
                     FROM grad_artifacts WHERE workspace_id=$1
                     AND trainer_id=$2 AND kind='checkpoint' AND trainer_seq=$3
                     AND NOT ($4 AND manifest->>'reason' IS DISTINCT FROM 'close'
                       AND (expired_at IS NOT NULL OR coalesce(expires_at<=clock_timestamp(),false)))",
                    &[&workspace,&id,&int(request,"seq")?,&(request["reason"]=="close")],
                ).await? {
                    // Repacking can change the bytes without changing the state.
                    // The first live save owns this sequence and its digest.
                    if row.try_get::<_, bool>(3)? && request["reason"] != "close" {
                        return Err(StoreError::CheckpointExpired);
                    }
                    return Ok(Blob {
                        key: row.try_get(0)?,
                        pending: None,
                        sha: row.try_get(1)?,
                        size: row.try_get(2)?,
                    });
                }
            }
            let object = self
                .stage_model_upload(workspace, kind, &key, sha, None)
                .await?;
            return Ok(Blob {
                key: object.key().to_owned(),
                size: object.bytes,
                pending: Some(object),
                sha: sha.into(),
            });
        }
        let mut chunks = self.objects()?.stream(&key).await?;
        let mut hash = Sha256::new();
        let mut size = 0u64;
        while let Some(chunk) = chunks.try_next().await.map_err(|_| StoreError::Storage)? {
            hash.update(&chunk);
            size += chunk.len() as u64;
        }
        if size == 0 || hex::encode(hash.finalize()) != sha {
            return Err(StoreError::InvalidFilter);
        }
        Ok(Blob {
            key,
            pending: None,
            sha: sha.into(),
            size: i64::try_from(size).map_err(|_| StoreError::InvalidFilter)?,
        })
    }

    pub async fn save_trainer_state(&self, id: &str, body: &Value) -> Result<Value> {
        let workspace = self.trainer_lease(id, body).await?;
        let blob = self
            .trainer_upload(&workspace, id, body, ObjectKind::Checkpoint)
            .await?;
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let ws = leased(&tx, id, body).await?;
        let trainer = lock(&tx, &ws, id).await?;
        let step = int(body, "step")?;
        let seq = int(body, "seq")?;
        if seq > int(&trainer, "next_seq")? {
            return Err(StoreError::InvalidFilter);
        }
        let op=tx.query_opt("SELECT request FROM grad_trainer_ops WHERE trainer_id=$1 AND seq=$2 AND type='save_state'",&[&id,&seq]).await?
            .and_then(|row| row.get::<_,Option<Value>>(0)).unwrap_or_default();
        let ttl = match text(body, "reason")? {
            "save_state" => body.get("ttl_s").unwrap_or(&op["ttl_s"]).as_i64(),
            "close" => None,
            "park" | "autosave" => Some(trainer["checkpoint_ttl_s"].as_i64().unwrap_or(2592000)),
            _ => return Err(StoreError::InvalidFilter),
        };
        if ttl.is_some_and(|s| !(300..=7776000).contains(&s)) {
            return Err(StoreError::InvalidFilter);
        }
        let metadata = body
            .get("metadata")
            .or_else(|| op.get("metadata"))
            .cloned()
            .unwrap_or(json!({}));
        let manifest = json!({"name":body.get("name").unwrap_or(&op["name"]),"reason":body["reason"],"model":trainer["model"],
            "adapter":trainer["adapter"],"seq":seq,"format":"trainer_state","user_metadata":metadata,"from_artifact_id":trainer["from_artifact_id"]});
        let encrypted_close = self.model_writer().is_some() && body["reason"] == "close";
        if encrypted_close
            && (trainer["close_seq"].is_null()
                || seq != int(&trainer, "applied_seq")?
                || worker::pending(&tx, id).await?)
        {
            return Err(StoreError::Conflict);
        }
        if encrypted_close && blob.pending.is_some() {
            // Free the unique sequence for a fresh close. Keep the expired ID,
            // manifest and immutable storage reference for history and cleanup.
            tx.execute(
                "UPDATE grad_artifacts SET trainer_seq=NULL
                WHERE workspace_id=$1 AND trainer_id=$2 AND trainer_seq=$3 AND kind='checkpoint'
                  AND manifest->>'reason' IS DISTINCT FROM 'close'
                  AND (expired_at IS NOT NULL OR expires_at<=clock_timestamp())",
                &[&ws, &id, &seq],
            )
            .await?;
        }
        // Keep the original save reason on reuse. Only a new close checkpoint
        // should reject a late retry of the previous save at this sequence.
        let row=tx.query_opt("INSERT INTO grad_artifacts AS a (id,workspace_id,kind,trainer_id,trainer_seq,base_model,recipe_kind,
            storage_key,sha256,size_bytes,manifest,attempt,step,expires_at,created_at)
            VALUES($1,$2,'checkpoint',$3,$4,$5,'trainer',$6,$7,$8,$9,$10,$11,now()+$12::bigint*interval '1 second',now())
            ON CONFLICT(trainer_id,trainer_seq) WHERE kind='checkpoint' AND trainer_id IS NOT NULL DO UPDATE SET
                expires_at=CASE WHEN $13 THEN NULL ELSE a.expires_at END
            WHERE NOT $13 OR (a.expired_at IS NULL AND (a.expires_at IS NULL OR a.expires_at>clock_timestamp()))
            RETURNING jsonb_build_object('checkpoint_id',id,'step',step,'expires_at',expires_at,'name',manifest->'name','metadata',manifest->'user_metadata'),storage_key,
                expired_at IS NOT NULL OR coalesce(expires_at<=clock_timestamp(),false),
                coalesce(manifest->>'reason'='close',false)",
            &[&new_id("ckpt"),&ws,&id,&seq,&text(&trainer,"model")?,&blob.key,&blob.sha,&blob.size,&manifest,&int(body,"attempt")?,&step,&ttl,&encrypted_close])
            .await?.ok_or(StoreError::CheckpointExpired)?;
        if self.model_writer().is_some()
            && (row.try_get::<_, bool>(2)?
                || (row.try_get::<_, bool>(3)? && body["reason"] != "close"))
        {
            return Err(StoreError::CheckpointExpired);
        }
        // A concurrent save may have won the sequence while this one staged.
        // Leave the losing upload's cleanup intent intact.
        if let Some(object) = blob.pending {
            object.publish_if_stored(&tx, row.try_get(1)?).await?;
        }
        let checkpoint: Value = row.try_get(0)?;
        tx.execute(
            "UPDATE grad_trainers SET state_checkpoint_id=$2 WHERE id=$1 AND applied_seq<=$3",
            &[&id, &text(&checkpoint, "checkpoint_id")?, &seq],
        )
        .await?;
        tx.commit().await?;
        Ok(checkpoint)
    }

    pub async fn trainer_result(
        &self,
        id: &str,
        seq: Option<i32>,
        op_id: Option<&str>,
        body: &Value,
    ) -> Result<Value> {
        let mut status = text(body, "status")?;
        if !matches!(status, "done" | "failed" | "requeue") {
            return Err(StoreError::InvalidFilter);
        }
        let attempt = int(body, "attempt")?;
        let mut upload_error = None;
        let blob = if status == "done" && body["upload_id"].is_string() {
            let workspace = self.trainer_lease(id, body).await?;
            if self.model_writer().is_some()
                && self
                    .db()
                    .await?
                    .query_opt(
                        "SELECT FROM grad_trainer_ops WHERE trainer_id=$1 AND status='running'
                     AND attempt=$2 AND seq=$3 AND type='export'",
                        &[&id, &attempt, &seq],
                    )
                    .await?
                    .is_none()
            {
                return Ok(json!({"accepted":false}));
            }
            match self
                .trainer_upload(&workspace, id, body, ObjectKind::Artifact)
                .await
            {
                Err(err @ StoreError::EncryptedModelTooLarge) => {
                    status = "failed";
                    upload_error =
                        Some(json!({"code":"encrypted_model_too_large","message":err.to_string()}));
                    None
                }
                other => Some(other?),
            }
        } else {
            None
        };
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let ws = leased(&tx, id, body).await?;
        let t = lock(&tx, &ws, id).await?;
        let Some(row)=tx.query_opt("SELECT id,type,seq,max_tokens,request FROM grad_trainer_ops
              WHERE trainer_id=$1 AND status='running' AND attempt=$2 AND (seq=$3 OR (id=$4 AND type='sample')) FOR UPDATE",
              &[&id,&attempt,&seq,&op_id]).await? else{return Ok(json!({"accepted":false}))};
        let op: &str = row.try_get(0)?;
        let kind: &str = row.try_get(1)?;
        let applied: Option<i32> = row.try_get(2)?;
        let max_tokens: i64 = row.try_get(3)?;
        let input: Value = row.try_get::<_, Option<Value>>(4)?.unwrap_or_default();
        if status == "requeue" {
            tx.execute("UPDATE grad_trainer_ops SET status='queued',started_at=NULL,attempt=NULL WHERE id=$1",&[&op]).await?;
            tx.commit().await?;
            return Ok(json!({"accepted":true}));
        }
        let step = if seq.is_some() {
            int(body, "step")?
        } else {
            int(&t, "step")?
        };
        let success = status == "done";
        let mut result = body.get("result").cloned().unwrap_or_else(|| json!({}));
        let (inline, key, error) = if success {
            if !result.is_object() {
                return Err(StoreError::InvalidFilter);
            }
            result["type"] = kind.into();
            match kind {
                "forward_backward" | "forward" => {
                    if let Some(metrics) = result.get_mut("metrics") {
                        normalize_loss_counts(metrics)?;
                    }
                }
                "save_state" => {
                    result["checkpoint"]=tx.query_opt("SELECT jsonb_build_object('id',id,'step',step,'name',manifest->'name',
                       'expires_at',expires_at,'metadata',manifest->'user_metadata') FROM grad_artifacts WHERE workspace_id=$1
                       AND trainer_id=$2 AND id=$3 AND kind='checkpoint' AND trainer_seq=$4",
                        &[&ws,&id,&text(body,"checkpoint_id")?,&seq]).await?.ok_or(StoreError::InvalidFilter)?.try_get(0)?;
                }
                "export" => {
                    let name = input["name"].as_str().unwrap_or(text(&t, "name")?);
                    result["artifact"] = export(
                        &tx,
                        &ws,
                        &t,
                        name,
                        (seq.ok_or(StoreError::InvalidFilter)?, attempt),
                        blob.ok_or(StoreError::InvalidFilter)?,
                        body["manifest"].clone(),
                    )
                    .await?;
                }
                "optim_step" if result.get("lr").is_none() => result["lr"] = input["lr"].clone(),
                _ => {}
            }
            let (inline, key) = ops::payload(self, &ws, id, &result).await?;
            (inline, key, None)
        } else {
            (
                None,
                None,
                Some(
                    upload_error
                        .or_else(|| body.get("error").cloned())
                        .unwrap_or_else(|| json!({"code":"op_failed","message":"The op failed."})),
                ),
            )
        };
        let count = |field: &str| body[field].as_i64().unwrap_or_default().max(0);
        let tokens = count("tokens").min(max_tokens);
        let sampled = if kind == "sample" {
            count("sampled_tokens").min(tokens)
        } else {
            0
        };
        let prompt = if kind == "sample" {
            count("prompt_tokens").min(tokens - sampled)
        } else {
            0
        };
        let cost = (tokens as f64
            * t["price_per_million_tokens"]
                .as_f64()
                .ok_or(StoreError::InvalidRecord)?
            * 100.)
            .round()
            / 1e8;
        let compute = count("compute_ms").min(i32::MAX as i64) as i32;
        tx.execute("UPDATE grad_trainer_ops SET status=$2,result=$3,result_key=$4,error=$5,tokens=$6,prompt_tokens=$7,sampled_tokens=$8,
           cost_usd=$9,compute_ms=$10,finished_at=now(),request=NULL WHERE id=$1",
           &[&op,&status,&inline,&key,&error,&tokens,&prompt,&sampled,&cost,&compute]).await?;
        // Batched samples may finish out of order. Never resume past a gap.
        let applied = if applied.is_some() && t["mode"] == "sample" {
            tx.query_one(
                "SELECT coalesce(min(seq)-1,$2) FROM grad_trainer_ops
               WHERE trainer_id=$1 AND seq IS NOT NULL AND status IN ('queued','running')",
                &[&id, &int(&t, "next_seq")?],
            )
            .await?
            .try_get(0)?
        } else {
            applied
        };
        tx.execute("UPDATE grad_trainers SET applied_seq=greatest(applied_seq,$2),step=$3,last_op_at=now(),tokens=tokens+$4,
           prompt_tokens=prompt_tokens+$5,sampled_tokens=sampled_tokens+$6,cost_usd=cost_usd+$7,
           train_ms=train_ms+$8,sample_ms=sample_ms+$9 WHERE id=$1",
           &[&id,&applied,&step,&tokens,&prompt,&sampled,&cost,&if seq.is_some(){i64::from(compute)}else{0},&if seq.is_none(){i64::from(compute)}else{0}]).await?;
        if kind == "snapshot" {
            tx.execute("UPDATE grad_trainer_snapshots SET status=CASE WHEN $3 THEN 'live' ELSE 'released' END,step=$4,
              released_at=CASE WHEN NOT $3 THEN now() END WHERE trainer_id=$1 AND seq=$2 AND status='pending'",&[&id,&seq,&success,&step]).await?;
            if !success {
                tx.execute("UPDATE grad_trainer_ops SET status='failed',finished_at=now(),
                 error=jsonb_build_object('code','snapshot_released','message','Snapshot creation failed.')
                 WHERE trainer_id=$1 AND snapshot_seq=$2 AND status='queued'",&[&id,&seq]).await?;
            }
        }
        if tokens > 0 {
            tx.execute("INSERT INTO grad_usage(idempotency_key,workspace_id,kind,ref_id,attempt,tokens_from,tokens_through,tokens,
              cost_usd,price_version,created_at,prompt_tokens,sampled_tokens,amount_nano_usd,sku)
              SELECT $1,$2,'trainer',id,$4,tokens-$5,tokens,$5,$6,coalesce(price_version,'catalog'),now(),$7,$8,
                round($5 * round(price_per_million_tokens::numeric * 1000000000) / 1000000)::bigint,'train:'||model
              FROM grad_trainers WHERE id=$3",
              &[&format!("trainer-usage:{id}:{attempt}:{}",t["tokens"].as_i64().unwrap_or_default()+tokens),&ws,&id,&attempt,&tokens,&cost,&prompt,&sampled]).await?;
        }
        tx.commit().await?;
        drop(client);
        self.notify(id).await;
        Ok(json!({"accepted":true}))
    }
}

async fn export(
    tx: &Transaction<'_>,
    ws: &str,
    t: &Value,
    name: &str,
    (seq, attempt): (i32, i32),
    blob: Blob,
    mut manifest: Value,
) -> Result<Value> {
    let id = text(t, "id")?;
    if !manifest.is_object() {
        manifest = json!({})
    }
    manifest["schema"] = "grad.artifact/1".into();
    let format = match TrainerTask::from_trainer(t)? {
        TrainerTask::Embedding => {
            manifest["recipe_kind"] = "embedding".into();
            "encoder_safetensors"
        }
        TrainerTask::Language => "peft_lora",
    };
    manifest["format"] = format.into();
    manifest["trainer_id"] = id.into();
    manifest["trainer_seq"] = seq.into();
    manifest["provenance"] = json!({"source":"trainer","trainer_id":id});
    manifest
        .as_object_mut()
        .unwrap()
        .entry("recipe_kind")
        .or_insert(json!("trainer"));
    // Bind cleanup to the leased operation, never to the supplied manifest.
    let trainer = blob.pending.is_some().then_some((id, attempt));
    if let Some(object) = blob.pending {
        object.publish(tx).await?;
    }
    crate::checkpoints::Release {
        name,
        model: text(t, "model")?,
        recipe: text(&manifest, "recipe_kind")?,
        format,
        key: &blob.key,
        sha: &blob.sha,
        size: blob.size,
        manifest: &manifest,
        source: None,
        trainer,
    }
    .insert(tx, ws)
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loss_counts_are_json_integers_without_rounding() {
        let mut metrics =
            json!({"tokens":151.0,"trained_tokens":12.0,"truncated":2,"token_accuracy":0.33});
        normalize_loss_counts(&mut metrics).unwrap();
        assert_eq!(
            metrics,
            json!({"tokens":151,"trained_tokens":12,"truncated":2,"token_accuracy":0.33})
        );
        for invalid in [json!(-1), json!(2.5), json!("3")] {
            assert!(normalize_loss_counts(&mut json!({"tokens":invalid})).is_err());
        }
    }
}
