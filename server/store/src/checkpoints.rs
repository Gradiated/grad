//! Checkpoints are mutable until expiry. Promotions create independent,
//! immutable releases. Both operations serialize on the checkpoint row.
use crate::db::Transaction;
use crate::workspace_objects::{bounded_model_io, ObjectKind, STAGING_TIMEOUT};
use crate::{artifacts::RELEASE, workspace_key, Store, StoreError};
use serde_json::Value;

/// Keep the latest three plus the best score and any explicitly pinned states.
/// Returns the ids of the checkpoints it expired.
pub(crate) async fn trim(tx: &Transaction<'_>, run_id: &str) -> Result<Vec<String>, StoreError> {
    let rows = tx
        .query(include_str!("retain_checkpoints.sql"), &[&run_id, &false])
        .await?;
    Ok(rows
        .iter()
        .map(|r| r.try_get(0))
        .collect::<Result<_, _>>()?)
}

/// Pin the winners in the transaction that closes the attempt. A resumed
/// run can replace either flag, but never shortens a previous pin's lifetime.
pub(crate) async fn pin(tx: &Transaction<'_>, run_id: &str) -> Result<(), StoreError> {
    tx.execute(include_str!("retain_checkpoints.sql"), &[&run_id, &true])
        .await?;
    Ok(())
}

impl Store {
    /// A conflict indicates the checkpoint expired and cannot be reactivated.
    pub async fn checkpoint(
        &self,
        ws: &str,
        id: &str,
        patch: Option<&Value>,
    ) -> Result<Value, StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if let Some(patch) = patch {
            let ttl = patch["ttl_s"].as_i64();
            tx.execute("UPDATE grad_artifacts SET
                expires_at=CASE WHEN $3 THEN now()+$4::bigint*interval '1 second' ELSE expires_at END,
                device_pin_expires_at=CASE WHEN $3 THEN NULL ELSE device_pin_expires_at END,
                manifest=CASE WHEN $5::jsonb IS NULL THEN manifest
                    WHEN trainer_id IS NOT NULL THEN jsonb_set(manifest,'{user_metadata}',$5)
                    ELSE $5 || jsonb_strip_nulls(jsonb_build_object('metric_name',manifest->'metric_name',
                        'metric_mode',manifest->'metric_mode')) END
                WHERE workspace_id=$1 AND id=$2 AND kind='checkpoint'
                    AND expired_at IS NULL AND (expires_at IS NULL OR expires_at>now())",
                &[&ws,&id,&patch.get("ttl_s").is_some(),&ttl,&patch.get("metadata")]).await?;
        }
        let row=tx.query_opt("SELECT jsonb_build_object(
            'id',id,'workspace_id',workspace_id,'run_id',run_id,'trainer_id',trainer_id,
            'name',NULLIF(manifest->>'name',''),'attempt',attempt,'step',step,'eval_score',eval_score,
            'format',CASE WHEN trainer_id IS NOT NULL THEN 'trainer_state' ELSE format END,
            'base_model',base_model,'sha256',sha256,'size_bytes',size_bytes,'metadata',
            CASE WHEN trainer_id IS NOT NULL THEN coalesce(manifest->'user_metadata','{}') ELSE manifest END,
            'best',best,'final',final,'expires_at',expires_at,'created_at',created_at),
            expired_at IS NOT NULL OR coalesce(expires_at<=now(),false)
            FROM grad_artifacts WHERE workspace_id=$1 AND id=$2 AND kind='checkpoint'",
            &[&ws,&id]).await?.ok_or(StoreError::NotFound)?;
        if row.try_get::<_, bool>(1)? {
            return Err(StoreError::Conflict);
        }
        tx.commit().await?;
        Ok(row.try_get(0)?)
    }
}

impl Store {
    pub async fn promote_checkpoint(
        &self,
        ws: &str,
        id: &str,
        name: Option<&str>,
    ) -> Result<Value, StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let row=tx.query_opt("SELECT a.storage_key, a.sha256, a.size_bytes, a.format, a.run_id,
            r.name, r.resolved_config->>'model', r.recipe_kind, a.manifest || jsonb_build_object(
            'schema','grad.artifact/1','run_id',a.run_id,'provenance',jsonb_build_object('source','run','run_id',a.run_id),
            'promoted_from_checkpoint',a.id,'step',a.step,'attempt',a.attempt,'resolved_config',r.resolved_config), a.attempt
            FROM grad_artifacts a LEFT JOIN grad_runs r ON r.id=a.run_id
            WHERE a.workspace_id=$1 AND a.id=$2 AND a.kind='checkpoint'
            AND a.expired_at IS NULL AND (a.expires_at IS NULL OR a.expires_at>now()) FOR UPDATE OF a",
            &[&ws,&id]).await?.ok_or(StoreError::NotFound)?;
        let run: &str = row
            .try_get::<_, Option<&str>>(4)?
            .ok_or(StoreError::Unsupported)?;
        let format = row
            .try_get::<_, Option<&str>>(3)?
            .filter(|f| *f != "trainer_state")
            .ok_or(StoreError::Unsupported)?;
        let name = name.unwrap_or(row.try_get(5)?);
        if let Some(release) = tx
            .query_opt(
                &format!("{RELEASE} AND workspace_id=$1 AND source_id=$2 AND name=$3"),
                &[&ws, &id, &name],
            )
            .await?
        {
            return Ok(release.try_get(0)?);
        }
        let sha: &str = row.try_get(1)?;
        let source: &str = row.try_get(0)?;
        let size = row.try_get(2)?;
        let key = if source.starts_with('/') {
            self.model_writer().ok_or(StoreError::Unsupported)?;
            bounded_model_io(STAGING_TIMEOUT, async {
                let bytes = self
                    .read_model(ws, ObjectKind::Checkpoint, source, sha, size)
                    .await?;
                self.stage_workspace_object(ws, ObjectKind::Artifact, bytes)
                    .await
            })
            .await?
            .publish(&tx)
            .await?
        } else if self.model_writer().is_some() {
            if source != crate::queue::job_blob(ws, run, row.try_get(9)?, sha) {
                return Err(StoreError::InvalidRecord);
            }
            self.stage_model_upload(ws, ObjectKind::Artifact, source, sha, size)
                .await?
                .publish(&tx)
                .await?
        } else {
            let key = format!("artifacts/{}/{sha}", workspace_key(ws));
            crate::maintenance::protect_blob(&tx, &key).await?;
            self.objects()?.copy(source, &key).await?;
            key
        };
        let release = Release {
            name,
            model: row.try_get(6)?,
            recipe: row.try_get(7)?,
            format,
            key: &key,
            sha,
            size,
            manifest: &row.try_get(8)?,
            source: Some((run, id)),
        }
        .insert(&tx, ws)
        .await?;
        // The row lock excludes edits, but staged I/O can outlive the TTL.
        if self.model_writer().is_some() {
            tx.query_opt(
                "SELECT FROM grad_artifacts WHERE workspace_id=$1 AND id=$2
                 AND (expires_at IS NULL OR expires_at>clock_timestamp())",
                &[&ws, &id],
            )
            .await?
            .ok_or(StoreError::NotFound)?;
        }
        tx.commit().await?;
        Ok(release)
    }
}

/// A promoted checkpoint or an interactive trainer export.
pub(crate) struct Release<'a> {
    pub name: &'a str,
    pub model: &'a str,
    pub recipe: &'a str,
    pub format: &'a str,
    pub key: &'a str,
    pub sha: &'a str,
    pub size: i64,
    pub manifest: &'a Value,
    pub source: Option<(&'a str, &'a str)>,
}

impl Release<'_> {
    pub async fn insert(
        self,
        tx: &crate::db::Transaction<'_>,
        ws: &str,
    ) -> Result<Value, StoreError> {
        let name = self.name;
        tx.query_one(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            &[&format!("artifact:{ws}:{name}")],
        )
        .await?;
        let row=tx.query_one("SELECT to_char(now() AT TIME ZONE 'UTC','YYYY-MM-DD'),coalesce(max(version_seq),0)+1
            FROM grad_artifacts WHERE workspace_id=$1 AND name=$2 AND kind='release' AND version_day=to_char(now() AT TIME ZONE 'UTC','YYYY-MM-DD')",&[&ws,&name]).await?;
        let day: &str = row.try_get(0)?;
        let number: i32 = row.try_get(1)?;
        let version = format!("{day}-{number}");
        let release = format!("{name}@{version}");
        let (run, checkpoint) = self.source.unzip();
        tx.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,name,version,version_day,version_seq,base_model,
            recipe_kind,format,storage_key,sha256,size_bytes,manifest,created_at,run_id,source_id)
            VALUES($1,$2,'release',$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,now(),$14,$15)",
            &[&release,&ws,&name,&version,&day,&number,&self.model,&self.recipe,&self.format,&self.key,&self.sha,
              &self.size,&self.manifest,&run,&checkpoint]).await?;
        Ok(tx
            .query_one(
                &format!("{RELEASE} AND workspace_id=$1 AND id=$2"),
                &[&ws, &release],
            )
            .await?
            .try_get(0)?)
    }
}

/// Must run in the same transaction that marks the evaluation terminal.
/// Unlinked evaluations (the usual case) leave training jobs untouched.
pub(crate) async fn record_eval(
    tx: &crate::db::Transaction<'_>,
    id: &str,
) -> Result<(), StoreError> {
    let Some(row) = tx
        .query_opt(
            "SELECT e.run_id, jsonb_build_object(
        'name',e.name,'step',e.run_step,'checkpoint_id',e.models->>0,'eval_id',e.id,
        'dataset',e.dataset_name,'dataset_version',e.dataset_version,'status',j.status,
        'score',CASE WHEN j.status='completed' THEN e.summary->0->'overall' END,
        'cost_usd',e.total_cost_usd,'error',j.last_error)
        FROM grad_evals e JOIN grad_jobs j USING (id)
        WHERE e.id=$1 AND e.run_id IS NOT NULL AND e.run_step IS NOT NULL
            AND j.status IN ('completed','failed','cancelled')",
            &[&id],
        )
        .await?
    else {
        return Ok(());
    };
    append_eval(tx, row.try_get(0)?, &row.try_get(1)?).await
}

async fn append_eval(
    tx: &crate::db::Transaction<'_>,
    run: &str,
    result: &Value,
) -> Result<(), StoreError> {
    let name = crate::text(result, "name")?;
    let step = result["step"]
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .ok_or(StoreError::InvalidRecord)?;
    let identity = serde_json::json!([{"name":name,"step":step,"eval_id":result["eval_id"]}]);
    // Follow the same job -> run lock order as training progress writes.
    let updated=tx.execute("UPDATE grad_runs r SET checkpoint_evals=r.checkpoint_evals || jsonb_build_array($2::jsonb)
        FROM (SELECT id FROM grad_jobs WHERE id=$1 FOR NO KEY UPDATE) j
        WHERE r.id=j.id AND NOT r.checkpoint_evals @> $3",&[&run,result,&identity]).await?;
    if updated > 0 {
        crate::events::event(
            tx,
            run,
            0,
            &format!("checkpoint_eval:{name}"),
            &step.to_string(),
            step,
            result,
        )
        .await?;
    }
    Ok(())
}

impl Store {
    pub async fn checkpoint_eval_failed(
        &self,
        run: &str,
        result: &Value,
    ) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        append_eval(&tx, run, result).await?;
        tx.commit().await?;
        Ok(())
    }
}
