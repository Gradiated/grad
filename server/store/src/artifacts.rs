use crate::db::Transaction;
use crate::workspace_objects::{ModelDownload, ObjectKind};
use serde_json::Value;
use std::path::PathBuf;

use crate::{blobs::Blob, text, Claim, RunQuery, Store, StoreError};

pub(crate) const RELEASE: &str = "SELECT jsonb_build_object(
    'id', id, 'name', name, 'workspace_id', workspace_id, 'version', version, 'run_id',run_id,
    'checkpoint_id',source_id, 'base_model',base_model, 'recipe_kind',recipe_kind, 'format',format,
    'sha256',sha256,'size_bytes',size_bytes,'manifest',manifest,'eval_report',eval_report,
    'provenance', jsonb_build_object('project_id',project_id, 'source',coalesce(manifest->'provenance'->>'source','run'),
        'run_id',run_id, 'trainer_id',manifest->'provenance'->>'trainer_id',
        'uploader',manifest->'provenance'->>'uploader', 'uri',manifest->'provenance'->>'uri'),
    'created_at',created_at
),storage_key FROM grad_artifacts j WHERE kind='release'";

pub(crate) fn serving_copy_key(
    workspace: &str,
    source: &str,
    sha: &str,
    bytes: u64,
) -> Option<String> {
    // Cloud rejects larger bundles before accessing storage.
    const MAX_SERVING_BYTES: u64 = 4 * 1024 * 1024 * 1024;
    let ws = crate::workspace_key(workspace);
    (bytes <= MAX_SERVING_BYTES && source.starts_with(&format!("ws/{ws}/jobs/")))
        .then(|| format!("artifacts/{ws}/{sha}"))
}

impl crate::Objects {
    pub(crate) async fn verify_release(
        &self,
        key: &str,
        sha: &[u8; 32],
        bytes: u64,
    ) -> Result<String, StoreError> {
        use futures_util::StreamExt;
        use sha2::{Digest, Sha256};

        let mut stream = self.stream(key).await?;
        let mut digest = Sha256::new();
        let mut size = 0u64;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| StoreError::Storage)?;
            size += chunk.len() as u64;
            digest.update(chunk);
        }
        let actual: [u8; 32] = digest.finalize().into();
        if size != bytes || actual != *sha {
            return Err(StoreError::Conflict);
        }
        Ok(key.to_owned())
    }
}

impl Store {
    pub async fn artifacts(&self, workspace: &str, query: &RunQuery) -> Result<Value, StoreError> {
        self.artifacts_named(workspace, query, None).await
    }

    pub async fn artifacts_named(
        &self,
        workspace: &str,
        query: &RunQuery,
        name: Option<&str>,
    ) -> Result<Value, StoreError> {
        self.page(workspace, query, RELEASE, crate::page::Filter::Name(name))
            .await
    }

    async fn release(
        &self,
        workspace: &str,
        reference: &str,
    ) -> Result<Option<(Value, String)>, StoreError> {
        let sql = format!("{RELEASE} AND workspace_id=$1 AND (id=$2 OR name=$3) ORDER BY version_day DESC, version_seq DESC LIMIT 1");
        let latest = reference
            .strip_suffix("@latest")
            .or_else(|| (!reference.contains('@')).then_some(reference));
        self.db()
            .await?
            .query_opt(&sql, &[&workspace, &reference, &latest])
            .await?
            .map(|r| Ok((r.try_get(0)?, r.try_get(1)?)))
            .transpose()
    }

    pub async fn artifact(
        &self,
        workspace: &str,
        reference: &str,
    ) -> Result<Option<Value>, StoreError> {
        Ok(self
            .release(workspace, reference)
            .await?
            .map(|(value, _)| value))
    }

    pub async fn training_artifact(
        &self,
        workspace: &str,
        reference: &str,
    ) -> Result<Option<Value>, StoreError> {
        let Some((meta, key)) = self.release(workspace, reference).await? else {
            return Ok(None);
        };
        self.resolve_artifact_key(workspace, text(&meta, "sha256")?, key)?;
        Ok(Some(meta))
    }

    /// Resolve metadata and contents from the same immutable release, even for @latest.
    pub async fn artifact_download(
        &self,
        workspace: &str,
        reference: &str,
    ) -> Result<Option<(Value, ModelDownload)>, StoreError> {
        let Some((meta, key)) = self.release(workspace, reference).await? else {
            return Ok(None);
        };
        let sha = text(&meta, "sha256")?;
        let source = if key.starts_with('/') {
            crate::workspace_objects::model_filename(
                text(&meta, "name")?,
                text(&meta, "version")?,
            )?;
            let size = meta["size_bytes"]
                .as_i64()
                .ok_or(StoreError::InvalidRecord)?;
            self.download_model(workspace, ObjectKind::Artifact, &key, sha, size)
                .await?
        } else {
            ModelDownload::Legacy(self.resolve_artifact_key(workspace, sha, key)?)
        };
        Ok(Some((meta, source)))
    }

    pub async fn artifact_key(
        &self,
        workspace: &str,
        reference: &str,
    ) -> Result<Option<String>, StoreError> {
        self.release(workspace, reference)
            .await?
            .map(|(value, key)| self.resolve_artifact_key(workspace, text(&value, "sha256")?, key))
            .transpose()
    }

    /// Verify the actual download object. A pin keeps the job key live for
    /// existing downloads and worker leases, and adds a serving copy.
    pub async fn verified_release_key(
        &self,
        workspace: &str,
        id: &str,
        digest: &[u8; 32],
        bytes: u64,
        pin: bool,
    ) -> Result<String, StoreError> {
        let sha = hex::encode(digest);
        let size = i64::try_from(bytes).map_err(|_| StoreError::InvalidRecord)?;
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT storage_key FROM grad_artifacts WHERE workspace_id=$1 AND id=$2
             AND kind='release' AND expired_at IS NULL AND sha256=$3 AND size_bytes=$4",
                &[&workspace, &id, &sha, &size],
            )
            .await?
            .ok_or(StoreError::NotFound)?;
        let source = self.resolve_artifact_key(workspace, &sha, row.try_get(0)?)?;
        let objects = self.objects()?;
        let dest = serving_copy_key(workspace, &source, &sha, bytes).filter(|_| pin);
        let Some(dest) = dest else {
            return objects.verify_release(&source, digest, bytes).await;
        };
        // Wait out any sweep that started before the release committed.
        // Later sweeps see the live release in referenced.sql. Release
        // the checkout before touching object storage.
        {
            let mut client = self.db().await?;
            let tx = client.transaction().await?;
            crate::maintenance::protect_blob(&tx, &dest).await?;
            tx.commit().await?;
        }
        match objects.verify_release(&dest, digest, bytes).await {
            Err(StoreError::NotFound | StoreError::Conflict) => {
                objects.verify_release(&source, digest, bytes).await?;
                objects.copy(&source, &dest).await?;
                objects.verify_release(&dest, digest, bytes).await
            }
            result => result,
        }
    }

    pub(crate) fn resolve_artifact_key(
        &self,
        workspace: &str,
        sha: &str,
        key: String,
    ) -> Result<String, StoreError> {
        if key == format!("artifacts/{}/{sha}", crate::workspace_key(workspace))
            || key.starts_with(&format!("ws/{}/", crate::workspace_key(workspace)))
        {
            return Ok(key);
        }
        // A bare legacy filename needs a local blob directory. Retrying
        // a claim on an object-only store cannot make that format usable.
        if self.blob_dir.is_none() {
            return Err(StoreError::Unsupported);
        }
        self.object_path(workspace, sha, &key, "grad.tar.gz")?;
        Ok(format!("{}/{key}", crate::blobs::hash(workspace)))
    }

    pub async fn artifact_path(
        &self,
        workspace: &str,
        reference: &str,
    ) -> Result<Option<PathBuf>, StoreError> {
        self.release(workspace, reference)
            .await?
            .map(|(value, key)| {
                self.object_path(workspace, text(&value, "sha256")?, &key, "grad.tar.gz")
            })
            .transpose()
    }
}

pub(crate) async fn register(
    tx: &Transaction<'_>,
    claim: &Claim,
    blob: &Blob,
    manifest: &Value,
    report: &Option<Value>,
) -> Result<String, StoreError> {
    let name = text(&claim.config, "name")?;
    let model = text(&claim.config, "model")?;
    let recipe = text(&claim.config, "recipe_kind")?;
    let format = text(manifest, "format")?;
    let workspace = &claim.workspace_id;
    if manifest["provenance"]["run_id"] != claim.id || manifest["provenance"]["source"] != "run" {
        return Err(StoreError::InvalidRecord);
    }
    tx.query_one(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        &[&format!("artifact:{workspace}:{name}")],
    )
    .await?;
    let row = tx.query_one("SELECT to_char(now() AT TIME ZONE 'UTC','YYYY-MM-DD'), coalesce(max(version_seq),0)+1
        FROM grad_artifacts WHERE workspace_id=$1 AND name=$2 AND kind='release' AND version_day=to_char(now() AT TIME ZONE 'UTC','YYYY-MM-DD')",
        &[workspace,&name]).await?;
    let day: &str = row.try_get(0)?;
    let seq: i32 = row.try_get(1)?;
    let version = format!("{day}-{seq}");
    let id = format!("{name}@{version}");
    tx.execute("INSERT INTO grad_artifacts
        (id,workspace_id,kind,name,version,version_day,version_seq,run_id,base_model,recipe_kind,format,
            storage_key,sha256,size_bytes,manifest,eval_report,created_at)
        VALUES ($1,$2,'release',$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,now())",
        &[&id,workspace,&name,&version,&day,&seq,&claim.id,&model,&recipe,&format,
            &blob.key,&blob.sha256,&blob.bytes,manifest,report]).await?;
    Ok(id)
}

pub(crate) async fn register_import(
    tx: &Transaction<'_>,
    ws: &str,
    artifact: &Value,
    manifest: &Value,
    key: &str,
    sha: &str,
    size: i64,
) -> Result<String, StoreError> {
    let name = text(artifact, "name")?;
    let model = text(artifact, "base_model")?;
    let format = text(artifact, "format")?;
    if manifest["format"] != format || manifest["base_model"] != model {
        return Err(StoreError::InvalidRecord);
    }
    let recipe = match format {
        "peft_lora" | "merged_safetensors" => "sft",
        "encoder_safetensors" => "embedding",
        "cartridge" => "cartridge",
        "router_bundle" => "router",
        "decision_bundle" => "decision",
        "reward_bundle" => "reward",
        _ => return Err(StoreError::InvalidRecord),
    };
    tx.query_one(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        &[&format!("artifact:{ws}:{name}")],
    )
    .await?;
    let row=tx.query_one("SELECT to_char(now() AT TIME ZONE 'UTC','YYYY-MM-DD'),coalesce(max(version_seq),0)+1 FROM grad_artifacts
        WHERE workspace_id=$1 AND name=$2 AND kind='release' AND version_day=to_char(now() AT TIME ZONE 'UTC','YYYY-MM-DD')",&[&ws,&name]).await?;
    let day: &str = row.try_get(0)?;
    let seq: i32 = row.try_get(1)?;
    let version = format!("{day}-{seq}");
    let id = format!("{name}@{version}");
    tx.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,name,version,version_day,version_seq,base_model,recipe_kind,format,
        storage_key,sha256,size_bytes,manifest,run_id,created_at) VALUES($1,$2,'release',$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,now())",
        &[&id,&ws,&name,&version,&day,&seq,&model,&recipe,&format,&key,&sha,&size,&manifest,&artifact["provenance"]["run_id"].as_str()]).await?;
    Ok(id)
}
