//! The shared job queue is also used for remote dataset and artifact imports.
//! Parts stay invisible until the owning attempt finalizes the new version.
use crate::{
    blobs::hash,
    datasets::WriteOutcome,
    new_id,
    outcomes::{self, Failure, Finished},
    page::Filter,
    queue::job_blob,
    text,
    timing::{self, Timed},
    workspace_key, RunQuery, Store, StoreError,
};
use serde_json::{json, Value};

const LEGACY_ERROR: &str = "Cannot append to legacy JSONL data. Reimport into a new dataset or replace the dataset with a full import.";
const IMPORT: &str = include_str!("import.sql");
const ARTIFACT_IMPORT: &str = include_str!("artifact_import.sql");
type Result<T> = std::result::Result<T, StoreError>;

static BENCHMARKS: std::sync::LazyLock<Value> = std::sync::LazyLock::new(|| {
    serde_json::from_str(include_str!("benchmarks.json")).expect("benchmark catalog")
});

pub fn benchmark(name: &str) -> Option<Value> {
    let b = BENCHMARKS.get(name)?;
    Some(
        json!({"kind":"hf","benchmark":name,"repo":b["repo"],"config":b["config"],"split":b["split"],"revision":b["revision"],"columns":{}}),
    )
}
fn benchmark_metadata(name: &str) -> Option<Value> {
    let b = BENCHMARKS.get(name)?;
    Some(
        json!({"benchmark":{"name":name,"repo":b["repo"],"config":b["config"],"split":b["split"],"revision":b["revision"]},
        "rubric":[{"name":b["score"],"kind":"validator","weight":1,"validator":b["validator"]}]}),
    )
}

/// Activate the last benchmark covered by this publication.
pub(crate) async fn publish_benchmark(
    tx: &crate::db::Transaction<'_>,
    ds: &str,
    previous: i32,
    version: i32,
) -> Result<()> {
    let row = tx
        .query_opt(
            "SELECT j.payload->'source'->>'benchmark' FROM grad_dataset_parts p
        JOIN grad_jobs j ON j.id=p.job_id WHERE p.dataset_id=$1 AND p.version>$2 AND p.version<=$3
        AND j.kind='import' AND j.payload->'source'->>'benchmark' IS NOT NULL
        AND NOT EXISTS (SELECT FROM grad_dataset_parts r WHERE r.dataset_id=p.dataset_id AND r.resets
            AND r.version<= $3 AND (r.version,coalesce(r.batch,2147483647),r.id)>
                (p.version,coalesce(p.batch,2147483647),p.id))
        AND NOT EXISTS (SELECT FROM grad_jobs newer WHERE newer.kind='import'
            AND newer.payload->>'dataset_id'=$1 AND newer.status='completed'
            AND (newer.payload->>'benchmark_override_version')::int >= p.version)
        ORDER BY p.version DESC LIMIT 1",
            &[&ds, &previous, &version],
        )
        .await?;
    if let Some(row) = row {
        if let Some(metadata) = benchmark_metadata(row.try_get(0)?) {
            tx.execute(
                "UPDATE grad_datasets SET metadata=metadata||$2::jsonb,updated_at=now() WHERE id=$1",
                &[&ds, &metadata],
            )
            .await?;
        }
    }
    Ok(())
}

fn integer(v: &Value, key: &str) -> Result<i32> {
    v[key]
        .as_u64()
        .and_then(|n| i32::try_from(n).ok())
        .ok_or(StoreError::InvalidRecord)
}
fn digest(v: &Value, key: &str) -> Result<String> {
    let s = text(v, key)?;
    if s.len() != 64
        || !s
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Err(StoreError::InvalidRecord);
    }
    Ok(s.into())
}

// Use only caller inputs. The upload size comes from temporary storage and
// the job's counts and version change when the worker finishes.
fn upload_fingerprint(payload: &Value) -> String {
    let source = &payload["source"];
    let mut request = json!([
        payload["dataset"],
        payload["connector"],
        source["sha256"],
        source["format"],
        payload["dataset_metadata"]
    ]);
    request.sort_all_objects();
    hash(request.to_string())
}

async fn save_import_metadata(
    tx: &crate::db::Transaction<'_>,
    ds: &str,
    payload: &Value,
    pending: Option<i32>,
) -> Result<()> {
    let Some(metadata) = payload.get("dataset_metadata") else {
        return Ok(());
    };
    if let Some(version) = pending {
        tx.execute(
            "UPDATE grad_dataset_versions SET import_metadata=coalesce(import_metadata,'{}') || $3::jsonb
             WHERE dataset_id=$1 AND version=$2",
            &[&ds, &version, metadata],
        ).await?;
    } else {
        crate::datasets::merge_metadata(tx, ds, metadata).await?;
    }
    Ok(())
}

impl Store {
    pub async fn queue_import(
        &self,
        ws: &str,
        payload: &Value,
        key: Option<&str>,
    ) -> Result<Value> {
        let artifact = payload.get("artifact").is_some();
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if let Some(dataset) = payload["dataset_id"].as_str() {
            crate::datasets::lock_input(&tx, ws, dataset).await?;
        }
        let (id, outcome) = self.insert_import(&tx, ws, payload, key).await?;
        if outcome == WriteOutcome::Created {
            if let Some(ds) = payload["dataset_id"].as_str() {
                if Self::inline_only(&tx, ds).await? {
                    return Err(StoreError::EncryptedDataset);
                }
            }
            self.check_admission(&tx, ws, "import").await?;
        }
        tx.commit().await?;
        drop(client);
        self.import_record(ws, &id, artifact)
            .await?
            .ok_or(StoreError::NotFound)
    }

    /// Look up the retry before touching staging. Older servers stored only
    /// the first key on the job, so also check that key for in-flight upgrades.
    pub async fn replay_dataset_import(
        &self,
        ws: &str,
        key: &str,
        payload: &Value,
    ) -> Result<Option<Value>> {
        let row = self.db().await?.query_opt(
            "SELECT j.id, coalesce(k.request_hash,j.request_hash), d.id IS NOT NULL,
                    CASE WHEN k.request_hash IS NULL AND j.payload->'source'->>'kind'='upload' THEN j.payload END,
                    j.payload->>'dataset_id'
             FROM (
                SELECT job_id, request_hash FROM grad_import_keys
                 WHERE workspace_id=$1 AND idempotency_key=$2
                UNION ALL
                SELECT id, NULL FROM grad_jobs WHERE workspace_id=$1 AND idempotency_key=$2 AND kind='import'
             ) k JOIN grad_jobs j ON j.id=k.job_id AND j.workspace_id=$1
             LEFT JOIN grad_datasets d ON d.id=j.payload->>'dataset_id' AND d.workspace_id=$1
             ORDER BY k.request_hash IS NULL LIMIT 1", &[&ws,&key]).await?;
        let Some(row) = row else { return Ok(None) };
        let saved = match row.try_get::<_, Option<Value>>(3)? {
            Some(original) => upload_fingerprint(&original),
            None => row
                .try_get::<_, Option<String>>(1)?
                .ok_or(StoreError::IdempotencyReused)?,
        };
        let requested = if payload["source"]["kind"] == "upload" {
            upload_fingerprint(payload)
        } else {
            // Remote job hashes include the original dataset ID, even after deletion.
            let mut request = payload.clone();
            request["dataset_id"] = json!(row.try_get::<_, Option<&str>>(4)?);
            hash(request.to_string())
        };
        if saved != requested {
            return Err(StoreError::IdempotencyReused);
        }
        if !row.try_get::<_, bool>(2)? {
            return Err(StoreError::DatasetDeleted);
        }
        self.import_record(ws, row.try_get(0)?, false).await
    }

    /// The implicit dataset, retry key, and job must commit together.
    pub async fn import_dataset(
        &self,
        ws: &str,
        mut payload: Value,
        key: Option<&str>,
        rows: Option<&[Value]>,
    ) -> Result<(Value, bool)> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let name = text(&payload, "dataset")?;
        let ds: String = match tx
            .query_opt(
                "SELECT id FROM grad_datasets WHERE workspace_id=$1 AND (id=$2 OR name=$2)
             ORDER BY (id=$2) DESC LIMIT 1 FOR UPDATE",
                &[&ws, &name],
            )
            .await?
        {
            Some(row) => row.try_get(0)?,
            None => tx
                .query_one(
                    "INSERT INTO grad_datasets(id,workspace_id,name,created_at,updated_at)
                 VALUES($1,$2,$3,now(),now()) ON CONFLICT(workspace_id,name)
                 DO UPDATE SET name=EXCLUDED.name RETURNING id",
                    &[&new_id("ds"), &ws, &name],
                )
                .await?
                .try_get(0)?,
        };
        payload["dataset_id"] = json!(ds);
        let (id, outcome) = self.insert_import(&tx, ws, &payload, key).await?;
        let finished = if let (WriteOutcome::Created, Some(rows)) = (outcome, rows) {
            // The import job already owns the retry key.
            let (dataset, append) = self.append_in(&tx, ws, &ds, rows, None).await?;
            // Wait for the matching rows, even if a newer push owns the head.
            let version = match append {
                WriteOutcome::Created => Some(integer(&dataset, "version")?),
                WriteOutcome::PendingDuplicate(version) => Some(version),
                WriteOutcome::Duplicate | WriteOutcome::Replay => None,
            };
            let pending = version.filter(|_| dataset["version"] != dataset["ready_version"]);
            if let (WriteOutcome::PendingDuplicate(v), Some(fields)) =
                (append, payload.get("dataset_metadata"))
            {
                if v < integer(&dataset, "version")? {
                    // A queued reset would discard this edit. Leave its replacement intact.
                    if tx
                        .query_opt(
                            "SELECT 1 FROM grad_dataset_parts
                             WHERE dataset_id=$1 AND version>$2 AND resets LIMIT 1",
                            &[&ds, &v],
                        )
                        .await?
                        .is_some()
                    {
                        return Err(StoreError::DatasetBusy);
                    }
                    crate::datasets::supersede_pending_fields(&tx, &ds, v, fields).await?;
                }
            }
            save_import_metadata(&tx, &ds, &payload, pending).await?;
            let scores: std::collections::BTreeSet<_> = rows
                .iter()
                .filter_map(|row| row["scores"].as_object())
                .flat_map(|s| s.keys())
                .collect();
            payload["detected_scores"] = json!(scores);
            payload["imported_count"] = json!(rows.len());
            payload["dataset_version"] = json!(version);
            let saved = tx.query(&format!("UPDATE grad_jobs SET status='completed',attempt=1,payload=$2,finished_at=now() WHERE id=$1{}", outcomes::returning()), &[&id,&payload]).await?;
            Some(Finished::read(&saved, Failure::JobError)?)
        } else {
            if outcome == WriteOutcome::Created {
                if Self::inline_only(&tx, &ds).await? {
                    return Err(StoreError::EncryptedDataset);
                }
                self.check_admission(&tx, ws, "import").await?;
            } else if outcome == WriteOutcome::Duplicate
                && payload.get("dataset_metadata").is_some()
            {
                // A fresh key can update metadata on an already published upload.
                // While it is still running, only accept the original metadata.
                let prior = tx.query_one(
                    "SELECT j.status='completed' AND v.state IS DISTINCT FROM 'pending',
                            j.payload->'dataset_metadata' IS NOT DISTINCT FROM $2::jsonb
                     FROM grad_jobs j LEFT JOIN grad_dataset_versions v
                       ON v.dataset_id=j.payload->>'dataset_id' AND v.version=(j.payload->>'dataset_version')::int
                     WHERE j.id=$1", &[&id,&payload["dataset_metadata"]]).await?;
                if prior.try_get::<_, bool>(0)? {
                    save_import_metadata(&tx, &ds, &payload, None).await?;
                } else if !prior.try_get::<_, bool>(1)? {
                    return Err(StoreError::DatasetBusy);
                }
            }
            None
        };
        tx.commit().await?;
        if let Some(done) = finished {
            done.record();
        }
        drop(client);
        self.import_record(ws, &id, false)
            .await?
            .map(|job| (job, outcome == WriteOutcome::Replay))
            .ok_or(StoreError::NotFound)
    }

    pub(crate) async fn insert_import(
        &self,
        tx: &crate::db::Transaction<'_>,
        ws: &str,
        payload: &Value,
        key: Option<&str>,
    ) -> Result<(String, WriteOutcome)> {
        let fingerprint = hash(payload.to_string());
        // A second key may resolve to an existing upload. Reserve it before
        // deduplication so concurrent requests cannot bind it to another job.
        if let Some(key) = key {
            let fingerprint = if payload["source"]["kind"] == "upload" {
                upload_fingerprint(payload)
            } else {
                fingerprint.clone()
            };
            let reserved = tx
                .execute(
                    "INSERT INTO grad_import_keys(workspace_id,idempotency_key,request_hash)
                 VALUES($1,$2,$3) ON CONFLICT DO NOTHING",
                    &[&ws, &key, &fingerprint],
                )
                .await?;
            if reserved == 0 {
                let prior = tx.query_one(
                    "SELECT job_id,request_hash FROM grad_import_keys WHERE workspace_id=$1 AND idempotency_key=$2",
                    &[&ws,&key]).await?;
                if prior.try_get::<_, &str>(1)? != fingerprint {
                    return Err(StoreError::IdempotencyReused);
                }
                return Ok((prior.try_get(0)?, WriteOutcome::Replay));
            }
        }
        let row=tx.query_opt(
            "INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,idempotency_key,request_hash,created_at,updated_at)
             VALUES($1,$2,'import','queued',$6,$3,$4,$5,now(),now()) ON CONFLICT DO NOTHING RETURNING id",
            &[&new_id("imp"),&ws,&payload,&key,&fingerprint,&self.policy.max_attempts]).await?;
        let mut outcome = WriteOutcome::Created;
        let id = if let Some(row) = row {
            row.try_get(0)?
        } else {
            // A reused key takes precedence over a matching upload, including when
            // the new content already belongs to a different import.
            let previous = tx.query_opt("SELECT id, idempotency_key=$2, request_hash FROM grad_jobs
                WHERE workspace_id=$1 AND kind='import' AND (idempotency_key=$2 OR (payload->>'dataset_id'=$3
                AND payload->'source'->>'sha256'=$4 AND status<>'failed'))
                ORDER BY (idempotency_key=$2) DESC NULLS LAST LIMIT 1",
                &[&ws,&key,&payload["dataset_id"].as_str(),&payload["source"]["sha256"].as_str()]).await?.ok_or(StoreError::Conflict)?;
            outcome = if previous.try_get::<_, Option<bool>>(1)? == Some(true) {
                if previous.try_get::<_, Option<&str>>(2)? != Some(&fingerprint) {
                    return Err(StoreError::IdempotencyReused);
                }
                WriteOutcome::Replay
            } else {
                WriteOutcome::Duplicate
            };
            previous.try_get(0)?
        };
        if let Some(key) = key {
            tx.execute("UPDATE grad_import_keys SET job_id=$3 WHERE workspace_id=$1 AND idempotency_key=$2",
                &[&ws,&key,&id]).await?;
        }
        Ok((id, outcome))
    }
    pub async fn import_record(&self, ws: &str, id: &str, artifact: bool) -> Result<Option<Value>> {
        let public = if artifact { ARTIFACT_IMPORT } else { IMPORT };
        let row = self
            .db()
            .await?
            .query_opt(
                &format!("{public} AND j.workspace_id=$1 AND j.id=$2"),
                &[&ws, &id],
            )
            .await?;
        Ok(row.map(|r| r.try_get(0)).transpose()?)
    }
    pub async fn artifact_imports(&self, ws: &str, q: &RunQuery) -> Result<Value> {
        self.page(ws, q, ARTIFACT_IMPORT, Filter::Status).await
    }
    async fn convert_legacy_part(
        &self,
        ws: &str,
        dataset: &str,
        key: &str,
        sha: Option<&str>,
    ) -> Result<(String, Vec<u8>, i64)> {
        use std::io::Read;
        const MAX: u64 = 32 * 1024 * 1024;
        static CONVERSIONS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
        let permit = CONVERSIONS
            .try_acquire()
            .map_err(|_| StoreError::Unavailable)?;
        let local = key.ends_with(".jsonl.gz") && !key.contains('/');
        let bytes = if local {
            let path =
                self.object_path(ws, sha.ok_or(StoreError::InvalidRecord)?, key, "jsonl.gz")?;
            if tokio::fs::metadata(&path).await?.len() > MAX {
                return Err(StoreError::InvalidRecord);
            }
            tokio::fs::read(path).await?
        } else {
            crate::datasets::check_dataset_key(self.objects.as_ref(), ws, key)?;
            if self.objects()?.head(key).await? > MAX {
                return Err(StoreError::InvalidRecord);
            }
            self.objects()?.get(key).await?
        };
        let expected = sha.map(str::to_owned);
        let (encoded, rows) = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let mut raw = Vec::new();
            flate2::read::MultiGzDecoder::new(bytes.as_slice())
                .take(MAX + 1)
                .read_to_end(&mut raw)?;
            if raw.len() as u64 > MAX || (local && Some(hash(&raw)) != expected) {
                return Err(StoreError::InvalidRecord);
            }
            let rows = serde_json::Deserializer::from_slice(&raw)
                .into_iter::<Value>()
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| StoreError::InvalidRecord)?;
            Ok((crate::segments::encode(&rows, false)?, rows.len() as i64))
        })
        .await
        .map_err(|_| StoreError::Storage)??;
        let dest = match self.objects()? {
            crate::Objects::Local(_) => format!("{}/{}.parquet", hash(ws), hash(&encoded)),
            crate::Objects::S3(_) => format!(
                "ws/{}/datasets/{dataset}/{}.parquet",
                workspace_key(ws),
                hash(&encoded)
            ),
        };
        Ok((dest, encoded, rows))
    }
    pub async fn claim_import(&self, req: &Value) -> Result<Option<Value>> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let lease = req["lease_seconds"].as_i64().unwrap_or(120).clamp(10, 3600) as i32;
        let expired = tx.query(&format!("UPDATE grad_jobs SET status='failed',finished_at=now(),updated_at=now(),lease_expires_at=NULL,
              worker_key=NULL,worker_id=NULL,last_error='Import worker lease expired'
            WHERE kind='import' AND status='running' AND attempt>=max_attempts AND lease_expires_at<=now(){},id",
            outcomes::returning()),&[]).await?;
        let mut done = Finished::read(&expired, Failure::AttemptsExhausted)?;
        if !expired.is_empty() {
            let ids: Vec<&str> = expired.iter().map(|row| row.get("id")).collect();
            report_publication_failures(&tx, &ids, "Import worker lease expired.").await?;
        }
        let worker = text(req, "worker_id")?;
        let key = text(req, "worker_key")?;
        let held = crate::queue::held_job(&tx, "import", worker, key).await?;
        let replay = held.is_some();
        let id = match held {
            Some(id) => id,
            None => {
                let Some(id) = self.candidate(&tx, crate::limits::Pool::Import).await? else {
                    outcomes::commit(tx, done).await?;
                    return Ok(None);
                };
                id
            }
        };
        // Avoid downloading a whole source just to reject a legacy append.
        if !replay {
            if let Some(row) = tx.query_opt(
                "SELECT j.workspace_id,j.payload,p.id,p.key,p.sha256,j.attempt FROM grad_jobs j JOIN grad_datasets d
                   ON d.id=j.payload->>'dataset_id' AND d.workspace_id=j.workspace_id
                 JOIN grad_dataset_parts p ON p.dataset_id=d.id AND p.format='jsonl'
                 WHERE j.id=$1 AND NOT (j.payload ? 'artifact')
                     AND p.key IS NOT NULL AND p.version<=d.version
                     AND NOT EXISTS (SELECT FROM grad_dataset_parts r WHERE r.dataset_id=d.id AND r.resets
                       AND r.version<=d.version AND (r.version,coalesce(r.batch,2147483647),r.id)>
                          (p.version,coalesce(p.batch,2147483647),p.id))
                     AND NOT EXISTS (SELECT FROM grad_dataset_versions v WHERE v.dataset_id=d.id AND v.version>=p.version
                       AND v.state IN ('ready','superseded') AND (v.base_fold IS NOT NULL OR v.delta_fold IS NOT NULL))
                     AND NOT EXISTS (SELECT FROM grad_jobs f WHERE f.kind='dataset' AND f.payload->>'op'='fold'
                       AND f.status='completed' AND f.payload->>'dataset_id'=d.id AND (f.payload#>>'{result,version}')::int>=p.version) ORDER BY p.id LIMIT 1",
                &[&id]).await? {
                // Give other workers a turn even during slow storage I/O.
                tx.execute("UPDATE grad_jobs SET payload=payload||jsonb_build_object('retry_at',now()+interval '30 seconds') WHERE id=$1",&[&id]).await?;
                // Convert one historical part per poll. Release the queue lock
                // and connection before downloading and encoding the old part.
                outcomes::commit(tx, done).await?;
                drop(client);
                let ws:&str=row.try_get(0)?;
                let payload:Value=row.try_get(1)?;
                let part:i64=row.try_get(2)?;
                let old:&str=row.try_get(3)?;
                let converted=self.convert_legacy_part(ws,text(&payload,"dataset_id")?,old,row.try_get(4)?).await;
                if matches!(converted,Err(StoreError::Unavailable)) {return Ok(None);}
                let mut client=self.db().await?;
                let tx=client.transaction().await?;
                let converted=match converted {
                    Ok((key,encoded,rows))=>{
                        let bytes=encoded.len() as i64;
                        crate::maintenance::protect_blob(&tx, &key).await?;
                        self.objects()?.put(&key,encoded).await.map(|()| (key,bytes,rows))
                    }
                    Err(error)=>Err(error),
                };
                if let Ok((key,bytes,rows))=converted {
                    tx.execute("UPDATE grad_dataset_parts SET key=$2,bytes=$3,rows=$4,format='parquet'
                        WHERE id=$1 AND format='jsonl' AND key=$5", &[&part,&key,&bytes,&rows,&old]).await?;
                    tx.execute("UPDATE grad_jobs SET payload=(payload-'conversion_retries'-'retry_at')||
                       CASE WHEN EXISTS(SELECT FROM grad_dataset_parts WHERE dataset_id=$2 AND version IS NOT NULL AND format='jsonl' AND key IS NOT NULL)
                         THEN jsonb_build_object('retry_at',now()+interval '1 second') ELSE '{}'::jsonb END
                       WHERE id=$1 AND attempt=$3", &[&id,&text(&payload,"dataset_id")?,&row.try_get::<_,i32>(5)?]).await?;
                    tx.commit().await?;
                    return Ok(None);
                }
                if tx.query_opt("SELECT 1 FROM grad_jobs WHERE id=$1 AND attempt=$3
                    AND (status='queued' OR (status='running' AND lease_expires_at<=now()))
                    AND EXISTS (SELECT FROM grad_dataset_parts WHERE id=$2 AND format='jsonl') FOR UPDATE",
                    &[&id,&part,&row.try_get::<_,i32>(5)?]).await?.is_none() {return Ok(None);}
                let transient=matches!(converted,Err(StoreError::Storage));
                if transient {
                    let retries=payload["conversion_retries"].as_i64().unwrap_or(0);
                    if retries<3 {
                        tx.execute("UPDATE grad_jobs SET status='queued',worker_key=NULL,worker_id=NULL,
                            lease_expires_at=NULL,updated_at=now(),payload=payload||jsonb_build_object(
                            'conversion_retries',$2::bigint,'retry_at',now()+interval '30 seconds') WHERE id=$1",
                            &[&id,&(retries+1)]).await?;
                        tx.commit().await?;
                        return Ok(None);
                    }
                }
                let error=if transient {"Could not read or store a legacy dataset part after retries."} else {LEGACY_ERROR};
                let failed = tx.query(&format!("UPDATE grad_jobs SET status='failed',finished_at=now(),updated_at=now(),
                    worker_key=NULL,worker_id=NULL,lease_expires_at=NULL,last_error=$2 WHERE id=$1{}",
                    outcomes::returning()), &[&id,&error]).await?;
                let failed = Finished::read(&failed, Failure::JobError)?;
                crate::sources::finish_sync(&tx, row.try_get(0)?, &id, &row.try_get(1)?,
                    &json!({"error_code":"dataset_input","error":error}), "failed", self.policy.max_attempts).await?;
                outcomes::commit(tx, failed).await?;
                return Ok(None);
            }
        }
        // Read a consistent pin without waiting on the dataset row while holding
        // the queue lock. Completion checks it again under the dataset lock.
        let mut pin: Option<i32> = None;
        if !replay {
            if let Some(row) = tx.query_opt(
                "SELECT j.workspace_id,j.payload,d.version, greatest(d.ready_version,coalesce((SELECT max(v.version)
                 FROM grad_dataset_versions v WHERE v.dataset_id=d.id AND v.state='ready'),0)),
                 greatest(j.created_at,coalesce((SELECT min(v.created_at) FROM grad_dataset_versions v
                     WHERE v.dataset_id=d.id AND v.state='pending' AND v.version>d.ready_version),d.updated_at))
                     <=now()-(CASE WHEN j.payload ? 'continuation' THEN interval '24 hours' ELSE interval '15 minutes' END) AND NOT EXISTS (SELECT FROM grad_jobs f WHERE f.kind='dataset' AND f.payload->>'op'='fold'
                     AND f.payload->>'dataset_id'=d.id AND ((f.status='queued' AND f.created_at>now()-interval '15 minutes')
                     OR (f.status='running' AND f.lease_expires_at>now())))
                 FROM grad_jobs j JOIN grad_datasets d ON d.id=j.payload->>'dataset_id' AND d.workspace_id=j.workspace_id
                 WHERE j.id=$1 AND j.payload->'source'->>'kind'='provider'", &[&id]).await? {
                let head: i32 = row.try_get(2)?;
                if head > row.try_get::<_,i32>(3)? {
                    if row.try_get::<_,bool>(4)? {
                        let error = "Dataset version still pending after the sync wait limit. Check the dataset fold worker and retry the sync.";
                        let failed = tx.query(&format!("UPDATE grad_jobs SET status='failed',finished_at=now(),updated_at=now(),
                            worker_key=NULL,worker_id=NULL,lease_expires_at=NULL,last_error=$2 WHERE id=$1{}",
                            outcomes::returning()), &[&id,&error]).await?;
                        done.add(Finished::read(&failed, Failure::JobError)?);
                        crate::sources::finish_sync(&tx, row.try_get(0)?, &id, &row.try_get(1)?,
                            &json!({"status":"abandoned","error_code":"source_dataset_busy","error":error}), "failed", self.policy.max_attempts).await?;
                    }
                    outcomes::commit(tx, done).await?;
                    return Ok(None);
                }
                pin = Some(head);
            }
        }
        // Pin the readable version per attempt, including retries. Keep it
        // outside the public source descriptor and any continuation job.
        let row=tx.query_one(&format!("UPDATE grad_jobs j SET status='running',attempt=attempt+(NOT $5::bool)::int,worker_id=$1,worker_key=$2,
              payload=CASE WHEN NOT $5 AND payload->'source'->>'kind'='provider' THEN payload||jsonb_build_object(
                'source_version',$6::int)
                ELSE payload END,
              lease_seconds=$3,lease_expires_at=now()+make_interval(secs=>$3::int),updated_at=now(),last_error=NULL
             WHERE id=$4 RETURNING id,workspace_id,attempt,to_jsonb(lease_expires_at),payload,{}",timing::columns("j")),
             &[&worker,&key,&lease,&id,&replay,&pin]).await?;
        let timed = if replay {
            Timed::default()
        } else {
            Timed::claim(&row)?
        };
        outcomes::commit(tx, done).await?;
        timed.record();
        let id: &str = row.try_get(0)?;
        let ws: &str = row.try_get(1)?;
        let attempt: i32 = row.try_get(2)?;
        let deadline: Value = row.try_get(3)?;
        let p: Value = row.try_get(4)?;
        let mut job = json!({"id":id,"kind":"import","attempt":attempt,"lease_seconds":lease,"lease_expires_at":deadline,
            "run":null,"dataset":null,"resume":null,"price_per_million_tokens":null,"max_cost_usd":null,
            "eval":null,"artifact_import":null,"import":null});
        if let Some(artifact) = p.get("artifact") {
            job["artifact_import"] = json!({"id":id,"workspace_id":ws,"name":artifact["name"],"format":artifact["format"],
                "source":artifact["source"],"base_model":artifact["base_model"],"provenance":artifact["provenance"]});
        } else {
            job["import"] = json!({"id":id,"workspace_id":ws,"dataset":p["dataset"],"connector":p["connector"],"source":p["source"]});
        }
        Ok(Some(job))
    }
    pub async fn import_lease(&self, id: &str, req: &Value) -> Result<String> {
        let row=self.db().await?.query_opt("SELECT workspace_id FROM grad_jobs WHERE id=$1 AND kind='import' AND status='running'
            AND attempt=$2 AND worker_id=$3 AND worker_key=$4 AND lease_expires_at>now()",
            &[&id,&integer(req,"attempt")?,&text(req,"worker_id")?,&text(req,"worker_key")?]).await?.ok_or(StoreError::Conflict)?;
        Ok(row.try_get(0)?)
    }
    pub async fn import_heartbeat(&self, id: &str, req: &Value) -> Result<Value> {
        let row=self.db().await?.query_opt("UPDATE grad_jobs SET lease_expires_at=now()+make_interval(secs=>lease_seconds),updated_at=now()
            WHERE id=$1 AND kind='import' AND status='running' AND attempt=$2 AND worker_id=$3 AND worker_key=$4 AND lease_expires_at>now()
            RETURNING to_jsonb(lease_expires_at)",&[&id,&integer(req,"attempt")?,&text(req,"worker_id")?,&text(req,"worker_key")?]).await?.ok_or(StoreError::Conflict)?;
        Ok(
            json!({"status":"running","lease_expires_at":row.try_get::<_,Value>(0)?,"should_stop":false,"stop_reason":null}),
        )
    }
    pub async fn import_part(&self, id: &str, req: &Value) -> Result<Value> {
        let ws = self.import_lease(id, req).await?;
        let attempt = integer(req, "attempt")?;
        let upload = digest(req, "upload_id")?;
        let key = job_blob(&ws, id, attempt, &upload);
        let size = self.objects()?.head(&key).await? as i64;
        let scores: Vec<String> =
            serde_json::from_value(req.get("detected_scores").cloned().unwrap_or(json!([])))
                .map_err(|_| StoreError::InvalidRecord)?;
        let count = i64::from(integer(req, "count")?);
        let rows = i64::from(integer(req, "records")?);
        let updates = req["score_updates"].as_i64().unwrap_or_default();
        if size < 8 || count > rows || updates < 0 || updates > rows || scores.len() > 1000 {
            return Err(StoreError::InvalidRecord);
        }
        // A lost acknowledgement must not cause another full object scan.
        if self
            .db()
            .await?
            .query_opt(
                "SELECT 1 FROM grad_dataset_parts WHERE job_id=$1
            AND attempt=$2 AND batch=$3 AND key=$4 AND sha256=$5 AND rows=$6 AND count=$7
            AND resets=$8 AND updates=$9 AND score_names=$10 AND version IS NULL AND import_validated",
                &[
                    &id,
                    &attempt,
                    &integer(req, "seq")?,
                    &key,
                    &digest(req, "sha256")?,
                    &rows,
                    &count,
                    &req["resets"].as_bool().unwrap_or(false),
                    &updates,
                    &scores,
                ],
            )
            .await?
            .is_some()
        {
            return Ok(json!({"staged":false}));
        }
        self.objects()?
            .validate_upload(&key, &upload, rows, size as u64)
            .await?;
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let job = lock(&tx, id, req).await?;
        let data: Value = job.try_get("payload")?;
        let n=tx.execute("INSERT INTO grad_dataset_parts (dataset_id,job_id,attempt,batch,key,count,resets,sha256,bytes,format,rows,updates,score_names,min_ts,max_ts,created_at,source_id,import_validated)
            VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,'parquet',$10,$11,$12,$13::text::timestamptz,$14::text::timestamptz,now(),$15,true)
            ON CONFLICT(job_id,attempt,batch) DO UPDATE SET import_validated=true
            WHERE NOT grad_dataset_parts.import_validated AND grad_dataset_parts.version IS NULL
              AND grad_dataset_parts.key=excluded.key AND grad_dataset_parts.rows=excluded.rows
              AND grad_dataset_parts.sha256=excluded.sha256 AND grad_dataset_parts.count=excluded.count
              AND grad_dataset_parts.resets=excluded.resets AND grad_dataset_parts.updates=excluded.updates",
            &[&text(&data,"dataset_id")?,&id,&attempt,&integer(req,"seq")?,&key,&count,&req["resets"].as_bool().unwrap_or(false),
            &digest(req,"sha256")?,&size,&rows,&updates,&scores,&req["min_ts"].as_str(),&req["max_ts"].as_str(),&data["source"]["source_id"].as_str()]).await?;
        tx.commit().await?;
        Ok(json!({"staged":n==1}))
    }

    pub async fn import_complete(&self, id: &str, req: &Value) -> Result<Value> {
        let mut client = self.db().await?;
        let mut tx = client.transaction().await?;
        let job = lock(&tx, id, req).await?;
        let ws: &str = job.try_get("workspace_id")?;
        let mut payload: Value = job.try_get("payload")?;
        let artifact = payload.get("artifact").is_some();
        let attempt = integer(req, "attempt")?;
        let mut status = text(req, "status")?;
        let mut error = req["error"].as_str();
        let reclaimed = status == "abandoned" && req["reason"] == "compute_reclaimed";
        let preempted = reclaimed && req["unstarted"] != true;
        match status {
            "completed" if artifact => 'model: {
                let sha = digest(req, "upload_id")?;
                let key = job_blob(ws, id, attempt, &sha);
                let head = self.objects()?.head(&key);
                let bytes = if self.model_writer().is_some() {
                    use crate::workspace_objects::{bounded_model_io, TRANSFER_TIMEOUT};
                    bounded_model_io(TRANSFER_TIMEOUT, head).await?
                } else {
                    head.await?
                } as i64;
                let dest = if self.model_writer().is_some() {
                    if crate::workspace_objects::model_size(bytes).is_err() {
                        status = "failed";
                        error = Some("Encrypted artifacts must be between 1 byte and 64 MiB.");
                        payload["artifact"]["error_code"] = json!("invalid_artifact");
                        break 'model;
                    }
                    match self
                        .stage_model_upload(
                            ws,
                            crate::workspace_objects::ObjectKind::Artifact,
                            &key,
                            &sha,
                            bytes,
                        )
                        .await
                    {
                        Ok(object) => object.publish(&tx).await?,
                        Err(StoreError::InvalidModelUpload) => {
                            status = "failed";
                            error = Some(
                                "The staged upload does not match the artifact digest or size.",
                            );
                            payload["artifact"]["error_code"] = json!("invalid_artifact");
                            break 'model;
                        }
                        Err(err) => return Err(err),
                    }
                } else {
                    let dest = format!("artifacts/{}/{sha}", workspace_key(ws));
                    crate::maintenance::protect_blob(&tx, &dest).await?;
                    self.objects()?.copy(&key, &dest).await?;
                    dest
                };
                if payload["artifact"]["source"]["kind"] == "hf" {
                    let uri = text(&req["manifest"]["provenance"], "uri")?;
                    let repo = text(&payload["artifact"]["source"], "repo")?;
                    let revision = uri
                        .strip_prefix(&format!("hf://{repo}@"))
                        .filter(|s| s.len() == 40 && s.bytes().all(|c| c.is_ascii_hexdigit()))
                        .ok_or(StoreError::InvalidRecord)?;
                    payload["artifact"]["source"]["revision"] = json!(revision);
                }
                let release = crate::artifacts::register_import(
                    &tx,
                    ws,
                    &payload["artifact"],
                    &req["manifest"],
                    &dest,
                    &sha,
                    bytes,
                )
                .await?;
                // This field is set only by the authenticated device result
                // or private completion handler. Never take lineage from uploaded manifest contents.
                if let Some(run) = payload["device_run"].as_str() {
                    if tx
                        .execute(
                            "UPDATE grad_runs r SET artifact_id=$1 FROM grad_jobs j WHERE r.id=$2
                        AND j.id=r.id AND j.workspace_id=$3 AND j.payload->>'executor' IN ('device','registered')
                        AND j.status='completed' AND r.artifact_id IS NULL",
                            &[&release, &run, &ws],
                        )
                        .await?
                        != 1
                    {
                        return Err(StoreError::Conflict);
                    }
                }
                payload["artifact"]["artifact_id"] = json!(release);
            }
            "completed" => 'dataset: {
                let ds = text(&payload, "dataset_id")?.to_owned();
                let row=tx.query_one("SELECT version FROM grad_datasets WHERE id=$1 AND workspace_id=$2 FOR UPDATE",&[&ds,&ws]).await?;
                let mut version: i32 = row.try_get(0)?;
                if payload["source"]["kind"] == "provider" {
                    // Hold both locks through publication and watermark advancement,
                    // including no-op syncs. Never accept a newer client-supplied pin.
                    tx.query_opt("SELECT 1 FROM grad_sources WHERE workspace_id=$1 AND id=$2 AND sync_job_id=$3 AND dataset_id=$4 FOR UPDATE",
                        &[&ws,&text(&payload["source"],"source_id")?,&id,&ds]).await?.ok_or(StoreError::SourceRemoved)?;
                    let reported = req["import_summary"].get("dataset_version");
                    let pinned = payload.get("source_version").or(reported);
                    if pinned != Some(&json!(version))
                        || reported.is_some_and(|v| Some(v) != pinned)
                    {
                        return Err(StoreError::SourceDatasetChanged);
                    }
                }
                let parts=tx.query("SELECT batch,bytes,resets,count,score_names,rows,import_validated FROM grad_dataset_parts WHERE job_id=$1 AND attempt=$2 AND version IS NULL ORDER BY batch LIMIT 10001",&[&id,&attempt]).await?;
                if parts.iter().any(|r| !r.get::<_, bool>(6)) {
                    status = if attempt < job.try_get::<_, i32>("max_attempts")? {
                        "queued"
                    } else {
                        "failed"
                    };
                    error=Some("An older server staged unvalidated parts. Retry the import to restage them.");
                    break 'dataset;
                }
                let (mut bytes, mut rows) = (0i64, 0i64);
                for part in &parts {
                    bytes = bytes.saturating_add(part.try_get(1)?);
                    rows = rows.saturating_add(part.try_get(5)?);
                }
                // Each pending version is published in its own fold. A backlog
                // cannot make an otherwise valid version too large.
                if !crate::datasets::import_fits(parts.len(), rows, bytes) {
                    status = "failed";
                    error=Some("Import exceeds the worker fold input limit. Split it into smaller imports or increase the worker disk budget.");
                    break 'dataset;
                }
                let mut count = 0i64;
                let mut scores = std::collections::BTreeSet::<String>::new();

                for (i, p) in parts.iter().enumerate() {
                    if p.try_get::<_, i32>(0)? != i as i32 {
                        return Err(StoreError::InvalidRecord);
                    }
                    if p.try_get::<_, bool>(2)? {
                        count = 0;
                    }
                    count += p.try_get::<_, i64>(3)?;
                    scores.extend(p.try_get::<_, Vec<String>>(4)?);
                }
                if !parts.is_empty() {
                    if Self::inline_only(&tx, &ds).await? {
                        status = "failed";
                        error = Some("This dataset only supports inline writes.");
                        break 'dataset;
                    }
                    // Keep the published count until a worker has resolved duplicate IDs.
                    version += 1;
                    let stage = tx.transaction().await?;
                    stage.execute("UPDATE grad_dataset_parts SET version=$3 WHERE job_id=$1 AND attempt=$2 AND version IS NULL",&[&id,&attempt,&version]).await?;
                    stage
                        .execute(
                            "UPDATE grad_datasets SET version=$2,updated_at=now() WHERE id=$1",
                            &[&ds, &version],
                        )
                        .await?;
                    stage.execute("INSERT INTO grad_dataset_versions(dataset_id,version,created_at) VALUES($1,$2,now())",&[&ds,&version]).await?;
                    // Never send an import to legacy API-side recovery. A reset
                    // or a checkpoint covering all JSONL parts is still safe.
                    if stage.query_opt("SELECT 1 FROM grad_dataset_parts WHERE dataset_id=$1 AND version IS NOT NULL AND format='jsonl' AND key IS NOT NULL LIMIT 1", &[&ds]).await?.is_some()
                        && self.fold_blocked(&stage,&ds).await? {
                        stage.rollback().await?;
                        status = "failed";
                        error = Some(LEGACY_ERROR);
                        break 'dataset;
                    }
                    stage.commit().await?;
                    // A failure (another replica's fold) rolls back to its savepoint, not the import.
                    let fold = tx.transaction().await?;
                    match self.request_fold(&fold, &ds, false).await {
                        Ok(_) => fold.commit().await?,
                        Err(e) => eprintln!(
                            "Could not queue a fold of {ds} ({e}). Maintenance retries it."
                        ),
                    }
                } else if let Some(metadata) = payload["source"]["benchmark"]
                    .as_str()
                    .and_then(benchmark_metadata)
                {
                    // A later fold of this head must not overwrite this no-op import.
                    payload["benchmark_override_version"] = json!(version);
                    crate::datasets::pending_benchmark_rubric(&tx, &ds, 0, None).await?;
                    tx.execute(
                        "UPDATE grad_datasets SET metadata=metadata||$2::jsonb,updated_at=now() WHERE id=$1",
                        &[&ds, &metadata],
                    )
                    .await?;
                }
                save_import_metadata(&tx, &ds, &payload, (!parts.is_empty()).then_some(version))
                    .await?;
                payload["imported_count"] = json!(count);
                payload["dataset_version"] = json!((!parts.is_empty()).then_some(version));
                payload["detected_scores"] = json!(scores);
                for field in ["dropped_count", "drop_reasons", "sync"] {
                    if let Some(v) = req["import_summary"].get(field) {
                        payload[field] = v.clone();
                    }
                }
            }
            "abandoned" if reclaimed => {
                if preempted
                    && job.try_get::<_, i32>("preemptions")? + 1 >= self.policy.max_preemptions
                {
                    status = "failed";
                    error = Some("Import stopped after repeated compute interruptions.");
                } else {
                    status = "queued";
                }
            }
            "abandoned" => {
                status = if attempt < job.try_get::<_, i32>("max_attempts")? {
                    "queued"
                } else {
                    "failed"
                }
            }
            "failed" => {
                if artifact {
                    payload["artifact"]["error_code"] = req["error_code"].clone();
                }
            }
            _ => return Err(StoreError::InvalidRecord),
        }
        // The job lock prevents reassignment, but now() is frozen at BEGIN.
        // Recheck the lease after encrypted storage I/O before publishing.
        if artifact && req["status"] == "completed" && self.model_writer().is_some() {
            tx.query_opt(
                "SELECT FROM grad_jobs WHERE id=$1 AND lease_expires_at>clock_timestamp()",
                &[&id],
            )
            .await?
            .ok_or(StoreError::Conflict)?;
        }
        // Attempt numbers fence stale workers and their staged uploads.
        // Extend the retry ceiling instead of reusing a reclaimed attempt.
        let finished = tx.query(&format!("UPDATE grad_jobs SET status=$2,payload=$3,last_error=$4,worker_id=NULL,worker_key=NULL,lease_expires_at=NULL,
             preemptions=preemptions+$5::bool::int,max_attempts=max_attempts+($6::bool AND $2='queued')::int,
             updated_at=now(),finished_at=CASE WHEN $2='queued' THEN NULL ELSE now() END WHERE id=$1{}", outcomes::returning()),
             &[&id,&status,&payload,&error,&preempted,&reclaimed]).await?;
        if artifact && status == "failed" && payload["device_run"].is_string() {
            let reason = if req["status"] == "completed" {
                error.unwrap_or("Artifact validation failed.")
            } else {
                "See the artifact import for details."
            };
            report_publication_failures(&tx, &[id], reason).await?;
        }
        let cause = if reclaimed {
            Failure::PreemptionsExhausted
        } else if req["status"] == "abandoned" {
            Failure::AttemptsExhausted
        } else {
            Failure::JobError
        };
        let finished = Finished::read(&finished, cause)?;
        let failure;
        let outcome = if !artifact && status == "failed" && req["status"] == "completed" {
            failure = json!({"status":"failed","error":error,"error_code":"dataset_input"});
            &failure
        } else {
            req
        };
        crate::sources::finish_sync(
            &tx,
            ws,
            id,
            &payload,
            outcome,
            status,
            self.policy.max_attempts,
        )
        .await?;
        outcomes::commit(tx, finished).await?;
        drop(client);
        let public = self.import_record(ws, id, artifact).await?;
        let mut result = json!({"kind":"import","status":status,"run":null,"artifact":null,"import":null,"artifact_import":null});
        if artifact {
            if let Some(reference) = payload["artifact"]["artifact_id"].as_str() {
                result["artifact"] = json!(self.artifact(ws, reference).await?);
            }
            result["artifact_import"] = json!(public);
        } else {
            result["import"] = json!(public);
        }
        Ok(result)
    }
}

// A registered or device run finishes before its repack. Report terminal
// publication failures without changing the training outcome. Never include
// worker-provided errors in the server-generated message on the parent run.
async fn report_publication_failures(
    tx: &crate::db::Transaction<'_>,
    imports: &[&str],
    reason: &str,
) -> Result<()> {
    tx.execute(
        "UPDATE grad_jobs j SET updated_at=now(),
           last_error='Model publication failed (import '||i.id||'). '||$2
         FROM grad_jobs i, grad_runs r
         WHERE i.id=ANY($1) AND i.kind='import' AND i.status='failed' AND i.payload ? 'artifact'
           AND j.id=i.payload->>'device_run' AND j.workspace_id=i.workspace_id
           AND j.kind='train' AND j.status='completed'
           AND j.payload->>'executor' IN ('device','registered')
           AND r.id=j.id AND r.artifact_id IS NULL",
        &[&imports, &reason],
    )
    .await?;
    Ok(())
}

async fn lock(
    tx: &crate::db::Transaction<'_>,
    id: &str,
    req: &Value,
) -> Result<deadpool_postgres::tokio_postgres::Row> {
    tx.query_opt("SELECT workspace_id,payload,max_attempts,preemptions FROM grad_jobs WHERE id=$1 AND kind='import' AND status='running'
          AND attempt=$2 AND worker_id=$3 AND worker_key=$4 AND lease_expires_at>now() FOR UPDATE",
          &[&id,&integer(req,"attempt")?,&text(req,"worker_id")?,&text(req,"worker_key")?]).await?.ok_or(StoreError::Conflict)
}
