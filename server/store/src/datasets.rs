mod folds;
pub(crate) use folds::import_fits;
mod recovery;
use crate::db::Transaction;
use crate::workspace_objects::{self, ObjectKind};
use crate::{blobs::hash, segments, workspace_key};
use crate::{new_id, text, tokio_postgres, RunQuery, Store, StoreError};
use serde_json::{json, Value};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Append {
    EvalScores,
    Inline,
    Push,
    EncryptedPush,
    Canary { enroll: bool },
}

#[derive(Clone, Copy)]
pub(crate) enum PartRead {
    Full,
    Preview,
    // Only the records endpoint and inline merge may open encrypted parts.
    Records,
}

// Eval score updates share the larger evaluation completion transaction.
struct AppendIo(Option<std::time::Duration>);

impl AppendIo {
    fn for_mode(mode: Append, encrypted: bool) -> Self {
        Self(
            (encrypted && mode != Append::EvalScores).then_some(std::time::Duration::from_secs(15)),
        )
    }

    async fn wait<T, E>(
        &mut self,
        work: impl std::future::Future<Output = Result<T, E>>,
    ) -> Result<T, StoreError>
    where
        StoreError: From<E>,
    {
        self.wait_with_timeout(workspace_objects::TRANSFER_TIMEOUT, work)
            .await
    }

    // Legacy storage has no encrypted-adapter deadline. Let the read use
    // the remaining allowance, with the same minimum window as a new part.
    fn legacy_timeout(&self) -> std::time::Duration {
        self.0
            .unwrap_or_default()
            .max(workspace_objects::TRANSFER_TIMEOUT)
    }

    async fn legacy_part(
        &mut self,
        objects: &crate::Objects,
        key: &str,
    ) -> Result<Vec<u8>, StoreError> {
        if self.0.is_none() {
            return objects.get(key).await;
        }
        self.wait_with_timeout(self.legacy_timeout(), objects.get_for_history(key))
            .await
    }

    async fn wait_with_timeout<T, E>(
        &mut self,
        limit: std::time::Duration,
        work: impl std::future::Future<Output = Result<T, E>>,
    ) -> Result<T, StoreError>
    where
        StoreError: From<E>,
    {
        if self.0.is_none() {
            return work.await.map_err(StoreError::from);
        }
        self.charge(Self::bounded(limit, work)).await
    }

    async fn bounded<T, E>(
        limit: std::time::Duration,
        work: impl std::future::Future<Output = Result<T, E>>,
    ) -> Result<T, StoreError>
    where
        StoreError: From<E>,
    {
        crate::db::watchdog(limit, work)
            .await
            .ok_or(StoreError::Unavailable)?
            .map_err(StoreError::from)
            .map_err(append_query_error)
    }

    // Only refuse to start another history read. Keep a successful last read
    // even if it spent the remaining allowance. Individual timeouts remain retryable.
    async fn charge<T>(
        &mut self,
        bounded: impl std::future::Future<Output = Result<T, StoreError>>,
    ) -> Result<T, StoreError> {
        let Some(left) = &mut self.0 else {
            return bounded.await;
        };
        if left.is_zero() {
            return Err(StoreError::EncryptedHistoryBudget);
        }
        let start = std::time::Instant::now();
        let value = bounded.await?;
        *left = left.saturating_sub(start.elapsed());
        Ok(value)
    }

    fn allow_parts(&mut self, parts: impl Iterator) {
        // Cap the allowance for starting another read at 45s. CPU, locks and publication
        // can still take the entire push past a client's request timeout.
        if let Some(left) = &mut self.0 {
            *left += std::time::Duration::from_millis(100 * parts.take(300).count() as u64);
        }
    }
}

fn append_query_error(error: StoreError) -> StoreError {
    match error {
        StoreError::Query(code) if code == "57014" => StoreError::Unavailable,
        other => other,
    }
}

fn append_error(error: StoreError) -> StoreError {
    match error {
        StoreError::PreviewTooLarge => StoreError::EncryptedAppendTooLarge,
        other => other,
    }
}

/// Database references are not authority to read or sign another workspace's
/// objects. Older local parts use a hashed directory rather than the S3 prefix.
pub(crate) fn check_dataset_key(
    objects: Option<&crate::Objects>,
    ws: &str,
    key: &str,
) -> Result<(), StoreError> {
    crate::Objects::path(key).map_err(|_| StoreError::InvalidPart)?;
    if key
        .strip_prefix(&format!("ws/{}/", workspace_key(ws)))
        .is_some_and(|tail| !tail.is_empty())
    {
        return Ok(());
    }
    if matches!(objects, Some(crate::Objects::Local(_))) {
        if let Some((dir, file)) = key.split_once('/') {
            let digest = file
                .strip_suffix(".parquet")
                .or_else(|| file.strip_suffix(".jsonl.gz"));
            if dir == hash(ws) && digest.is_some_and(is_digest) {
                return Ok(());
            }
        }
    }
    Err(StoreError::InvalidPart)
}

fn is_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

fn check_export_files(ws: &str, id: &str, attempt: i32, files: &Value) -> Result<(), StoreError> {
    for file in files.as_array().ok_or(StoreError::InvalidRecord)? {
        let key = text(file, "key")?;
        let (_, sha) = key.rsplit_once('/').ok_or(StoreError::InvalidRecord)?;
        if !is_digest(sha) || key != crate::queue::job_blob(ws, id, attempt, sha) {
            return Err(StoreError::InvalidRecord);
        }
        crate::Objects::path(key)?;
    }
    Ok(())
}

/// A content match can still carry new metadata. Only a key replay
/// must leave the dataset untouched.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum WriteOutcome {
    Created,
    Duplicate,
    PendingDuplicate(i32),
    Replay,
}

/// Pin a new consumer's input until commit. If deletion won the race, the
/// locking read sees the missing row before we publish a job or check its FK.
pub(crate) async fn lock_input(
    tx: &Transaction<'_>,
    workspace: &str,
    dataset: &str,
) -> Result<(), StoreError> {
    tx.query_opt(
        "SELECT id FROM grad_datasets WHERE workspace_id=$1 AND id=$2 FOR KEY SHARE",
        &[&workspace, &dataset],
    )
    .await?
    .ok_or(StoreError::NotFound)?;
    Ok(())
}

/// Serialize with fold publication. A later fold must not restore older
/// values for fields that have already been edited on the live dataset.
pub(crate) async fn merge_metadata(
    tx: &Transaction<'_>,
    id: &str,
    fields: &Value,
) -> Result<(Value, Value), StoreError> {
    let row = tx
        .query_opt(
            "UPDATE grad_datasets SET metadata=metadata || $2::jsonb, updated_at=now() WHERE id=$1
             RETURNING metadata,to_jsonb(updated_at),version>ready_version",
            &[&id, fields],
        )
        .await?
        .ok_or(StoreError::NotFound)?;
    if row.try_get::<_, bool>(2)? {
        supersede_pending_fields(tx, id, 0, fields).await?;
    }
    Ok((row.try_get(0)?, row.try_get(1)?))
}

/// A later request can target an earlier version when the rows already exist.
/// Keep its edits from being undone by versions still waiting to publish.
pub(crate) async fn supersede_pending_fields(
    tx: &Transaction<'_>,
    id: &str,
    after: i32,
    fields: &Value,
) -> Result<(), StoreError> {
    tx.execute(
        "UPDATE grad_dataset_versions SET import_metadata=import_metadata - edits.keys
         FROM (SELECT ARRAY(SELECT jsonb_object_keys($2::jsonb)) AS keys) edits
         WHERE dataset_id=$1 AND state='pending' AND version>$3 AND import_metadata ?| edits.keys",
        &[&id, fields, &after],
    )
    .await?;
    if let Some(rubric) = fields.get("rubric") {
        pending_benchmark_rubric(tx, id, after, Some(rubric)).await?;
    }
    Ok(())
}

// A benchmark generates its default rubric at publication. Carry forward
// a newer edit, or clear its staged override when a later benchmark wins.
// Ordinary file imports keep their own rubrics.
pub(crate) async fn pending_benchmark_rubric(
    tx: &Transaction<'_>,
    id: &str,
    after: i32,
    rubric: Option<&Value>,
) -> Result<(), StoreError> {
    let patch = rubric.map_or_else(|| json!({}), |r| json!({"rubric":r}));
    tx.execute(
        "UPDATE grad_dataset_versions v SET import_metadata=(coalesce(import_metadata,'{}') - 'benchmark' - 'rubric') || $2::jsonb
         WHERE v.dataset_id=$1 AND v.state='pending' AND v.version>$3 AND EXISTS (
            SELECT FROM grad_dataset_parts p JOIN grad_jobs j ON j.id=p.job_id
            WHERE p.dataset_id=v.dataset_id AND p.version=v.version
              AND j.kind='import' AND j.payload->'source'->>'benchmark' IS NOT NULL
         )",
        &[&id,&patch,&after],
    ).await?;
    Ok(())
}

pub struct DatasetRecords {
    pub id: String,
    pub name: String,
    pub version: u64,
    pub records: Vec<Value>,
}

const DATASET: &str = "SELECT jsonb_build_object(
    'id', id, 'name', name, 'workspace_id', workspace_id, 'version', version, 'ready_version', ready_version,
    'record_count', record_count, 'metadata', metadata, 'created_at',created_at, 'updated_at',updated_at
) FROM grad_datasets j WHERE true";

pub async fn encode_export(
    mut records: Vec<Value>,
    format: &str,
    include_raw: bool,
) -> Result<Vec<u8>, StoreError> {
    use std::io::Write;
    let parquet = match format {
        "parquet" => true,
        "jsonl" => false,
        _ => return Err(StoreError::InvalidRecord),
    };
    tokio::task::spawn_blocking(move || {
        if !include_raw {
            for record in &mut records {
                if let Some(m) = record.as_object_mut() {
                    m.remove("raw");
                }
            }
        }
        if parquet {
            return segments::encode(&records, true);
        }
        let mut writer = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        for record in &records {
            serde_json::to_writer(&mut writer, record).map_err(|_| StoreError::Storage)?;
            writer.write_all(b"\n")?;
        }
        Ok(writer.finish()?)
    })
    .await
    .map_err(|_| StoreError::Storage)?
}

impl Store {
    pub async fn dataset(
        &self,
        workspace: &str,
        reference: &str,
    ) -> Result<Option<Value>, StoreError> {
        let sql = format!(
            "{DATASET} AND workspace_id=$1 AND (id=$2 OR name=$2) ORDER BY (id=$2) DESC LIMIT 1"
        );
        Ok(self
            .db()
            .await?
            .query_opt(&sql, &[&workspace, &reference])
            .await?
            .map(|r| r.try_get(0))
            .transpose()?)
    }

    pub async fn datasets(&self, workspace: &str, query: &RunQuery) -> Result<Value, StoreError> {
        self.page(workspace, query, DATASET, crate::page::Filter::Any)
            .await
    }

    pub async fn create_dataset(
        &self,
        workspace: &str,
        name: &str,
        metadata: &Value,
    ) -> Result<Value, StoreError> {
        Ok(self
            .create_dataset_once(workspace, name, metadata, None)
            .await?
            .0)
    }

    /// The unique name and request-key constraints serialize simultaneous retries.
    pub async fn create_dataset_once(
        &self,
        workspace: &str,
        name: &str,
        metadata: &Value,
        request: Option<(&str, &str)>,
    ) -> Result<(Value, bool), StoreError> {
        let id = new_id("ds");
        let (key, fingerprint) = request.unzip();
        let client = self.db().await?;
        let created=client.execute("INSERT INTO grad_datasets(id,workspace_id,name,metadata,idempotency_key,request_hash,created_at,updated_at)
            VALUES($1,$2,$3,$4,$5,$6,now(),now()) ON CONFLICT DO NOTHING",&[&id,&workspace,&name,&metadata,&key,&fingerprint]).await?;
        let replayed = created == 0;
        let id = if replayed {
            let existing=client.query_opt("SELECT id,request_hash FROM grad_datasets WHERE workspace_id=$1 AND idempotency_key=$2",
                &[&workspace,&key]).await?.ok_or(StoreError::Conflict)?;
            if existing.try_get::<_, Option<&str>>(1)? != fingerprint {
                return Err(StoreError::IdempotencyReused);
            }
            existing.try_get(0)?
        } else {
            id
        };
        drop(client);
        Ok((
            self.dataset(workspace, &id)
                .await?
                .ok_or(StoreError::NotFound)?,
            replayed,
        ))
    }

    pub async fn append_records(
        &self,
        workspace: &str,
        reference: &str,
        records: &[Value],
        idempotency_key: Option<&str>,
    ) -> Result<Value, StoreError> {
        if records.is_empty() {
            return Err(StoreError::InvalidRecord);
        }
        let dataset = self
            .dataset(workspace, reference)
            .await?
            .ok_or(StoreError::NotFound)?;
        let id = text(&dataset, "id")?;
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let (result, _) = self
            .append_in(&tx, workspace, id, records, idempotency_key)
            .await?;
        tx.commit().await?;
        Ok(result)
    }

    pub(crate) async fn append_scores_in(
        &self,
        tx: &Transaction<'_>,
        workspace: &str,
        id: &str,
        patches: &[Value],
        eval: &str,
    ) -> Result<(Value, WriteOutcome), StoreError> {
        self.append_batch(
            tx,
            workspace,
            id,
            patches,
            (Some(eval), None),
            Append::EvalScores,
        )
        .await
    }

    pub(crate) async fn append_in(
        &self,
        tx: &Transaction<'_>,
        workspace: &str,
        id: &str,
        records: &[Value],
        idempotency_key: Option<&str>,
    ) -> Result<(Value, WriteOutcome), StoreError> {
        self.append_batch(
            tx,
            workspace,
            id,
            records,
            (idempotency_key, None),
            Append::Inline,
        )
        .await
    }

    // New admissions pin the dataset. Provider follow-ups still have an
    // active consumer until commit, which also prevents first-time opt-in.
    pub(crate) async fn inline_only(tx: &Transaction<'_>, id: &str) -> Result<bool, StoreError> {
        Ok(tx
            .query_opt(
                "SELECT FROM grad_dataset_parts WHERE dataset_id=$1 AND version IS NOT NULL
             AND starts_with(key,'/encrypted/') LIMIT 1",
                &[&id],
            )
            .await?
            .is_some())
    }

    async fn append_batch(
        &self,
        tx: &Transaction<'_>,
        workspace: &str,
        id: &str,
        records: &[Value],
        (idempotency_key, request_hash): (Option<&str>, Option<&str>),
        mode: Append,
    ) -> Result<(Value, WriteOutcome), StoreError> {
        let row=tx.query_opt("SELECT version,ready_version,metadata ? 'view' FROM grad_datasets WHERE workspace_id=$1 AND id=$2 FOR UPDATE",
            &[&workspace,&id]).await?.ok_or(StoreError::NotFound)?;
        let current: i32 = row.try_get(0)?;
        let ready: i32 = row.try_get(1)?;
        let mut data = records.to_vec();
        let fingerprint = hash(serde_json::to_vec(&data).map_err(|_| StoreError::InvalidRecord)?);
        let previous = tx
            .query(
                "SELECT push_sha256,idempotency_key,request_hash,version,
                 coalesce(starts_with(key,'/encrypted/'),false) AS encrypted
                 FROM grad_dataset_parts WHERE dataset_id=$1
            AND (idempotency_key=$2 OR push_sha256=$3)",
                &[&id, &idempotency_key, &fingerprint],
            )
            .await?;
        let mut outcome = WriteOutcome::Duplicate;
        if previous.is_empty() {
            outcome = WriteOutcome::Created;
            // Each accepted write can pin its own version. Bound the outstanding
            // queue rather than silently skipping versions promised to callers.
            if current.saturating_sub(ready) >= 32
                && matches!(mode, Append::Push | Append::EncryptedPush)
            {
                return Err(StoreError::DatasetBusy);
            }
            for (i, r) in data.iter_mut().enumerate() {
                if !r.is_object() {
                    return Err(StoreError::InvalidRecord);
                }
                if r.get("id").is_none() {
                    r["id"] = json!(format!("rec_{}", &hash(format!("{fingerprint}:{i}"))[..16]));
                }
            }
            // Installing the Cloud reader must not change the format of ordinary
            // pushes or training snapshots. Once opted in, never downgrade.
            let inline_only = Self::inline_only(tx, id).await?;
            let encrypted = inline_only || mode == Append::EncryptedPush;
            if encrypted && self.workspace_objects.is_none() {
                return Err(StoreError::Unavailable);
            }
            if encrypted && current != ready {
                return Err(StoreError::DatasetBusy);
            }
            // The dataset lock serializes the first encrypted part with worker
            // admission. In particular, an eval may still need to write scores.
            if encrypted && !inline_only {
                let active = tx
                    .query_opt(
                        "SELECT FROM grad_dataset_consumers WHERE workspace_id=$1
                         AND dataset_id=$2 AND last_use='infinity' LIMIT 1",
                        &[&workspace, &id],
                    )
                    .await?;
                if active.is_some() {
                    return Err(StoreError::DatasetBusy);
                }
            }
            let mut io = AppendIo::for_mode(mode, encrypted);
            // A client watchdog alone leaves a blocked query holding the dataset
            // lock. Limit history statements without changing publication timeouts.
            let previous_limit = if io.0.is_some() {
                let row = io
                    .wait(tx.query_one(
                        "SELECT setting, set_config('statement_timeout',
                        least(nullif(setting::int,0),2000)::text, true)
                     FROM pg_settings WHERE name='statement_timeout'",
                        &[],
                    ))
                    .await?;
                Some(row.try_get::<_, String>(0)?)
            } else {
                None
            };
            let (history, remaining) = if current != ready {
                (None, None)
            } else {
                let read = async {
                    io.wait(Self::check_read_size(tx, id, current)).await?;
                    self.read_parts_budgeted(tx, workspace, id, current, PartRead::Records, &mut io)
                        .await
                }
                .await;
                match read {
                    Ok((rows, remaining)) => (Some(rows), remaining),
                    Err(StoreError::PreviewTooLarge) if encrypted => {
                        return Err(StoreError::EncryptedAppendTooLarge)
                    }
                    Err(StoreError::PreviewTooLarge) => (None, None),
                    Err(err) => return Err(err),
                }
            };
            // Never fold through a placeholder view or legacy recovery. A Parquet
            // import can accept another version while its worker is busy.
            if history.is_none()
                && ((ready == 0 && row.try_get::<_, bool>(2)?) || self.fold_blocked(tx, id).await?)
            {
                return Err(StoreError::DatasetBusy);
            }
            let version = current.checked_add(1).ok_or(StoreError::Conflict)?;
            let n = data.len() as i64;
            let updates = data
                .iter()
                .filter(|r| r["metadata"]["score_update"] == true)
                .count() as i64;
            let (bytes, content) = tokio::task::spawn_blocking(move || {
                let bytes = segments::encode(&data, false)?;
                let content = records_sha(&data);
                let total = history.map(|mut rows| {
                    rows.extend(data);
                    segments::merge(rows).len() as i64
                });
                Ok::<_, StoreError>((bytes, (content, total)))
            })
            .await
            .map_err(|_| StoreError::Storage)??;
            let (sha, total) = content;
            let size = bytes.len() as i64;
            if !import_fits(1, n, size) {
                return Err(StoreError::InvalidRecord);
            }
            let (key, legacy) = if encrypted {
                // Check the same stored and decoded limits as page_records before
                // the first external side effect. Compression can hide large rows.
                // History is complete. Validation and timeout restoration still
                // have independent deadlines even if no read budget remains.
                let check = Self::check_projected_size(tx, id, current, n, size);
                if let Some(limit) = previous_limit {
                    AppendIo::bounded(workspace_objects::TRANSFER_TIMEOUT, check)
                        .await
                        .map_err(append_error)?;
                    AppendIo::bounded(
                        workspace_objects::TRANSFER_TIMEOUT,
                        tx.query_one("SELECT set_config('statement_timeout',$1,true)", &[&limit]),
                    )
                    .await?;
                } else {
                    check.await.map_err(append_error)?;
                }
                segments::preview_rows(bytes.clone(), remaining.ok_or(StoreError::InvalidPart)?)
                    .await
                    .map_err(append_error)?;
                let key = self
                    .stage_workspace_object(workspace, ObjectKind::Dataset, bytes)
                    .await?
                    .publish(tx)
                    .await?;
                (key, None)
            } else {
                let key = match self.objects()? {
                    crate::Objects::Local(_) => {
                        format!("{}/{}.parquet", hash(workspace), hash(&bytes))
                    }
                    crate::Objects::S3(_) => format!(
                        "ws/{}/datasets/{id}/{}.parquet",
                        workspace_key(workspace),
                        hash(&bytes)
                    ),
                };
                (key, Some(bytes))
            };
            tx.execute("INSERT INTO grad_dataset_parts (dataset_id,version,key,count,rows,sha256,push_sha256,bytes,idempotency_key,format,updates,created_at,request_hash)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,'parquet',$10,now(),$11)",
                   &[&id,&version,&key,&(n-updates),&n,&sha,&fingerprint,&size,&idempotency_key,&updates,&request_hash]).await?;
            if let Some(total) = total {
                tx.execute("UPDATE grad_datasets SET version=$2,ready_version=$2,record_count=$3,updated_at=now() WHERE id=$1",&[&id,&version,&total]).await?;
                tx.execute("INSERT INTO grad_dataset_versions(dataset_id,version,state,record_count,created_at,ready_at)
                SELECT id,version,'ready',record_count,now(),now() FROM grad_datasets WHERE id=$1",&[&id]).await?;
            } else {
                // Commit only this batch. The active fold queues its successor,
                // or maintenance picks up the pending version after a crash.
                tx.execute(
                    "UPDATE grad_datasets SET version=$2,updated_at=now() WHERE id=$1",
                    &[&id, &version],
                )
                .await?;
                tx.execute("INSERT INTO grad_dataset_versions(dataset_id,version,created_at) VALUES($1,$2,now())",&[&id,&version]).await?;
                tx.control("SAVEPOINT enqueue_append").await?;
                if let Err(e) = self.request_fold(tx, id, false).await {
                    tx.control("ROLLBACK TO SAVEPOINT enqueue_append").await?;
                    eprintln!("Could not queue fold for {id} ({e}). Maintenance retries it.");
                }
                tx.control("RELEASE SAVEPOINT enqueue_append").await?;
            }
            if let Some(bytes) = legacy {
                crate::maintenance::protect_blob(tx, &key).await?;
                self.objects()?.put(&key, bytes).await?;
            }
        } else if let Some(hit) = previous.iter().find(|r| {
            idempotency_key.is_some()
                && r.get::<_, Option<&str>>("idempotency_key") == idempotency_key
        }) {
            // Previous native writers persisted only the record digest.
            let matches = match (
                request_hash,
                hit.try_get::<_, Option<&str>>("request_hash")?,
            ) {
                (Some(expected), Some(stored)) => expected == stored,
                _ => hit.try_get::<_, Option<&str>>("push_sha256")? == Some(fingerprint.as_str()),
            };
            if !matches {
                return Err(if request_hash.is_some() {
                    StoreError::IdempotencyReused
                } else {
                    StoreError::Conflict
                });
            }
            if mode == Append::EncryptedPush && !hit.try_get::<_, bool>("encrypted")? {
                return Err(StoreError::Conflict);
            }
            outcome = WriteOutcome::Replay;
        } else {
            // With no key match, the unique push digest identifies the part.
            if mode == Append::EncryptedPush && !previous[0].try_get::<_, bool>("encrypted")? {
                return Err(StoreError::Conflict);
            }
            let version: i32 = previous[0].try_get("version")?;
            if version > ready {
                outcome = WriteOutcome::PendingDuplicate(version);
            }
        }
        let result = tx
            .query_one(&format!("{DATASET} AND id=$1"), &[&id])
            .await?
            .try_get(0)?;
        Ok((result, outcome))
    }

    pub(crate) async fn load_parts(
        &self,
        tx: &Transaction<'_>,
        ws: &str,
        id: &str,
        version: i32,
    ) -> Result<Vec<Value>, StoreError> {
        self.read_parts_for_version(tx, ws, id, version, PartRead::Full)
            .await
    }

    pub(crate) async fn check_read_size(
        tx: &Transaction<'_>,
        id: &str,
        version: i32,
    ) -> Result<(), StoreError> {
        Self::check_projected_size(tx, id, version, 0, 0).await
    }

    async fn check_projected_size(
        tx: &Transaction<'_>,
        id: &str,
        version: i32,
        rows: i64,
        bytes: i64,
    ) -> Result<(), StoreError> {
        let large: bool = tx.query_one(
                "WITH active AS (SELECT version,batch,id,bytes,rows,count,resets FROM grad_dataset_parts
                   WHERE dataset_id=$1 AND version<=$2),
                 reset AS (SELECT version,coalesce(batch,2147483647) AS batch,id FROM active WHERE resets
                   ORDER BY version DESC,2 DESC,id DESC LIMIT 1)
                 SELECT coalesce(sum(greatest(rows,count)),0)+$3::bigint>100000 OR coalesce(sum(bytes),0)+$4::bigint>33554432
                 FROM active a LEFT JOIN reset r ON true WHERE r.id IS NULL OR
                   (a.version,coalesce(a.batch,2147483647),a.id)>=(r.version,r.batch,r.id)",
                &[&id,&version,&rows,&bytes]).await?.try_get(0)?;
        if large {
            return Err(StoreError::PreviewTooLarge);
        }
        Ok(())
    }

    pub(crate) async fn read_parts_for_version(
        &self,
        tx: &Transaction<'_>,
        ws: &str,
        id: &str,
        version: i32,
        mode: PartRead,
    ) -> Result<Vec<Value>, StoreError> {
        Ok(self
            .read_parts_budgeted(tx, ws, id, version, mode, &mut AppendIo(None))
            .await?
            .0)
    }

    async fn read_parts_budgeted(
        &self,
        tx: &Transaction<'_>,
        ws: &str,
        id: &str,
        version: i32,
        mode: PartRead,
        io: &mut AppendIo,
    ) -> Result<(Vec<Value>, Option<usize>), StoreError> {
        let rows = io.wait(Self::part_rows(tx, id, version)).await?;
        self.read_part_rows(ws, rows, mode, io).await
    }

    async fn part_rows(
        tx: &Transaction<'_>,
        id: &str,
        version: i32,
    ) -> Result<Vec<tokio_postgres::Row>, tokio_postgres::Error> {
        tx.query(
            "SELECT key,sha256,format,resets,bytes FROM grad_dataset_parts
             WHERE dataset_id=$1 AND version<=$2 ORDER BY version,batch,id",
            &[&id, &version],
        )
        .await
    }

    async fn read_part_rows(
        &self,
        ws: &str,
        rows: Vec<tokio_postgres::Row>,
        mode: PartRead,
        io: &mut AppendIo,
    ) -> Result<(Vec<Value>, Option<usize>), StoreError> {
        let mut budget = (!matches!(mode, PartRead::Full)).then_some(32 * 1024 * 1024usize);
        let mut records = Vec::new();
        let offset = rows
            .iter()
            .rposition(|r| r.get::<_, bool>("resets"))
            .unwrap_or_default();
        io.allow_parts(
            rows[offset..]
                .iter()
                .filter(|row| row.get::<_, Option<&str>>("key").is_some()),
        );
        for row in rows.into_iter().skip(offset) {
            let Some(key) = row.try_get::<_, Option<String>>("key")? else {
                continue;
            };
            let format = row.try_get::<_, &str>("format")?;
            // Bare legacy JSONL names are validated and rooted by object_path.
            let local = format == "jsonl" && key.ends_with(".jsonl.gz") && !key.contains('/');
            let encrypted = format == "parquet" && key.starts_with("/encrypted/");
            if !local && !encrypted {
                check_dataset_key(self.objects.as_ref(), ws, &key)?;
            }
            match format {
                "jsonl" if budget.is_some() => {
                    let limit = budget.unwrap_or_default();
                    let digest: Option<String> = row.try_get("sha256")?;
                    let bytes = if local {
                        let path = self.object_path(
                            ws,
                            digest.as_deref().ok_or(StoreError::InvalidPart)?,
                            &key,
                            "jsonl.gz",
                        )?;
                        io.wait_with_timeout(io.legacy_timeout(), async {
                            tokio::fs::read(path).await.map_err(|error| {
                                if error.kind() == std::io::ErrorKind::NotFound {
                                    StoreError::InvalidPart
                                } else {
                                    StoreError::Storage
                                }
                            })
                        })
                        .await?
                    } else {
                        io.legacy_part(self.objects()?, &key).await?
                    };
                    let expected = if local { digest } else { None };
                    let (part, remaining) = segments::preview_jsonl(bytes, limit, expected).await?;
                    budget = Some(remaining);
                    records.extend(part);
                }
                "jsonl" if local => {
                    records.extend(
                        self.read_parts(ws, vec![(key, row.try_get("sha256")?)])
                            .await?,
                    );
                }
                "jsonl" => {
                    let bytes = self.objects()?.get(&key).await?;
                    let gzip = flate2::read::MultiGzDecoder::new(bytes.as_slice());
                    for item in serde_json::Deserializer::from_reader(gzip).into_iter::<Value>() {
                        records.push(item.map_err(|_| StoreError::Storage)?);
                    }
                }
                "parquet" => {
                    let bytes = if encrypted {
                        if !matches!(mode, PartRead::Records) {
                            return Err(StoreError::EncryptedDataset);
                        }
                        let port = self
                            .workspace_objects
                            .as_deref()
                            .ok_or(StoreError::Unavailable)?;
                        // The workspace adapter already enforces the transfer timeout.
                        io.charge(workspace_objects::get(
                            port,
                            ws,
                            ObjectKind::Dataset,
                            &key,
                            row.try_get("bytes")?,
                        ))
                        .await?
                    } else {
                        io.legacy_part(self.objects()?, &key).await?
                    };
                    if let Some(left) = budget {
                        let (part, remaining) = segments::preview_rows(bytes, left).await?;
                        budget = Some(remaining);
                        records.extend(part);
                    } else {
                        records.extend(segments::decode(bytes).await?)
                    }
                }
                _ => return Err(StoreError::Unsupported),
            }
        }
        Ok((records, budget))
    }

    /// Authorized record pages only. Derived exports and worker snapshots
    /// must not republish decrypted records to the legacy object store.
    pub async fn page_records(
        &self,
        workspace: &str,
        reference: &str,
        version: Option<u64>,
    ) -> Result<Option<DatasetRecords>, StoreError> {
        self.read_dataset_records(workspace, reference, version, None, PartRead::Records)
            .await
    }

    /// Bind the reader to the canonical name and keep the resolved ID even
    /// when the request uses an alias or the name is later reused.
    pub async fn page_records_with<'a>(
        &'a self,
        workspace: &str,
        reference: &str,
        version: Option<u64>,
        bind: impl FnOnce(&str) -> Result<std::borrow::Cow<'a, Store>, StoreError>,
    ) -> Result<Option<DatasetRecords>, StoreError> {
        let Some(dataset) = self.dataset(workspace, reference).await? else {
            return Ok(None);
        };
        bind(text(&dataset, "name")?)?
            .read_resolved_records(workspace, dataset, version, None, PartRead::Records)
            .await
    }

    /// The HTTP preview still merges raw parts. Check its working set
    /// before fetching anything, including for single-record lookups.
    pub async fn preview_records(
        &self,
        workspace: &str,
        reference: &str,
        version: Option<u64>,
    ) -> Result<Option<DatasetRecords>, StoreError> {
        self.read_dataset_records(workspace, reference, version, None, PartRead::Preview)
            .await
    }

    pub async fn dataset_records(
        &self,
        workspace: &str,
        reference: &str,
        version: Option<u64>,
    ) -> Result<Option<DatasetRecords>, StoreError> {
        self.read_dataset_records(workspace, reference, version, None, PartRead::Full)
            .await
    }

    /// Validate the pin against the same ID used to read the parts. A
    /// missing version selects the latest data from that same dataset.
    pub async fn snapshot_records(
        &self,
        workspace: &str,
        reference: &str,
        id: &str,
        version: Option<u64>,
    ) -> Result<Option<DatasetRecords>, StoreError> {
        self.read_dataset_records(workspace, reference, version, Some(id), PartRead::Full)
            .await
    }

    async fn read_dataset_records(
        &self,
        workspace: &str,
        reference: &str,
        version: Option<u64>,
        expected_id: Option<&str>,
        mode: PartRead,
    ) -> Result<Option<DatasetRecords>, StoreError> {
        let Some(dataset) = self.dataset(workspace, reference).await? else {
            return Ok(None);
        };
        self.read_resolved_records(workspace, dataset, version, expected_id, mode)
            .await
    }

    async fn read_resolved_records(
        &self,
        workspace: &str,
        dataset: Value,
        version: Option<u64>,
        expected_id: Option<&str>,
        mode: PartRead,
    ) -> Result<Option<DatasetRecords>, StoreError> {
        let id = text(&dataset, "id")?.to_owned();
        if expected_id.is_some_and(|expected| expected != id) {
            return Err(StoreError::DatasetSnapshotMismatch);
        }
        let name = text(&dataset, "name")?.to_owned();
        let ready = dataset["ready_version"]
            .as_u64()
            .ok_or(StoreError::InvalidRecord)?;
        let version = version.unwrap_or(ready);
        if version > ready {
            return Ok(None);
        }
        // Preserve the pool's former snapshot concurrency limit through merge.
        // Wait before loading the part list, without holding a connection.
        let (_read, mut client) = crate::db::watchdog(crate::connection::POOL_TIMEOUT, async {
            let permit = self
                .dataset_read_slots
                .acquire()
                .await
                .map_err(|_| StoreError::Unavailable)?;
            self.db().await.map(|client| (permit, client))
        })
        .await
        .ok_or(StoreError::Unavailable)??;
        let tx = client.transaction().await?;
        if !matches!(mode, PartRead::Full) {
            Self::check_read_size(&tx, &id, version as i32).await?;
        }
        // Ready versions have immutable part references. Release the pool
        // slot before fetching objects or decoding the snapshot.
        let rows = Self::part_rows(&tx, &id, version as i32).await?;
        tx.commit().await?;
        drop(client);

        let (records, _) = self
            .read_part_rows(workspace, rows, mode, &mut AppendIo(None))
            .await?;
        let records = segments::merge(records);
        Ok(Some(DatasetRecords {
            id,
            name,
            version,
            records,
        }))
    }
}

fn records_sha(rows: &[Value]) -> String {
    use sha2::{Digest, Sha256};
    let mut sha = Sha256::new();
    for row in rows {
        sha.update(row.to_string());
        sha.update(b"\n");
    }
    hex::encode(sha.finalize())
}

impl Store {
    /// A ready fold already describes an immutable worker snapshot. Return only
    /// the segment manifest, in bucket and file order, without reading any objects.
    pub async fn folded_plan(
        &self,
        ws: &str,
        id: &str,
        version: u64,
    ) -> Result<Option<Value>, StoreError> {
        let version = i32::try_from(version).map_err(|_| StoreError::NotFound)?;
        let plan=self.db().await?.query_opt(
            "SELECT jsonb_build_object(
                'format','grad.dataset/2','version',v.version,'record_count',v.record_count,
                'bucket_bits',coalesce(b.bucket_bits,d.bucket_bits),
                'base',coalesce((SELECT jsonb_agg(jsonb_build_object(
                     'bucket',f.bucket,'key',f.key,'rows',f.rows,'bytes',f.bytes)
                     ORDER BY f.bucket,f.ordinal)
                    FROM grad_dataset_fold_files f WHERE f.fold_id=b.id),'[]'::jsonb),
                'deltas',coalesce((SELECT jsonb_agg(jsonb_build_object(
                     'bucket',f.bucket,'key',f.key,'rows',f.rows,'bytes',f.bytes)
                     ORDER BY f.bucket,f.ordinal)
                    FROM grad_dataset_fold_files f WHERE f.fold_id=d.id),'[]'::jsonb))
             FROM grad_dataset_versions v JOIN grad_datasets ds ON ds.id=v.dataset_id
             LEFT JOIN grad_dataset_folds b ON b.id=v.base_fold AND b.dataset_id=v.dataset_id AND b.kind='base'
             LEFT JOIN grad_dataset_folds d ON d.id=v.delta_fold AND d.dataset_id=v.dataset_id AND d.kind='delta'
             WHERE ds.workspace_id=$1 AND ds.id=$2 AND v.version=$3 AND v.state='ready'
               AND (v.base_fold IS NOT NULL OR v.delta_fold IS NOT NULL)
               AND v.base_fold IS NOT DISTINCT FROM b.id AND v.delta_fold IS NOT DISTINCT FROM d.id",
            &[&ws,&id,&version]).await?;
        let Some(row) = plan else { return Ok(None) };
        let plan: Value = row.try_get(0)?;
        for field in ["base", "deltas"] {
            for file in plan[field].as_array().ok_or(StoreError::InvalidRecord)? {
                check_dataset_key(self.objects.as_ref(), ws, text(file, "key")?)?;
            }
        }
        Ok(Some(plan))
    }

    pub async fn dataset_plan(
        &self,
        ws: &str,
        id: &str,
        version: u64,
    ) -> Result<Value, StoreError> {
        if let Some(plan) = self.folded_plan(ws, id, version).await? {
            return Ok(plan);
        }
        let ds = self
            .dataset_records(ws, id, Some(version))
            .await?
            .ok_or(StoreError::NotFound)?;
        self.snapshot_plan(ws, &ds.id, version, ds.records).await
    }

    pub async fn label_plan(
        &self,
        ws: &str,
        id: &str,
        version: u64,
        label_id: &str,
    ) -> Result<Value, StoreError> {
        let records = self.label_records(ws, label_id).await?;
        self.snapshot_plan(ws, id, version, records).await
    }

    async fn snapshot_plan(
        &self,
        ws: &str,
        id: &str,
        version: u64,
        records: Vec<Value>,
    ) -> Result<Value, StoreError> {
        let n = records.len();
        let mut base = Vec::new();
        if n > 0 {
            let bytes = tokio::task::spawn_blocking(move || segments::encode_snapshot(&records))
                .await
                .map_err(|_| StoreError::Storage)??;
            let key = format!(
                "ws/{}/datasets/{}/plans/{}.parquet",
                workspace_key(ws),
                id,
                hash(&bytes)
            );
            let size = bytes.len();
            self.objects()?.put(&key, bytes).await?;
            base.push(json!({"bucket":0,"key":key,"rows":n,"bytes":size}));
        }
        Ok(
            json!({"format":"grad.dataset/2","record_count":n,"version":version,"bucket_bits":0,"base":base,"deltas":[]}),
        )
    }
    pub async fn delete_dataset(&self, ws: &str, name: &str) -> Result<bool, StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let Some(row) = tx
            .query_opt(
                "SELECT id FROM grad_datasets WHERE name=$1 AND workspace_id=$2 FOR UPDATE",
                &[&name, &ws],
            )
            .await?
        else {
            return Ok(false);
        };
        let id: &str = row.try_get(0)?;
        // Manual deletion waits for source edits. The cleanup worker skips them.
        // Recheck consumers after the wait in case a sync just queued an import.
        tx.query(
            "SELECT id FROM grad_sources WHERE workspace_id=$1 AND dataset_id=$2 FOR UPDATE",
            &[&ws, &id],
        )
        .await?;
        if !self.remove_dataset(&tx, ws, id, None).await? {
            return Err(StoreError::Conflict);
        }
        tx.commit().await?;
        Ok(true)
    }
    pub async fn versions(&self, ws: &str, name: &str, q: &RunQuery) -> Result<Value, StoreError> {
        let dataset = self.dataset(ws, name).await?.ok_or(StoreError::NotFound)?;
        let id = text(&dataset, "id")?;
        let before = q
            .cursor
            .as_ref()
            .map(|s| {
                s.parse::<i32>()
                    .ok()
                    .filter(|n| *n >= 0)
                    .ok_or(StoreError::InvalidCursor)
            })
            .transpose()?;
        if q.limit == 0 {
            return Err(StoreError::InvalidFilter);
        }
        let limit = q.limit.min(200) as usize;
        let rows = self
            .db()
            .await?
            .query(
                include_str!("versions.sql"),
                &[&id, &before, &((limit + 1) as i64)],
            )
            .await?;
        let data = rows
            .iter()
            .take(limit)
            .map(|row| row.try_get(0))
            .collect::<Result<Vec<Value>, _>>()?;
        let next = (rows.len() > limit).then(|| data[limit - 1]["version"].to_string());
        Ok(json!({"data":data,"next_cursor":next}))
    }
}

// Parquet stores scores as doubles, while JSONL can contain integers.
// Compare other fields exactly, including user-supplied record IDs.
fn same_view_rows(saved: &[Value], expected: &[Value]) -> bool {
    fn normalized(row: &Value) -> Value {
        let mut row = row.clone();
        if let Some(scores) = row.get_mut("scores").and_then(Value::as_object_mut) {
            for score in scores.values_mut() {
                // Never round distinct JSON integers onto the same double.
                if let Some(value) = score.as_i64().filter(|n| n.unsigned_abs() <= 1 << 53) {
                    *score = json!(value as f64);
                }
            }
        }
        row
    }
    saved.len() == expected.len()
        && saved
            .iter()
            .zip(expected)
            .all(|(a, b)| a == b || normalized(a) == normalized(b))
}

#[test]
fn legacy_score_comparison_preserves_record_identity() {
    let source = [json!({"id":"r","scores":{"value":1}})];
    let parquet = [json!({"id":"r","scores":{"value":1.0}})];
    assert!(same_view_rows(&source, &parquet));
    assert!(!same_view_rows(
        &[json!({"scores":{"value":9007199254740992_u64}})],
        &[json!({"scores":{"value":9007199254740993_u64}})]
    ));
    assert!(!same_view_rows(
        &source,
        &[json!({"id":"s","scores":{"value":1.0}})]
    ));
    assert!(!same_view_rows(
        &source,
        &[json!({"id":"r","scores":{"value":0.0}})]
    ));
}

impl Store {
    /// Legacy metadata has no source ID. A replacement dataset with the
    /// same name would postdate the saved view, even at version zero.
    pub async fn legacy_view(
        &self,
        ws: &str,
        name: &str,
        source_id: &str,
        view: &Value,
        records: &[Value],
    ) -> Result<Option<Value>, StoreError> {
        let sql = format!(
            "{DATASET} AND workspace_id=$1 AND name=$2 AND metadata->'view'=$4::jsonb
             AND EXISTS (SELECT 1 FROM grad_datasets src
                         WHERE src.workspace_id=j.workspace_id AND src.id=$3
                         AND src.created_at <= j.created_at)"
        );
        let Some(row) = self
            .db()
            .await?
            .query_opt(&sql, &[&ws, &name, &source_id, &view])
            .await?
        else {
            return Ok(None);
        };
        let saved: Value = row.try_get(0)?;
        let id = text(&saved, "id")?;
        // Asynchronous filters started with a placeholder. The job records
        // both the resolved source ID and the version that published matches.
        let job = self
            .db()
            .await?
            .query_opt(
                r#"SELECT status, payload FROM grad_jobs
               WHERE workspace_id=$1 AND kind='dataset' AND payload->>'op'='filter'
                 AND payload->>'dataset_id'=$2
               ORDER BY created_at DESC, id COLLATE "C" DESC LIMIT 1"#,
                &[&ws, &id],
            )
            .await?;
        let ready = saved["ready_version"]
            .as_u64()
            .ok_or(StoreError::InvalidRecord)?;
        if let Some(job) = job {
            let payload: Value = job.try_get("payload")?;
            // Before jobs recorded result.version, completion and the v2
            // append committed together. Version one was just a placeholder.
            let output = &payload["result"]["version"];
            let version = if output.is_null() {
                Some(2)
            } else {
                output.as_u64()
            };
            let published = job.try_get::<_, &str>("status")? == "completed"
                && payload["params"]["source_dataset_id"] == source_id
                && payload["params"]["version"] == view["version"]
                && version.is_some_and(|v| v > 0 && v <= ready);
            return Ok(published.then_some(saved));
        }
        // Synchronous filters committed the view and its matches together.
        // Early writers skipped the first append entirely for empty results.
        if ready == 0 {
            return Ok((saved["version"] == 0 && records.is_empty()).then_some(saved));
        }
        // A push can copy metadata.view. Verify the original publication
        // for every synchronous view, independent of later appends.
        // Storage outages must abort the request, not create another view.
        match self.preview_records(ws, id, Some(1)).await {
            Ok(Some(ds)) if ds.id == id && same_view_rows(&ds.records, records) => Ok(Some(saved)),
            Ok(_)
            | Err(
                StoreError::PreviewTooLarge
                | StoreError::InvalidPart
                | StoreError::EncryptedDataset
                | StoreError::Unsupported
                | StoreError::NotFound,
            ) => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub async fn save_view(
        &self,
        ws: &str,
        name: &str,
        view: &Value,
        records: &[Value],
    ) -> Result<(bool, Value), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let id = new_id("ds");
        let n=tx.execute("INSERT INTO grad_datasets(id,workspace_id,name,metadata,created_at,updated_at)
            VALUES($1,$2,$3,jsonb_build_object('view',$4::jsonb),now(),now()) ON CONFLICT(workspace_id,name) DO NOTHING",
            &[&id,&ws,&name,&view]).await?;
        let dataset = if n == 0 {
            let value: Value = tx
                .query_one(
                    &format!("{DATASET} AND workspace_id=$1 AND name=$2"),
                    &[&ws, &name],
                )
                .await?
                .try_get(0)?;
            if value["metadata"]["view"] != *view {
                return Err(StoreError::Conflict);
            }
            value
        } else {
            self.append_in(&tx, ws, &id, records, None).await?.0
        };
        tx.commit().await?;
        Ok((n == 1, dataset))
    }

    pub async fn push_records(
        &self,
        ws: &str,
        name: &str,
        records: &[Value],
        metadata: Value,
        key: Option<&str>,
    ) -> Result<Value, StoreError> {
        Ok(self
            .push_batch(ws, name, records, metadata, (key, None))
            .await?
            .0)
    }

    /// Staged files can expire after acceptance. Resolve their retries before reading storage.
    pub async fn replay_push(
        &self,
        ws: &str,
        name: &str,
        key: &str,
        digest: &str,
    ) -> Result<Option<Value>, StoreError> {
        let row=self.db().await?.query_opt(&format!(
            "SELECT p.request_hash, ({DATASET} AND j.id=p.dataset_id)
             FROM grad_dataset_parts p JOIN grad_datasets d ON d.id=p.dataset_id
             WHERE d.workspace_id=$1 AND d.name=$2 AND p.idempotency_key=$3 AND p.request_hash IS NOT NULL"),
            &[&ws,&name,&key]).await?;
        let Some(row) = row else {
            return Ok(None);
        };
        if row.try_get::<_, &str>(0)? != digest {
            return Err(StoreError::IdempotencyReused);
        }
        Ok(Some(row.try_get(1)?))
    }

    /// Input snapshots are created as a single first version. Never append
    /// into a colliding name, even if an ordinary push raced this request.
    pub async fn training_input(
        &self,
        ws: &str,
        digest: &str,
        records: Option<&[Value]>,
    ) -> Result<Option<Value>, StoreError> {
        if !is_digest(digest) {
            return Err(StoreError::InvalidRecord);
        }
        let name = format!("input-{}", &digest[..48]);
        let key = format!("input-{digest}");
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if let Some(records) = records {
            let id = new_id("ds");
            let inserted = tx
                .execute(
                    "INSERT INTO grad_datasets(id,workspace_id,name,metadata,created_at,updated_at)
                VALUES($1,$2,$3,$4,now(),now()) ON CONFLICT(workspace_id,name) DO NOTHING",
                    &[&id, &ws, &name, &json!({"input_sha256":digest})],
                )
                .await?;
            if inserted == 1 {
                let (dataset, _) = self
                    .append_batch(
                        &tx,
                        ws,
                        &id,
                        records,
                        (Some(&key), Some(digest)),
                        Append::Push,
                    )
                    .await?;
                tx.commit().await?;
                return Ok(Some(dataset));
            }
        }
        // Verify the original committed part. A user-editable dataset name
        // or metadata field alone is never evidence of identical contents.
        let row = tx
            .query_opt(
                &format!(
                    "SELECT ({DATASET} AND j.id=d.id), EXISTS(
            SELECT 1 FROM grad_dataset_parts p WHERE p.dataset_id=d.id AND p.version=1
            AND p.idempotency_key=$3 AND p.request_hash=$4)
            FROM grad_datasets d WHERE d.workspace_id=$1 AND d.name=$2"
                ),
                &[&ws, &name, &key, &digest],
            )
            .await?;
        match row {
            Some(row) if row.try_get::<_, bool>(1)? => Ok(Some(row.try_get(0)?)),
            Some(_) => Err(StoreError::Conflict),
            None => Ok(None),
        }
    }

    pub async fn push_batch(
        &self,
        ws: &str,
        name: &str,
        records: &[Value],
        metadata: Value,
        identity: (Option<&str>, Option<&str>),
    ) -> Result<(Value, bool), StoreError> {
        self.push_with_mode(ws, name, records, metadata, identity, Append::Push)
            .await
    }

    /// Trusted Cloud rollout entry point. This decision never comes from client metadata.
    pub async fn push_encrypted_batch(
        &self,
        ws: &str,
        name: &str,
        records: &[Value],
        metadata: Value,
        identity: (Option<&str>, Option<&str>),
    ) -> Result<(Value, bool), StoreError> {
        if self.workspace_objects.is_none() {
            return Err(StoreError::Unavailable);
        }
        self.push_with_mode(ws, name, records, metadata, identity, Append::EncryptedPush)
            .await
    }

    /// Only a trusted Cloud configuration may select this mode. With enrollment
    /// paused, an already encrypted dataset stays writable without admitting a new one.
    pub async fn push_canary_batch(
        &self,
        ws: &str,
        name: &str,
        records: &[Value],
        metadata: Value,
        identity: (Option<&str>, Option<&str>),
        enroll: bool,
    ) -> Result<(Value, bool), StoreError> {
        if self.workspace_objects.is_none() {
            return Err(StoreError::Unavailable);
        }
        self.push_with_mode(
            ws,
            name,
            records,
            metadata,
            identity,
            Append::Canary { enroll },
        )
        .await
    }

    async fn push_with_mode(
        &self,
        ws: &str,
        name: &str,
        records: &[Value],
        metadata: Value,
        identity: (Option<&str>, Option<&str>),
        mode: Append,
    ) -> Result<(Value, bool), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let proposed = new_id("ds");
        let id:String=tx.query_one("INSERT INTO grad_datasets AS d(id,workspace_id,name,metadata,created_at,updated_at)
            VALUES($1,$2,$3,$4,now(),now()) ON CONFLICT(workspace_id,name) DO UPDATE SET name=EXCLUDED.name RETURNING id",
            &[&proposed,&ws,&name,&metadata]).await?.try_get(0)?;
        let mode = if let Append::Canary { enroll } = mode {
            if id == proposed && !enroll {
                return Err(StoreError::Conflict);
            }
            // The upsert holds the row lock. A concurrent creator or a replay
            // against an existing name must never enroll legacy history.
            if id != proposed
                && tx
                    .query_opt(
                        "SELECT FROM grad_dataset_parts WHERE dataset_id=$1 AND version=1
                 AND starts_with(key,'/encrypted/v1/') LIMIT 1",
                        &[&id],
                    )
                    .await?
                    .is_none()
            {
                return Err(StoreError::Conflict);
            }
            Append::EncryptedPush
        } else {
            mode
        };
        let (mut result, outcome) = self
            .append_batch(&tx, ws, &id, records, identity, mode)
            .await?;
        let replayed = outcome == WriteOutcome::Replay;
        if !replayed && metadata.as_object().is_some_and(|m| !m.is_empty()) {
            let (fields, updated) = merge_metadata(&tx, &id, &metadata).await?;
            result["metadata"] = fields;
            result["updated_at"] = updated;
        }
        tx.commit().await?;
        Ok((result, replayed))
    }

    pub async fn create_export(
        &self,
        ws: &str,
        ds: DatasetRecords,
        format: &str,
        include_raw: bool,
    ) -> Result<Value, StoreError> {
        self.db()
            .await?
            .query_opt(
                "SELECT id FROM grad_datasets WHERE workspace_id=$1 AND id=$2",
                &[&ws, &ds.id],
            )
            .await?
            .ok_or(StoreError::NotFound)?;

        let rows = ds.records.len();
        let data = encode_export(ds.records, format, include_raw).await?;
        let id = new_id("djob");
        let key = crate::queue::job_blob(ws, &id, 1, &hash(&data));
        let payload = json!({"op":"export","dataset_id":ds.id,"params":{"source_dataset_id":ds.id,
            "version":ds.version,"format":format,"include_raw":include_raw},
            "result":{"files":[{"key":key,"rows":rows,"bytes":data.len()}]}});
        self.objects()?.put(&key, data).await?;

        // Lock only for publication. If the dataset expired during upload,
        // enqueue this job's unique object instead of publishing a stale export.
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        match lock_input(&tx, ws, &ds.id).await {
            Ok(()) => (),
            Err(StoreError::NotFound) => {
                tx.execute("INSERT INTO grad_content_cleanup(key) VALUES ($1)", &[&key])
                    .await?;
                tx.commit().await?;
                return Err(StoreError::NotFound);
            }
            Err(error) => return Err(error),
        }

        let saved = tx.query(&format!("INSERT INTO grad_jobs(id,workspace_id,kind,status,attempt,max_attempts,payload,created_at,updated_at,finished_at)
            VALUES($1,$2,'dataset','completed',1,1,$3,now(),now(),now()){}", crate::outcomes::returning()),&[&id,&ws,&payload]).await?;
        let finished = crate::outcomes::Finished::read(&saved, crate::outcomes::Failure::JobError)?;
        tx.commit().await?;
        drop(client);
        finished.record();
        self.export(ws, &ds.name, &id)
            .await?
            .ok_or(StoreError::NotFound)
    }
    pub async fn export(
        &self,
        ws: &str,
        name: &str,
        id: &str,
    ) -> Result<Option<Value>, StoreError> {
        let row=self.db().await?.query_opt("SELECT jsonb_build_object('id',j.id,'dataset',d.name,'version',j.payload->'params'->'version',
            'format',j.payload->'params'->'format','include_raw',coalesce(j.payload->'params'->'include_raw','false'),
            'status',j.status,'files',coalesce(j.payload->'result'->'files','[]'),'error',j.last_error,
            'created_at',j.created_at,'finished_at',j.finished_at),j.attempt
            FROM grad_jobs j JOIN grad_datasets d ON d.id=j.payload->>'dataset_id' AND d.workspace_id=j.workspace_id
            WHERE j.id=$1 AND j.workspace_id=$2 AND d.name=$3 AND j.kind='dataset' AND j.payload->>'op'='export'",&[&id,&ws,&name]).await?;
        let Some(row) = row else { return Ok(None) };
        let export: Value = row.try_get(0)?;
        check_export_files(ws, id, row.try_get(1)?, &export["files"])?;
        Ok(Some(export))
    }
}

#[test]
fn dataset_objects_belong_to_the_exact_workspace() {
    let local = crate::Objects::Local(".".into());
    let part = format!("{}/{}.parquet", hash("team/blue"), hash("part"));
    let job = crate::queue::job_blob("team/blue", "job", 1, &hash("part"));
    assert!(check_dataset_key(None, "team/blue", &job).is_ok());
    assert!(check_dataset_key(Some(&local), "team/blue", &part).is_ok());
    assert!(check_dataset_key(None, "team/blue", &part).is_err());
    let jsonl = format!("{}/{}.jsonl.gz", hash("team/blue"), hash("part"));
    assert!(check_dataset_key(Some(&local), "team/blue", &jsonl).is_ok());
    assert!(check_dataset_key(Some(&local), "another", &jsonl).is_err());
    assert!(check_dataset_key(None, "team/blue", &jsonl).is_err());
    assert!(check_dataset_key(Some(&local), "another", &part).is_err());
    for key in [
        "ws/a-b/file",
        "ws/a/../b/file",
        "ws/b/file",
        "ws/a/",
        "uploads/a/file",
    ] {
        assert!(check_dataset_key(Some(&local), "a", key).is_err(), "{key}");
    }
}

#[test]
fn export_files_are_bound_to_the_workspace_job_and_attempt() {
    let key = |ws, id, attempt| crate::queue::job_blob(ws, id, attempt, &hash("data"));
    // Historical remote workers used encodeURIComponent(workspace) and
    // the successful lease attempt. Keep the fixture independent of job_blob.
    let old = format!("ws/team%2Fblue/jobs/djob_1/3/{}", hash("data"));
    assert!(check_export_files("team/blue", "djob_1", 3, &json!([{"key":old}])).is_ok());
    let good = key("a", "export", 2);
    assert!(check_export_files("a", "export", 2, &json!([{"key":good}])).is_ok());
    for bad in [
        key("b", "export", 2),
        key("a", "other", 2),
        key("a", "export", 1),
        format!("{good}/extra"),
        crate::queue::job_blob("a", "export", 2, &"z".repeat(64)),
    ] {
        let files = json!([{"key":good},{"key":bad}]);
        assert!(matches!(
            check_export_files("a", "export", 2, &files),
            Err(StoreError::InvalidRecord)
        ));
    }
}

#[tokio::test]
async fn snapshot_permit_and_checkout_share_one_timeout() {
    use tokio::time::{sleep, Duration, Instant};
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let store = Store::from_pool(crate::connection::pool(&url, 1).unwrap()).unwrap();
    let _client = store.db().await.unwrap();
    let permit = store.dataset_read_slots.try_acquire().unwrap();
    tokio::time::pause();
    let read = || {
        let dataset = json!({"id":"ds_test","name":"example","ready_version":1});
        crate::metrics::recorded(store.read_resolved_records(
            "fixture",
            dataset,
            None,
            None,
            PartRead::Records,
        ))
    };

    // Waiting only for a snapshot permit never touches PostgreSQL.
    let (counts, result) = read().await;
    assert!(matches!(result, Err(StoreError::Unavailable)));
    assert_eq!(counts, (0, 0, 0));

    // The remaining four seconds expire during checkout. Count one DB error.
    let start = Instant::now();
    let ((counts, result), ()) = tokio::join!(read(), async {
        sleep(Duration::from_secs(6)).await;
        drop(permit);
    });
    assert!(matches!(result, Err(StoreError::Unavailable)));
    assert_eq!(counts, (1, 1, 0));
    assert!(start.elapsed() >= crate::connection::POOL_TIMEOUT);
    assert!(start.elapsed() < crate::connection::POOL_TIMEOUT + Duration::from_secs(1));
    assert_eq!(store.dataset_read_slots.available_permits(), 1);
}

#[tokio::test]
async fn legacy_history_read_recognizes_s3_transport_failures_after_retry() {
    use object_store::aws::AmazonS3Builder;
    use std::time::Duration;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let builder = AmazonS3Builder::new()
        .with_access_key_id("fixture")
        .with_secret_access_key("fixture")
        .with_region("us-east-1")
        .with_bucket_name("grad")
        .with_endpoint(format!("http://{addr}"))
        .with_client_options(
            object_store::ClientOptions::new()
                .with_allow_http(true)
                .with_timeout(Duration::from_millis(500)),
        );
    let builder = builder
        .with_proxy_url("http://127.0.0.1:9")
        .with_proxy_excludes("127.0.0.1");
    let accept = || async {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut lines = BufReader::new(&mut socket).lines();
        while lines
            .next_line()
            .await
            .unwrap()
            .is_some_and(|s| !s.is_empty())
        {}
        socket
    };
    #[derive(Debug, Clone, Copy)]
    enum Retry {
        None,
        Stall,
        Disconnect,
    }
    for (encrypted, retry) in [
        (true, Retry::None),
        (false, Retry::None),
        (true, Retry::Stall),
        (true, Retry::Disconnect),
        (false, Retry::Disconnect),
    ] {
        let objects = crate::Objects::s3(
            builder.clone().with_retry(object_store::RetryConfig {
                max_retries: usize::from(!matches!(retry, Retry::None)),
                ..Default::default()
            }),
            None,
        )
        .unwrap();
        // Keep the connection open with one byte still missing.
        let serve = async {
            let mut socket = accept().await;
            socket
                .write_all(
                    concat!(
                        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nETag: \"a\"\r\n",
                        "Last-Modified: Wed, 21 Oct 2015 07:28:00 GMT\r\n\r\nx"
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            // The final GET fails before headers, through the retry wrapper.
            let retry = match retry {
                Retry::None => None,
                Retry::Stall => Some(accept().await),
                Retry::Disconnect => {
                    drop(accept().await);
                    None
                }
            };
            (socket, retry)
        };
        let mut io = AppendIo::for_mode(Append::Push, encrypted);
        let result = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(io.legacy_part(&objects, "ws/team/data.parquet"), serve).0
        })
        .await
        .unwrap();
        if encrypted {
            assert!(matches!(result, Err(StoreError::Unavailable)), "{retry:?}");
        } else {
            assert!(matches!(result, Err(StoreError::Storage)), "{retry:?}");
        }
    }
}

#[tokio::test]
async fn rebuilt_snapshots_keep_the_previous_size_and_key() {
    use parquet::{arrow::ArrowWriter, basic::Compression, file::properties::WriterProperties};
    let rows: Vec<_> = (0..20_000).map(|i| json!({"id":i.to_string()})).collect();
    // Simulate the server that signed the original plan before the upgrade.
    let mut old = Vec::new();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(Default::default()))
        .build();
    let first = segments::columns(&rows[..16_384], false).unwrap();
    let mut writer = ArrowWriter::try_new(&mut old, first.schema(), Some(props)).unwrap();
    writer.write(&first).unwrap();
    writer
        .write(&segments::columns(&rows[16_384..], false).unwrap())
        .unwrap();
    writer.close().unwrap();

    let blobs = tempfile::tempdir().unwrap();
    let store = Store::connect_lazy("postgres://localhost/unused")
        .unwrap()
        .with_blob_dir(blobs.path());
    let plan = store.snapshot_plan("a", "ds", 1, rows).await.unwrap();
    let file = &plan["base"][0];
    assert_eq!(file["bytes"], old.len());
    assert_eq!(
        file["key"],
        format!(
            "ws/{}/datasets/ds/plans/{}.parquet",
            workspace_key("a"),
            hash(&old)
        )
    );
}

#[tokio::test]
async fn stalled_history_operation_is_retryable_even_near_the_budget_limit() {
    let mut budget = AppendIo(Some(std::time::Duration::from_millis(5)));
    assert!(matches!(
        budget
            .wait_with_timeout(
                std::time::Duration::from_millis(10),
                std::future::pending::<Result<(), StoreError>>(),
            )
            .await,
        Err(StoreError::Unavailable)
    ));
}

#[tokio::test]
async fn append_io_charges_only_waits_and_caps_long_histories() {
    use std::time::Duration;
    for (mode, encrypted) in [
        (Append::Inline, false),
        (Append::EvalScores, true),
        (Append::Push, false),
    ] {
        let mut unbounded = AppendIo::for_mode(mode, encrypted);
        unbounded.allow_parts(0..200);
        assert!(unbounded.0.is_none());
    }
    assert_eq!(
        AppendIo::for_mode(Append::Inline, true).0,
        Some(Duration::from_secs(15))
    );
    let mut budget = AppendIo::for_mode(Append::EncryptedPush, true);
    assert_eq!(budget.0, Some(Duration::from_secs(15)));
    budget
        .wait(async {
            tokio::time::sleep(Duration::from_millis(5)).await;
            Ok::<_, StoreError>(())
        })
        .await
        .unwrap();
    let left = budget.0.unwrap();
    assert!(left < Duration::from_secs(15));
    // Work between waits (including decoding, merge and encoding) costs no I/O time.
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(budget.0, Some(left));
    budget.allow_parts(0..200);
    assert_eq!(budget.0, Some(left + Duration::from_secs(20)));
    let mut capped = AppendIo::for_mode(Append::Push, true);
    assert_eq!(capped.0, Some(Duration::from_secs(15)));
    capped.allow_parts(0..usize::MAX);
    assert_eq!(capped.0, Some(Duration::from_secs(45)));
    assert_eq!(capped.legacy_timeout(), Duration::from_secs(45));
    let mut history = AppendIo::for_mode(Append::Push, true);
    assert_eq!(history.legacy_timeout(), Duration::from_secs(15));
    history.allow_parts(0..400);
    let allowance = history.0.unwrap();
    for used in 0..allowance.as_secs() {
        let spent = Duration::from_secs(used);
        history.0 = Some(allowance - spent);
        assert!(history.legacy_timeout() >= allowance - spent);
        assert!(spent + history.legacy_timeout() <= Duration::from_secs(55));
        assert!(spent + workspace_objects::TRANSFER_TIMEOUT <= Duration::from_secs(55));
    }
    // A transfer can time out after the allowance runs out. Its own
    // error must win, even when the remaining budget is only 1 ms.
    budget.0 = Some(Duration::from_millis(1));
    assert!(matches!(
        budget
            .charge(async {
                tokio::time::sleep(Duration::from_millis(10)).await;
                Err::<(), _>(StoreError::Unavailable)
            })
            .await,
        Err(StoreError::Unavailable)
    ));
    // The final read may finish within its own deadline after spending the
    // last millisecond. Its result is still usable.
    let last = budget
        .wait(async {
            tokio::time::sleep(Duration::from_millis(10)).await;
            Ok::<_, StoreError>(42)
        })
        .await
        .unwrap();
    assert_eq!(last, 42);
    assert_eq!(budget.0, Some(Duration::ZERO));
    // Validation is still allowed, but a further history fetch must not start.
    AppendIo::bounded(workspace_objects::TRANSFER_TIMEOUT, async {
        Ok::<_, StoreError>(())
    })
    .await
    .unwrap();
    let mut started = false;
    let next = budget
        .wait(async {
            started = true;
            Ok::<_, StoreError>(())
        })
        .await;
    assert!(matches!(next, Err(StoreError::EncryptedHistoryBudget)));
    assert!(!started);
}
