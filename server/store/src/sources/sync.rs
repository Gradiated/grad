use super::*;
use crate::db::Transaction;

// Callers already own the source row. New syncs pin the dataset before
// enqueueing. During completion the old import remains an active dataset
// consumer to other transactions until its replacement commits.
async fn enqueue(
    tx: &Transaction<'_>,
    ws: &str,
    id: &str,
    mut spec: Value,
    max_attempts: i32,
) -> Result<String> {
    let source=tx.query_one("SELECT j.provider,j.dataset_id,d.name,j.pending_full FROM grad_sources j JOIN grad_datasets d ON d.id=j.dataset_id
        WHERE j.workspace_id=$1 AND j.id=$2 AND d.workspace_id=$1",&[&ws,&id]).await?;
    if Store::inline_only(tx, source.try_get(1)?).await? {
        return Err(StoreError::EncryptedDataset);
    }
    let explicit =
        spec.get("from").is_some() || spec["replay"] == true || spec.get("manifest").is_some();
    let full = spec["full"] == true || !explicit && source.try_get::<_, bool>(3)?;
    spec["kind"] = json!("provider");
    spec["provider"] = json!(source.try_get::<_, &str>(0)?);
    spec["source_id"] = json!(id);
    spec["full"] = json!(full);
    let payload = json!({"dataset_id":source.try_get::<_,&str>(1)?,"dataset":source.try_get::<_,&str>(2)?,"source":spec,"connector":"auto"});
    let job = new_id("imp");
    tx.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
        VALUES($1,$2,'import','queued',$4,$3,now(),now())",&[&job,&ws,&payload,&max_attempts]).await?;
    tx.execute("UPDATE grad_sources SET sync_job_id=$2,pending_full=pending_full AND NOT $3,updated_at=now() WHERE id=$1",&[&id,&job,&full]).await?;
    Ok(job)
}

// A blocked follow-up must not roll back the completed import or the
// scheduler's other sources. Manual syncs return the error to the caller.
async fn enqueue_or_pause(
    tx: &Transaction<'_>,
    ws: &str,
    id: &str,
    spec: Value,
    max_attempts: i32,
) -> Result<Option<String>> {
    match enqueue(tx, ws, id, spec, max_attempts).await {
        Err(StoreError::EncryptedDataset) => {
            tx.execute(
                "UPDATE grad_sources SET status='paused',
                 paused_reason='Encrypted dataset does not support source sync',
                 next_sync_at=NULL, updated_at=now() WHERE id=$1",
                &[&id],
            )
            .await?;
            Ok(None)
        }
        result => result.map(Some),
    }
}

// Match deletion and import publication by locking the dataset first.
// Retention can rebind the source and delete its old dataset while we wait.
// Retry once with a fresh READ COMMITTED snapshot before reporting a miss.
async fn lock_sync_source(
    tx: &Transaction<'_>,
    ws: &str,
    id: &str,
) -> Result<crate::tokio_postgres::Row> {
    for _ in 0..2 {
        let Some(dataset) = tx
            .query_opt(
                "SELECT d.id FROM grad_datasets d JOIN grad_sources j ON j.dataset_id=d.id
                 WHERE d.workspace_id=$1 AND j.workspace_id=$1 AND j.id=$2 FOR KEY SHARE OF d",
                &[&ws, &id],
            )
            .await?
        else {
            continue;
        };
        if let Some(source) = tx
            .query_opt(
                "SELECT sync_job_id, status, schedule FROM grad_sources
                 WHERE workspace_id=$1 AND id=$2 AND dataset_id=$3 FOR UPDATE",
                &[&ws, &id, &dataset.try_get::<_, &str>(0)?],
            )
            .await?
        {
            return Ok(source);
        }
    }
    tx.query_opt(
        "SELECT FROM grad_sources j JOIN grad_datasets d ON d.id=j.dataset_id
         WHERE j.workspace_id=$1 AND j.id=$2 AND d.workspace_id=$1",
        &[&ws, &id],
    )
    .await?
    .ok_or(StoreError::NotFound)?;
    Err(StoreError::Conflict)
}

struct SyncJob {
    id: String,
    active: bool,
    full: bool,
    retry_after: Option<i32>,
}

// Read the job in a separate statement after locking the source. A join in
// the locking statement can see the updated source but miss a job inserted
// by the transaction we just waited for.
async fn current_sync(
    tx: &Transaction<'_>,
    job_id: Option<&str>,
    cooldown: i32,
) -> Result<Option<SyncJob>> {
    let Some(id) = job_id else {
        return Ok(None);
    };
    let row = tx
        .query_opt(
            "SELECT status IN ('queued','running'), payload->'source'->>'full',
                ceil(extract(epoch FROM created_at + make_interval(secs=>$2::int) - now()))::int
             FROM grad_jobs WHERE id=$1",
            &[&id, &cooldown],
        )
        .await?;
    let Some(row) = row else {
        return Ok(None);
    };
    let active = row.try_get(0)?;
    let seconds: i32 = row.try_get(2)?;
    Ok(Some(SyncJob {
        id: id.into(),
        active,
        full: row.try_get::<_, Option<&str>>(1)? == Some("true"),
        retry_after: (!active && seconds > 0).then_some(seconds),
    }))
}

impl Store {
    pub async fn schedule_sources(&self) -> Result<()> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let due = tx
            .query(
                "SELECT j.id, j.workspace_id, j.schedule, j.sync_job_id FROM grad_sources j
             JOIN grad_datasets d ON d.id=j.dataset_id AND d.workspace_id=j.workspace_id
             WHERE j.status='active' AND j.schedule IS NOT NULL AND j.next_sync_at<=now()
             ORDER BY j.next_sync_at LIMIT 50
             FOR KEY SHARE OF d SKIP LOCKED FOR UPDATE OF j SKIP LOCKED",
                &[],
            )
            .await?;
        for row in due {
            let id: &str = row.try_get(0)?;
            let Ok(next) = next_fire(row.try_get(2)?) else {
                tx.execute("UPDATE grad_sources SET status='paused',paused_reason='Invalid schedule',next_sync_at=NULL WHERE id=$1",&[&id]).await?;
                continue;
            };
            if !current_sync(&tx, row.try_get(3)?, 0)
                .await?
                .is_some_and(|job| job.active)
                && enqueue_or_pause(
                    &tx,
                    row.try_get(1)?,
                    id,
                    json!({"scheduled":true}),
                    self.policy.max_attempts,
                )
                .await?
                .is_none()
            {
                continue;
            }
            tx.execute("UPDATE grad_sources SET next_sync_at=$2::text::timestamptz,updated_at=now() WHERE id=$1",&[&id,&next]).await?;
        }
        tx.commit().await?;
        Ok(())
    }
    pub async fn sync_source(&self, ws: &str, id: &str, options: Value) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let cooldown = std::env::var("SOURCE_SYNC_INTERVAL_SECONDS")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .filter(|n| (0..=3600).contains(n))
            .unwrap_or(60);
        let source = lock_sync_source(&tx, ws, id).await?;
        let current = current_sync(&tx, source.try_get(0)?, cooldown).await?;
        let explicit = options.get("from").is_some()
            || options["replay"] == true
            || options.get("manifest").is_some();
        let (job, disposition, retry) = if let Some(job) =
            current.filter(|job| job.active || job.retry_after.is_some())
        {
            if explicit {
                return Err(StoreError::Conflict);
            }
            if job.active && options["full"] == true && !job.full {
                tx.execute(
                    "UPDATE grad_sources SET pending_full=true,updated_at=now() WHERE id=$1",
                    &[&id],
                )
                .await?;
            }
            (
                job.id,
                if job.active { "active" } else { "reused" },
                job.retry_after,
            )
        } else {
            if source.try_get::<_, &str>(1)? == "paused" {
                let next = source
                    .try_get::<_, Option<&str>>(2)?
                    .map(next_fire)
                    .transpose()?;
                tx.execute("UPDATE grad_sources SET status='active',paused_reason=NULL,consecutive_failures=0,next_sync_at=$2::text::timestamptz WHERE id=$1",&[&id,&next]).await?;
            }
            (
                enqueue(&tx, ws, id, options, self.policy.max_attempts).await?,
                "queued",
                None,
            )
        };
        tx.commit().await?;
        drop(client);
        let mut public = self
            .import_record(ws, &job, false)
            .await?
            .ok_or(StoreError::NotFound)?;
        public["sync_request"] = json!({"disposition":disposition,"retry_after_seconds":retry});
        Ok(public)
    }
    pub async fn source_records(
        &self,
        ws: &str,
        job: &str,
        version: u64,
        ids: Option<&std::collections::BTreeSet<&str>>,
    ) -> Result<Vec<Value>> {
        let source = self.source_worker_spec(ws, job).await?;
        let dataset = text(&source, "dataset_id")?;
        if version
            > source["dataset_version"]
                .as_u64()
                .ok_or(StoreError::InvalidRecord)?
        {
            return Err(StoreError::Conflict);
        }
        if let Some(ids) = ids {
            if ids.is_empty() {
                return Ok(Vec::new());
            }
            if let Some(plan) = self.folded_plan(ws, dataset, version).await? {
                let bits = plan["bucket_bits"]
                    .as_u64()
                    .ok_or(StoreError::InvalidRecord)?;
                let wanted = ids
                    .iter()
                    .map(|id| crate::segments::bucket_for_id(id, bits))
                    .collect::<std::collections::BTreeSet<_>>();
                let mut rows = Vec::new();
                let mut left = 32 * 1024 * 1024;
                for group in ["base", "deltas"] {
                    for f in plan[group].as_array().ok_or(StoreError::InvalidRecord)? {
                        if !f["bucket"].as_u64().is_some_and(|b| wanted.contains(&b)) {
                            continue;
                        }
                        let (batch, remaining) = crate::segments::matching_records(
                            self.objects()?,
                            text(f, "key")?,
                            ids,
                            false,
                            left,
                        )
                        .await?;
                        left = remaining;
                        rows.extend(batch);
                    }
                }
                return Ok(crate::segments::merge_for_source(rows));
            }
        }
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        // A ready inline append has no exact-version manifest. Filter each
        // raw part before retaining rows, preserving sequence within the part.
        if let Some(ids) = ids {
            let parts = tx
                .query(
                    "SELECT key,format,resets FROM grad_dataset_parts
                WHERE dataset_id=$1 AND version<=$2 ORDER BY version,batch,id",
                    &[&dataset, &(version as i32)],
                )
                .await?;
            let start = parts
                .iter()
                .rposition(|r| r.get::<_, bool>(2))
                .unwrap_or_default();
            let active = &parts[start..];
            if active.iter().all(|r| r.get::<_, &str>(1) == "parquet") {
                tx.commit().await?;
                drop(client);
                let mut rows = Vec::new();
                let mut left = 32 * 1024 * 1024;
                for part in active {
                    if let Some(key) = part.try_get::<_, Option<&str>>(0)? {
                        if key.starts_with("/encrypted/") {
                            return Err(StoreError::EncryptedDataset);
                        }
                        crate::datasets::check_dataset_key(self.objects.as_ref(), ws, key)?;
                        let (batch, remaining) = crate::segments::matching_records(
                            self.objects()?,
                            key,
                            ids,
                            true,
                            left,
                        )
                        .await?;
                        rows.extend(batch);
                        left = remaining;
                    }
                }
                return Ok(crate::segments::merge_for_source(rows));
            }
        }
        Self::check_read_size(&tx, dataset, version as i32).await?;
        let rows = self
            .read_parts_for_version(
                &tx,
                ws,
                dataset,
                version as i32,
                crate::datasets::PartRead::Preview,
            )
            .await?;
        tx.commit().await?;
        Ok(crate::segments::merge_for_source(rows))
    }
    pub async fn source_worker_spec(&self, ws: &str, job: &str) -> Result<Value> {
        let row=self.db().await?.query_opt("SELECT j.payload->'source'||jsonb_build_object(
            'dataset_id',s.dataset_id,'dataset_version',coalesce(j.payload->'source_version',to_jsonb(d.ready_version)),'integration_id',s.integration_id,
            'project_scope',coalesce(s.integration_id,s.workspace_id),'project',s.project,'filters',s.filters,
            'sample_rate',s.sample_rate,'max_records',least(s.max_records_per_sync,CASE WHEN s.max_records_per_day IS NOT NULL THEN
                greatest(0,s.max_records_per_day-CASE WHEN s.records_day=(now() AT TIME ZONE 'UTC')::date::text THEN s.records_today ELSE 0 END) END),
            'watermark',s.watermark,'reconciliation_seconds',CASE WHEN s.provider IN ('braintrust','gradiated') THEN 0 ELSE 3600 END)
            FROM grad_jobs j JOIN grad_sources s ON s.sync_job_id=j.id JOIN grad_datasets d ON d.id=s.dataset_id
            WHERE j.workspace_id=$1 AND j.id=$2 AND j.status='running' AND j.kind='import' AND j.payload->'source'->>'kind'='provider'
            AND s.workspace_id=j.workspace_id AND d.workspace_id=s.workspace_id AND s.id=j.payload->'source'->>'source_id'",
            &[&ws,&job]).await?.ok_or(StoreError::NotFound)?;
        let mut spec: Value = row.try_get(0)?;
        if spec["full"] == true {
            spec["merge_watermark"] = spec["watermark"].take();
        }
        Ok(spec)
    }
}

pub(crate) async fn finish_sync(
    tx: &Transaction<'_>,
    ws: &str,
    job: &str,
    payload: &Value,
    req: &Value,
    status: &str,
    max_attempts: i32,
) -> Result<()> {
    let source = &payload["source"];
    if source["kind"] != "provider" || status == "queued" {
        return Ok(());
    }
    let id = text(source, "source_id")?;
    let Some(row)=tx.query_opt("SELECT pending_full,schedule,consecutive_failures FROM grad_sources WHERE workspace_id=$1 AND id=$2 AND sync_job_id=$3 FOR UPDATE",
        &[&ws,&id,&job]).await?else{return Ok(())};
    let schedule = row
        .try_get::<_, Option<&str>>(1)?
        .map(next_fire)
        .transpose()?;
    if status == "completed" {
        let summary = &req["import_summary"];
        let traces = summary["traces"]
            .as_i64()
            .unwrap_or(0)
            .clamp(0, 1_000_000_000);
        let watermark = summary.get("watermark").filter(|v| v.is_object());
        tx.execute("UPDATE grad_sources SET last_synced_at=now(),watermark=coalesce($2,watermark),
             records_today=least(2147483647,$3::bigint+CASE WHEN records_day=(now() AT TIME ZONE 'UTC')::date::text THEN records_today ELSE 0 END),
             records_day=(now() AT TIME ZONE 'UTC')::date::text,last_error=NULL,last_error_at=NULL,
             next_sync_at=CASE WHEN consecutive_failures>0 THEN $4::text::timestamptz ELSE next_sync_at END,
             consecutive_failures=0,updated_at=now() WHERE id=$1",&[&id,&watermark,&traces,&schedule]).await?;
        if summary["sync"]["has_more"] == true && summary["sync"]["capped_rows"] == 0 {
            if let Some(next) = enqueue_or_pause(tx, ws, id, source.clone(), max_attempts).await? {
                tx.execute("UPDATE grad_jobs SET payload=payload||'{\"continuation\":true}'::jsonb WHERE id=$1",&[&next]).await?;
            }
            return Ok(());
        }
    } else if req["error_code"] == "dataset_input" && row.try_get::<_, bool>(0)? {
        tx.execute("UPDATE grad_sources SET last_error=$2,last_error_at=now(),updated_at=now() WHERE id=$1",
            &[&id,&req["error"].as_str()]).await?;
        // A requested full sync may replace the legacy input. Fall through
        // to the normal pending_full enqueue without penalizing the source.
    } else if req["status"] == "abandoned" && req["error_code"] == "source_dataset_busy" {
        // Exhausting retries due to competing writes must not pause a healthy source.
        tx.execute(
            "UPDATE grad_sources SET last_error='Dataset changed during sync',last_error_at=now(),
            pending_full=pending_full OR $2,updated_at=now() WHERE id=$1",
            &[&id, &(source["full"] == true)],
        )
        .await?;
        // Preserve a full sync explicitly requested during this attempt.
        // The common tail enqueues it once, without retrying this attempt.
    } else {
        let failures = row.try_get::<_, i32>(2)? + 1;
        let paused = failures >= 10;
        let seconds = (60_i32 << failures.min(6)).min(3600);
        tx.execute("UPDATE grad_sources SET last_error=$2,last_error_at=now(),consecutive_failures=$3,status=CASE WHEN $4 THEN 'paused' ELSE status END,
            paused_reason=CASE WHEN $4 THEN 'Repeated source failures' END,
            next_sync_at=CASE WHEN NOT $4 AND schedule IS NOT NULL THEN greatest(next_sync_at,now()+make_interval(secs=>$5::int)) END,
            updated_at=now() WHERE id=$1",&[&id,&req["error"].as_str().unwrap_or("Source sync failed"),&failures,&paused,&seconds]).await?;
        if paused {
            return Ok(());
        }
    }
    if row.try_get::<_, bool>(0)? {
        enqueue_or_pause(tx, ws, id, json!({"full":true}), max_attempts).await?;
    }
    Ok(())
}
