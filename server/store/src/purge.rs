//! Version destruction is deliberately separate from API maintenance. No
//! caller can supply a key or a version ID to the worker.
use crate::{db::Transaction, maintenance::owned_key, Objects, Store, StoreError};

// Export keys belong to a single job. Staged uploads are reused by digest
// across datasets, so only the age-checked orphan scanner may retire them.
// The normal collector rechecks shared references before hiding anything.
pub(crate) async fn record_deletion(
    tx: &Transaction<'_>,
    ws: &str,
    id: &str,
) -> Result<(), StoreError> {
    tx.execute(
        "INSERT INTO grad_deleted_datasets(id,workspace_id) VALUES ($1,$2)",
        &[&id, &ws],
    )
    .await?;
    tx.execute(
        "INSERT INTO grad_content_cleanup(key)
        SELECT DISTINCT f->>'key' FROM grad_jobs j CROSS JOIN LATERAL
          jsonb_array_elements(CASE WHEN jsonb_typeof(payload#>'{result,files}')='array'
              THEN payload#>'{result,files}' ELSE '[]'::jsonb END) f
        WHERE workspace_id=$1 AND payload->>'dataset_id'=$2 AND kind='dataset'
          AND payload->>'op'='export' AND starts_with(f->>'key','ws/'||$1||'/jobs/'||j.id||'/')
        ON CONFLICT (key) DO UPDATE SET queued_at=now(),orphan_before=NULL,missing_since=NULL",
        &[&ws, &id],
    )
    .await?;
    Ok(())
}

pub(crate) async fn eligible(tx: &Transaction<'_>, key: &str) -> Result<bool, StoreError> {
    if !owned_key(key) {
        return Ok(false);
    }
    let parts: Vec<_> = key.split('/').collect();
    let (ws, id, query) = match parts.as_slice() {
        ["ws", ws, "datasets", id, ..] => (
            *ws,
            *id,
            "SELECT FROM grad_deleted_datasets WHERE workspace_id=$1 AND id=$2",
        ),
        ["evals", ws, id, "trajectories", _] => (
            *ws,
            *id,
            "SELECT FROM grad_evals e JOIN grad_jobs j USING(id)
                  WHERE j.workspace_id=$1 AND j.id=$2 AND j.kind='eval' AND e.outputs_expired",
        ),
        ["ws", ws, "jobs", id, _, _] => {
            if uuid::Uuid::parse_str(ws).is_err() {
                return Ok(false);
            }
            // PostgreSQL checks column grants even on unreachable OR branches.
            // Keep the original ownership check for pre-encryption roles.
            let staging = if tx.query_one(LINEAGE_ACCESS, &[]).await?.get::<_, bool>(0) {
                ENCRYPTED_STAGING
            } else {
                ""
            };
            let query = format!(
                "SELECT FROM grad_jobs j
                 WHERE workspace_id=$1 AND id=$2
                   AND ((finished_at IS NOT NULL AND kind IN ('dataset','import'))
                     OR (kind='train' AND EXISTS (
                       SELECT FROM grad_artifacts WHERE workspace_id=$1 AND run_id=$2
                         AND storage_key=$3 AND kind='checkpoint' AND expired_at IS NOT NULL
                         AND NOT best AND NOT final))
                     {staging})
                   AND NOT EXISTS (SELECT FROM grad_artifacts WHERE storage_key=$3 AND
                     (kind <> 'checkpoint' OR best OR final OR expired_at IS NULL))"
            );
            return Ok(tx.query_opt(&query, &[ws, id, &key]).await?.is_some());
        }
        ["media", ws, sha] => (
            *ws,
            *sha,
            "SELECT FROM grad_deleted_media WHERE workspace_id=$1 AND sha256=$2",
        ),
        // A presigned PUT can race the staging sweeper's HEAD and DELETE.
        // A subsequent marker is never proof that every upload was stale.
        ["uploads", ..] => return Ok(false),
        _ => return Ok(false),
    };
    Ok(uuid::Uuid::parse_str(ws).is_ok() && tx.query_opt(query, &[&ws, &id]).await?.is_some())
}

const LINEAGE_ACCESS: &str = "SELECT has_column_privilege('grad_artifacts','attempt','SELECT')
    AND has_column_privilege('grad_artifacts','trainer_id','SELECT')";

// A separate encrypted version owns the bytes. Match only the exact
// attempt and digest, using the checkpoint and live release partial indexes.
const ENCRYPTED_STAGING: &str = "
    OR (kind='trainer' AND (EXISTS (
      SELECT FROM grad_artifacts WHERE workspace_id=$1 AND trainer_id=$2 AND kind='checkpoint'
        AND attempt::text=split_part($3,'/',5) AND sha256=split_part($3,'/',6)
        AND starts_with(storage_key,'/encrypted/v1/'))
    OR EXISTS (
      SELECT FROM grad_artifacts WHERE workspace_id=$1 AND trainer_id=$2 AND kind='release'
        AND expired_at IS NULL AND attempt::text=split_part($3,'/',5) AND sha256=split_part($3,'/',6)
        AND starts_with(storage_key,'/encrypted/v1/'))))
    OR (kind='train' AND EXISTS (
      SELECT FROM grad_artifacts WHERE workspace_id=$1 AND run_id=$2 AND kind='checkpoint'
        AND attempt::text=split_part($3,'/',5) AND sha256=split_part($3,'/',6)
        AND starts_with(storage_key,'/encrypted/v1/')))";

// If the purge role has not been upgraded, retain trainer and encrypted
// staging intents rather than discarding them as ineligible on rollback.
pub(crate) const LEGACY_DEFER: &str = "EXISTS (
    SELECT FROM grad_jobs j WHERE split_part(p.key,'/',3)='jobs'
      AND j.id=split_part(p.key,'/',4) AND j.workspace_id=split_part(p.key,'/',2)
      AND (j.kind='trainer' OR (j.kind='train' AND (j.finished_at IS NULL
        OR EXISTS (SELECT FROM grad_artifacts a
          WHERE a.workspace_id=j.workspace_id AND a.run_id=j.id AND a.kind='checkpoint'
            AND starts_with(a.storage_key,'/encrypted/v1/') AND a.sha256=split_part(p.key,'/',6)))))
)";

// Use the same gate for the circuit breaker and the locked recheck. A run
// waiting for secure resume has no worker. Its exact published checkpoint
// staging upload is disposable, but every other job key must still wait.
const DEFER_UNFINISHED: &str = r#"EXISTS (
    SELECT FROM grad_jobs j WHERE split_part(p.key,'/',3)='jobs'
      AND j.id=split_part(p.key,'/',4) AND j.workspace_id=split_part(p.key,'/',2)
      AND j.kind IN ('train','trainer') AND j.finished_at IS NULL
      AND NOT (j.kind='train' AND j.status='queued' AND j.payload @> '{"encrypted_resume":true}'
        AND EXISTS (SELECT FROM grad_artifacts a
          WHERE a.workspace_id=j.workspace_id AND a.run_id=j.id AND a.kind='checkpoint'
            AND starts_with(a.storage_key,'/encrypted/v1/')
            AND p.key='ws/'||a.workspace_id||'/jobs/'||a.run_id||'/'||a.attempt::text||'/'||a.sha256)
        AND NOT EXISTS (SELECT FROM grad_artifacts WHERE storage_key=p.key
          AND (kind<>'checkpoint' OR best OR final OR expired_at IS NULL)))
)"#;

impl Store {
    /// One bounded invocation, scheduled independently of the API.
    pub async fn purge_versions(&self) -> Result<(), StoreError> {
        let limit = match std::env::var("GRAD_VERSION_PURGE_QUEUE_LIMIT") {
            Ok(raw) => raw.parse().map_err(|_| StoreError::Configuration)?,
            Err(std::env::VarError::NotPresent) => 1000,
            Err(_) => return Err(StoreError::Configuration),
        };
        self.purge_versions_with_limit(limit).await
    }

    pub(crate) async fn purge_versions_with_limit(&self, limit: i64) -> Result<(), StoreError> {
        if !(1..=100_000).contains(&limit) {
            return Err(StoreError::Configuration);
        }
        let Objects::S3(s3) = self.objects()? else {
            return Err(StoreError::Configuration);
        };
        let mut client = self.db().await?;
        let defer = if client
            .query_one(LINEAGE_ACCESS, &[])
            .await?
            .get::<_, bool>(0)
        {
            DEFER_UNFINISHED
        } else {
            LEGACY_DEFER
        };
        // A spike requires operator investigation. Never drain it in small
        // batches that would silently defeat the circuit breaker.
        let rows = client
            .query(
                // Holds for an unfinished run cannot be processed yet. Keep
                // them durable without charging them to the safety limit.
                &format!(
                    "SELECT key,retry_at<=now(),bucket,count(*) OVER () FROM (
                 SELECT key,retry_at,bucket FROM grad_version_purge p
                 WHERE NOT {defer} ORDER BY retry_at LIMIT $1
                 ) candidates ORDER BY retry_at LIMIT 32"
                ),
                &[&(limit + 1)],
            )
            .await?;
        if rows.first().is_some_and(|row| row.get::<_, i64>(3) > limit) {
            eprintln!("version_purge paused: queue exceeds {limit} keys outside unfinished runs");
            return Err(StoreError::Configuration);
        }
        let mut failed = false;
        for row in &rows {
            if !row.get::<_, bool>(1) {
                break;
            }
            let key: &str = row.get(0);
            let bucket: &str = row.get(2);
            if bucket != s3.bucket {
                eprintln!(
                    "version_purge bucket mismatch key_sha256={}",
                    crate::blobs::hash(key)
                );
                failed = true;
                client.execute("UPDATE grad_version_purge SET retry_at=now()+interval '5 minutes' WHERE key=$1 AND bucket=$2",&[&key,&bucket]).await?;
                continue;
            }
            let tx = client.transaction().await?;
            if !tx.query_one("SELECT pg_try_advisory_xact_lock(hashtextextended($1,0))",
                &[&format!("blob:{key}")]).await?.get::<_,bool>(0)
                || tx.query_opt("SELECT FROM grad_version_purge WHERE key=$1 AND bucket=$2 AND retry_at<=now() FOR UPDATE SKIP LOCKED",&[&key,&bucket]).await?.is_none() {
                continue;
            }
            // Older attempts can expire while the next attempt is running.
            // Keep the intent until the run finishes, without treating it as a failure.
            if tx
                .execute(
                    &format!(
                        "UPDATE grad_version_purge p SET retry_at=now()+interval '5 minutes'
                         WHERE key=$1 AND bucket=$2 AND {defer}"
                    ),
                    &[&key, &bucket],
                )
                .await?
                > 0
            {
                tx.commit().await?;
                continue;
            }
            let digest = crate::blobs::hash(key);
            if !eligible(&tx, key).await? {
                eprintln!("version_purge ineligible key_sha256={digest}");
            } else {
                use crate::objects::PurgeOutcome;
                let referenced = tx
                    .query_one(include_str!("referenced.sql"), &[&key])
                    .await?
                    .get::<_, bool>(0);
                match s3.purge_hidden(key, referenced).await {
                    Ok(PurgeOutcome::Verified) => {
                        eprintln!("version_purge verified key_sha256={digest}")
                    }
                    Ok(PurgeOutcome::Replaced) => {
                        eprintln!("version_purge replaced key_sha256={digest}")
                    }
                    Ok(PurgeOutcome::More) => {
                        tx.execute("UPDATE grad_version_purge SET retry_at=now() WHERE key=$1 AND bucket=$2",&[&key,&bucket]).await?;
                        tx.commit().await?;
                        eprintln!("version_purge partial key_sha256={digest}");
                        continue;
                    }
                    deferred => {
                        // A reference alone does not prove a new version exists.
                        // Holds can be transient, so preserve the hidden deletion.
                        tx.execute("UPDATE grad_version_purge SET retry_at=now()+interval '5 minutes' WHERE key=$1 AND bucket=$2",&[&key,&bucket]).await?;
                        tx.commit().await?;
                        if matches!(deferred, Ok(PurgeOutcome::NullVersion)) {
                            failed = true;
                            eprintln!("version_purge operator required for null version key_sha256={digest}");
                        } else if deferred.is_err() {
                            failed = true;
                            eprintln!("version_purge deferred key_sha256={digest}");
                        } else {
                            eprintln!("version_purge referenced key_sha256={digest}");
                        }
                        continue;
                    }
                }
            }
            tx.execute(
                "DELETE FROM grad_version_purge WHERE key=$1 AND bucket=$2",
                &[&key, &bucket],
            )
            .await?;
            tx.commit().await?;
        }
        if failed {
            return Err(StoreError::Storage);
        }
        Ok(())
    }
}
