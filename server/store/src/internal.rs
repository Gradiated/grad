//! Lease-bound worker credentials. Only the digest of a lease token reaches storage.
use crate::db::Transaction;
use crate::{Store, StoreError};

pub fn worker_key(issuer: &str, host: &str, lease: &str) -> String {
    let label = issuer.strip_prefix("orchestrator:").unwrap_or(issuer);
    format!("lease:{label}/{host}/{lease}")
}

// A grant can be rotated. Serialize issuance with retirement even when a
// concurrent INSERT would be invisible to row locks on the existing tokens.
async fn lock_grants(tx: &Transaction<'_>, issuer: &str, lease: &str) -> Result<(), StoreError> {
    tx.query_one(
        "SELECT pg_advisory_xact_lock(72419034,hashtext($1::text || '/' || $2::text))",
        &[&issuer, &lease],
    )
    .await?;
    Ok(())
}

pub(crate) async fn lock_claim(tx: &Transaction<'_>, key: &str) -> Result<bool, StoreError> {
    let Some(parts) = key.strip_prefix("lease:") else {
        return Ok(true);
    };
    let mut fields = parts.split('/');
    let (Some(label), Some(host), Some(lease), None) =
        (fields.next(), fields.next(), fields.next(), fields.next())
    else {
        return Err(StoreError::InvalidFilter);
    };
    let issuer = format!("orchestrator:{label}");
    // Hold the grant through the job commit. A retire request either sees
    // the committed job or prevents this claim, including after authentication.
    Ok(tx
        .query_opt(
            "SELECT 1 FROM grad_worker_tokens WHERE created_by=$1 AND host_id=$2
        AND lease_id=$3 AND revoked_at IS NULL AND expires_at>now() LIMIT 1 FOR SHARE",
            &[&issuer, &host, &lease],
        )
        .await?
        .is_some())
}

pub struct Grant {
    pub issuer: String,
    pub lease: String,
    pub host: String,
    pub kinds: Vec<String>,
    pub gpu_memory_gb: Option<f64>,
}

impl Store {
    pub async fn issue_worker_token(
        &self,
        digest: &str,
        grant: &Grant,
        expires_at: &str,
    ) -> Result<(), StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        lock_grants(&tx, &grant.issuer, &grant.lease).await?;
        if tx
            .query_opt(
                "SELECT 1 FROM grad_worker_tokens WHERE created_by=$1 AND lease_id=$2
            AND host_id=$3 AND retired_at IS NOT NULL LIMIT 1",
                &[&grant.issuer, &grant.lease, &grant.host],
            )
            .await?
            .is_some()
        {
            return Err(StoreError::Conflict);
        }
        tx.execute(
            "INSERT INTO grad_worker_tokens(token_sha256,created_by,lease_id,host_id,kinds,gpu_memory_gb,expires_at,created_at)
            VALUES($1,$2,$3,$4,$5,$6,$7::text::timestamptz,now())",
            &[&digest,&grant.issuer,&grant.lease,&grant.host,&grant.kinds,&grant.gpu_memory_gb,&expires_at]).await?;
        tx.commit().await?;
        Ok(())
    }

    pub async fn retire_idle_trainer(
        &self,
        issuer: &str,
        host: &str,
        lease: &str,
    ) -> Result<bool, StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        lock_grants(&tx, issuer, lease).await?;
        // Even a revoked or expired grant may have authenticated a claim
        // before retirement began. Only the two training paths lock grants.
        let grants = tx
            .query(
                "SELECT kinds <@ ARRAY['train','trainer']::text[]
            FROM grad_worker_tokens WHERE created_by=$1 AND lease_id=$2 AND host_id=$3 FOR UPDATE",
                &[&issuer, &lease, &host],
            )
            .await?;
        if grants.is_empty() || grants.iter().any(|r| !r.get::<_, bool>(0)) {
            return Ok(false);
        }
        // An expired deadline is not a handoff. A concurrent heartbeat may
        // still commit. Wait for completion or reclamation to clear ownership.
        let key = worker_key(issuer, host, lease);
        if tx
            .query_opt(
                "SELECT 1 FROM grad_jobs WHERE worker_key=$1 AND worker_id IS NOT NULL AND status IN ('running','cancelled') LIMIT 1",
                &[&key],
            )
            .await?
            .is_some()
        {
            return Ok(false);
        }
        tx.execute(
            "UPDATE grad_worker_tokens SET revoked_at=coalesce(revoked_at,now()),retired_at=now()
            WHERE created_by=$1 AND lease_id=$2 AND host_id=$3 AND retired_at IS NULL",
            &[&issuer, &lease, &host],
        )
        .await?;
        tx.commit().await?;
        Ok(true)
    }

    /// Routing hint for local Cloud uploads, never authorization to claim work.
    pub async fn has_live_import_lease(&self, issuers: &[String]) -> Result<bool, StoreError> {
        Ok(self
            .db()
            .await?
            .query_opt(
                "SELECT 1 FROM grad_worker_tokens
             WHERE created_by = ANY($1) AND revoked_at IS NULL AND expires_at > now()
               AND 'import' = ANY(kinds) AND NOT (kinds && ARRAY['train', 'trainer']::text[])
             LIMIT 1",
                &[&issuers],
            )
            .await?
            .is_some())
    }

    pub async fn worker_grant(&self, digest: &str) -> Result<Option<Grant>, StoreError> {
        let row=self.db().await?.query_opt(
            "SELECT created_by,lease_id,host_id,kinds,gpu_memory_gb
             FROM grad_worker_tokens WHERE token_sha256=$1 AND revoked_at IS NULL AND expires_at>now()",
            &[&digest]).await?;
        row.map(|r| {
            Ok(Grant {
                issuer: r.try_get(0)?,
                lease: r.try_get(1)?,
                host: r.try_get(2)?,
                kinds: r.try_get(3)?,
                gpu_memory_gb: r.try_get(4)?,
            })
        })
        .transpose()
    }

    pub async fn revoke_worker_tokens(&self, issuer: &str, lease: &str) -> Result<u64, StoreError> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        lock_grants(&tx, issuer, lease).await?;
        let count = tx
            .execute(
                "UPDATE grad_worker_tokens SET revoked_at=now()
            WHERE created_by=$1 AND lease_id=$2 AND revoked_at IS NULL",
                &[&issuer, &lease],
            )
            .await?;
        tx.commit().await?;
        Ok(count)
    }

    pub async fn active_worker_ids(&self, kinds: &[String]) -> Result<Vec<String>, StoreError> {
        let rows=self.db().await?.query("SELECT DISTINCT worker_id FROM grad_jobs
            WHERE worker_id IS NOT NULL AND status IN ('running','cancelled') AND kind=ANY($1) ORDER BY worker_id",&[&kinds]).await?;
        rows.iter()
            .map(|r| r.try_get(0).map_err(Into::into))
            .collect()
    }
}
