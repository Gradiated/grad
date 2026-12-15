//! Lease-bound worker credentials. Only the digest of a lease token reaches storage.
use crate::{Store, StoreError};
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
        self.client().await?.execute(
            "INSERT INTO grad_worker_tokens(token_sha256,created_by,lease_id,host_id,kinds,gpu_memory_gb,expires_at,created_at)
            VALUES($1,$2,$3,$4,$5,$6,$7::text::timestamptz,now())",
            &[&digest,&grant.issuer,&grant.lease,&grant.host,&grant.kinds,&grant.gpu_memory_gb,&expires_at]).await?;
        Ok(())
    }

    pub async fn worker_grant(&self, digest: &str) -> Result<Option<Grant>, StoreError> {
        let row=self.client().await?.query_opt(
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
        Ok(self
            .client()
            .await?
            .execute(
                "UPDATE grad_worker_tokens SET revoked_at=now()
            WHERE created_by=$1 AND lease_id=$2 AND revoked_at IS NULL",
                &[&issuer, &lease],
            )
            .await?)
    }

    pub async fn active_worker_ids(&self, kinds: &[String]) -> Result<Vec<String>, StoreError> {
        let rows=self.client().await?.query("SELECT DISTINCT worker_id FROM grad_jobs
            WHERE worker_id IS NOT NULL AND status IN ('running','cancelled') AND kind=ANY($1) ORDER BY worker_id",&[&kinds]).await?;
        rows.iter()
            .map(|r| r.try_get(0).map_err(Into::into))
            .collect()
    }
}
