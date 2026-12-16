use crate::{Store, StoreError};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn digest(method: &str, token: &str) -> String {
    hex::encode(
        Sha256::new()
            .chain_update(method)
            .chain_update(b":")
            .chain_update(token)
            .finalize(),
    )
}

impl Store {
    /// Issue the entire input list with one database round trip. Only token
    /// hashes cross the database boundary, including in query parameters.
    pub async fn issue_local_transfers(
        &self,
        method: &str,
        grants: &[Value],
        expires_at: i64,
    ) -> Result<Vec<String>, StoreError> {
        if grants.is_empty() {
            return Ok(Vec::new());
        }
        let tokens: Vec<_> = grants
            .iter()
            .map(|_| uuid::Uuid::new_v4().simple().to_string())
            .collect();
        let hashes: Vec<_> = tokens.iter().map(|t| digest(method, t)).collect();
        self.client().await?.execute(
            "INSERT INTO grad_local_transfers (digest, grant_data, expires_at)
             SELECT h,g,to_timestamp($3::bigint) FROM unnest($1::text[], $2::jsonb[]) AS grants(h,g)",
            &[&hashes,&grants,&expires_at],
        ).await?;
        Ok(tokens)
    }

    pub async fn local_transfer(
        &self,
        method: &str,
        token: &str,
    ) -> Result<Option<Value>, StoreError> {
        if token.len() != 32 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(None);
        }
        Ok(self
            .client()
            .await?
            .query_opt(
                "SELECT grant_data FROM grad_local_transfers WHERE digest=$1 AND expires_at>now()",
                &[&digest(method, token)],
            )
            .await?
            .map(|row| row.get(0)))
    }
}
