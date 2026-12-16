use crate::{Store, StoreError};

pub struct TransferSigner {
    pub expires_at: i64,
    pub payload_key: Option<Vec<u8>>,
}

impl Store {
    pub async fn register_transfer_signer(
        &self,
        public_key: &[u8],
        expires_at: i64,
        payload_key: &[u8],
    ) -> Result<(), StoreError> {
        self.client().await?.execute(
            "WITH retired AS (DELETE FROM grad_local_transfer_signers WHERE expires_at <= now())
             INSERT INTO grad_local_transfer_signers (public_key, expires_at, payload_key)
             VALUES ($1, to_timestamp($2::bigint), $3)",
            &[&public_key, &expires_at, &payload_key],
        ).await?;
        Ok(())
    }

    pub async fn transfer_signer(
        &self,
        public_key: &[u8],
    ) -> Result<Option<TransferSigner>, StoreError> {
        Ok(self
            .client()
            .await?
            .query_opt(
                "SELECT extract(epoch FROM expires_at)::bigint, payload_key
             FROM grad_local_transfer_signers WHERE public_key=$1 AND expires_at>now()",
                &[&public_key],
            )
            .await?
            .map(|row| TransferSigner {
                expires_at: row.get(0),
                payload_key: row.get(1),
            }))
    }
}
