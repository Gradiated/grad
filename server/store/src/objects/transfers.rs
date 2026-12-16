use crate::{Store, StoreError};

impl Store {
    /// Each filesystem API process registers at most once per day. Retain
    /// previous public keys until the last link they signed has expired.
    pub async fn register_transfer_signer(
        &self,
        public_key: &[u8],
        expires_at: i64,
    ) -> Result<(), StoreError> {
        self.client().await?.execute(
            "WITH retired AS (DELETE FROM grad_local_transfer_signers WHERE expires_at <= now())
             INSERT INTO grad_local_transfer_signers (public_key, expires_at)
             VALUES ($1, to_timestamp($2::bigint))",
            &[&public_key, &expires_at],
        ).await?;
        Ok(())
    }

    pub async fn transfer_signer_valid(
        &self,
        public_key: &[u8],
        until: i64,
    ) -> Result<bool, StoreError> {
        Ok(self
            .client()
            .await?
            .query_opt(
                "SELECT 1 FROM grad_local_transfer_signers WHERE public_key=$1
             AND expires_at >= to_timestamp($2::bigint) AND expires_at > now()",
                &[&public_key, &until],
            )
            .await?
            .is_some())
    }
}
