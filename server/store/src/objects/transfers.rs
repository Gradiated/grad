use crate::{Store, StoreError};
use deadpool_postgres::{
    tokio_postgres::{types::ToSql, Row},
    Client,
};

// Dropping a tokio-postgres future does not cancel its statement. On
// cancellation detach the client so a fast recycle cannot reuse a busy session.
struct InFlight(Option<Client>);

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Some(client) = self.0.take() {
            drop(Client::take(client));
        }
    }
}

pub struct TransferSigner {
    pub expires_at: i64,
    pub payload_key: Option<Vec<u8>>,
}

impl Store {
    async fn signer_query(
        &self,
        sql: &str,
        params: &[&(dyn ToSql + Sync)],
    ) -> Result<Option<Row>, StoreError> {
        let mut pending = InFlight(Some(self.client().await?));
        let client = pending.0.as_mut().expect("checked out signer client");
        let tx = client.transaction().await?;
        // Bound backend work even if a disconnected client is waiting on a lock.
        tx.batch_execute("SET LOCAL statement_timeout = '4s'")
            .await?;
        let row = tx.query_opt(sql, params).await?;
        tx.commit().await?;
        // Only a completed transaction can be recycled.
        drop(pending.0.take());
        Ok(row)
    }

    pub async fn register_transfer_signer(
        &self,
        public_key: &[u8],
        expires_at: i64,
        payload_key: &[u8],
    ) -> Result<(), StoreError> {
        self.signer_query(
            "WITH retired AS (DELETE FROM grad_local_transfer_signers WHERE expires_at <= now())
             INSERT INTO grad_local_transfer_signers (public_key, expires_at, payload_key)
             VALUES ($1, to_timestamp($2::bigint), $3)",
            &[&public_key, &expires_at, &payload_key],
        )
        .await?;
        Ok(())
    }

    pub async fn transfer_signer(
        &self,
        public_key: &[u8],
    ) -> Result<Option<TransferSigner>, StoreError> {
        Ok(self
            .signer_query(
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
