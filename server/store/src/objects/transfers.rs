use crate::{Store, StoreError};
use deadpool_postgres::{tokio_postgres::Row, Client};
use std::time::Duration;

pub struct TransferSigner {
    pub expires_at: i64,
    pub payload_key: Option<Vec<u8>>,
}

enum Operation {
    Lookup,
    Register {
        expires_at: i64,
        payload_key: Vec<u8>,
    },
}

async fn execute(
    client: &mut Client,
    public_key: &[u8],
    op: Operation,
    reusable: &mut bool,
) -> Result<Option<Row>, StoreError> {
    let tx = client.transaction().await?;
    let result = async {
        tx.batch_execute("SET LOCAL statement_timeout = '1200ms'")
            .await?;
        match op {
            Operation::Lookup => tx.query_opt(
                "SELECT extract(epoch FROM expires_at)::bigint, payload_key
                 FROM grad_local_transfer_signers WHERE public_key=$1 AND expires_at>now()",
                &[&public_key],
            ).await,
            Operation::Register { expires_at, payload_key } => tx.query_opt(
                "WITH retired AS (DELETE FROM grad_local_transfer_signers WHERE expires_at <= now())
                 INSERT INTO grad_local_transfer_signers (public_key, expires_at, payload_key)
                 VALUES ($1, to_timestamp($2::bigint), $3)",
                &[&public_key, &expires_at, &payload_key],
            ).await,
        }
    }
    .await;
    match result {
        Ok(row) => {
            tx.commit().await?;
            *reusable = true;
            Ok(row)
        }
        Err(e) => {
            *reusable = tx.rollback().await.is_ok();
            Err(e.into())
        }
    }
}

impl Store {
    async fn signer_query(
        &self,
        public_key: &[u8],
        op: Operation,
    ) -> Result<Option<Row>, StoreError> {
        // Acquire before checkout. The task keeps both permits until the
        // transaction finishes, even when its HTTP caller goes away.
        let permit = self
            .signer_slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| StoreError::Unavailable)?;
        let mut client = self.client().await?;
        let key = public_key.to_vec();
        let task = tokio::spawn(async move {
            let _permit = permit;
            let mut reusable = false;
            // Start the transport watchdog after scheduling. Leave room for
            // transaction setup and rollback around the 1.2s statement limit.
            let result = tokio::time::timeout(
                Duration::from_secs(3),
                execute(&mut client, &key, op, &mut reusable),
            )
            .await;
            if !reusable {
                // Transport timeout or incomplete transaction cleanup.
                drop(Client::take(client));
            }
            result.unwrap_or(Err(StoreError::Unavailable))
        });
        match task.await {
            Ok(result) => result,
            Err(e) => {
                if e.is_panic() {
                    eprintln!("Local transfer signer task panicked");
                }
                Err(StoreError::Unavailable)
            }
        }
    }

    pub async fn register_transfer_signer(
        &self,
        public_key: &[u8],
        expires_at: i64,
        payload_key: &[u8],
    ) -> Result<(), StoreError> {
        self.signer_query(
            public_key,
            Operation::Register {
                expires_at,
                payload_key: payload_key.to_vec(),
            },
        )
        .await?;
        Ok(())
    }

    pub async fn transfer_signer(
        &self,
        public_key: &[u8],
    ) -> Result<Option<TransferSigner>, StoreError> {
        Ok(self
            .signer_query(public_key, Operation::Lookup)
            .await?
            .map(|row| TransferSigner {
                expires_at: row.get(0),
                payload_key: row.get(1),
            }))
    }
}
