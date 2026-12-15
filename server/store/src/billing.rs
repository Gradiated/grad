//! Durable Cloud usage export. A locked cursor serializes concurrent exporters.
//! Events are idempotent by their ledger key, including after a lost response.
use crate::{Store, StoreError};
use serde_json::Value;
use std::future::Future;

// Fetch one extra row to distinguish an exact count from a lower bound.
const SAMPLE_LIMIT: i64 = 10_000;

#[derive(Clone, Copy)]
pub struct UsageBacklog {
    pub oldest_seconds: f64,
    pub pending: i64,
    pub parked: i64,
}

impl UsageBacklog {
    pub fn complete(self) -> bool {
        self.pending <= SAMPLE_LIMIT && self.parked <= SAMPLE_LIMIT
    }
}

impl Store {
    /// Retrying a parked event changes its transaction ID, not its creation time.
    /// Bound work on PostgreSQL even if the caller times out during a scrape.
    pub async fn usage_backlog(&self) -> Result<UsageBacklog, StoreError> {
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        tx.batch_execute("SET LOCAL statement_timeout = '400ms'")
            .await?;
        let row = tx
            .query_one(
                "WITH pending AS (
                    SELECT created_at FROM grad_usage
                    WHERE billed_by='grad' AND (txid,seq) > (
                        SELECT txid,seq FROM grad_usage_export WHERE name='cloud'
                    )
                    ORDER BY txid,seq LIMIT $1
                 ), parked AS (
                    SELECT 1 FROM grad_usage WHERE parked_at IS NOT NULL LIMIT $1
                 )
                 SELECT greatest(0,extract(epoch FROM now()-min(created_at)))::float8,
                        count(*), (SELECT count(*) FROM parked) FROM pending",
                &[&(SAMPLE_LIMIT + 1)],
            )
            .await?;
        tx.commit().await?;
        Ok(UsageBacklog {
            oldest_seconds: row.try_get(0)?,
            pending: row.try_get(1)?,
            parked: row.try_get(2)?,
        })
    }

    pub async fn billing_workspace(&self, id: &str) -> Result<String, StoreError> {
        Ok(self
            .client()
            .await?
            .query_opt("SELECT workspace_id FROM grad_jobs WHERE id=$1", &[&id])
            .await?
            .ok_or(StoreError::NotFound)?
            .try_get(0)?)
    }

    /// The callback returns the indexes and permanent rejection codes of any
    /// refused events. A transient failure rolls back the complete batch.
    pub async fn export_usage<F, Fut>(&self, limit: i64, push: F) -> Result<usize, StoreError>
    where
        F: FnOnce(Vec<Value>) -> Fut,
        Fut: Future<Output = Result<Vec<(usize, String)>, StoreError>>,
    {
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        // Never skip an older uncommitted transaction, even if it reserved a
        // lower sequence number before the last exported row was inserted.
        let rows=tx.query("WITH cursor AS (
            SELECT txid,seq FROM grad_usage_export WHERE name='cloud' FOR UPDATE SKIP LOCKED)
            SELECT u.seq,jsonb_build_object(
                'event_id','training:'||u.idempotency_key,'workspace_id',u.workspace_id,'product','training',
                'sku',coalesce(u.sku,u.kind||':unknown'),'quantity',u.tokens,'amount_nano_usd',u.amount_nano_usd,
                'price_version',u.price_version,'occurred_at',to_char(u.created_at AT TIME ZONE 'UTC','YYYY-MM-DD\"T\"HH24:MI:SS.MS\"Z\"'),
                'subject_id',u.ref_id,'tags',jsonb_strip_nulls(jsonb_build_object(
                    'attempt',u.attempt::text,'recipe_kind',r.recipe_kind,'kind',CASE WHEN u.kind='trainer' THEN 'trainer' END)))
            FROM cursor c JOIN grad_usage u ON (u.txid,u.seq)>(c.txid,c.seq)
            LEFT JOIN grad_runs r ON u.kind='run' AND r.id=u.ref_id
            WHERE u.billed_by='grad' AND u.txid<pg_snapshot_xmin(pg_current_snapshot())
            ORDER BY u.txid,u.seq LIMIT $1",&[&limit]).await?;
        let Some(last) = rows.last() else {
            return Ok(0);
        };
        let events = rows
            .iter()
            .map(|r| r.try_get(1))
            .collect::<Result<Vec<Value>, _>>()?;
        let refused = push(events).await?;
        for (index, code) in refused {
            let seq = rows
                .get(index)
                .ok_or(StoreError::InvalidRecord)?
                .try_get::<_, i64>(0)?;
            tx.execute(
                "UPDATE grad_usage SET parked_code=$2, parked_at=now() WHERE seq=$1",
                &[&seq, &code],
            )
            .await?;
        }
        let seq: i64 = last.try_get(0)?;
        tx.execute(
            "UPDATE grad_usage_export c SET txid=u.txid,seq=u.seq,updated_at=now()
            FROM grad_usage u WHERE c.name='cloud' AND u.seq=$1",
            &[&seq],
        )
        .await?;
        tx.commit().await?;
        Ok(rows.len())
    }
}
