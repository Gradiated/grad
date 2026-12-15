//! Durable Cloud usage export. A locked cursor serializes concurrent exporters.
//! Events are idempotent by their ledger key, including after a lost response.
use crate::{Store, StoreError};
use serde_json::Value;
use std::future::Future;

impl Store {
    /// Age of the next unexported event and count of permanent rejections.
    /// Keep this off the queue depth path used by autoscalers.
    pub async fn usage_backlog(&self) -> Result<(f64, i64), StoreError> {
        let client = self.client().await?;
        // Use the same ordered cursor and partial indexes as the exporter.
        let usage = client
            .query_one(
                "SELECT coalesce((
            SELECT greatest(0,extract(epoch FROM now()-u.created_at))::float8
            FROM grad_usage_export c JOIN grad_usage u ON (u.txid,u.seq)>(c.txid,c.seq)
            WHERE c.name='cloud' AND u.billed_by='grad' ORDER BY u.txid,u.seq LIMIT 1
        ),0), (SELECT count(*) FROM grad_usage WHERE parked_at IS NOT NULL)",
                &[],
            )
            .await?;
        Ok((usage.try_get(0)?, usage.try_get(1)?))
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
