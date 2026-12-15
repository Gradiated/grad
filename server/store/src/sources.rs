//! Dataset source configuration and serialized scheduling. The source row
//! owns the current import id; every transition locks that row before queuing.
mod integrations;
mod sync;
use crate::{blobs::hash, new_id, page::Filter, text, RunQuery, Store, StoreError};
mod schedule;
pub use integrations::{Binding, Sealed};
pub use schedule::next_fire;
use serde_json::{json, Value};
pub(crate) use sync::finish_sync;

const SOURCE: &str = include_str!("sources/source.sql");
type Result<T> = std::result::Result<T, StoreError>;
impl Store {
    pub async fn sources(&self, ws: &str, dataset: Option<&str>, q: &RunQuery) -> Result<Value> {
        self.page(ws, q, SOURCE, Filter::Name(dataset)).await
    }
    pub async fn source(&self, ws: &str, id: &str) -> Result<Value> {
        Ok(self
            .client()
            .await?
            .query_opt(
                &format!("{SOURCE} AND j.workspace_id=$1 AND j.id=$2"),
                &[&ws, &id],
            )
            .await?
            .ok_or(StoreError::NotFound)?
            .try_get(0)?)
    }
    pub async fn add_source(
        &self,
        ws: &str,
        name: &str,
        input: &Value,
        key: Option<&str>,
    ) -> Result<(Value, bool)> {
        let fingerprint = hash(json!([name, input]).to_string());
        let provider = &input["provider"];
        let schedule = input["schedule"].as_str();
        let next = schedule.map(next_fire).transpose()?;
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        let ds:String=tx.query_one("INSERT INTO grad_datasets AS d(id,workspace_id,name,metadata,created_at,updated_at)
            VALUES($1,$2,$3,'{}',now(),now()) ON CONFLICT(workspace_id,name) DO UPDATE SET name=d.name RETURNING id",
            &[&new_id("ds"),&ws,&name]).await?.try_get(0)?;
        let row=tx.query_opt("INSERT INTO grad_sources(id,workspace_id,dataset_id,provider,integration_id,integration_name,project,filters,
            sample_rate,max_records_per_sync,max_records_per_day,version_interval,schedule,next_sync_at,idempotency_key,request_hash,created_at,updated_at)
            VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10::bigint,$11::bigint,$12::bigint,$13,$14::text::timestamptz,$15,$16,now(),now())
            ON CONFLICT(workspace_id,idempotency_key) DO NOTHING RETURNING id",
            &[&new_id("src"),&ws,&ds,&text(provider,"kind")?,&provider["integration_id"].as_str(),&provider["integration"].as_str(),
              &provider["project"].as_str(),&provider["filters"],&input["sample_rate"].as_f64().unwrap_or(1.0),&input["max_records_per_sync"].as_i64(),
              &input["max_records_per_day"].as_i64(),&input["version_interval"].as_i64().unwrap_or(900),&schedule,&next,&key,&fingerprint]).await?;
        let replayed = row.is_none();
        let id:String=match row{
            Some(row)=>row.try_get(0)?,
            None=>tx.query_opt("SELECT id FROM grad_sources WHERE workspace_id=$1 AND idempotency_key=$2 AND request_hash=$3",&[&ws,&key,&fingerprint]).await?.ok_or(StoreError::Conflict)?.try_get(0)?,
        };
        let res = tx
            .query_one(
                &format!("{SOURCE} AND j.workspace_id=$1 AND j.id=$2"),
                &[&ws, &id],
            )
            .await?
            .try_get(0)?;
        tx.commit().await?;
        Ok((res, replayed))
    }
    pub async fn patch_source(&self, ws: &str, id: &str, patch: &Value) -> Result<Value> {
        let next = patch["schedule"].as_str().map(next_fire).transpose()?;
        let n=self.client().await?.execute("UPDATE grad_sources SET
            filters=coalesce($3->'filters',filters),sample_rate=coalesce(($3->>'sample_rate')::float8,sample_rate),
            version_interval=coalesce(($3->>'version_interval')::integer,version_interval),
            max_records_per_sync=CASE WHEN $3?'max_records_per_sync' THEN ($3->>'max_records_per_sync')::integer ELSE max_records_per_sync END,
            max_records_per_day=CASE WHEN $3?'max_records_per_day' THEN ($3->>'max_records_per_day')::integer ELSE max_records_per_day END,
            schedule=CASE WHEN $3?'schedule' THEN $3->>'schedule' ELSE schedule END,
            next_sync_at=CASE WHEN $3?'schedule' AND status='active' THEN $4::text::timestamptz ELSE next_sync_at END,updated_at=now()
            WHERE workspace_id=$1 AND id=$2 AND jsonb_typeof($3::jsonb)='object'",&[&ws,&id,&patch,&next]).await?;
        if n != 1 {
            return Err(StoreError::NotFound);
        }
        self.source(ws, id).await
    }
    pub async fn delete_source(&self, ws: &str, id: &str) -> Result<()> {
        if self
            .client()
            .await?
            .execute(
                "DELETE FROM grad_sources WHERE workspace_id=$1 AND id=$2",
                &[&ws, &id],
            )
            .await?
            != 1
        {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }
}
