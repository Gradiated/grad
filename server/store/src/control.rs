//! Workspace-scoped key metadata and billing ledger projections.
use crate::{new_id, Store, StoreError};
use serde_json::{json, Value};

const KEY: &str = "jsonb_build_object('id',id,'name',name,'workspace_id',workspace_id,'scopes',scopes,'prefix',prefix,'created_at',created_at,'revoked_at',revoked_at)";
pub struct NewKey<'a> {
    pub name: &'a str,
    pub scopes: &'a Value,
    pub prefix: &'a str,
    pub digest: &'a str,
    pub request_id: Option<&'a str>,
    pub request_hash: &'a str,
}
#[derive(Default)]
pub struct Period {
    pub from: Option<String>,
    pub to: Option<String>,
    pub kind: Option<String>,
    pub run_id: Option<String>,
    pub eval_id: Option<String>,
    pub group_by: Option<String>,
}

impl Store {
    pub async fn issue_key(&self, ws: &str, key: NewKey<'_>) -> Result<Option<Value>, StoreError> {
        let row=self.client().await?.query_opt(&format!("INSERT INTO grad_api_keys (id,workspace_id,name,prefix,key_hash,scopes,idempotency_key,request_hash,created_at)
          VALUES ($1,$2,$3,$4,$5,$6,$7,$8,now()) ON CONFLICT(workspace_id,idempotency_key) DO NOTHING RETURNING {KEY}"),
          &[&new_id("key"),&ws,&key.name,&key.prefix,&key.digest,&key.scopes,&key.request_id,&key.request_hash]).await?;
        Ok(row.map(|r| r.get(0)))
    }
    pub async fn workspace_key(
        &self,
        ws: &str,
        id: &str,
        revoke: bool,
    ) -> Result<Option<Value>, StoreError> {
        let sql = if revoke {
            format!("UPDATE grad_api_keys SET revoked_at=coalesce(revoked_at,now()) WHERE workspace_id=$1 AND id=$2 RETURNING {KEY}")
        } else {
            format!("SELECT {KEY} FROM grad_api_keys WHERE workspace_id=$1 AND id=$2")
        };
        Ok(self
            .client()
            .await?
            .query_opt(&sql, &[&ws, &id])
            .await?
            .map(|r| r.get(0)))
    }
    pub async fn workspace_keys(
        &self,
        ws: &str,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<Value>, StoreError> {
        Ok(self.client().await?.query(&format!("SELECT {KEY} FROM grad_api_keys WHERE workspace_id=$1 ORDER BY created_at DESC,id DESC LIMIT $2 OFFSET $3"),
        &[&ws,&limit,&offset]).await?.into_iter().map(|r|r.get(0)).collect())
    }

    pub async fn ledger(
        &self,
        ws: &str,
        p: &Period,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<Value>, StoreError> {
        let sql=format!("WITH entries AS ({}) SELECT jsonb_build_object(
        'id','use_'||seq,'kind',usage_kind,'ref_id',ref_id,'ref_name',ref_name,'run_id',run_id,'attempt',attempt,
        'tokens_from',tokens_from,'tokens_through',tokens_through,'tokens',tokens,'prompt_tokens',prompt_tokens,
        'sampled_tokens',sampled_tokens,'cost_usd',cost_usd,'price_version',price_version,'billed_by',coalesce(billed_by,'grad'),
        'idempotency_key',idempotency_key,'created_at',created_at)
        FROM entries WHERE ($4::text IS NULL OR usage_kind=$4)
        AND ($5::text IS NULL OR run_id=$5) AND ($6::text IS NULL OR (kind='eval' AND ref_id=$6))
        ORDER BY seq DESC LIMIT $7 OFFSET $8",include_str!("ledger.sql"));
        Ok(self
            .client()
            .await?
            .query(
                &sql,
                &[
                    &ws, &p.from, &p.to, &p.kind, &p.run_id, &p.eval_id, &limit, &offset,
                ],
            )
            .await?
            .into_iter()
            .map(|r| r.get(0))
            .collect())
    }
    pub async fn ledger_summary(&self, ws: &str, p: &Period) -> Result<Value, StoreError> {
        let row=self.client().await?.query_one("WITH bounds AS (SELECT coalesce($2::text::timestamptz,date_trunc('month',greatest(now(),$1::text::timestamptz),'UTC')+interval '1 month') AS hi)
        SELECT jsonb_build_array(coalesce($1::text::timestamptz,date_trunc('month',hi-interval '1 microsecond','UTC')),hi) FROM bounds",&[&p.from,&p.to]).await?;
        let [lo, hi]: [String; 2] =
            serde_json::from_value(row.get(0)).map_err(|_| StoreError::InvalidFilter)?;
        let sql = format!(
            "WITH u AS ({}) {}",
            include_str!("ledger.sql"),
            include_str!("summary.sql")
        );
        let mut summary: Value = self
            .client()
            .await?
            .query_one(&sql, &[&ws, &lo, &hi, &p.group_by])
            .await?
            .get(0);
        summary["from"] = json!(lo);
        summary["to"] = json!(hi);
        Ok(summary)
    }
}
