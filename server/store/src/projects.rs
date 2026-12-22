use crate::{Store, StoreError};
use serde_json::{json, Value};

impl Store {
    pub async fn projects(&self, ws: &str, name: Option<&str>) -> Result<Vec<Value>, StoreError> {
        let db = self.db().await?;
        let rows = db
            .query(
                "SELECT source || jsonb_build_object('id',id,'name',name) FROM grad_projects
             WHERE workspace_id=$1 AND ($2::text IS NULL OR lower(name)=lower($2)) ORDER BY lower(name)",
                &[&ws, &name],
            )
            .await?;
        Ok(rows.iter().map(|row| row.get(0)).collect())
    }

    pub async fn create_project(
        &self,
        ws: &str,
        name: &str,
        key: Option<&str>,
    ) -> Result<Option<(Value, bool)>, StoreError> {
        self.create_project_with_source(ws, name, key, &json!({}))
            .await
    }

    pub async fn create_project_with_source(
        &self,
        ws: &str,
        name: &str,
        key: Option<&str>,
        source: &Value,
    ) -> Result<Option<(Value, bool)>, StoreError> {
        let db = self.db().await?;
        let row = db
            .query_opt(
                "INSERT INTO grad_projects(workspace_id,name,idempotency_key,source) VALUES ($1,$2,$3,$4)
             ON CONFLICT DO NOTHING RETURNING source || jsonb_build_object('id',id,'name',name)",
                &[&ws, &name, &key, source],
            )
            .await?;
        if let Some(row) = row {
            return Ok(Some((row.get(0), false)));
        }
        if let Some(key) = key {
            if let Some(row) = db
                .query_opt(
                    "SELECT source || jsonb_build_object('id',id,'name',name), source FROM grad_projects
                 WHERE workspace_id=$1 AND idempotency_key=$2",
                    &[&ws, &key],
                )
                .await?
            {
                let prior: Value = row.get(0);
                if prior["name"] != name || row.get::<_, Value>(1) != *source {
                    return Err(StoreError::IdempotencyReused);
                }
                return Ok(Some((prior, true)));
            }
        }
        Ok(None)
    }

    pub async fn resolve_project(
        &self,
        ws: &str,
        name: Option<&str>,
    ) -> Result<Option<String>, StoreError> {
        let db = self.db().await?;
        let rows = db
            .query(
                "SELECT id FROM grad_projects WHERE workspace_id=$1
             AND ($2::text IS NULL OR lower(name)=lower($2)) LIMIT 2",
                &[&ws, &name],
            )
            .await?;
        match rows.as_slice() {
            [] => Ok(None),
            [row] => Ok(Some(row.get(0))),
            _ => Err(StoreError::ProjectRequired),
        }
    }
}

type StoreResult<T> = std::result::Result<T, StoreError>;

impl Store {
    pub async fn project_id(&self, ws: &str, reference: &str) -> StoreResult<String> {
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT id FROM grad_projects WHERE workspace_id=$1 AND CASE WHEN left($2,4)='prj_' THEN id=$2 ELSE lower(name)=lower($2) END",
                &[&ws, &reference],
            )
            .await?
            .ok_or(StoreError::NotFound)?;
        Ok(row.try_get(0)?)
    }

    pub async fn project_runs(
        &self,
        ws: &str,
        project: &str,
        run: Option<&str>,
    ) -> StoreResult<Value> {
        let id = self.project_id(ws, project).await?;
        let rows = self
            .db()
            .await?
            .query(include_str!("project_runs.sql"), &[&ws, &id, &run])
            .await?;
        let data = rows
            .iter()
            .map(|r| r.try_get::<_, Value>(0))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(json!({"project_id":id,"data":data}))
    }
}

pub(crate) async fn record(
    tx: &crate::db::Transaction<'_>,
    id: &str,
    input: &Value,
) -> StoreResult<()> {
    if let Some(launch) = input.get("launch") {
        tx.execute(
            "INSERT INTO grad_run_inputs(job_id,launch) VALUES($1,$2)",
            &[&id, launch],
        )
        .await?;
    }
    Ok(())
}

// A unique receipt serializes concurrent retries. Both reservation and result
// are written in the transaction which creates the resource.
pub(crate) async fn replay(
    tx: &crate::db::Transaction<'_>,
    ws: &str,
    key: Option<&str>,
    request: &Value,
) -> StoreResult<Option<(Value, bool)>> {
    let Some(key) = key else { return Ok(None) };
    let digest = crate::blobs::hash(request.to_string());
    let saved=tx.query_opt("INSERT INTO grad_project_receipts AS r(workspace_id,request_key,request_hash)
        VALUES($1,$2,$3) ON CONFLICT(workspace_id,request_key) DO UPDATE SET request_hash=excluded.request_hash
        WHERE r.request_hash=excluded.request_hash RETURNING result", &[&ws,&key,&digest])
        .await?.ok_or(StoreError::IdempotencyReused)?;
    Ok(saved.try_get::<_, Option<Value>>(0)?.map(|v| (v, true)))
}

pub(crate) async fn finish(
    tx: crate::db::Transaction<'_>,
    ws: &str,
    key: Option<&str>,
    result: Value,
) -> StoreResult<(Value, bool)> {
    if let Some(key) = key {
        tx.execute(
            "UPDATE grad_project_receipts SET result=$3 WHERE workspace_id=$1 AND request_key=$2",
            &[&ws, &key, &result],
        )
        .await?;
    }
    tx.commit().await?;
    Ok((result, false))
}
