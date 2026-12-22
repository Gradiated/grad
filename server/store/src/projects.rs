use crate::{Store, StoreError};
use serde_json::Value;

impl Store {
    pub async fn projects(&self, ws: &str, name: Option<&str>) -> Result<Vec<Value>, StoreError> {
        let db = self.db().await?;
        let rows = db
            .query(
                "SELECT jsonb_build_object('id',id,'name',name) FROM grad_projects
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
        let db = self.db().await?;
        let row = db
            .query_opt(
                "INSERT INTO grad_projects(workspace_id,name,idempotency_key) VALUES ($1,$2,$3)
             ON CONFLICT DO NOTHING RETURNING jsonb_build_object('id',id,'name',name)",
                &[&ws, &name, &key],
            )
            .await?;
        if let Some(row) = row {
            return Ok(Some((row.get(0), false)));
        }
        if let Some(key) = key {
            if let Some(row) = db
                .query_opt(
                    "SELECT jsonb_build_object('id',id,'name',name) FROM grad_projects
                 WHERE workspace_id=$1 AND idempotency_key=$2",
                    &[&ws, &key],
                )
                .await?
            {
                let prior: Value = row.get(0);
                if prior["name"] != name {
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
