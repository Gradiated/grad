use crate::{Store, StoreError};
use serde_json::Value;

impl Store {
    pub async fn projects(&self, ws: &str, name: Option<&str>) -> Result<Vec<Value>, StoreError> {
        let db = self.db().await?;
        let rows = db
            .query(
                "SELECT jsonb_build_object('id',id,'name',name) FROM grad_projects
             WHERE workspace_id=$1 AND ($2::text IS NULL OR name=$2) ORDER BY name",
                &[&ws, &name],
            )
            .await?;
        Ok(rows.iter().map(|row| row.get(0)).collect())
    }

    pub async fn create_project(&self, ws: &str, name: &str) -> Result<Option<Value>, StoreError> {
        let db = self.db().await?;
        let row = db
            .query_opt(
                "INSERT INTO grad_projects(workspace_id,name) VALUES ($1,$2)
             ON CONFLICT (workspace_id,name) DO NOTHING RETURNING jsonb_build_object('id',id,'name',name)",
                &[&ws, &name],
            )
            .await?;
        Ok(row.map(|row| row.get(0)))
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
             AND ($2::text IS NULL OR name=$2) LIMIT 2",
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
