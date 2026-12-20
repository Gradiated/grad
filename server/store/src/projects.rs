use crate::{Store, StoreError};
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, StoreError>;

impl Store {
    pub async fn projects(&self, ws: &str) -> Result<Value> {
        let rows = self.client().await?.query(
            "SELECT to_jsonb(p) || jsonb_build_object('run_count',count(j.id),
               'active',count(*) FILTER(WHERE j.status IN ('queued','running')),
               'last_activity',max(j.updated_at))
             FROM grad_projects p LEFT JOIN grad_jobs j ON j.project_id=p.id
             AND NOT EXISTS (SELECT 1 FROM grad_trainers t WHERE t.id=j.id AND t.mode='sample')
             WHERE p.workspace_id=$1 GROUP BY p.id ORDER BY max(j.updated_at) DESC NULLS LAST,p.slug",
            &[&ws]).await?;
        let data = rows
            .iter()
            .map(|r| r.try_get::<_, Value>(0))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(json!({"data":data}))
    }

    pub async fn create_project(&self, ws: &str, input: &Value) -> Result<Value> {
        let row=self.client().await?.query_opt(
            "INSERT INTO grad_projects AS p(workspace_id,slug,name,origin,repository,directory,git_ref)
             SELECT $1,d->>'slug',coalesce(d->>'name',d->>'slug'),d->>'origin',d->>'repository',d->>'directory',d->>'git_ref'
             FROM (SELECT $2::jsonb AS d) v
             ON CONFLICT(workspace_id,slug) DO UPDATE SET slug=excluded.slug
             WHERE (p.origin,p.repository,p.directory,p.git_ref) IS NOT DISTINCT FROM
                   (excluded.origin,excluded.repository,excluded.directory,excluded.git_ref)
             RETURNING to_jsonb(p)", &[&ws,input]).await?.ok_or(StoreError::Conflict)?;
        Ok(row.try_get(0)?)
    }

    pub async fn project_id(&self, ws: &str, reference: &str) -> Result<String> {
        let row = self
            .client()
            .await?
            .query_opt(
                "SELECT id FROM grad_projects WHERE workspace_id=$1 AND (id=$2 OR slug=$2)",
                &[&ws, &reference],
            )
            .await?
            .ok_or(StoreError::NotFound)?;
        Ok(row.try_get(0)?)
    }

    pub async fn project_runs(&self, ws: &str, project: &str, run: Option<&str>) -> Result<Value> {
        let id = self.project_id(ws, project).await?;
        let rows = self
            .client()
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
    tx: &deadpool_postgres::Transaction<'_>,
    ws: &str,
    id: &str,
    input: &Value,
) -> Result<()> {
    if let Some(project) = input["project_id"].as_str() {
        if tx
            .execute(
                "UPDATE grad_jobs SET project_id=$3 WHERE id=$1 AND workspace_id=$2
          AND EXISTS(SELECT 1 FROM grad_projects WHERE workspace_id=$2 AND id=$3)",
                &[&id, &ws, &project],
            )
            .await?
            != 1
        {
            return Err(StoreError::NotFound);
        }
    }
    if let Some(launch) = input.get("launch") {
        tx.execute(
            "INSERT INTO grad_run_inputs(job_id,launch) VALUES($1,$2)",
            &[&id, launch],
        )
        .await?;
    }
    Ok(())
}
