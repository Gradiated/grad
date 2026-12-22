use serde_json::{json, Value};

use crate::{page::search, RunQuery, Store, StoreError};

const STATUSES: &[&str] = &[
    "queued",
    "running",
    "completed",
    "failed",
    "cancelled",
    "stopped_budget",
    "stopped_balance",
];

// Project the public view directly, never returning job payloads or worker credentials.
const RUN: &str = include_str!("run.sql");

impl Store {
    pub async fn move_run(
        &self,
        workspace: &str,
        id: &str,
        project: &str,
    ) -> Result<bool, StoreError> {
        let updated = self.db().await?.execute(
            "UPDATE grad_jobs SET project_id=$3 WHERE workspace_id=$1 AND id=$2 AND kind IN ('train','trainer')",
            &[&workspace, &id, &project],
        ).await?;
        Ok(updated == 1)
    }

    pub async fn run(&self, workspace: &str, id: &str) -> Result<Option<Value>, StoreError> {
        let sql = format!("{RUN} AND j.workspace_id=$1 AND j.id=$2");
        let row = self.db().await?.query_opt(&sql, &[&workspace, &id]).await?;
        Ok(row.map(|r| r.try_get(0)).transpose()?)
    }

    pub async fn runs(&self, workspace: &str, query: &RunQuery) -> Result<Value, StoreError> {
        if query
            .status
            .iter()
            .any(|status| !STATUSES.contains(&status.as_str()))
        {
            return Err(StoreError::InvalidFilter);
        }
        self.page(workspace, query, RUN, crate::page::Filter::Status)
            .await
    }

    pub async fn run_counts(&self, workspace: &str, q: Option<&str>) -> Result<Value, StoreError> {
        let q = search(q)?;
        let rows = self
            .db()
            .await?
            .query(
                "SELECT j.status, count(*) FROM grad_jobs j JOIN grad_runs r USING(id)
            WHERE j.workspace_id=$1 AND j.kind='train'
              AND ($2::text IS NULL OR strpos(lower(name), lower($2)) > 0 OR j.id = $2)
            GROUP BY j.status",
                &[&workspace, &q],
            )
            .await?;
        let mut counts = json!({});
        for status in STATUSES {
            counts[*status] = json!(0);
        }
        let mut total = 0i64;
        for row in rows {
            let n: i64 = row.try_get(1)?;
            total += n;
            counts[row.try_get::<_, &str>(0)?] = n.into();
        }
        Ok(json!({"by_status": counts, "total":total}))
    }
}

impl Store {
    pub async fn run_examples(
        &self,
        workspace: &str,
        id: &str,
    ) -> Result<(Option<Value>, Option<String>), StoreError> {
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT e.examples,r.eval_report->>'fallback_model'
          FROM grad_runs r JOIN grad_jobs j USING(id) LEFT JOIN grad_run_examples e ON e.run_id=r.id
          WHERE j.workspace_id=$1 AND j.id=$2",
                &[&workspace, &id],
            )
            .await?
            .ok_or(StoreError::NotFound)?;
        Ok((row.try_get(0)?, row.try_get(1)?))
    }
}
