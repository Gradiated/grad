//! Evaluation jobs share the existing job queue and dataset versions.
//! Check ownership before uploading trajectories, then verify it under the
//! job lock before publishing outputs or changing status.
mod labels;
mod outputs;
pub use outputs::Page;
mod worker;

use crate::db::Transaction;
use crate::{
    new_id,
    outcomes::{self, Failure, Finished},
    Store, StoreError,
};
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, StoreError>;

#[derive(Clone)]
pub struct Lease {
    pub worker: String,
    pub key: String,
    pub attempt: i32,
}

pub enum Guard<'a> {
    Client { workspace: &'a str, status: &'a str },
    Worker(&'a Lease),
}

impl Guard<'_> {
    async fn lock(&self, tx: &Transaction<'_>, id: &str) -> Result<()> {
        self.check(tx, id, None, true).await
    }

    async fn check(
        &self,
        tx: &Transaction<'_>,
        id: &str,
        expected_workspace: Option<&str>,
        lock: bool,
    ) -> Result<()> {
        const OWNER: &str = "SELECT workspace_id,status,attempt,worker_id,worker_key,
            COALESCE(lease_expires_at>clock_timestamp(),false)
            FROM grad_jobs WHERE kind='eval' AND id=$1";
        let locked;
        let sql = if lock {
            locked = format!("{OWNER} FOR UPDATE");
            locked.as_str()
        } else {
            OWNER
        };
        let row = tx
            .query_opt(sql, &[&id])
            .await?
            .ok_or(StoreError::NotFound)?;
        let owner: &str = row.try_get(0)?;
        let state: &str = row.try_get(1)?;
        let valid = match self {
            Self::Client { workspace, status } => owner == *workspace && *status == state,
            Self::Worker(lease) => {
                state == "running"
                    && row.try_get::<_, i32>(2)? == lease.attempt
                    && row.try_get::<_, Option<&str>>(3)? == Some(&lease.worker)
                    && row.try_get::<_, Option<&str>>(4)? == Some(&lease.key)
                    && row.try_get::<_, bool>(5)?
            }
        };
        if !valid || expected_workspace.is_some_and(|ws| ws != owner) {
            return Err(StoreError::Conflict);
        }
        Ok(())
    }
}

impl Store {
    pub async fn eval_by_id(
        &self,
        workspace: &str,
        id: &str,
        baseline_for: Option<&str>,
    ) -> Result<Value> {
        let sql = format!(
            "{} AND j.workspace_id=$1 AND j.id=$2
             AND ($3::text IS NULL OR (e.dataset_id=$3 AND NOT e.outputs_expired))",
            include_str!("../eval.sql")
        );
        self.db()
            .await?
            .query_opt(&sql, &[&workspace, &id, &baseline_for])
            .await?
            .ok_or(StoreError::NotFound)?
            .try_get(0)
            .map_err(Into::into)
    }

    pub async fn eval_replay(
        &self,
        workspace: &str,
        key: &str,
        digest: &str,
    ) -> Result<Option<String>> {
        let row=self.db().await?.query_opt(
            "SELECT id,kind='eval' AND request_hash=$3 FROM grad_jobs WHERE workspace_id=$1 AND idempotency_key=$2",
            &[&workspace,&key,&digest]).await?;
        row.map(|r| {
            if r.try_get::<_, Option<bool>>(1)? == Some(true) {
                Ok(r.try_get(0)?)
            } else {
                Err(StoreError::Conflict)
            }
        })
        .transpose()
    }

    pub async fn create_eval(
        &self,
        workspace: &str,
        config: &Value,
        key: Option<&str>,
        digest: &str,
    ) -> Result<(String, bool)> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let created = self
            .insert_eval(&tx, workspace, config, key, digest)
            .await?;
        if !created.1 && config["mode"] != "env" {
            self.check_admission(&tx, workspace, "eval").await?;
        }
        tx.commit().await?;
        Ok(created)
    }

    pub(crate) async fn insert_eval(
        &self,
        tx: &Transaction<'_>,
        workspace: &str,
        config: &Value,
        key: Option<&str>,
        digest: &str,
    ) -> Result<(String, bool)> {
        let id = new_id("eval");
        let status = if config["mode"] == "env" {
            "awaiting_outputs"
        } else {
            "queued"
        };
        let inserted=tx.execute("INSERT INTO grad_jobs (id,workspace_id,kind,status,max_attempts,idempotency_key,request_hash,created_at,updated_at,payload)
            VALUES($1,$2,'eval',$3,$7,$4,$5,now(),now(),coalesce($6,'{}'::jsonb)) ON CONFLICT(workspace_id,idempotency_key) DO NOTHING",
            &[&id,&workspace,&status,&key,&digest,&config.get("billing"),&self.policy.max_attempts]).await?;
        if inserted == 0 {
            let row=tx.query_opt("SELECT id FROM grad_jobs WHERE workspace_id=$1 AND idempotency_key=$2 AND kind='eval' AND request_hash=$3",
                &[&workspace,&key,&digest]).await?.ok_or(StoreError::Conflict)?;
            return Ok((row.try_get(0)?, true));
        }
        let dataset = config["dataset_id"].as_str().ok_or(StoreError::NotFound)?;
        crate::datasets::lock_input(tx, workspace, dataset).await?;
        if Self::inline_only(tx, dataset).await? {
            return Err(StoreError::EncryptedDataset);
        }
        if let Some(base) = config["baseline_eval"]["id"].as_str() {
            tx.query_opt(
                "SELECT e.id FROM grad_evals e JOIN grad_jobs j USING(id)
              WHERE e.id=$1 AND j.workspace_id=$2 AND e.dataset_id=$3
                AND NOT e.outputs_expired FOR SHARE OF e",
                &[&base, &workspace, &dataset],
            )
            .await?
            .ok_or(StoreError::Conflict)?;
        }
        let inserted=tx.execute("INSERT INTO grad_evals
            (id,name,models,model_targets,baseline,dataset_id,dataset_name,dataset_version,rubric,mode,samples,
             temperature,max_tokens,\"limit\",pass_threshold,judge_models,judge_targets,local_scorers,total_outputs,env,baseline_eval,gate,run_id,run_step)
            SELECT $1,c.name,c.models,c.model_targets,c.baseline,c.dataset_id,c.dataset_name,c.dataset_version,c.rubric,c.mode,c.samples,
              c.temperature,c.max_tokens,c.\"limit\",c.pass_threshold,c.judge_models,c.judge_targets,c.local_scorers,c.total_outputs,
              c.env,c.baseline_eval,c.gate,c.run_id,c.run_step
            FROM jsonb_populate_record(NULL::grad_evals,$2) c
            JOIN grad_datasets d ON d.id=c.dataset_id AND d.name=c.dataset_name AND d.workspace_id=$3 AND d.ready_version>=c.dataset_version",
            &[&id,&config,&workspace]).await?;
        if inserted != 1 {
            return Err(StoreError::NotFound);
        }
        Ok((id, false))
    }

    pub async fn cancel_eval(&self, workspace: &str, id: &str) -> Result<()> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let cancelled=tx.query(
            &format!("UPDATE grad_jobs SET status='cancelled',finished_at=coalesce(finished_at,now()),updated_at=now()
             WHERE workspace_id=$1 AND id=$2 AND kind='eval' AND status IN ('queued','running','awaiting_outputs','awaiting_scores','cancelled'){}",
             outcomes::returning()),
            &[&workspace,&id]).await?;
        if cancelled.is_empty() {
            return Err(StoreError::Conflict);
        }
        let mut done = Finished::read(&cancelled, Failure::JobError)?;
        done.add(labels::settle(&tx, id).await?);
        outcomes::commit(tx, done).await
    }

    /// A snapshot of small numeric score fields, without prompts, generations or trajectories.
    pub async fn eval_summary_rows(
        &self,
        id: &str,
        guard: &Guard<'_>,
    ) -> Result<(Value, Vec<Value>)> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        guard.lock(&tx, id).await?;
        let spec: Value = tx
            .query_one("SELECT to_jsonb(e) FROM grad_evals e WHERE id=$1", &[&id])
            .await?
            .try_get(0)?;
        let rows=tx.query("SELECT jsonb_build_object('id',id,'task_index',task_index,'task_id',task_id,'model',model,
                'scores',scores,'answered',output IS NOT NULL,'error',error IS NOT NULL,
                'tokens',prompt_tokens::int8+completion_tokens,'cost',cost_usd+judge_cost_usd,
                'turns',coalesce(trajectory->'turns',record->'metrics'->'turns'))
            FROM grad_eval_outputs WHERE eval_id=$1 ORDER BY task_index,model COLLATE \"C\",sample_index",&[&id]).await?;
        let rows = rows
            .iter()
            .map(|r| r.try_get(0))
            .collect::<std::result::Result<_, _>>()?;
        tx.commit().await?;
        Ok((spec, rows))
    }

    pub async fn baseline_scores(&self, workspace: &str, id: &str, model: &str) -> Result<Value> {
        let rows=self.db().await?.query(
            "SELECT o.task_id,avg(o.score) FROM grad_eval_outputs o JOIN grad_jobs j ON o.eval_id=j.id
             WHERE j.workspace_id=$1 AND j.id=$2 AND j.status='completed' AND o.model=$3 GROUP BY o.task_id",
            &[&workspace,&id,&model]).await?;
        let mut values = json!({});
        for row in rows {
            values[row.try_get::<_, &str>(0)?] = json!(row.try_get::<_, Option<f64>>(1)?);
        }
        Ok(values)
    }

    pub async fn transition_eval(
        &self,
        id: &str,
        guard: &Guard<'_>,
        status: &str,
        error: Option<&str>,
        report: Option<&Value>,
    ) -> Result<()> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        guard.lock(&tx, id).await?;
        if let Some(report) = report {
            let mut scored_version = None;
            if let Some(patches) = report["patches"].as_array().filter(|v| !v.is_empty()) {
                let row=tx.query_one("SELECT workspace_id,dataset_id FROM grad_evals JOIN grad_jobs USING(id) WHERE id=$1",&[&id]).await?;
                let (dataset, _) = self
                    .append_scores_in(&tx, row.try_get(0)?, row.try_get(1)?, patches, id)
                    .await?;
                scored_version = dataset["version"].as_i64().map(|n| n as i32);
            }
            tx.execute("UPDATE grad_eval_outputs o SET score=s.score FROM jsonb_to_recordset($2) AS s(id text,score float8)
                WHERE o.eval_id=$1 AND o.id=s.id",&[&id,&report["scores"]]).await?;
            tx.execute("UPDATE grad_evals SET summary=$2,gate=NULLIF($3,'null'::jsonb),
                total_cost_usd=$4,scored_dataset_version=CASE WHEN mode='score' THEN COALESCE($5,dataset_version) END WHERE id=$1",
                &[&id,&report["summary"],&report["gate"],&report["total_cost_usd"].as_f64().unwrap_or(0.),&scored_version]).await?;
        }
        let finished = tx.query(&format!("UPDATE grad_jobs SET status=$2,last_error=$3,worker_id=NULL,lease_expires_at=NULL,updated_at=now(),
            payload=CASE WHEN $2='queued' THEN payload||{} ELSE payload END,
            finished_at=CASE WHEN $2 IN ('completed','failed','cancelled') THEN now() END WHERE id=$1{}",
            crate::timing::CLAIMABLE, outcomes::returning()),
            &[&id,&status,&error]).await?;
        let mut done = Finished::read(&finished, Failure::JobError)?;
        if matches!(status, "completed" | "failed" | "cancelled") {
            done.add(labels::settle(&tx, id).await?);
        }
        outcomes::commit(tx, done).await
    }
}
