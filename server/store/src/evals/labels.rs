use super::{Result, Store, StoreError, Transaction};
use crate::outcomes::{self, Failure, Finished};
use serde_json::Value;

/// Job completion and publication of scored labels are one transaction. A
/// worker cannot claim a run against a partially written set of answers.
pub(super) async fn settle(tx: &Transaction<'_>, id: &str) -> Result<Finished> {
    crate::checkpoints::record_eval(tx, id).await?;
    let runs = tx.query(
        &format!("UPDATE grad_jobs run SET waiting_on=NULL, updated_at=now(), payload=run.payload||{},
            status=CASE WHEN e.status='completed' THEN run.status ELSE 'cancelled' END,
            finished_at=CASE WHEN e.status<>'completed' THEN now() END,
            last_error=CASE WHEN e.status<>'completed' THEN
              'Cancelled because labeling eval '||e.id||' ended '||e.status||coalesce(': '||e.last_error,'') END
         FROM grad_jobs e WHERE e.id=$1 AND e.kind='eval' AND run.waiting_on=e.id
           AND run.workspace_id=e.workspace_id AND run.status='queued' AND run.kind='train'
         RETURNING {}", crate::timing::CLAIMABLE, outcomes::columns("run")),
        &[&id]).await?;
    Finished::read(&runs, Failure::JobError)
}

impl Store {
    /// Keep each candidate's answer in the same prompt group and preserve the
    /// serving cost separately from judge charges for router calibration.
    pub(crate) async fn label_records(&self, ws: &str, eval_id: &str) -> Result<Vec<Value>> {
        let rows=self.db().await?.query(
            r#"SELECT jsonb_build_object('id',o.id,'group_id',o.eval_id||':'||o.task_index,
                  'messages',o.input||jsonb_build_array(jsonb_build_object('role','assistant','content',o.output)),
                  'metadata',jsonb_build_object('model',o.model),'scores',jsonb_build_object('rubric',o.score))
                || CASE WHEN e.model_targets->o.model->>'price_per_million_tokens' IS NULL
                    THEN '{}'::jsonb ELSE jsonb_build_object('metrics',jsonb_build_object('cost_usd',
                        (o.prompt_tokens::bigint+o.completion_tokens) *
                        (e.model_targets->o.model->>'price_per_million_tokens')::float8 / 1000000)) END
               FROM grad_eval_outputs o JOIN grad_evals e ON e.id=o.eval_id JOIN grad_jobs j ON j.id=e.id
               WHERE j.workspace_id=$1 AND j.id=$2 AND j.status='completed' AND o.output IS NOT NULL
               ORDER BY o.task_index,o.model COLLATE "C",o.sample_index"#,
            &[&ws,&eval_id]).await?;
        if rows.is_empty() {
            return Err(StoreError::NotFound);
        }
        rows.iter().map(|row| Ok(row.try_get(0)?)).collect()
    }
}
