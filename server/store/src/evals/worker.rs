use super::{Guard, Lease, Result, Store, StoreError};
use crate::{
    outcomes::{self, Failure, Finished},
    timing,
};
use serde_json::{json, Value};

impl Store {
    pub async fn claim_eval(&self, worker: &str, key: &str, seconds: i32) -> Result<Option<Value>> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        // A worker process has a unique ID and executes a single job at a time.
        // Re-deliver its current lease if the original claim response was lost.
        tx.query_one(
            "SELECT pg_advisory_xact_lock(72419033, hashtext($1))",
            &[&worker],
        )
        .await?;
        let active = tx
            .query_opt(
                "SELECT id,attempt FROM grad_jobs WHERE kind='eval' AND status='running'
             AND worker_id=$1 AND worker_key=$2 AND lease_expires_at>now()
             ORDER BY created_at,id LIMIT 1 FOR UPDATE",
                &[&worker, &key],
            )
            .await?;
        if let Some(row) = active {
            let id: String = row.try_get(0)?;
            let lease = Lease {
                worker: worker.into(),
                key: key.into(),
                attempt: row.try_get(1)?,
            };
            tx.commit().await?;
            drop(client);
            return self.eval_for_worker(&id, &lease).await.map(Some);
        }
        // A lease that ran out of attempts has failed_attempts at max_attempts.
        let expired=tx.query(&format!("UPDATE grad_jobs SET status='failed',finished_at=now(),updated_at=now(),worker_id=NULL,lease_expires_at=NULL,
                worker_key=NULL,failed_attempts=failed_attempts+(status='running')::int,
                last_error=CASE WHEN status='running' THEN 'Evaluation worker lease expired' ELSE 'Evaluation timed out waiting for client inputs' END
            WHERE kind='eval' AND ((status='running' AND failed_attempts+1>=max_attempts AND lease_expires_at<=now())
            OR (status IN ('awaiting_outputs','awaiting_scores') AND updated_at<now()-interval '24 hours')) RETURNING id,{}",
            outcomes::columns("grad_jobs")),&[]).await?;
        let mut done = Finished::read(&expired, Failure::JobError)?;
        for row in &expired {
            done.add(super::labels::settle(&tx, row.try_get(0)?).await?);
        }
        tx.execute(
            "UPDATE grad_jobs SET worker_id=NULL,lease_expires_at=NULL
             WHERE kind='eval' AND status='cancelled' AND lease_expires_at<=now()",
            &[],
        )
        .await?;
        let Some(id) = self.candidate(&tx, crate::limits::Pool::Eval).await? else {
            outcomes::commit(tx, done).await?;
            return Ok(None);
        };
        // A running candidate lost its lease. Account for it once, as part
        // of the new claim. Queued handoffs have already spent their budget.
        let row=tx.query_one(&format!("UPDATE grad_jobs SET status='running',attempt=attempt+1,billed_through=0,billed_cost=0,worker_id=$1,worker_key=$2,
            failed_attempts=failed_attempts+(status='running')::int,payload=payload-'abandoned_by'-'eval_retry_at',
            lease_seconds=$3,lease_expires_at=now()+make_interval(secs=>$3::int),updated_at=now(),last_error=NULL
            WHERE id=$4 RETURNING attempt,{}",timing::columns("grad_jobs")),&[&worker,&key,&seconds,&id]).await?;
        let attempt = row.try_get(0)?;
        let timed = timing::Timed::claim(&row)?;
        outcomes::commit(tx, done).await?;
        timed.record();
        drop(client);
        self.eval_for_worker(
            &id,
            &Lease {
                worker: worker.into(),
                key: key.into(),
                attempt,
            },
        )
        .await
        .map(Some)
    }

    pub async fn eval_for_worker(&self, id: &str, lease: &Lease) -> Result<Value> {
        let row=self.db().await?.query_opt("SELECT to_jsonb(e) || jsonb_build_object(
            'workspace_id',j.workspace_id,'status',j.status,'attempt',j.attempt,'lease_seconds',j.lease_seconds,
            'lease_expires_at',j.lease_expires_at,'record_count',v.record_count)
            FROM grad_jobs j JOIN grad_evals e USING (id)
            JOIN grad_dataset_versions v ON v.dataset_id=e.dataset_id AND v.version=e.dataset_version
            WHERE j.id=$1 AND j.worker_id=$2 AND j.worker_key=$3 AND j.attempt=$4 AND j.status IN ('running','cancelled')
              AND j.lease_expires_at>now()", &[&id,&lease.worker,&lease.key,&lease.attempt]).await?;
        Ok(row.ok_or(StoreError::Conflict)?.try_get(0)?)
    }

    pub async fn eval_closed_by(&self, id: &str, lease: &Lease) -> Result<String> {
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT workspace_id FROM grad_jobs WHERE id=$1 AND worker_key=$2 AND attempt=$3
            AND kind='eval' AND worker_id IS NULL AND status<>'running'
            AND (status<>'queued' OR payload->>'abandoned_by'=$4)",
                &[&id, &lease.key, &lease.attempt, &lease.worker],
            )
            .await?;
        Ok(row.ok_or(StoreError::Conflict)?.try_get(0)?)
    }

    pub async fn abandon_eval(
        &self,
        id: &str,
        lease: &Lease,
        preempted: bool,
        error: Option<&str>,
    ) -> Result<()> {
        self.abandon_eval_after(id, lease, preempted, error, 0)
            .await
    }

    pub async fn abandon_eval_after(
        &self,
        id: &str,
        lease: &Lease,
        preempted: bool,
        error: Option<&str>,
        retry_after_seconds: u64,
    ) -> Result<()> {
        let delay = i32::try_from(retry_after_seconds)
            .ok()
            .filter(|n| *n <= 86_400)
            .ok_or(StoreError::InvalidRecord)?;
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        if let Err(error) = Guard::Worker(lease).lock(&tx, id).await {
            // A duplicate handoff can lock the already requeued row. Finish
            // rollback before returning so an immediate SKIP LOCKED claim sees it.
            tx.rollback().await?;
            return Err(error);
        }
        // A validator can commit useful work without spending tokens. Only
        // cells first written or judged by this lease reset the restart budget.
        let row = tx
            .query_one(
                "SELECT failed_attempts,max_attempts,preemptions,
                EXISTS (SELECT 1 FROM grad_eval_outputs o WHERE o.eval_id=j.id
                  AND (o.attempt=j.attempt OR o.judge_attempt=j.attempt))
             FROM grad_jobs j WHERE j.id=$1",
                &[&id],
            )
            .await?;
        let mut failures: i32 = row.try_get(0)?;
        let max_attempts: i32 = row.try_get(1)?;
        let mut preemptions: i32 = row.try_get(2)?;
        let max_preemptions = self.policy.max_preemptions;
        let (reason, failed) = if preempted {
            preemptions = if row.try_get(3)? { 0 } else { preemptions + 1 };
            ("Compute reclaimed", preemptions >= max_preemptions)
        } else {
            failures += 1;
            ("Worker error", failures >= max_attempts)
        };
        let mut message = format!("{reason} on eval attempt {}", lease.attempt);
        if let Some(error) = error.filter(|s| !s.is_empty()) {
            message.push_str(": ");
            message.extend(error.chars().take(200));
        }
        if !failed {
            message.push_str(". Requeued.");
        } else if preempted {
            message.push_str(&format!(
                ". Reached {preemptions} preemptions without progress."
            ));
        } else {
            message.push_str(&format!(". Reached {failures} failed attempts."));
        }
        let abandoned = tx
            .query(
                &format!(
                    "UPDATE grad_jobs SET status=CASE WHEN $2 THEN 'failed' ELSE 'queued' END,
                failed_attempts=$3,preemptions=$4,last_error=$5,updated_at=now(),
                finished_at=CASE WHEN $2 THEN now() END,
                payload=payload||jsonb_build_object('abandoned_by',worker_id)||
                    CASE WHEN NOT $2 AND $6::int>0 THEN jsonb_build_object(
                        'eval_retry_at',now()+make_interval(secs=>$6::int)) ELSE '{{}}'::jsonb END,
                worker_id=NULL,lease_expires_at=NULL WHERE id=$1{}",
                    outcomes::returning()
                ),
                &[&id, &failed, &failures, &preemptions, &message, &delay],
            )
            .await?;
        let cause = if preempted {
            Failure::PreemptionsExhausted
        } else {
            Failure::AttemptsExhausted
        };
        let mut done = Finished::read(&abandoned, cause)?;
        if failed {
            done.add(super::labels::settle(&tx, id).await?);
        }
        outcomes::commit(tx, done).await
    }

    pub async fn release_cancelled_eval(&self, id: &str, lease: &Lease) -> Result<()> {
        self.db().await?.execute("UPDATE grad_jobs SET worker_id=NULL,lease_expires_at=NULL
            WHERE kind='eval' AND status='cancelled' AND id=$1 AND worker_key=$2 AND worker_id=$3 AND attempt=$4",
            &[&id,&lease.key,&lease.worker,&lease.attempt]).await?;
        Ok(())
    }

    pub async fn heartbeat_eval(
        &self,
        id: &str,
        lease: &Lease,
        seconds: Option<i32>,
    ) -> Result<Value> {
        let row=self.db().await?.query_opt(
            "UPDATE grad_jobs SET lease_seconds=coalesce($5,lease_seconds),
               lease_expires_at=now()+make_interval(secs=>coalesce($5,lease_seconds)::int),updated_at=now()
             WHERE kind='eval' AND id=$1 AND worker_id=$2 AND worker_key=$3 AND attempt=$4
               AND status IN ('running','cancelled') AND lease_expires_at>now()
             RETURNING jsonb_build_object('status',status,'should_stop',status='cancelled',
               'stop_reason',CASE WHEN status='cancelled' THEN 'cancelled' END,'lease_expires_at',lease_expires_at)",
             &[&id,&lease.worker,&lease.key,&lease.attempt,&seconds]).await?;
        Ok(row.ok_or(StoreError::Conflict)?.try_get(0)?)
    }

    pub async fn eval_done(&self, id: &str, lease: &Lease) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        Guard::Worker(lease).lock(&tx, id).await?;
        let mut done = json!({});
        for row in tx.query("SELECT o.model,jsonb_agg(o.task_index::int8*e.samples+o.sample_index)
            FROM grad_eval_outputs o JOIN grad_evals e ON e.id=o.eval_id WHERE e.id=$1 GROUP BY o.model",&[&id]).await?{
            done[row.try_get::<_,&str>(0)?]=row.try_get(1)?;
        }
        tx.commit().await?;
        Ok(done)
    }
}
