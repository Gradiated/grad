use super::{Guard, Lease, Result, Store, StoreError};
use crate::{
    new_id,
    page::{decode_cursor, encode_cursor},
};
use serde_json::{json, Value};

#[derive(Default)]
pub struct Page<'a> {
    pub limit: usize,
    pub cursor: Option<&'a str>,
    pub model: Option<&'a str>,
    pub missing: Option<&'a str>,
    pub keys_only: bool,
    pub for_judging: bool,
}

impl Page<'_> {
    fn finish(&self, mut data: Vec<Value>, outcomes: bool) -> Value {
        let mut next = Value::Null;
        if data.len() > self.limit && self.limit > 0 {
            data.truncate(self.limit);
            let last = &data[self.limit - 1];
            let key = if outcomes {
                json!([last["task_index"], last["model"]])
            } else {
                json!([last["task_index"], last["model"], last["sample_index"]])
            };
            next = json!(encode_cursor(&key));
        }
        if outcomes {
            for row in &mut data {
                if let Some(row) = row.as_object_mut() {
                    row.remove("task_index");
                }
            }
        }
        json!({"data":data,"next_cursor":next})
    }

    fn key(&self, outcomes: bool) -> Result<(i32, String, i32)> {
        if self.limit == 0 || self.limit > 256 {
            return Err(StoreError::InvalidFilter);
        }
        let Some(cursor) = self.cursor else {
            return Ok((-1, String::new(), -1));
        };
        let key = decode_cursor(cursor)?;
        let parse = |v: &Value| {
            v.as_i64()
                .filter(|n| *n >= 0)
                .and_then(|n| i32::try_from(n).ok())
                .ok_or(StoreError::InvalidCursor)
        };
        if key.as_array().map(Vec::len) != Some(if outcomes { 2 } else { 3 }) {
            return Err(StoreError::InvalidCursor);
        }
        Ok((
            parse(&key[0])?,
            key[1]
                .as_str()
                .filter(|s| !s.contains('\0'))
                .ok_or(StoreError::InvalidCursor)?
                .into(),
            if outcomes { 0 } else { parse(&key[2])? },
        ))
    }
}

impl Store {
    pub async fn eval_outputs(&self, workspace: &str, id: &str, page: &Page<'_>) -> Result<Value> {
        let (index, model, sample) = page.key(false)?;
        let rows=self.db().await?.query("SELECT jsonb_build_object('id',o.id,'eval_id',eval_id,'task_index',task_index,
            'task_id',task_id,'model',model,'sample_index',sample_index) ||
            CASE WHEN $9 THEN '{}'::jsonb ELSE jsonb_build_object(
            'input',input,'output',output,'expected_output',expected_output,'record',record,'score',score,'scores',scores,
            'error',error,'usage',jsonb_build_object('prompt_tokens',prompt_tokens,'completion_tokens',completion_tokens),
            'trajectory',trajectory,'trajectory_key',trajectory_key) END
            FROM grad_eval_outputs o JOIN grad_jobs j ON j.id=o.eval_id
            WHERE j.workspace_id=$1 AND o.eval_id=$2 AND ($3::text IS NULL OR model=$3)
            AND ($4::text IS NULL OR (error IS NULL AND NOT (scores ? $4)))
            AND (task_index,model COLLATE \"C\",sample_index)>($5,$6,$7)
            AND (NOT $10 OR (error IS NULL AND judge_attempt IS NULL))
            ORDER BY task_index,model COLLATE \"C\",sample_index LIMIT $8",
            &[&workspace,&id,&page.model,&page.missing,&index,&model,&sample,&((page.limit+1) as i64),&page.keys_only,&page.for_judging]).await?;
        Ok(page.finish(
            rows.iter()
                .map(|r| r.try_get(0))
                .collect::<std::result::Result<_, _>>()?,
            false,
        ))
    }

    pub async fn eval_results(
        &self,
        workspace: &str,
        id: &str,
        page: &Page<'_>,
        threshold: Option<f64>,
    ) -> Result<Value> {
        let (index, model, _) = page.key(true)?;
        let rows=self.db().await?.query("SELECT jsonb_build_object('task_index',task_index,'task_id',task_id,'model',model,
            'score',round(avg(coalesce(score,0))::numeric,4),'passed',bool_or(coalesce(score,0)>=e.pass_threshold),
            'sample_scores',jsonb_agg(round(coalesce(score,0)::numeric,4) ORDER BY sample_index),
            'judge_model',e.judge_models->0,'record',(array_agg(record ORDER BY sample_index))[1])
            FROM grad_eval_outputs o JOIN grad_jobs j ON j.id=o.eval_id JOIN grad_evals e ON j.id=e.id
            WHERE j.workspace_id=$1 AND o.eval_id=$2 AND ($3::text IS NULL OR model=$3)
            AND (task_index,model COLLATE \"C\")>($4,$5)
            GROUP BY task_index,task_id,model,e.id
            HAVING $6::float8 IS NULL OR round(avg(coalesce(score,0))::numeric,4)<$6
            ORDER BY task_index,model COLLATE \"C\" LIMIT $7",
            &[&workspace,&id,&page.model,&index,&model,&threshold,&((page.limit+1) as i64)]).await?;
        Ok(page.finish(
            rows.iter()
                .map(|r| r.try_get(0))
                .collect::<std::result::Result<_, _>>()?,
            true,
        ))
    }

    pub async fn insert_eval_outputs(
        &self,
        ws: &str,
        id: &str,
        guard: &Guard<'_>,
        mut rows: Vec<Value>,
    ) -> Result<(u64, i32)> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let mut uploads = std::collections::BTreeMap::new();
        let attempt = match guard {
            Guard::Worker(l) => l.attempt,
            _ => 0,
        };
        for row in &mut rows {
            row["id"] = json!(new_id("evout"));
            // Never trust a client-supplied key. Keep the upload protected until commit.
            row["trajectory_key"] = Value::Null;
            if !row["trajectory"].is_null() {
                let bytes = serde_json::to_vec(&row["trajectory"])
                    .map_err(|_| StoreError::InvalidRecord)?;
                if bytes.len() > 16 * 1024 {
                    let key = format!(
                        "evals/{ws}/{id}/trajectories/{}.json",
                        crate::blobs::hash(&bytes)
                    );
                    uploads.entry(key.clone()).or_insert(bytes);
                    row["trajectory"] = Value::Null;
                    row["trajectory_key"] = json!(key);
                }
            }
        }
        if !uploads.is_empty() {
            guard.check(&tx, id, Some(ws), false).await?;
        }
        // Protect each digest from cleanup through commit. Heartbeats and cancellation
        // can still update the job during uploads. Recheck ownership after the last PUT.
        use futures_util::{stream, TryStreamExt};
        stream::iter(uploads.into_iter().map(Ok))
            .try_for_each_concurrent(8, |(key, bytes)| {
                let tx = &tx;
                async move {
                    crate::maintenance::protect_blob(tx, &key).await?;
                    self.objects()?.put(&key, bytes).await
                }
            })
            .await?;
        guard.check(&tx, id, Some(ws), true).await?;
        let batch=tx.query_one("WITH inserted AS (INSERT INTO grad_eval_outputs
            (id,eval_id,attempt,task_index,task_id,model,sample_index,record,input,output,expected_output,scores,error,
            prompt_tokens,completion_tokens,cost_usd,trajectory,trajectory_key,created_at)
            SELECT id,$1,$2,task_index,task_id,model,sample_index,record,input,output,expected_output,coalesce(scores,'{}'),
                error,coalesce(prompt_tokens,0),coalesce(completion_tokens,0),coalesce(cost_usd,0),trajectory,trajectory_key,statement_timestamp()
            FROM jsonb_to_recordset($3) x(id text,task_index int,task_id text,model text,sample_index int,record jsonb,input jsonb,
                 output text,expected_output jsonb,scores jsonb,error text,prompt_tokens int,completion_tokens int,cost_usd float8,trajectory jsonb,trajectory_key text)
            ON CONFLICT (eval_id,model,task_index,sample_index) DO NOTHING
            RETURNING prompt_tokens,completion_tokens,cost_usd)
            SELECT count(*),coalesce(sum(prompt_tokens::int8+completion_tokens),0)::int8,coalesce(sum(cost_usd),0) FROM inserted",
            &[&id,&attempt,&Value::Array(rows)]).await?;
        let accepted = batch.try_get::<_, i64>(0)? as u64;
        let generated=tx.query_one("UPDATE grad_evals SET generated=generated+$2,last_output_at=statement_timestamp() WHERE id=$1 RETURNING generated",
            &[&id,&(accepted as i32)]).await?.try_get(0)?;
        tx.execute(
            "UPDATE grad_jobs SET updated_at=statement_timestamp() WHERE id=$1",
            &[&id],
        )
        .await?;
        if accepted > 0 && attempt > 0 {
            bill(&tx, id, batch.try_get(1)?, batch.try_get(2)?).await?;
        }
        tx.commit().await?;
        Ok((accepted, generated))
    }

    /// Reclaim a bounded number of client submissions whose final aggregate
    /// did not commit. The job guard still fences cancellation and other finishers.
    pub async fn due_score_finalizations(&self) -> Result<Vec<(String, String)>> {
        let rows = self
            .db()
            .await?
            .query(
                "WITH due AS (
            SELECT id FROM grad_jobs WHERE kind='eval' AND status='awaiting_scores'
              AND payload ? 'finalize_scores' AND updated_at<now()-interval '30 seconds'
              AND coalesce((payload->>'score_retry_at')::timestamptz,updated_at)<=now()
            ORDER BY updated_at LIMIT 4 FOR UPDATE SKIP LOCKED)
            UPDATE grad_jobs j SET payload=j.payload||jsonb_build_object('score_retry_at',now()+interval '30 seconds') FROM due WHERE j.id=due.id
            RETURNING j.workspace_id,j.id",
                &[],
            )
            .await?;
        rows.iter()
            .map(|r| Ok((r.try_get(0)?, r.try_get(1)?)))
            .collect()
    }

    pub async fn set_eval_scores(
        &self,
        workspace: &str,
        id: &str,
        entries: &Value,
    ) -> Result<(i64, i64)> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        Guard::Client {
            workspace,
            status: "awaiting_scores",
        }
        .lock(&tx, id)
        .await?;
        let accepted=tx.query_one("WITH batches AS (SELECT output_id,jsonb_object_agg(scorer,score) scores,count(*) n
            FROM jsonb_to_recordset($2) x(output_id text,scorer text,score float8) GROUP BY output_id),
            writes AS (UPDATE grad_eval_outputs o SET scores=o.scores||b.scores FROM batches b
                WHERE o.eval_id=$1 AND o.id=b.output_id RETURNING b.n)
            SELECT coalesce(sum(n),0)::int8 FROM writes",&[&id,&entries]).await?.try_get(0)?;
        let pending=tx.query_one("SELECT count(*) FROM grad_eval_outputs o JOIN grad_evals e ON o.eval_id=e.id
            WHERE e.id=$1 AND o.error IS NULL AND NOT(o.scores ?& ARRAY(SELECT jsonb_array_elements_text(e.local_scorers)))",
            &[&id]).await?.try_get(0)?;
        tx.execute(
            "UPDATE grad_jobs SET updated_at=now(),payload=CASE WHEN $2
            THEN payload||jsonb_build_object('finalize_scores',true) ELSE payload END WHERE id=$1",
            &[&id, &(pending == 0)],
        )
        .await?;
        tx.commit().await?;
        Ok((accepted, pending))
    }

    pub async fn set_eval_judgments(
        &self,
        id: &str,
        lease: &Lease,
        entries: &Value,
    ) -> Result<u64> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        Guard::Worker(lease).lock(&tx, id).await?;
        let batch=tx.query_one("WITH updates AS (UPDATE grad_eval_outputs o SET scores=o.scores||x.scores,judge_attempt=$2,
            judge_tokens=x.judge_tokens,judge_cost_usd=x.judge_cost_usd,error=x.error
            FROM jsonb_to_recordset($3) x(output_id text,scores jsonb,judge_tokens int,judge_cost_usd float8,error text)
            WHERE o.eval_id=$1 AND o.id=x.output_id AND o.error IS NULL AND o.judge_attempt IS NULL
            RETURNING o.judge_tokens,o.judge_cost_usd)
            SELECT count(*),coalesce(sum(judge_tokens),0)::int8,coalesce(sum(judge_cost_usd),0) FROM updates",
            &[&id,&lease.attempt,&entries]).await?;
        let accepted = batch.try_get::<_, i64>(0)? as u64;
        if accepted > 0 {
            bill(&tx, id, batch.try_get(1)?, batch.try_get(2)?).await?;
        }
        tx.commit().await?;
        Ok(accepted)
    }
}

// A lease owns the job lock here. Repeated cells are ignored before billing.
async fn bill(tx: &super::Transaction<'_>, id: &str, tokens: i64, cost: f64) -> Result<()> {
    if tokens == 0 {
        return Ok(());
    }
    tx.execute("WITH totals AS (
          UPDATE grad_jobs SET billed_through=billed_through+$2,billed_cost=billed_cost+$3,billed_at=now() WHERE id=$1
          RETURNING id,workspace_id,attempt,billed_through,payload)
        INSERT INTO grad_usage(idempotency_key,workspace_id,kind,ref_id,attempt,tokens_from,tokens_through,tokens,cost_usd,
          price_version,created_at,amount_nano_usd,billed_by)
        SELECT concat('eval-usage:',id,':',attempt,':',billed_through),workspace_id,'eval',id,attempt,billed_through-$2,billed_through,
               $2,$3,coalesce(payload->>'price_version','catalog'),now(),round($3*1e9)::int8,
               coalesce(payload->>'billed_by','grad') FROM totals",&[&id,&tokens,&cost]).await?;
    Ok(())
}
