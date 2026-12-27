//! Reports append observations to a run. There is deliberately no claim,
//! billing, retry or scheduling operation in this write path.
use crate::{events::event, Store, StoreError};
use serde_json::{json, Value};

pub struct DeviceReport<'a> {
    pub id: &'a str,
    pub identity: &'a str,
    pub project: Option<&'a str>,
    pub config: &'a Value,
    pub digest: &'a str,
    pub steps: i32,
    pub offset: i64,
    pub metrics: &'a [Value],
    pub status: &'a str,
}

impl Store {
    pub async fn report_device(
        &self,
        ws: &str,
        report: DeviceReport<'_>,
    ) -> Result<Value, StoreError> {
        let DeviceReport {
            id,
            identity,
            project,
            config,
            digest,
            steps,
            offset,
            metrics,
            status,
        } = report;
        let name = crate::text(config, "name")?;
        let mut db = self.db().await?;
        let tx = db.transaction().await?;
        let state = json!({"executor":"device","owner":identity,"input":digest,"offset":0,"project":project,"cancel":false});
        // Only the first delivery resolves a project name. Retries stay
        // attached to the original ID even if the project is renamed.
        if offset == 0
            && tx
                .query_opt("SELECT 1 FROM grad_jobs WHERE id=$1", &[&id])
                .await?
                .is_none()
        {
            let project_id: Option<String> = match project {
                Some(name) => Some(
                    tx.query_opt(
                        "SELECT id FROM grad_projects WHERE workspace_id=$1 AND name=$2",
                        &[&ws, &name],
                    )
                    .await?
                    .ok_or(StoreError::NotFound)?
                    .get(0),
                ),
                None => None,
            };
            let created=tx.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,attempt,max_attempts,payload,created_at,updated_at,project_id)
                 VALUES($1,$2,'train','running',1,1,$3,now(),now(),$4) ON CONFLICT(id) DO NOTHING",&[&id,&ws,&state,&project_id]).await?;
            if created == 1 {
                tx.execute("INSERT INTO grad_runs(id,name,dataset_name,dataset_version,recipe_kind,resolved_config,price_per_million_tokens,total_steps)
                    VALUES ($1,$2,'local',0,'sft',$3,0,$4)",&[&id,&name,&config,&steps]).await?;
                event(
                    &tx,
                    id,
                    1,
                    "phase",
                    "training",
                    0,
                    &json!({"phase":"training"}),
                )
                .await?;
            }
        }
        let row=tx.query_opt("SELECT j.payload,j.status,j.project_id,to_jsonb(now()),r.current_step
               FROM grad_jobs j JOIN grad_runs r USING(id)
               WHERE j.id=$1 AND j.workspace_id=$2 AND j.payload->>'executor'='device'
                 AND j.payload->>'owner'=$3 AND r.resolved_config=$4 AND r.total_steps>=$5 FOR UPDATE",
               &[&id,&ws,&identity,&config,&steps]).await?.ok_or(StoreError::Conflict)?;
        let payload: Value = row.get(0);
        let current: &str = row.get(1);
        let project_id: &str = row.get(2);
        let timestamp: Value = row.get(3);
        let mut step: i32 = row.get(4);
        let mut cursor = payload["offset"].as_i64().ok_or(StoreError::Conflict)?;
        if payload["input"] != digest
            || payload["project"] != state["project"]
            || offset > cursor
            || (current != "running"
                && (current != status || offset + metrics.len() as i64 > cursor))
        {
            return Err(StoreError::Conflict);
        }
        // A lost response can leave the journal behind the server. Apply
        // only the missing suffix, even if the retry also closes the run.
        if current == "running" && offset + metrics.len() as i64 >= cursor {
            for metric in metrics.iter().skip((cursor - offset) as usize) {
                let mut point = metric.clone();
                let next = point["step"]
                    .as_i64()
                    .and_then(|i| i32::try_from(i).ok())
                    .ok_or(StoreError::InvalidRecord)?;
                if next < 0 {
                    return Err(StoreError::InvalidRecord);
                }
                // An OOM retry may resume from an earlier checkpoint. The
                // journal cursor, not the optimizer step, orders deliveries.
                step = step.max(next);
                point["timestamp"] = timestamp.clone();
                point["cost_usd"] = json!(0.0);
                cursor += 1;
                let seq = event(&tx, id, 1, "metric", &cursor.to_string(), next, &point)
                    .await?
                    .ok_or(StoreError::Conflict)?;
                if cursor == offset + metrics.len() as i64 {
                    point["seq"] = seq.into();
                    point["attempt"] = 1.into();
                    let tokens = point["tokens"].as_i64().ok_or(StoreError::InvalidRecord)?;
                    tx.execute("UPDATE grad_runs SET current_step=$2,total_steps=greatest(total_steps,$2),attempt_tokens=greatest(attempt_tokens,$3),latest_metric=$4 WHERE id=$1",&[&id,&step,&tokens,&point]).await?;
                }
            }
            tx.execute("UPDATE grad_jobs SET status=$2,payload=jsonb_set(payload,'{offset}',to_jsonb($3::bigint)),
                updated_at=now(),finished_at=CASE WHEN $2='running' THEN NULL ELSE now() END WHERE id=$1",&[&id,&status,&cursor]).await?;
        }
        tx.commit().await?;
        Ok(json!({"offset":cursor,"cancel_requested":payload["cancel"],"project_id":project_id}))
    }

    pub async fn request_device_cancel(
        &self,
        ws: &str,
        id: &str,
        identity: &str,
    ) -> Result<bool, StoreError> {
        let changed=self.db().await?.execute("UPDATE grad_jobs SET payload=jsonb_set(payload,'{cancel}','true')
            WHERE workspace_id=$1 AND id=$2 AND payload->>'executor'='device' AND payload->>'owner'=$3 AND status='running'",
            &[&ws,&id,&identity]).await?;
        Ok(changed == 1)
    }
}

impl Store {
    pub async fn save_device_model(
        &self,
        ws: &str,
        identity: &str,
        id: &str,
        upload: &str,
        key: &str,
        bytes: u64,
    ) -> Result<Value, StoreError> {
        let row=self.db().await?.query_opt("SELECT r.name,r.resolved_config->>'model' FROM grad_runs r JOIN grad_jobs j USING(id)
            WHERE j.id=$1 AND j.workspace_id=$2 AND j.payload->>'owner'=$3 AND j.payload->>'executor'='device'
            AND j.status='completed' AND r.recipe_kind='sft' AND r.resolved_config #>> '{adapter,kind}'='lora'",
            &[&id,&ws,&identity]).await?.ok_or(StoreError::NotFound)?;
        let name: &str = row.try_get(0)?;
        let model: &str = row.try_get(1)?;
        let payload = result_payload(id, name, model, upload, key, bytes);
        self.queue_import(ws, &payload, Some(&format!("device-result-{id}")))
            .await
    }
}

pub(crate) fn result_payload(
    id: &str,
    name: &str,
    model: &str,
    upload: &str,
    key: &str,
    bytes: u64,
) -> Value {
    json!({"upload_key":key,"device_run":id,"artifact":{"name":name,"format":"peft_lora","base_model":model,
            "source":{"kind":"upload","upload_id":upload,"size_bytes":bytes},"artifact_id":null,"error_code":null,
            "provenance":{"source":"run","run_id":id}}})
}
