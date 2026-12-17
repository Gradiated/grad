use deadpool_postgres::tokio_postgres::Transaction;
use serde_json::{json, Value};

use crate::{
    page::{decode_cursor, encode_cursor},
    Store, StoreError,
};

pub(crate) async fn event(
    tx: &Transaction<'_>,
    id: &str,
    attempt: i32,
    kind: &str,
    key: &str,
    step: i32,
    payload: &Value,
) -> Result<Option<i64>, StoreError> {
    let row = tx.query_opt("INSERT INTO grad_job_events(job_id,attempt,type,key,step,payload,created_at)
        VALUES ($1,$2,$3,$4,$5,$6,now()) ON CONFLICT (job_id,attempt,type,key) DO NOTHING RETURNING seq",
        &[&id,&attempt,&kind,&key,&step,payload]).await?;
    Ok(row.map(|r| r.try_get(0)).transpose()?)
}

fn sequence(cursor: Option<&str>) -> Result<i64, StoreError> {
    let Some(cursor) = cursor else {
        return Ok(0);
    };
    let [seq]: [i64; 1] =
        serde_json::from_value(decode_cursor(cursor)?).map_err(|_| StoreError::InvalidCursor)?;
    if seq < 0 {
        return Err(StoreError::InvalidCursor);
    }
    Ok(seq)
}

#[derive(PartialEq)]
enum Stream {
    Events,
    Metrics,
    Curve,
}

impl Store {
    pub async fn metric_curve(
        &self,
        workspace: &str,
        id: &str,
        cursor: Option<&str>,
        max_points: u32,
        after_step: Option<i64>,
    ) -> Result<Option<Value>, StoreError> {
        self.events(workspace, id, cursor, max_points, Stream::Curve, after_step)
            .await
    }

    pub async fn run_events(
        &self,
        workspace: &str,
        id: &str,
        cursor: Option<&str>,
        limit: u32,
    ) -> Result<Option<Value>, StoreError> {
        self.events(workspace, id, cursor, limit, Stream::Events, None)
            .await
    }

    pub async fn run_metrics(
        &self,
        workspace: &str,
        id: &str,
        cursor: Option<&str>,
        limit: u32,
        after_step: Option<i64>,
    ) -> Result<Option<Value>, StoreError> {
        self.events(workspace, id, cursor, limit, Stream::Metrics, after_step)
            .await
    }

    async fn events(
        &self,
        workspace: &str,
        id: &str,
        cursor: Option<&str>,
        limit: u32,
        stream: Stream,
        after_step: Option<i64>,
    ) -> Result<Option<Value>, StoreError> {
        if limit == 0 {
            return Err(StoreError::InvalidFilter);
        }
        let limit = limit.min(5000) as usize;
        let mut seq = sequence(cursor)?;
        let Some(run) = self.run(workspace, id).await? else {
            return Ok(None);
        };
        let client = self.client().await?;
        let metrics_only = stream != Stream::Events;
        let rows = if stream == Stream::Curve {
            client
                .query(
                    include_str!("metric_curve.sql"),
                    &[&id, &seq, &(limit as i64)],
                )
                .await?
        } else {
            client
                .query(
                    "SELECT seq,attempt,type,step,payload,to_jsonb(created_at)
                FROM grad_job_events WHERE job_id=$1 AND seq>$2 AND (NOT $3 OR type='metric')
                AND type IN ('metric','phase','warning','log','attempt','checkpoint')
                ORDER BY seq LIMIT $4",
                    &[&id, &seq, &metrics_only, &((limit + 1) as i64)],
                )
                .await?
        };
        // Curves retain a separate sample of eval points and return in one page.
        let limit = if stream == Stream::Curve {
            rows.len()
        } else {
            limit
        };
        let mut data = Vec::new();
        for row in rows.iter().take(limit) {
            seq = row.try_get(0)?;
            let attempt = row.try_get::<_, i32>(1)?.max(1);
            let kind: &str = row.try_get(2)?;
            let step: i32 = row.try_get(3)?;
            let mut payload: Value = row.try_get(4)?;
            let timestamp: Value = row.try_get(5)?;
            let mut item = json!({"type":kind,"run_id":id,"seq":seq,"attempt":attempt,"timestamp":timestamp,"step":step});
            match kind {
                "metric" => {
                    payload["seq"] = seq.into();
                    payload["attempt"] = attempt.into();
                    if metrics_only {
                        if after_step.is_none_or(|s| i64::from(step) > s) {
                            data.push(payload);
                        }
                        continue;
                    }
                    item["timestamp"] = payload["timestamp"].clone();
                    item["metric"] = payload;
                }
                "phase" => {
                    for field in [
                        "phase",
                        "workers_online",
                        "autoscaling",
                        "queue_position",
                        "message",
                        "gpu",
                    ] {
                        item[field] = payload[field].clone();
                    }
                }
                "attempt" => {
                    for field in [
                        "step",
                        "event",
                        "reason",
                        "resume_step",
                        "max_attempts",
                        "message",
                    ] {
                        item[field] = payload[field].clone();
                    }
                }
                "checkpoint" => {
                    for field in ["checkpoint_id", "eval_score", "format"] {
                        item[field] = payload[field].clone();
                    }
                }
                _ => {
                    item["message"] = payload["message"].clone();
                    item["step"] = payload["step"].clone();
                }
            }
            data.push(item);
        }
        let more = rows.len() > limit;
        if !metrics_only && !more && !run["finished_at"].is_null() {
            data.push(json!({"type":"completed","run_id":id,"seq":seq,"attempt":run["attempt"].as_i64().unwrap_or(1).max(1),
                "timestamp":run["finished_at"],"status":run["status"],"run":run}));
        }
        let tail = encode_cursor(&json!([seq]));
        Ok(Some(
            json!({"run_id":id, "status":run["status"],"data":data,"next_cursor":more.then_some(&tail),"tail_cursor":tail}),
        ))
    }
}
