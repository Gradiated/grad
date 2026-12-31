use super::*;
use crate::page::{decode_cursor, encode_cursor};

pub struct Operation {
    pub kind: String,
    /// Absent for keyed snapshot requests and server-sequenced endpoint samples.
    pub seq: Option<i32>,
    pub snapshot: Option<i32>,
    pub client_key: Option<String>,
    pub deadline_s: i32,
    pub tokens: i64,
    pub body: Value,
    pub media_kinds: std::collections::BTreeMap<String, &'static str>,
    pub adapter: Option<Value>,
}

#[derive(Debug, thiserror::Error)]
pub enum SubmitError {
    #[error("{0}")]
    Store(#[from] StoreError),
    #[error("{0}")]
    Refused(&'static str),
}

impl From<crate::tokio_postgres::Error> for SubmitError {
    fn from(error: crate::tokio_postgres::Error) -> Self {
        Self::Store(error.into())
    }
}

const OP: &str = include_str!("operation.sql");

fn operation(row: &crate::tokio_postgres::Row) -> Result<Value> {
    let mut op: Value = row.try_get(0)?;
    // Read generated text directly as JSON. Casting to JSONB would reject escaped NULs.
    if let Some(result) = row.try_get::<_, Option<Value>>(2)? {
        op["result"] = result;
    }
    Ok(op)
}

pub(super) async fn payload(
    store: &Store,
    ws: &str,
    id: &str,
    value: &Value,
) -> Result<(Option<Value>, Option<String>)> {
    let bytes = serde_json::to_vec(value).map_err(|_| StoreError::InvalidRecord)?;
    if bytes.len() <= 256 * 1024 {
        return Ok((Some(value.clone()), None));
    }
    let workspace = crate::workspace_key(ws);
    let key = format!(
        "ws/{workspace}/trainers/{id}/ops/{}.json",
        new_id("payload")
    );
    store.objects()?.put(&key, bytes).await?;
    Ok((None, Some(key)))
}

pub(super) async fn expire(tx: &Transaction<'_>, id: &str) -> Result<()> {
    tx.execute(
        "UPDATE grad_trainer_ops SET status='failed',finished_at=now(),
        error=jsonb_build_object('code','deadline_exceeded','message','Sample deadline elapsed.')
        WHERE trainer_id=$1 AND lane='sample' AND status='queued' AND deadline_at<=now()",
        &[&id],
    )
    .await?;
    tx.execute("UPDATE grad_trainer_snapshots s SET status='released',released_at=now()
        FROM grad_trainers t WHERE s.trainer_id=t.id AND t.id=$1 AND s.status='live'
        AND coalesce(s.last_sample_at,s.created_at)+t.snapshot_ttl_s*interval '1 second'<now()
        AND NOT EXISTS(SELECT 1 FROM grad_trainer_ops o WHERE o.trainer_id=t.id AND o.snapshot_seq=s.seq AND o.status IN ('queued','running'))",&[&id]).await?;
    Ok(())
}

impl Store {
    pub async fn submit_trainer_op(
        &self,
        ws: &str,
        id: &str,
        op: &Operation,
    ) -> std::result::Result<(Value, bool), SubmitError> {
        use SubmitError::Refused;
        let fingerprint =
            hash(json!([op.kind, op.seq, op.snapshot, op.deadline_s, op.body]).to_string());
        let lane = if op.client_key.is_some() {
            "sample"
        } else {
            "train"
        };
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let t = lock(&tx, ws, id).await?;
        expire(&tx, id).await?;
        // A compatibility endpoint has no client sequence to replay. Allocate
        // one while holding the trainer lock, even for identical prompts.
        let seq = if op.kind == "sample" && lane == "train" && op.seq.is_none() {
            let last = t["next_seq"].as_i64().ok_or(StoreError::InvalidRecord)?;
            Some(i32::try_from(last + 1).map_err(|_| Refused("seq_conflict"))?)
        } else {
            op.seq
        };
        let known=tx.query_opt("SELECT id,request_hash FROM grad_trainer_ops WHERE trainer_id=$1 AND (seq=$2 OR client_key=$3)",&[&id,&seq,&op.client_key]).await?;
        if let Some(row) = known {
            if row.try_get::<_, String>(1)? != fingerprint {
                return Err(Refused(if lane == "sample" {
                    "request_key_conflict"
                } else {
                    "seq_conflict"
                }));
            }
            let op_id: String = row.try_get(0)?;
            tx.commit().await?;
            drop(client);
            return Ok((self.trainer_op(ws, id, &op_id).await?, false));
        }
        if t["status"] == "failed" {
            return Err(Refused("trainer_failed"));
        }
        if !t["close_seq"].is_null() || t["status"] == "completed" {
            return Err(Refused("trainer_closed"));
        }
        if seq.is_some_and(|s| Some(i64::from(s) - 1) != t["next_seq"].as_i64()) {
            return Err(Refused("seq_conflict"));
        }
        if let Some(snapshot) = op.snapshot {
            if tx.execute("UPDATE grad_trainer_snapshots SET last_sample_at=now() WHERE trainer_id=$1 AND seq=$2 AND status!='released'",&[&id,&snapshot]).await?==0 {
                return Err(Refused("snapshot_released"))
            }
        }
        if op.kind == "snapshot" {
            let count:i64=tx.query_one("SELECT COUNT(*) FROM grad_trainer_snapshots WHERE trainer_id=$1 AND status!='released'",&[&id]).await?.try_get(0)?;
            if count >= t["max_snapshots"].as_i64().unwrap_or(4) {
                return Err(Refused("too_many_snapshots"));
            }
            tx.execute("INSERT INTO grad_trainer_snapshots(trainer_id,seq,status,created_at) VALUES($1,$2,'pending',now())",&[&id,&seq]).await?;
        }
        let reservations=tx.query_one("SELECT COALESCE(sum(max_tokens),0)::bigint, count(*) FILTER(WHERE lane='sample') FROM grad_trainer_ops WHERE trainer_id=$1 AND status IN ('queued','running')",&[&id]).await?;
        if lane == "sample" && reservations.try_get::<_, i64>(1)? >= 1024 {
            return Err(Refused("sample_queue_full"));
        }
        let reserved = reservations.try_get::<_, i64>(0)?.saturating_add(op.tokens);
        let price = t["price_per_million_tokens"]
            .as_f64()
            .ok_or(StoreError::InvalidRecord)?;
        if t["cost_usd"].as_f64().unwrap_or_default() + reserved as f64 * price / 1e6
            > t["max_cost_usd"].as_f64().unwrap_or_default()
        {
            return Err(Refused("budget_exceeded"));
        }
        let sample_key =
            if op.kind == "sample" && op.body["seed"].is_null() && op.body["stream"] != true {
                let mut cfg = op.body.clone();
                if let Some(m) = cfg.as_object_mut() {
                    m.remove("prompts");
                }
                Some(hash(cfg.to_string()))
            } else {
                None
            };
        // A replay can outlive its input media. Only new work needs live
        // rows, locked through publication so retention cannot remove them.
        let media_ids: Vec<_> = op.media_kinds.keys().collect();
        if !media_ids.is_empty() {
            let rows = tx.query("SELECT id,kind FROM grad_media WHERE workspace_id=$1 AND id=ANY($2) ORDER BY id FOR SHARE",&[&ws,&media_ids]).await?;
            if rows.len() != media_ids.len() {
                return Err(Refused("media_not_found"));
            }
            for row in rows {
                if op.media_kinds.get(row.get::<_, &str>(0)).copied() != Some(row.get::<_, &str>(1))
                {
                    return Err(Refused("invalid_media"));
                }
            }
        }
        let (body, key) = payload(self, ws, id, &op.body).await?;
        let op_id = new_id("op");
        tx.execute("INSERT INTO grad_trainer_ops(trainer_id,seq,id,type,status,request,request_key,max_tokens,request_hash,created_at,
            lane,snapshot_seq,client_key,sample_key,deadline_at,media_ids,adapter_ref)
            VALUES($1,$2,$3,$4,'queued',$5,$6,$7,$8,now(),$9,$10,$11,$12,CASE WHEN $9='sample' THEN now()+$13::int * interval '1 second' END,$14,$15)",
            &[&id,&seq,&op_id,&op.kind,&body,&key,&op.tokens,&fingerprint,&lane,&op.snapshot,&op.client_key,&sample_key,&op.deadline_s,&media_ids,&op.adapter]).await?;
        tx.execute(
            "UPDATE grad_trainers SET next_seq=coalesce($2,next_seq),last_op_at=now() WHERE id=$1",
            &[&id, &seq],
        )
        .await?;
        tx.execute("UPDATE grad_jobs SET status=CASE WHEN status='parked' THEN 'queued' ELSE status END,updated_at=now() WHERE id=$1",&[&id]).await?;
        tx.commit().await?;
        drop(client);
        self.notify(id).await;
        Ok((self.trainer_op(ws, id, &op_id).await?, true))
    }

    pub async fn trainer_op(&self, ws: &str, id: &str, op: &str) -> Result<Value> {
        let row = self
            .db()
            .await?
            .query_opt(&format!("{OP} AND o.id=$3"), &[&ws, &id, &op])
            .await?
            .ok_or(StoreError::NotFound)?;
        operation(&row)
    }

    pub async fn trainer_ops(
        &self,
        ws: &str,
        id: &str,
        after: Option<i32>,
        cursor: Option<&str>,
        limit: u32,
        ids: Option<&[String]>,
    ) -> Result<Value> {
        let before = cursor
            .map(|c| decode_cursor(c).and_then(|v| v[0].as_i64().ok_or(StoreError::InvalidCursor)))
            .transpose()?;
        let client = self.db().await?;
        let rows = if let Some(ids) = ids {
            client.query(&format!("{OP} AND o.id=ANY($3) AND o.status IN ('done','failed') ORDER BY o.queue_order"),&[&ws,&id,&ids]).await?
        } else if let Some(seq) = after {
            client.query(&format!("{OP} AND o.seq>$3 AND o.status IN ('done','failed') ORDER BY o.seq LIMIT $4"),&[&ws,&id,&seq,&i64::from(limit)]).await?
        } else {
            client.query(&format!("{OP} AND ($3::bigint IS NULL OR o.queue_order<$3) ORDER BY o.queue_order DESC LIMIT $4"),&[&ws,&id,&before,&(i64::from(limit)+1)]).await?
        };
        let limit = limit as usize;
        let next = if rows.len() > limit && limit > 0 {
            Some(encode_cursor(&json!([
                rows[limit - 1].try_get::<_, i64>(1)?
            ])))
        } else {
            None
        };
        let page = rows
            .iter()
            .take(limit)
            .map(operation)
            .collect::<Result<Vec<_>>>()?;
        Ok(json!({"data":page,"next_cursor":next}))
    }

    pub async fn trainer_snapshots(
        &self,
        ws: &str,
        id: &str,
        release: Option<i32>,
    ) -> Result<Value> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        lock(&tx, ws, id).await?;
        expire(&tx, id).await?;
        if let Some(seq) = release {
            tx.execute("UPDATE grad_trainer_snapshots SET status='released',released_at=coalesce(released_at,now()) WHERE trainer_id=$1 AND seq=$2",&[&id,&seq]).await?;
            tx.execute("UPDATE grad_trainer_ops SET status='failed',error=jsonb_build_object('code','snapshot_released','message','The snapshot was released.'),finished_at=now()
             WHERE trainer_id=$1 AND snapshot_seq=$2 AND status='queued' AND lane='sample'",&[&id,&seq]).await?;
        }
        let rows = tx
            .query(
                "SELECT to_jsonb(s) FROM grad_trainer_snapshots s WHERE trainer_id=$1 AND
            (seq=$2 OR ($2::int IS NULL AND status!='released')) ORDER BY seq",
                &[&id, &release],
            )
            .await?;
        tx.commit().await?;
        let mut data = rows
            .iter()
            .map(|r| r.try_get::<_, Value>(0))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if release.is_some() {
            data.pop().ok_or(StoreError::NotFound)
        } else {
            Ok(json!({"data":data}))
        }
    }
}
