use super::*;
use std::time::{Duration, Instant};

pub struct Grant {
    pub ws: String,
    pub trainer: String,
    pub snapshot: Option<i32>,
    pub thinking: String,
    pub preserve: bool,
}

/// Fenced ownership avoids holding a pool connection open while waiting for
/// an inference worker. If a server dies a different replica can take over.
pub struct Conversation {
    store: Store,
    trainer: String,
    name: String,
    owner: String,
    renewed: Instant,
    released: bool,
}

impl Conversation {
    pub async fn renew(&mut self) -> Result<()> {
        if self.renewed.elapsed() < Duration::from_secs(10) {
            return Ok(());
        }
        let n = self
            .store
            .client()
            .await?
            .execute(
                "UPDATE grad_endpoint_sessions SET lease_expires_at=now()+interval '60 seconds'
            WHERE trainer_id=$1 AND name=$2 AND lease_owner=$3 AND lease_expires_at>now()",
                &[&self.trainer, &self.name, &self.owner],
            )
            .await?;
        if n != 1 {
            return Err(StoreError::Conflict);
        }
        self.renewed = Instant::now();
        Ok(())
    }

    pub async fn save(&mut self, rows: Vec<Value>) -> Result<()> {
        let n=self.store.client().await?.execute("UPDATE grad_endpoint_sessions SET trajectories=$4,expires_at=now()+interval '24 hours',
            lease_owner=NULL,lease_expires_at=NULL WHERE trainer_id=$1 AND name=$2 AND lease_owner=$3 AND lease_expires_at>now()",
            &[&self.trainer,&self.name,&self.owner,&Value::Array(rows)]).await?;
        self.released = true;
        if n != 1 {
            return Err(StoreError::Conflict);
        }
        Ok(())
    }
}

impl Drop for Conversation {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let store = self.store.clone();
        let args = (self.trainer.clone(), self.name.clone(), self.owner.clone());
        runtime.spawn(async move {
            if let Ok(client) = store.client().await {
                let _ = client
                    .execute(
                        "UPDATE grad_endpoint_sessions SET lease_owner=NULL,lease_expires_at=NULL
                    WHERE trainer_id=$1 AND name=$2 AND lease_owner=$3",
                        &[&args.0, &args.1, &args.2],
                    )
                    .await;
            }
        });
    }
}

impl Store {
    pub async fn issue_endpoint_grant(&self, digest: &[u8], grant: &Grant, ttl: i32) -> Result<()> {
        let n=self.client().await?.execute("INSERT INTO grad_endpoint_grants(token_hash,trainer_id,snapshot_seq,thinking,preserve_thinking,expires_at)
            SELECT $1,id,$7,$4,$5,now()+$6::int*interval '1 second' FROM grad_jobs WHERE id=$2 AND workspace_id=$3 AND kind='trainer'",
            &[&digest,&grant.trainer,&grant.ws,&grant.thinking,&grant.preserve,&ttl,&grant.snapshot]).await?;
        if n != 1 {
            return Err(StoreError::NotFound);
        }
        Ok(())
    }

    pub async fn endpoint_grant(&self, digest: &[u8]) -> Result<Option<Grant>> {
        let row = self
            .client()
            .await?
            .query_opt(
                "SELECT j.workspace_id,g.trainer_id,g.snapshot_seq,g.thinking,g.preserve_thinking
            FROM grad_endpoint_grants g JOIN grad_jobs j ON j.id=g.trainer_id
            WHERE token_hash=$1 AND expires_at>now()",
                &[&digest],
            )
            .await?;
        row.map(|r| {
            Ok(Grant {
                ws: r.try_get(0)?,
                trainer: r.try_get(1)?,
                snapshot: r.try_get(2)?,
                thinking: r.try_get(3)?,
                preserve: r.try_get(4)?,
            })
        })
        .transpose()
    }

    pub async fn conversation(
        &self,
        ws: &str,
        id: &str,
        name: &str,
    ) -> Result<Option<(Conversation, Vec<Value>)>> {
        let owner = new_id("lease");
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        // Serialize admission per trainer for the 1024 session limit.
        tx.query_opt("SELECT 1 FROM grad_jobs WHERE id=$1 AND workspace_id=$2 AND kind='trainer' FOR NO KEY UPDATE",
            &[&id,&ws]).await?.ok_or(StoreError::NotFound)?;
        let row=tx.query_opt("INSERT INTO grad_endpoint_sessions AS s (trainer_id,name,lease_owner,lease_expires_at,expires_at)
            VALUES($1,$2,$3,now()+interval '60 seconds',now()+interval '24 hours')
            ON CONFLICT(trainer_id,name) DO UPDATE SET lease_owner=excluded.lease_owner,lease_expires_at=excluded.lease_expires_at,
                trajectories=CASE WHEN s.expires_at<=now() THEN '[]'::json ELSE s.trajectories END,expires_at=excluded.expires_at
                WHERE s.lease_owner IS NULL OR s.lease_expires_at<=now()
            RETURNING trajectories",&[&id,&name,&owner]).await?;
        let Some(row) = row else { return Ok(None) };
        let rows: Value = row.try_get(0)?;
        let Value::Array(rows) = rows else {
            return Err(StoreError::InvalidRecord);
        };
        tx.execute(
            "DELETE FROM grad_endpoint_sessions WHERE trainer_id=$1 AND name IN (
            SELECT name FROM grad_endpoint_sessions WHERE trainer_id=$1
            ORDER BY (lease_expires_at>now()) DESC NULLS LAST,expires_at DESC OFFSET 1024)",
            &[&id],
        )
        .await?;
        tx.commit().await?;
        Ok(Some((
            Conversation {
                store: self.clone(),
                trainer: id.into(),
                name: name.into(),
                owner,
                renewed: Instant::now(),
                released: false,
            },
            rows,
        )))
    }

    pub async fn trajectories(&self, ws: &str, id: &str, name: Option<&str>) -> Result<Vec<Value>> {
        let rows=self.client().await?.query("SELECT s.trajectories FROM grad_endpoint_sessions s JOIN grad_jobs j ON j.id=s.trainer_id
            WHERE j.workspace_id=$1 AND j.id=$2 AND ($3::text IS NULL OR s.name=$3) AND s.expires_at>now() ORDER BY s.name",
            &[&ws,&id,&name]).await?;
        let mut all = Vec::new();
        for row in rows {
            if let Value::Array(data) = row.try_get::<_, Value>(0)? {
                all.extend(data)
            }
        }
        Ok(all)
    }

    pub async fn clear_trajectories(&self, ws: &str, id: &str, name: Option<&str>) -> Result<u64> {
        Ok(self.client().await?.execute("DELETE FROM grad_endpoint_sessions s USING grad_jobs j WHERE j.id=s.trainer_id
            AND j.workspace_id=$1 AND j.id=$2 AND ($3::text IS NULL OR s.name=$3) AND s.expires_at>now()",
            &[&ws,&id,&name]).await?)
    }

    pub async fn trainer_chunks(
        &self,
        ws: &str,
        id: &str,
        op: &str,
        after: i32,
    ) -> Result<Vec<Value>> {
        self.client()
            .await?
            .query(
                "SELECT c.chunk FROM grad_trainer_chunks c JOIN grad_trainer_ops o ON o.id=c.op_id
            JOIN grad_jobs j ON j.id=o.trainer_id WHERE j.workspace_id=$1 AND j.id=$2 AND c.op_id=$3
            AND c.seq>$4 ORDER BY c.seq LIMIT 128",
                &[&ws, &id, &op, &after],
            )
            .await?
            .into_iter()
            .map(|r| Ok(r.try_get(0)?))
            .collect()
    }

    pub async fn append_trainer_chunks(
        &self,
        id: &str,
        op: &str,
        body: &Value,
        start: Option<i32>,
        chunks: &[Value],
    ) -> Result<usize> {
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        worker::leased(&tx, id, body).await?;
        tx.query_opt("SELECT 1 FROM grad_trainer_ops WHERE trainer_id=$1 AND id=$2 AND attempt=$3 AND type='sample' AND status='running'",
            &[&id,&op,&worker::int(body,"attempt")?]).await?.ok_or(StoreError::Conflict)?;
        let next: i32 = tx
            .query_one(
                "SELECT coalesce(max(seq),0)+1 FROM grad_trainer_chunks WHERE op_id=$1",
                &[&op],
            )
            .await?
            .try_get(0)?;
        let first = start.unwrap_or(next);
        if first < 1 || first > next {
            return Err(StoreError::InvalidCursor);
        }
        let delta = &chunks[((next - first) as usize).min(chunks.len())..];
        if next as usize + delta.len() > 32769 {
            return Err(StoreError::InvalidFilter);
        }
        if !delta.is_empty() {
            tx.execute("INSERT INTO grad_trainer_chunks(op_id,seq,chunk)
                SELECT $1,$2::int+idx::int-1,chunk FROM json_array_elements($3) WITH ORDINALITY AS x(chunk,idx)",
                &[&op,&next,&Value::Array(delta.to_vec())]).await?;
        }
        tx.commit().await?;
        Ok(delta.len())
    }
}
