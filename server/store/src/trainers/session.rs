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
    first_turn: bool,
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
                "UPDATE grad_endpoint_sessions SET lease_expires_at=now()+interval '60 seconds',
                expires_at=greatest(expires_at,now()+interval '60 seconds')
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
        let mut client = self.store.client().await?;
        let tx = client.transaction().await?;
        if self.first_turn {
            // Serialize additions with admissions and other first saves across replicas.
            tx.query_opt(
                "SELECT 1 FROM grad_jobs WHERE id=$1 FOR NO KEY UPDATE",
                &[&self.trainer],
            )
            .await?
            .ok_or(StoreError::Conflict)?;
        }
        let n = tx
            .execute(
                "UPDATE grad_endpoint_sessions SET trajectories=$4,expires_at=now()+interval '24 hours',
                    pending=false,lease_owner=NULL,lease_expires_at=NULL
                 WHERE trainer_id=$1 AND name=$2 AND lease_owner=$3 AND lease_expires_at>clock_timestamp()",
                &[&self.trainer, &self.name, &self.owner, &Value::Array(rows)],
            )
            .await?;
        if n != 1 {
            return Err(StoreError::Conflict);
        }
        if self.first_turn {
            // Keep this save and the 1023 most recent other histories, protecting live turns.
            // If all slots are leased, roll back instead of evicting an active conversation.
            let victim = tx
                .query_opt(
                    "SELECT name,coalesce(lease_expires_at>now(),false) AS active
                     FROM grad_endpoint_sessions
                     WHERE trainer_id=$1 AND name<>$2 AND NOT pending AND expires_at>now()
                     ORDER BY active DESC,expires_at DESC,name OFFSET 1023 LIMIT 1",
                    &[&self.trainer, &self.name],
                )
                .await?;
            if let Some(row) = victim {
                if row.try_get::<_, bool>("active")? {
                    return Err(StoreError::Conflict);
                }
                let name: &str = row.try_get("name")?;
                let removed = tx
                    .execute(
                        "DELETE FROM grad_endpoint_sessions WHERE trainer_id=$1 AND name=$2
                     AND (lease_owner IS NULL OR lease_expires_at<=now())",
                        &[&self.trainer, &name],
                    )
                    .await?;
                if removed == 0 {
                    return Err(StoreError::Conflict);
                }
            }
        }
        tx.commit().await?;
        self.released = true;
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
        let release = if self.first_turn {
            "DELETE FROM grad_endpoint_sessions WHERE trainer_id=$1 AND name=$2 AND lease_owner=$3"
        } else {
            "UPDATE grad_endpoint_sessions SET lease_owner=NULL,lease_expires_at=NULL
             WHERE trainer_id=$1 AND name=$2 AND lease_owner=$3"
        };
        runtime.spawn(async move {
            if let Ok(client) = store.client().await {
                let _ = client.execute(release, &[&args.0, &args.1, &args.2]).await;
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
        // A first save must not evict a session while another replica acquires it.
        tx.query_opt("SELECT 1 FROM grad_jobs WHERE id=$1 AND workspace_id=$2 AND kind='trainer' FOR NO KEY UPDATE",
            &[&id,&ws]).await?.ok_or(StoreError::NotFound)?;
        // A placeholder expires with its lease if the server exits before Drop runs.
        let row = tx
            .query_opt(
                "INSERT INTO grad_endpoint_sessions AS s
                (trainer_id,name,lease_owner,lease_expires_at,expires_at,pending)
             VALUES($1,$2,$3,now()+interval '60 seconds',now()+interval '60 seconds',true)
             ON CONFLICT(trainer_id,name) DO UPDATE SET
                lease_owner=excluded.lease_owner,lease_expires_at=excluded.lease_expires_at,
                trajectories=CASE WHEN s.expires_at<=now() THEN '[]'::json ELSE s.trajectories END,
                pending=s.expires_at<=now() OR s.pending,
                expires_at=greatest(s.expires_at,excluded.expires_at)
             WHERE s.lease_owner IS NULL OR s.lease_expires_at<=now()
             RETURNING trajectories",
                &[&id, &name, &owner],
            )
            .await?;
        let Some(row) = row else { return Ok(None) };
        let rows: Value = row.try_get(0)?;
        let Value::Array(rows) = rows else {
            return Err(StoreError::InvalidRecord);
        };
        tx.commit().await?;
        Ok(Some((
            Conversation {
                store: self.clone(),
                trainer: id.into(),
                name: name.into(),
                owner,
                renewed: Instant::now(),
                first_turn: rows.is_empty(),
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
}
