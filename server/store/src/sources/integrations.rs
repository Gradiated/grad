use crate::{new_id, page::Filter, RunQuery, Store, StoreError};
use deadpool_postgres::tokio_postgres::Transaction;
use serde_json::Value;

const PUBLIC: &str = concat!(
    "SELECT (to_jsonb(j)-'secret_name') || jsonb_build_object('used_by',usage.used_by) FROM grad_integrations j ",
    include_str!("integration.sql"),
    " WHERE true");
const USAGE: &str = concat!(
    "SELECT usage.used_by FROM (SELECT $1::text AS workspace_id,$2::text AS id) j ",
    include_str!("integration.sql")
);
type Result<T> = std::result::Result<T, StoreError>;

pub struct Sealed {
    pub key_id: String,
    pub nonce: Vec<u8>,
    pub ciphertext: Vec<u8>,
    pub wrapped_key: Option<Vec<u8>>,
}
pub struct Binding {
    pub id: String,
    pub name: String,
    pub provider: String,
    pub host: String,
    pub secret_name: Option<String>,
    pub encrypted: Option<Sealed>,
    pub revision: String,
}

async fn write_secret(tx: &Transaction<'_>, ws: &str, name: &str, s: &Sealed) -> Result<()> {
    tx.execute("INSERT INTO grad_secrets(id,workspace_id,name,key_id,nonce,ciphertext,wrapped_key,allowed_hosts,created_at,updated_at)
        VALUES($1,$2,$3,$4,$5,$6,$7,'{}',now(),now()) ON CONFLICT(workspace_id,name) DO UPDATE SET
        key_id=excluded.key_id,nonce=excluded.nonce,ciphertext=excluded.ciphertext,wrapped_key=excluded.wrapped_key,updated_at=now()",
        &[&new_id("sec"),&ws,&name,&s.key_id,&s.nonce,&s.ciphertext,&s.wrapped_key]).await?;
    Ok(())
}
async fn remove_unused(tx: &Transaction<'_>, ws: &str, name: Option<&str>) -> Result<()> {
    tx.execute(
        "DELETE FROM grad_secrets WHERE workspace_id=$1 AND name=$2 AND NOT EXISTS
        (SELECT 1 FROM grad_integrations WHERE workspace_id=$1 AND secret_name=$2)",
        &[&ws, &name],
    )
    .await?;
    Ok(())
}

impl Store {
    pub async fn integrations(
        &self,
        ws: &str,
        provider: Option<&str>,
        q: &RunQuery,
    ) -> Result<Value> {
        self.page(ws, q, PUBLIC, Filter::Provider(provider)).await
    }
    pub async fn integration(&self, ws: &str, name: &str) -> Result<Option<Value>> {
        let row = self
            .client()
            .await?
            .query_opt(
                &format!("{PUBLIC} AND j.workspace_id=$1 AND j.name=$2"),
                &[&ws, &name],
            )
            .await?;
        Ok(row.map(|r| r.try_get(0)).transpose()?)
    }
    pub async fn binding(&self, ws: &str, id: &str) -> Result<Binding> {
        let row=self.client().await?.query_opt("SELECT i.id,i.name,i.provider,i.host,i.secret_name,s.key_id,s.nonce,s.ciphertext,i.updated_at::text,s.wrapped_key
            FROM grad_integrations i LEFT JOIN grad_secrets s ON s.workspace_id=i.workspace_id AND s.name=i.secret_name
            WHERE i.workspace_id=$1 AND i.id=$2",&[&ws,&id]).await?.ok_or(StoreError::NotFound)?;
        let secret_name: Option<String> = row.try_get(4)?;
        let encrypted = if secret_name.is_some() {
            Some(Sealed {
                key_id: row.try_get(5)?,
                nonce: row.try_get(6)?,
                ciphertext: row.try_get(7)?,
                wrapped_key: row.try_get(9)?,
            })
        } else {
            None
        };
        Ok(Binding {
            id: row.try_get(0)?,
            name: row.try_get(1)?,
            provider: row.try_get(2)?,
            host: row.try_get(3)?,
            secret_name,
            encrypted,
            revision: row.try_get(8)?,
        })
    }
    pub async fn insert_integration(
        &self,
        ws: &str,
        id: &str,
        name: Option<&str>,
        provider: &str,
        host: &str,
        secret: Option<&Sealed>,
    ) -> Result<Value> {
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        let secret_name = secret.map(|_| format!("integration:{id}"));
        let mut inserted = None;
        for i in 1..=100 {
            let candidate = match name {
                Some(n) => n.to_string(),
                None if i == 1 => provider.to_string(),
                None => format!("{provider}-{i}"),
            };
            let n=tx.execute("INSERT INTO grad_integrations(id,workspace_id,name,provider,host,secret_name,created_at,updated_at)
               VALUES($1,$2,$3,$4,$5,$6,now(),now()) ON CONFLICT(workspace_id,name) DO NOTHING",
               &[&id,&ws,&candidate,&provider,&host,&secret_name]).await?;
            if n == 1 {
                inserted = Some(candidate);
                break;
            }
            if name.is_some() {
                return Err(StoreError::Conflict);
            }
        }
        let name = inserted.ok_or(StoreError::Conflict)?;
        if let (Some(key), Some(secret)) = (&secret_name, secret) {
            write_secret(&tx, ws, key, secret).await?;
        }
        let result = tx
            .query_one(
                &format!("{PUBLIC} AND j.workspace_id=$1 AND j.name=$2"),
                &[&ws, &name],
            )
            .await?
            .try_get(0)?;
        tx.commit().await?;
        Ok(result)
    }
    pub async fn rotate_integration(
        &self,
        ws: &str,
        old: &Binding,
        host: &str,
        secret: Option<&Sealed>,
    ) -> Result<Value> {
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        let secret_name = secret.map(|_| format!("integration:{}", old.id));
        let n=tx.execute("UPDATE grad_integrations SET host=$3,secret_name=$4,status='pending',last_error=NULL,updated_at=clock_timestamp()
            WHERE workspace_id=$1 AND id=$2 AND updated_at=$5::text::timestamptz",&[&ws,&old.id,&host,&secret_name,&old.revision]).await?;
        if n != 1 {
            return Err(StoreError::Conflict);
        }
        if let (Some(key), Some(secret)) = (&secret_name, secret) {
            write_secret(&tx, ws, key, secret).await?;
        }
        remove_unused(&tx, ws, old.secret_name.as_deref()).await?;
        tx.execute("UPDATE grad_sources SET status='active',paused_reason=NULL,consecutive_failures=0,updated_at=now(),
            next_sync_at=CASE WHEN schedule IS NOT NULL THEN now() END WHERE workspace_id=$1 AND integration_id=$2 AND status='paused'",
            &[&ws,&old.id]).await?;
        tx.commit().await?;
        drop(client);
        self.integration(ws, &old.name)
            .await?
            .ok_or(StoreError::NotFound)
    }
    pub async fn check_integration(
        &self,
        ws: &str,
        binding: &Binding,
        error: Option<&str>,
    ) -> Result<Value> {
        let n=self.client().await?.execute("UPDATE grad_integrations SET status=CASE WHEN $3::text IS NULL THEN 'active' ELSE 'failing' END,
            last_error=$3,last_checked_at=now(),updated_at=clock_timestamp() WHERE workspace_id=$1 AND id=$2 AND updated_at=$4::text::timestamptz",
            &[&ws,&binding.id,&error,&binding.revision]).await?;
        if n != 1 {
            return Err(StoreError::Conflict);
        }
        self.integration(ws, &binding.name)
            .await?
            .ok_or(StoreError::NotFound)
    }
    pub async fn remove_integration(&self, ws: &str, name: &str) -> Result<()> {
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        let row = tx
            .query_opt(
                &format!("{PUBLIC} AND j.workspace_id=$1 AND j.name=$2 FOR UPDATE OF j"),
                &[&ws, &name],
            )
            .await?
            .ok_or(StoreError::NotFound)?;
        let public: Value = row.try_get(0)?;
        if public["used_by"]["count"] != 0 {
            return Err(StoreError::Conflict);
        }
        let key:Option<String>=tx.query_one("DELETE FROM grad_integrations WHERE workspace_id=$1 AND name=$2 RETURNING secret_name",&[&ws,&name]).await?.try_get(0)?;
        remove_unused(&tx, ws, key.as_deref()).await?;
        tx.commit().await?;
        Ok(())
    }
}
impl Store {
    pub async fn integration_usage(&self, ws: &str, id: &str) -> Result<Value> {
        Ok(self
            .client()
            .await?
            .query_one(USAGE, &[&ws, &id])
            .await?
            .try_get(0)?)
    }
    pub async fn resume_sources(&self, ws: &str, id: &str) -> Result<Vec<String>> {
        self.client().await?.query("UPDATE grad_sources SET status='active',paused_reason=NULL,consecutive_failures=0,updated_at=now(),
            next_sync_at=CASE WHEN schedule IS NOT NULL THEN now() END WHERE workspace_id=$1 AND integration_id=$2 AND status='paused' RETURNING id",
            &[&ws,&id]).await?.into_iter().map(|r|Ok(r.try_get(0)?)).collect()
    }
}

pub struct PendingSecret {
    pub id: String,
    pub workspace: String,
    pub name: String,
    pub sealed: Sealed,
}

impl Store {
    pub async fn secrets_for_rotation(
        &self,
        current: &str,
        after: &str,
        limit: i64,
    ) -> Result<Vec<PendingSecret>> {
        self.client()
            .await?
            .query(
                "SELECT id,workspace_id,name,key_id,nonce,ciphertext,wrapped_key FROM grad_secrets
            WHERE key_id<>$1 AND id>$2 ORDER BY id LIMIT $3",
                &[&current, &after, &limit],
            )
            .await?
            .into_iter()
            .map(|row| {
                Ok(PendingSecret {
                    id: row.try_get(0)?,
                    workspace: row.try_get(1)?,
                    name: row.try_get(2)?,
                    sealed: Sealed {
                        key_id: row.try_get(3)?,
                        nonce: row.try_get(4)?,
                        ciphertext: row.try_get(5)?,
                        wrapped_key: row.try_get(6)?,
                    },
                })
            })
            .collect()
    }

    // KMS calls run without a database connection. Preserve a concurrent edit,
    // including one made under the same old key during a rolling upgrade.
    pub async fn replace_sealed(&self, prior: &PendingSecret, next: &Sealed) -> Result<bool> {
        let old = &prior.sealed;
        let n=self.client().await?.execute("UPDATE grad_secrets SET key_id=$5, nonce=$6, ciphertext=$7, wrapped_key=$8
            WHERE id=$1 AND key_id=$2 AND nonce=$3 AND ciphertext=$4 AND wrapped_key IS NOT DISTINCT FROM $9",
            &[&prior.id,&old.key_id,&old.nonce,&old.ciphertext,&next.key_id,&next.nonce,&next.ciphertext,&next.wrapped_key,&old.wrapped_key]).await?;
        Ok(n == 1)
    }
}
