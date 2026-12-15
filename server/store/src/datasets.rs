use crate::{new_id, text, RunQuery, Store, StoreError};
use serde_json::Value;

pub struct DatasetRecords {
    pub id: String,
    pub name: String,
    pub version: u64,
    pub records: Vec<Value>,
}

const DATASET: &str = "SELECT jsonb_build_object(
    'id', id, 'name', name, 'workspace_id', workspace_id, 'version', version, 'ready_version', ready_version,
    'record_count', record_count, 'metadata', metadata, 'created_at',created_at, 'updated_at',updated_at
) FROM grad_datasets j WHERE true";

impl Store {
    pub async fn dataset(
        &self,
        workspace: &str,
        reference: &str,
    ) -> Result<Option<Value>, StoreError> {
        let sql = format!(
            "{DATASET} AND workspace_id=$1 AND (id=$2 OR name=$2) ORDER BY (id=$2) DESC LIMIT 1"
        );
        Ok(self
            .client()
            .await?
            .query_opt(&sql, &[&workspace, &reference])
            .await?
            .map(|r| r.try_get(0))
            .transpose()?)
    }

    pub async fn datasets(&self, workspace: &str, query: &RunQuery) -> Result<Value, StoreError> {
        self.page(workspace, query, DATASET, crate::page::Filter::Any)
            .await
    }

    pub async fn create_dataset(
        &self,
        workspace: &str,
        name: &str,
        metadata: &Value,
    ) -> Result<Value, StoreError> {
        let id = new_id("ds");
        let inserted = self
            .client()
            .await?
            .execute(
                "INSERT INTO grad_datasets (id,workspace_id,name,metadata,created_at,updated_at)
             VALUES ($1,$2,$3,$4,now(),now()) ON CONFLICT (workspace_id, name) DO NOTHING",
                &[&id, &workspace, &name, &metadata],
            )
            .await?;
        if inserted == 0 {
            return Err(StoreError::Conflict);
        }
        self.dataset(workspace, &id)
            .await?
            .ok_or(StoreError::NotFound)
    }

    pub async fn append_records(
        &self,
        workspace: &str,
        reference: &str,
        records: &[Value],
        idempotency_key: Option<&str>,
    ) -> Result<Value, StoreError> {
        if records.is_empty() {
            return Err(StoreError::InvalidRecord);
        }
        let dataset = self
            .dataset(workspace, reference)
            .await?
            .ok_or(StoreError::NotFound)?;
        let id = text(&dataset, "id")?;
        let staged = self.stage_records(workspace, records).await?;
        let blob = &staged.meta;
        let count = records.len() as i64;
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        let row = tx.query_opt("SELECT version,ready_version FROM grad_datasets WHERE workspace_id=$1 AND id=$2 FOR UPDATE",
            &[&workspace, &id]).await?.ok_or(StoreError::NotFound)?;
        let current: i32 = row.try_get(0)?;
        if current != row.try_get::<_, i32>(1)? {
            return Err(StoreError::Conflict);
        }
        let previous = tx
            .query(
                "SELECT sha256 FROM grad_dataset_parts WHERE dataset_id=$1
            AND (idempotency_key=$2 OR push_sha256=$3)",
                &[&id, &idempotency_key, &blob.sha256],
            )
            .await?;
        if previous.is_empty() {
            let version = current.checked_add(1).ok_or(StoreError::Conflict)?;
            tx.execute("INSERT INTO grad_dataset_parts (dataset_id,version,key,count,rows,sha256,push_sha256,bytes,idempotency_key,format,created_at)
                VALUES ($1,$2,$3,$4,$4,$5,$5,$6,$7,'jsonl',now())",
                &[&id, &version, &blob.key, &count, &blob.sha256, &blob.bytes, &idempotency_key]).await?;
            tx.execute("UPDATE grad_datasets SET version=$2, ready_version=$2,record_count=record_count+$3,updated_at=now() WHERE id=$1",
                &[&id, &version, &count]).await?;
            tx.execute("INSERT INTO grad_dataset_versions(dataset_id,version,state,record_count,created_at,ready_at)
                SELECT id,version,'ready',record_count,now(),now() FROM grad_datasets WHERE id=$1", &[&id]).await?;
        } else if previous.len() != 1
            || previous[0].try_get::<_, Option<String>>(0)?.as_deref() != Some(&blob.sha256)
        {
            return Err(StoreError::Conflict);
        }
        let result = tx
            .query_one(&format!("{DATASET} AND id=$1"), &[&id])
            .await?
            .try_get(0)?;
        staged.publish()?;
        tx.commit().await?;
        Ok(result)
    }

    pub async fn dataset_records(
        &self,
        workspace: &str,
        reference: &str,
        version: Option<u64>,
    ) -> Result<Option<DatasetRecords>, StoreError> {
        let Some(dataset) = self.dataset(workspace, reference).await? else {
            return Ok(None);
        };
        let id = text(&dataset, "id")?.to_owned();
        let name = text(&dataset, "name")?.to_owned();
        let ready = dataset["ready_version"]
            .as_u64()
            .ok_or(StoreError::InvalidRecord)?;
        let version = version.unwrap_or(ready);
        if version > ready {
            return Ok(None);
        }
        let rows = self.client().await?.query(
            "SELECT key,sha256,format,resets FROM grad_dataset_parts WHERE dataset_id=$1 AND version <= $2 ORDER BY version,batch,id",
            &[&id, &(version as i32)]
        ).await?;
        if rows.len() != version as usize {
            return Err(StoreError::Unsupported);
        }
        let mut parts = Vec::new();
        for row in rows {
            if row.try_get::<_, &str>("format")? != "jsonl" || row.try_get::<_, bool>("resets")? {
                return Err(StoreError::Unsupported);
            }
            parts.push((row.try_get("key")?, row.try_get("sha256")?));
        }
        let records = self.read_parts(workspace, parts).await?;
        Ok(Some(DatasetRecords {
            id,
            name,
            version,
            records,
        }))
    }

    pub async fn save_import(&self, workspace: &str, import: &Value) -> Result<(), StoreError> {
        let dataset = self
            .dataset(workspace, text(import, "dataset")?)
            .await?
            .ok_or(StoreError::NotFound)?;
        let mut payload = import.clone();
        payload["dataset_id"] = dataset["id"].clone();
        self.client().await?.execute(
            "INSERT INTO grad_jobs (id,workspace_id,kind,status,attempt,max_attempts,payload,created_at,updated_at,finished_at)
             VALUES ($1,$2,'import',$3,1,1,$4,now(),now(),now()) ON CONFLICT (id) DO NOTHING",
            &[&text(import,"id")?, &workspace,&text(import,"status")?,&payload]
        ).await?;
        Ok(())
    }

    pub async fn import(&self, workspace: &str, id: &str) -> Result<Option<Value>, StoreError> {
        // Only serve the public projection of this store's own synchronous imports.
        let row = self.client().await?.query_opt(
            "SELECT payload - 'dataset_id' FROM grad_jobs WHERE workspace_id=$1 AND id=$2 AND kind='import'
             AND payload->>'id'=id AND payload->>'workspace_id'=workspace_id", &[&workspace,&id]
        ).await?;
        Ok(row.map(|row| row.try_get(0)).transpose()?)
    }
}
