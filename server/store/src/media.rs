use crate::{blobs::hash, new_id, workspace_key, Store, StoreError};
use serde_json::Value;

impl Store {
    pub async fn save_media(
        &self,
        ws: &str,
        kind: &str,
        mime: &str,
        data: Vec<u8>,
    ) -> Result<Value, StoreError> {
        // A waiting upload must hold neither a shared transfer slot nor a
        // connection. Both budgets stay with the transaction on disconnect.
        let media = self
            .media_slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| StoreError::Unavailable)?;
        let transfer = self
            .signer_slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| StoreError::Unavailable)?;
        let objects = self.objects()?.clone();
        let client = self.db().await?;
        let (ws, kind, mime) = (ws.to_owned(), kind.to_owned(), mime.to_owned());
        tokio::spawn(async move {
            let _permits = (transfer, media);
            let mut client = client;
            // Do not return an unfinished session after a transport timeout,
            // failed commit/rollback or task cancellation.
            client.close_on_drop();
            crate::db::watchdog(std::time::Duration::from_secs(70), async {
                let tx = client.transaction().await?;
                let result = publish(&tx, &objects, &ws, &kind, &mime, data).await;
                match result {
                    Ok(value) => {
                        tx.commit().await?;
                        client.pool_on_drop();
                        Ok(value)
                    }
                    Err(error) => {
                        if tx.rollback().await.is_ok() {
                            client.pool_on_drop();
                        }
                        Err(error)
                    }
                }
            })
            .await
            .unwrap_or(Err(StoreError::Unavailable))
        })
        .await
        .map_err(|_| StoreError::Unavailable)?
    }

    pub async fn media(&self, ws: &str, id: &str) -> Result<Option<Value>, StoreError> {
        self.db().await?.query_opt("SELECT to_jsonb(m)-'workspace_id'-'storage_key'-'last_upload_at' FROM grad_media m WHERE workspace_id=$1 AND id=$2",&[&ws,&id]).await?
            .map(|r|Ok(r.try_get(0)?)).transpose()
    }
}

async fn publish(
    tx: &crate::db::Transaction<'_>,
    objects: &crate::Objects,
    ws: &str,
    kind: &str,
    mime: &str,
    data: Vec<u8>,
) -> Result<Value, StoreError> {
    let digest = hash(&data);
    let size = data.len() as i64;
    let key = format!("media/{}/{digest}", workspace_key(ws));
    tx.control("SET LOCAL lock_timeout = '2s'").await?;
    crate::maintenance::protect_blob(tx, &key)
        .await
        .map_err(|error| match error {
            StoreError::Query(code) if code == "55P03" => StoreError::Unavailable,
            other => other,
        })?;
    tx.control("SET LOCAL lock_timeout = DEFAULT").await?;
    tokio::time::timeout(std::time::Duration::from_secs(60), objects.put(&key, data))
        .await
        .map_err(|_| StoreError::Storage)??;
    let id = new_id("med");
    tx.execute("INSERT INTO grad_media(id,workspace_id,kind,mime,sha256,size_bytes,storage_key,created_at)
        VALUES($1,$2,$3,$4,$5,$6,$7,now()) ON CONFLICT (workspace_id,sha256) DO UPDATE SET last_upload_at=now()",
        &[&id,&ws,&kind,&mime,&digest,&size,&key]).await?;
    let row=tx.query_one("SELECT to_jsonb(m)-'workspace_id'-'storage_key'-'last_upload_at' FROM grad_media m WHERE workspace_id=$1 AND sha256=$2",&[&ws,&digest]).await?;
    Ok(row.try_get(0)?)
}

// Lock the media before rechecking operations in a fresh statement. Submitters
// take a shared row lock through publication, so cleanup never races a new op.
pub(super) async fn expire(
    tx: &crate::db::Transaction<'_>,
    ws: &str,
    days: i32,
    queue_version_purge: bool,
) -> Result<(), StoreError> {
    let encoded_ws = workspace_key(ws);
    let candidates=tx.query("SELECT m.id FROM grad_media m WHERE workspace_id=$1
        AND storage_key='media/'||$3||'/'||sha256
        AND coalesce(last_upload_at,created_at)<=now()-make_interval(days=>$2)
        AND NOT EXISTS (SELECT FROM grad_trainer_ops WHERE cardinality(media_ids)>0
            AND media_ids @> ARRAY[m.id] AND (finished_at IS NULL OR finished_at>now()-make_interval(days=>$2)))
        ORDER BY m.id LIMIT 64 FOR UPDATE SKIP LOCKED", &[&ws,&days,&encoded_ws]).await?;
    if candidates.is_empty() {
        return Ok(());
    }
    let ids: Vec<String> = candidates.iter().map(|r| r.get(0)).collect();
    tx.execute("WITH removed AS (
        DELETE FROM grad_media m WHERE workspace_id=$1 AND id=ANY($3)
          AND storage_key='media/'||$4||'/'||sha256
          AND NOT EXISTS (SELECT FROM grad_trainer_ops WHERE cardinality(media_ids)>0
            AND media_ids @> ARRAY[m.id] AND (finished_at IS NULL OR finished_at>now()-make_interval(days=>$2)))
        RETURNING workspace_id,sha256,storage_key
    ), retired AS (
        INSERT INTO grad_deleted_media SELECT workspace_id,sha256 FROM removed WHERE $5
        ON CONFLICT DO NOTHING
    ) INSERT INTO grad_content_cleanup(key) SELECT storage_key FROM removed
      ON CONFLICT (key) DO UPDATE SET queued_at=now(),orphan_before=NULL,missing_since=NULL",
      &[&ws,&days,&ids,&encoded_ws,&queue_version_purge]).await?;
    Ok(())
}
