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
        let digest = hash(&data);
        let size = data.len() as i64;
        let key = format!("media/{}/{digest}", workspace_key(ws));
        self.objects()?.put(&key, data).await?;
        let client = self.client().await?;
        let id = new_id("med");
        client.execute("INSERT INTO grad_media(id,workspace_id,kind,mime,sha256,size_bytes,storage_key,created_at)
            VALUES($1,$2,$3,$4,$5,$6,$7,now()) ON CONFLICT (workspace_id,sha256) DO NOTHING",
            &[&id,&ws,&kind,&mime,&digest,&size,&key]).await?;
        let row=client.query_one("SELECT to_jsonb(m)-'workspace_id'-'storage_key' FROM grad_media m WHERE workspace_id=$1 AND sha256=$2",&[&ws,&digest]).await?;
        Ok(row.try_get(0)?)
    }

    pub async fn media(&self, ws: &str, id: &str) -> Result<Option<Value>, StoreError> {
        self.client().await?.query_opt("SELECT to_jsonb(m)-'workspace_id'-'storage_key' FROM grad_media m WHERE workspace_id=$1 AND id=$2",&[&ws,&id]).await?
            .map(|r|Ok(r.try_get(0)?)).transpose()
    }
}
