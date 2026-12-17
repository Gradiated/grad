//! Ephemeral sample deltas. The completed operation remains authoritative.
use super::*;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const TTL: Duration = Duration::from_secs(15 * 60);
const MAX_CHUNKS: usize = 32_768;
const READ_COUNT: usize = 128;
const MAX_MEMORY_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Default)]
pub(crate) struct Chunks(Arc<Mutex<Memory>>);

#[derive(Default)]
struct Memory {
    streams: HashMap<String, Stream>,
    bytes: usize,
}

struct Stream {
    expires: Instant,
    chunks: Vec<String>,
    bytes: usize,
}

impl Chunks {
    pub(super) fn expire(&self) {
        let now = Instant::now();
        let mut memory = self.0.lock().unwrap();
        let Memory { streams, bytes } = &mut *memory;
        streams.retain(|_, stream| {
            if stream.expires > now {
                return true;
            }
            *bytes -= stream.bytes;
            false
        });
    }

    fn append(&self, key: String, start: Option<i32>, chunks: Vec<String>) -> Result<usize> {
        let mut memory = self.0.lock().unwrap();
        let now = Instant::now();
        let (count, stored) = memory
            .streams
            .get(&key)
            .filter(|s| s.expires > now)
            .map_or((0, 0), |s| (s.chunks.len(), s.bytes));
        let first = start.unwrap_or(count as i32 + 1);
        if first < 1 || first as usize > count + 1 {
            return Err(StoreError::InvalidCursor);
        }
        let skip = (count + 1 - first as usize).min(chunks.len());
        let accepted = chunks.len() - skip;
        if accepted == 0 {
            return Ok(0);
        }
        if count + accepted > MAX_CHUNKS {
            return Err(StoreError::InvalidFilter);
        }
        let added = chunks[skip..].iter().map(String::len).sum::<usize>();
        if stored + added > MAX_MEMORY_BYTES {
            return Err(StoreError::InvalidFilter);
        }
        if count == 0 {
            if let Some(old) = memory.streams.remove(&key) {
                memory.bytes -= old.bytes;
            }
        }
        // Keep only whole operations. Never splice the tail of an evicted
        // response onto another stream, even under sustained memory pressure.
        while memory.bytes + added > MAX_MEMORY_BYTES
            || (count == 0 && memory.streams.len() >= 4096)
        {
            let oldest = memory
                .streams
                .iter()
                .filter(|(k, _)| **k != key)
                .min_by_key(|(_, s)| s.expires)
                .map(|(k, _)| k.clone())
                .ok_or(StoreError::InvalidFilter)?;
            memory.bytes -= memory.streams.remove(&oldest).unwrap().bytes;
        }
        memory.bytes += added;
        let stream = memory.streams.entry(key).or_insert_with(|| Stream {
            expires: now + TTL,
            chunks: vec![],
            bytes: 0,
        });
        stream.chunks.extend(chunks.into_iter().skip(skip));
        stream.bytes += added;
        stream.expires = now + TTL;
        Ok(accepted)
    }

    fn read(&self, key: &str, after: usize) -> Vec<String> {
        let memory = self.0.lock().unwrap();
        memory
            .streams
            .get(key)
            .filter(|s| s.expires > Instant::now())
            .map(|s| {
                s.chunks
                    .iter()
                    .skip(after)
                    .take(READ_COUNT)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }
}

fn stream_key(ws: &str, trainer: &str, op: &str) -> String {
    format!(
        "grad:v1:stream:{}",
        hash(json!([ws, trainer, op]).to_string())
    )
}

impl Store {
    pub async fn trainer_chunks(
        &self,
        ws: &str,
        id: &str,
        op: &str,
        after: i32,
    ) -> Result<Vec<Value>> {
        let key = stream_key(ws, id, op);
        let after = usize::try_from(after).map_err(|_| StoreError::InvalidCursor)?;
        let chunks = if let Some(mut conn) = self.redis() {
            // Never XREAD BLOCK on the shared command connection.
            let page: redis::streams::StreamRangeReply = redis::cmd("XRANGE")
                .arg(&key)
                .arg(format!("{}-0", after + 1))
                .arg("+")
                .arg("COUNT")
                .arg(READ_COUNT)
                .query_async(&mut conn)
                .await
                .map_err(|_| StoreError::Valkey)?;
            page.ids
                .into_iter()
                .map(|item| item.get("chunk").ok_or(StoreError::InvalidRecord))
                .collect::<Result<Vec<String>>>()?
        } else {
            self.chunks.read(&key, after)
        };
        chunks
            .into_iter()
            .map(|s| serde_json::from_str(&s).map_err(|_| StoreError::InvalidRecord))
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
        let chunks: Vec<_> = chunks.iter().map(Value::to_string).collect();
        let mut client = self.client().await?;
        let tx = client.transaction().await?;
        let ws = worker::leased(&tx, id, body).await?;
        tx.query_opt("SELECT 1 FROM grad_trainer_ops WHERE trainer_id=$1 AND id=$2 AND attempt=$3 AND type='sample' AND status='running'",
            &[&id,&op,&worker::int(body,"attempt")?]).await?.ok_or(StoreError::Conflict)?;
        let key = stream_key(&ws, id, op);
        // Keep the worker fenced until the append finishes, just as when
        // submitting its final result. No token data goes through PostgreSQL.
        let accepted = if let Some(mut conn) = self.redis() {
            static APPEND: std::sync::LazyLock<redis::Script> =
                std::sync::LazyLock::new(|| redis::Script::new(include_str!("append_chunks.lua")));
            let count: i32 = APPEND
                .key(key)
                .arg(start.map(|seq| seq.to_string()).unwrap_or_default())
                .arg(MAX_CHUNKS)
                .arg(TTL.as_secs())
                .arg(chunks)
                .invoke_async(&mut conn)
                .await
                .map_err(|_| StoreError::Valkey)?;
            match count {
                -1 => return Err(StoreError::InvalidCursor),
                -2 => return Err(StoreError::InvalidFilter),
                n => usize::try_from(n).map_err(|_| StoreError::InvalidRecord)?,
            }
        } else {
            self.chunks.append(key, start, chunks)?
        };
        tx.commit().await?;
        Ok(accepted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_replay_is_ordered_deduplicated_and_isolated() {
        let chunks = Chunks::default();
        let key = stream_key("acme", "session", "sample");
        let append = |first, items: &[&str]| {
            chunks.append(
                key.clone(),
                first,
                items.iter().map(|s| s.to_string()).collect(),
            )
        };
        assert!(matches!(
            append(Some(0), &["gap"]),
            Err(StoreError::InvalidCursor)
        ));
        assert!(matches!(
            append(Some(2), &["gap"]),
            Err(StoreError::InvalidCursor)
        ));
        assert_eq!(append(Some(1), &["a", "b"]).unwrap(), 2);
        assert_eq!(append(Some(1), &["a", "b"]).unwrap(), 0);
        assert_eq!(append(Some(2), &["b", "c"]).unwrap(), 1);
        assert_eq!(append(None, &["d"]).unwrap(), 1);
        assert_eq!(chunks.clone().read(&key, 1), ["b", "c", "d"]);
        assert!(chunks
            .read(&stream_key("other", "session", "sample"), 0)
            .is_empty());
        assert!(chunks.read(&key, 4).is_empty());
    }

    #[test]
    fn expiry_and_limits_apply_to_whole_responses() {
        let chunks = Chunks::default();
        let key = "session".to_owned();
        chunks
            .append(key.clone(), None, vec!["x".into(); MAX_CHUNKS])
            .unwrap();
        assert_eq!(chunks.read(&key, 0).len(), READ_COUNT);
        assert!(matches!(
            chunks.append(key.clone(), None, vec!["y".into()]),
            Err(StoreError::InvalidFilter)
        ));
        chunks
            .0
            .lock()
            .unwrap()
            .streams
            .get_mut(&key)
            .unwrap()
            .expires = Instant::now();
        assert!(chunks.read(&key, 0).is_empty());
        assert!(matches!(
            chunks.append(key.clone(), Some(2), vec!["lost prefix".into()]),
            Err(StoreError::InvalidCursor)
        ));
        chunks
            .append(key.clone(), Some(1), vec!["new".into()])
            .unwrap();
        assert_eq!(chunks.0.lock().unwrap().bytes, 3);
        chunks
            .0
            .lock()
            .unwrap()
            .streams
            .get_mut(&key)
            .unwrap()
            .expires = Instant::now();
        chunks.expire();
        assert_eq!(chunks.0.lock().unwrap().bytes, 0);
    }
}
