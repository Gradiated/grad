//! Worker presence is a short-lived scheduling hint. PostgreSQL owns leases
//! and capacity limits even while Valkey is unavailable.
use crate::{blobs::hash, text, Store, StoreError};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

mod stats;
use stats::Stats;

const ONLINE: Duration = Duration::from_secs(60);
const MAX_SIGHTINGS: usize = 4096;

// Keep both keys in the same Valkey cluster slot.
const INFO: &str = "grad:presence:{workers}:info";
const SEEN: &str = "grad:presence:{workers}:seen";

#[derive(Clone, Default)]
pub(crate) struct WorkerPresence(Arc<Mutex<Memory>>);

#[derive(Default)]
struct Memory {
    workers: HashMap<String, (Instant, Sighting)>,
    stats: HashMap<String, (Instant, Stats)>,
}

/// Placement depends on what the worker advertises, never its backend name.
#[derive(Clone)]
pub struct WorkerCapabilities {
    pub recipes: Option<Vec<String>>,
    pub models: Option<Vec<String>>,
    pub memory_gb: Option<f64>,
    pub cpu: bool,
    pub fallback: bool,
    pub interactive: bool,
    pub encoder_trainer: bool,
}

pub struct WorkerClaim<'a> {
    pub gpu_grant: Option<String>,
    pub worker: &'a str,
    pub key: &'a str,
    pub seconds: i32,
    pub gpu: &'a Value,
    pub capabilities: WorkerCapabilities,
}

#[derive(Clone, Serialize, Deserialize)]
struct Sighting {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gpu_grant: Option<String>,
    owner: String,
    worker: String,
    kinds: Vec<String>,
    #[serde(default)]
    encoder_trainer: bool,
    memory: Option<f64>,
    recipes: Option<Vec<String>>,
    models: Option<Vec<String>>,
}

enum Update {
    Observe(Sighting),
    Withdraw,
    Touch,
}

// A slow presence backend should not block heartbeat responses or hold
// the PostgreSQL claim transaction while the client reconnects.
async fn best_effort<T: Default>(
    op: impl std::future::Future<Output = redis::RedisResult<T>>,
) -> T {
    tokio::time::timeout(Duration::from_millis(250), op)
        .await
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default()
}

impl Store {
    /// Translate the original restricted worker protocol once, at the edge.
    /// New workers declare their own recipe filters and can serve every model.
    pub fn worker_claim<'a>(&self, request: &'a Value) -> Result<WorkerClaim<'a>, StoreError> {
        let worker = text(request, "worker_id")?;
        let key = text(request, "worker_key")?;
        if worker.trim().is_empty() || key.is_empty() {
            return Err(StoreError::InvalidFilter);
        }
        let seconds = request
            .get("lease_seconds")
            .map_or(Some(180), Value::as_i64)
            .filter(|s| (30..=3600).contains(s))
            .ok_or(StoreError::InvalidFilter)? as i32;
        let has = |name: &str| {
            request["capabilities"]
                .as_array()
                .is_some_and(|caps| caps.iter().any(|c| c == name))
        };
        let legacy = has("portable_sft_v1");
        let mut recipes: Option<Vec<String>> = serde_json::from_value(request["recipes"].clone())
            .map_err(|_| StoreError::InvalidFilter)?;
        if legacy {
            recipes
                .get_or_insert_with(|| vec!["sft".into()])
                .retain(|r| r == "sft");
        }
        let gpu = &request["gpu"];
        Ok(WorkerClaim {
            gpu_grant: None,
            worker,
            key,
            seconds,
            gpu,
            capabilities: WorkerCapabilities {
                memory_gb: gpu["memory_gb"].as_f64(),
                cpu: request["device"] == "cpu",
                fallback: has("local_cpu_fallback"),
                interactive: !legacy,
                encoder_trainer: has("encoder_trainer_v1"),
                recipes,
                models: legacy.then(|| self.legacy_models.clone()),
            },
        })
    }

    pub async fn observe_worker(&self, claim: &WorkerClaim<'_>, kinds: &[String]) {
        let owner = hash(claim.key);
        let caps = &claim.capabilities;
        let change = if kinds.is_empty() {
            Update::Withdraw
        } else {
            Update::Observe(Sighting {
                gpu_grant: claim.gpu_grant.clone(),
                owner: owner.clone(),
                worker: claim.worker.to_owned(),
                kinds: kinds.to_owned(),
                encoder_trainer: caps.encoder_trainer,
                memory: caps.memory_gb.filter(|n| !caps.cpu && *n > 0.),
                recipes: caps.recipes.clone(),
                models: caps.models.clone(),
            })
        };
        self.update_worker(claim.worker, &owner, change).await;
    }

    async fn update_worker(&self, worker: &str, owner: &str, update: Update) {
        if let Some(mut connection) = self.redis() {
            let (action, data) = match update {
                Update::Observe(record) => {
                    let Ok(payload) = serde_json::to_string(&record) else {
                        return;
                    };
                    ("observe", payload)
                }
                Update::Withdraw => ("withdraw", String::new()),
                Update::Touch => ("touch", String::new()),
            };
            best_effort(
                redis::Script::new(include_str!("placement/observe.lua"))
                    .key(INFO)
                    .key(SEEN)
                    .arg(worker)
                    .arg(owner)
                    .arg(action)
                    .arg(data)
                    .arg(MAX_SIGHTINGS)
                    .invoke_async::<i32>(&mut connection),
            )
            .await;
        } else if let Ok(mut local) = self.presence.0.lock() {
            let workers = &mut local.workers;
            match update {
                Update::Observe(record) => {
                    workers.retain(|_, (seen, _)| seen.elapsed() < Duration::from_secs(3600));
                    if workers.len() >= MAX_SIGHTINGS && !workers.contains_key(worker) {
                        if let Some((id, _)) = workers.iter().min_by_key(|(_, (seen, _))| *seen) {
                            workers.remove(&id.clone());
                        }
                    }
                    workers.insert(worker.to_owned(), (Instant::now(), record));
                }
                Update::Withdraw | Update::Touch => {
                    if let Some((seen, _)) =
                        workers.get_mut(worker).filter(|(_, s)| s.owner == owner)
                    {
                        if matches!(update, Update::Withdraw) {
                            workers.remove(worker);
                        } else {
                            *seen = Instant::now();
                        }
                    }
                }
            }
        }
    }

    async fn online_workers(&self, window: Duration) -> Vec<Sighting> {
        if let Some(mut connection) = self.redis() {
            let records = best_effort(
                redis::Script::new(include_str!("placement/online.lua"))
                    .key(INFO)
                    .key(SEEN)
                    .arg(window.as_secs())
                    .invoke_async::<Vec<String>>(&mut connection),
            )
            .await;
            records
                .into_iter()
                .filter_map(|raw| serde_json::from_str(&raw).ok())
                .collect()
        } else {
            self.presence
                .0
                .lock()
                .map(|local| {
                    local
                        .workers
                        .values()
                        .filter(|(seen, _)| seen.elapsed() < window)
                        .map(|(_, record)| record.clone())
                        .collect()
                })
                .unwrap_or_default()
        }
    }

    pub async fn ready_trainer_leases(&self, issuer: &str) -> Result<Vec<String>, StoreError> {
        let grants: std::collections::HashSet<_> = self
            .online_workers(Duration::from_secs(15))
            .await
            .into_iter()
            .filter(|s| {
                s.memory.is_some()
                    && ["train", "trainer"]
                        .iter()
                        .all(|kind| s.kinds.iter().any(|k| k == kind))
            })
            .filter_map(|s| s.gpu_grant)
            .collect();
        if grants.is_empty() {
            return Ok(Vec::new());
        }
        let rows = self
            .db()
            .await?
            .query(
                // The response identifies leases, not hosts. A shared ID
                // cannot identify which live host reported its GPU.
                "WITH live AS (
                    SELECT token_sha256,lease_id,host_id FROM grad_worker_tokens
                    WHERE created_by=$1 AND revoked_at IS NULL AND expires_at>now()
                 )
                 SELECT token_sha256,lease_id FROM live
                 WHERE lease_id IN (SELECT lease_id FROM live GROUP BY lease_id HAVING min(host_id)=max(host_id))",
                &[&issuer],
            )
            .await?;
        Ok(rows
            .into_iter()
            .filter_map(|row| {
                let lease: String = row.get(1);
                grants
                    .contains(&hash(row.get::<_, &str>(0)))
                    .then_some(lease)
            })
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect())
    }

    pub(crate) async fn compatible_gpus(&self, kind: &str) -> Value {
        let devices = self.online_workers(ONLINE).await.into_iter()
            .filter(|gpu| gpu.memory.is_some() && gpu.kinds.iter().any(|k| k == kind))
            .map(|gpu| json!({"worker":gpu.worker, "memory":gpu.memory, "recipes":gpu.recipes, "models":gpu.models, "encoder_trainer":gpu.encoder_trainer}))
            .collect();
        Value::Array(devices)
    }
}
