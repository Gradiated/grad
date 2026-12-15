//! Local Compose has one API and an always-on CPU worker. Remember accelerator
//! polls briefly so the CPU can cover unsupported jobs without racing a GPU.
//! This is a placement hint. PostgreSQL still owns leases and capacity limits.
use crate::{text, Store, StoreError};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const ONLINE: Duration = Duration::from_secs(60);

#[derive(Clone, Default)]
pub(crate) struct Accelerators(Arc<Mutex<HashMap<String, Accelerator>>>);

/// Placement depends on what the worker advertises, never its backend name.
#[derive(Clone)]
pub struct WorkerCapabilities {
    pub recipes: Option<Vec<String>>,
    pub models: Option<Vec<String>>,
    pub memory_gb: Option<f64>,
    pub cpu: bool,
    pub fallback: bool,
    pub interactive: bool,
}

pub struct WorkerClaim<'a> {
    pub worker: &'a str,
    pub key: &'a str,
    pub seconds: i32,
    pub gpu: &'a Value,
    pub capabilities: WorkerCapabilities,
}

struct Accelerator {
    key: String,
    seen: Instant,
    train: bool,
    trainer: bool,
    capabilities: WorkerCapabilities,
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
            worker,
            key,
            seconds,
            gpu,
            capabilities: WorkerCapabilities {
                memory_gb: gpu["memory_gb"].as_f64(),
                cpu: request["device"] == "cpu",
                fallback: has("local_cpu_fallback"),
                interactive: !legacy,
                recipes,
                models: legacy.then(|| self.legacy_models.clone()),
            },
        })
    }

    pub fn observe_accelerator(&self, claim: &WorkerClaim<'_>, kinds: &[String]) {
        let train = kinds.iter().any(|kind| kind == "train");
        let trainer = claim.capabilities.interactive && kinds.iter().any(|kind| kind == "trainer");
        let Ok(mut online) = self.accelerators.0.lock() else {
            return;
        };
        // An empty poll withdraws the worker before it releases the local
        // process lock. A different credential cannot retire its sighting.
        if !(train || trainer)
            || claim
                .capabilities
                .memory_gb
                .is_none_or(|memory| memory <= 0.)
        {
            if online
                .get(claim.worker)
                .is_some_and(|gpu| gpu.key == claim.key)
            {
                online.remove(claim.worker);
            }
            return;
        }
        online.retain(|_, gpu| gpu.seen.elapsed() < ONLINE);
        online.insert(
            claim.worker.to_owned(),
            Accelerator {
                key: claim.key.to_owned(),
                seen: Instant::now(),
                train,
                trainer,
                capabilities: claim.capabilities.clone(),
            },
        );
    }

    pub fn touch_accelerator(&self, worker: &str, key: &str) {
        if let Ok(mut online) = self.accelerators.0.lock() {
            if let Some(gpu) = online.get_mut(worker).filter(|gpu| gpu.key == key) {
                gpu.seen = Instant::now();
            }
        }
    }

    pub(crate) fn compatible_gpus(&self, kind: &str) -> Value {
        let Ok(online) = self.accelerators.0.lock() else {
            return json!([]);
        };
        let devices = online
            .iter()
            .filter(|(_, gpu)| {
                gpu.seen.elapsed() < ONLINE
                    && if kind == "train" {
                        gpu.train
                    } else {
                        gpu.trainer
                    }
            })
            .map(|(id, gpu)| {
                json!({
                    "worker":id, "memory":gpu.capabilities.memory_gb, "recipes":gpu.capabilities.recipes,
                    "models":gpu.capabilities.models,
                })
            })
            .collect();
        Value::Array(devices)
    }
}
