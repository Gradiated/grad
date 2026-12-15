//! Local Compose has one API and an always-on CPU worker. Remember accelerator
//! polls briefly so the CPU can cover unsupported jobs without racing a GPU.
//! This is a placement hint. PostgreSQL still owns leases and capacity limits.
use crate::Store;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const ONLINE: Duration = Duration::from_secs(60);

#[derive(Clone, Default)]
pub(crate) struct Accelerators(Arc<Mutex<HashMap<String, Accelerator>>>);

struct Accelerator {
    seen: Instant,
    memory: f64,
    train: bool,
    trainer: bool,
    portable: bool,
    recipes: Option<Vec<String>>,
}

pub(crate) fn fallback(request: &Value) -> bool {
    request["capabilities"]
        .as_array()
        .is_some_and(|caps| caps.iter().any(|c| c == "local_cpu_fallback"))
}

impl Store {
    pub fn observe_accelerator(
        &self,
        worker: &str,
        kinds: &[String],
        memory: f64,
        portable: bool,
        recipes: Option<Vec<String>>,
    ) {
        let train = kinds.iter().any(|kind| kind == "train");
        let trainer = !portable && kinds.iter().any(|kind| kind == "trainer");
        if !(train || trainer) || memory <= 0.0 {
            return;
        }
        let Ok(mut online) = self.accelerators.0.lock() else {
            return;
        };
        online.retain(|_, gpu| gpu.seen.elapsed() < ONLINE);
        online.insert(
            worker.to_owned(),
            Accelerator {
                seen: Instant::now(),
                memory,
                train,
                trainer,
                portable,
                recipes,
            },
        );
    }

    pub fn touch_accelerator(&self, worker: &str) {
        if let Ok(mut online) = self.accelerators.0.lock() {
            if let Some(gpu) = online.get_mut(worker) {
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
                    "worker":id, "memory":gpu.memory, "recipes":gpu.recipes,
                    "models":gpu.portable.then_some(&self.portable_models),
                })
            })
            .collect();
        Value::Array(devices)
    }
}
