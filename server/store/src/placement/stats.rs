//! Heartbeat measurements expire independently of scheduling hints. Only
//! report measurements for the exact attempts still leased in PostgreSQL.
use super::{best_effort, hash, Store, Update};
use crate::metrics::Kind;
use redis::AsyncCommands;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::{Duration, Instant};

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Stats {
    phase: Option<String>,
    tokens_per_second: f64,
    gpu_memory_used_bytes: f64,
    gpu_utilization: Option<f64>,
}

// Keep Prometheus label cardinality bounded to the protocol's phase names.
fn phase_name(phase: &str) -> &str {
    match phase {
        "starting"
        | "loading_model"
        | "training"
        | "evaluating"
        | "checkpointing"
        | "uploading"
        | "completing"
        | "importing"
        | "waiting_for_capacity"
        | "waiting_for_rate_limit"
        | "waiting_for_inference"
        | "waiting" => phase,
        _ => "other",
    }
}

impl Stats {
    fn from_heartbeat(stats: &Value) -> Self {
        Self {
            phase: stats["phase"].as_str().map(|p| phase_name(p).to_owned()),
            tokens_per_second: stats["tokens_per_second"]
                .as_f64()
                .unwrap_or_default()
                .max(0.),
            gpu_memory_used_bytes: stats["gpu_memory_used_bytes"]
                .as_f64()
                .unwrap_or_default()
                .max(0.),
            gpu_utilization: stats["gpu_utilization"]
                .as_f64()
                .filter(|v| (0.0..=1.0).contains(v)),
        }
    }
}

fn stats_key(attempt: &str) -> String {
    format!("grad:presence:{{stats}}:{attempt}")
}

impl Store {
    /// Called only after a worker has successfully renewed its lease.
    pub async fn record_heartbeat(&self, id: &str, body: &Value) {
        let (Some(worker), Some(key)) = (body["worker_id"].as_str(), body["worker_key"].as_str())
        else {
            return;
        };
        self.update_worker(worker, &hash(key), Update::Touch).await;
        let Some(attempt) = body["attempt"]
            .as_i64()
            .filter(|_| body["stats"].is_object())
        else {
            return;
        };
        let stats = Stats::from_heartbeat(&body["stats"]);
        let key = stats_key(&format!("{id}:{attempt}"));
        let ttl = body["lease_seconds"]
            .as_u64()
            .unwrap_or(180)
            .clamp(60, 3600)
            * 2;
        if let Some(mut connection) = self.redis() {
            if let Ok(data) = serde_json::to_string(&stats) {
                best_effort(connection.set_ex::<_, _, ()>(key, data, ttl)).await;
            }
        } else if let Ok(mut local) = self.presence.0.lock() {
            let now = Instant::now();
            local.stats.retain(|_, (expires, _)| *expires > now);
            local
                .stats
                .insert(key, (now + Duration::from_secs(ttl), stats));
        }
    }

    pub(crate) async fn worker_stats(&self, attempts: Vec<String>, kind: &mut Kind) {
        let keys: Vec<_> = attempts.iter().map(|a| stats_key(a)).collect();
        if keys.is_empty() {
            return;
        }
        let stats: Vec<Stats> = if let Some(mut connection) = self.redis() {
            let data: Vec<Option<String>> = best_effort(connection.mget(&keys)).await;
            data.into_iter()
                .flatten()
                .filter_map(|raw| serde_json::from_str(&raw).ok())
                .collect()
        } else if let Ok(mut local) = self.presence.0.lock() {
            let now = Instant::now();
            local.stats.retain(|_, (expires, _)| *expires > now);
            keys.iter()
                .filter_map(|key| local.stats.get(key).map(|(_, v)| v.clone()))
                .collect()
        } else {
            return;
        };
        let mut utilization_count = 0;
        for s in stats {
            if let Some(phase) = s.phase {
                *kind
                    .worker_phases
                    .entry(phase_name(&phase).to_owned())
                    .or_default() += 1;
            }
            kind.tokens_per_second += s.tokens_per_second;
            kind.gpu_memory_used_bytes += s.gpu_memory_used_bytes;
            if let Some(value) = s.gpu_utilization {
                kind.gpu_utilization += value;
                utilization_count += 1;
            }
        }
        if utilization_count > 0 {
            kind.gpu_utilization /= f64::from(utilization_count);
        }
    }
}
