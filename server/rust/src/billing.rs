//! Cloud prices and balance checks. A plan uses a single immutable price list.
//! Billing outages block new work after the freshness window, never a heartbeat.
use crate::{
    cloud,
    error::{Problem, Result},
    ServerError,
};
use grad_store::{Store, StoreError};
use reqwest::{Method, StatusCode};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::{sync::Mutex, task::JoinHandle};

const POLL: Duration = Duration::from_secs(300);
const MAX_STALE: Duration = Duration::from_secs(86400);
const BATCH: i64 = 500;

#[derive(Default)]
pub(crate) struct Billing {
    cloud: Option<Arc<Cloud>>,
    task: Option<JoinHandle<()>>,
}
impl Drop for Billing {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

struct Cloud {
    base: String,
    prices_url: String,
    prices: Mutex<Cache>,
    // Scrapes must never wait for the in-flight HTTP request holding prices.
    confirmed: tokio::sync::watch::Sender<Option<Instant>>,
    export_failures: AtomicU64,
    balances: Mutex<HashMap<String, (Instant, bool)>>,
}
#[derive(Default)]
struct Cache {
    current: Option<(Instant, Arc<Prices>)>,
    retry: Option<Instant>,
    failures: u32,
}

#[derive(Default)]
pub(crate) struct Prices {
    version: Option<String>,
    skus: HashMap<String, u64>,
}

#[derive(Deserialize)]
struct Product {
    sku: String,
    price_nano_usd_per_mtok: u64,
}
#[derive(Deserialize)]
struct Catalog {
    price_version: String,
    skus: Vec<Product>,
}

fn unavailable() -> Problem {
    Problem::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "billing_unavailable",
        "Billing unavailable",
        "Cloud billing could not price or authorize new work. Retry shortly.",
    )
}
fn denied() -> Problem {
    Problem::new(
        StatusCode::FORBIDDEN,
        "billing_denied",
        "Billing denied",
        "Check your workspace status and available balance before retrying.",
    )
}

impl Prices {
    fn parse(value: Value) -> Result<Self> {
        let catalog: Catalog = serde_json::from_value(value).map_err(|_| unavailable())?;
        if !(1..=200).contains(&catalog.price_version.len()) || catalog.skus.len() > 100_000 {
            return Err(unavailable());
        }
        let mut skus = HashMap::with_capacity(catalog.skus.len());
        for product in catalog.skus {
            let nano = product.price_nano_usd_per_mtok;
            if !(1..=300).contains(&product.sku.len())
                || nano > 9_007_199_254_740_991
                || skus.insert(product.sku, nano).is_some()
            {
                return Err(unavailable());
            }
        }
        Ok(Self {
            version: Some(catalog.price_version),
            skus,
        })
    }
    pub(crate) fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }

    pub(crate) fn usd(&self, kind: &str, id: &str) -> Option<f64> {
        self.skus
            .get(&format!("{kind}:{id}"))
            .map(|&nano| nano as f64 / 1e9)
    }

    pub(crate) fn listed(&self, models: &[Value]) -> Vec<Value> {
        models
            .iter()
            .filter_map(|m| {
                let mut item = m.clone();
                if self.version.is_some() {
                    item["price_per_million_tokens_usd"] =
                        json!(self.usd("train", m["id"].as_str()?)?);
                }
                Some(item)
            })
            .collect()
    }

    pub(crate) fn training(&self, plan: &mut Value, budget: Option<f64>) -> Result<()> {
        let Some(version) = self.version() else {
            return Ok(());
        };
        let model = plan["resolved_config"]["model"]
            .as_str()
            .ok_or_else(Problem::internal)?;
        let price = self
            .usd("train", model)
            .ok_or_else(|| Problem::invalid("This model is unavailable for training."))?;
        plan["price_version"] = json!(version);
        plan["price_per_million_tokens"] = json!(price);
        let Some(tokens) = plan["estimated_tokens"].as_u64() else {
            return Ok(());
        }; // interactive trainer
        let cost = tokens as f64 * price / 1e6;
        let teacher = plan["cost_breakdown"]["teacher_usd"]
            .as_f64()
            .unwrap_or_default();
        plan["estimated_cost_usd"] = json!((cost * 1e6).round() / 1e6);
        plan["cost_breakdown"]["train_usd"] = json!(((cost - teacher).max(0.) * 1e6).round() / 1e6);
        let warnings = plan["warnings"]
            .as_array_mut()
            .ok_or_else(Problem::internal)?;
        warnings.retain(|v| {
            !v.as_str()
                .is_some_and(|s| s.starts_with("Estimated training cost ("))
        });
        if let Some(cap) = budget.filter(|c| (cost * 1e9).round() > (*c * 1e9).round()) {
            warnings.push(json!(format!("Estimated training cost (${cost:.6}) exceeds max_cost_usd (${cap:.6}). The run will stop at its budget.")));
        }
        Ok(())
    }
}

impl Cloud {
    async fn prices(&self) -> Result<Arc<Prices>> {
        let mut cache = self.prices.lock().await;
        if cache.retry.is_none_or(|next| next <= Instant::now()) {
            match cloud::channel("prices", Method::GET, &self.prices_url, None)
                .await
                .and_then(Prices::parse)
            {
                Ok(prices) => {
                    let now = Instant::now();
                    cache.current = Some((now, Arc::new(prices)));
                    self.confirmed.send_replace(Some(now));
                    cache.retry = Some(Instant::now() + POLL);
                    cache.failures = 0;
                }
                Err(_) => {
                    let delay = if cache.current.is_some() {
                        (30u64 << cache.failures.min(4)).min(POLL.as_secs())
                    } else {
                        30
                    };
                    cache.retry = Some(Instant::now() + Duration::from_secs(delay));
                    cache.failures = cache.failures.saturating_add(1);
                    eprintln!("Cloud price list unavailable. Retrying in {delay}s.");
                }
            }
        }
        cache
            .current
            .as_ref()
            .filter(|(at, _)| at.elapsed() <= MAX_STALE)
            .map(|(_, prices)| Arc::clone(prices))
            .ok_or_else(unavailable)
    }

    async fn check(&self, ws: &str, usd: f64) -> Result<Value> {
        cloud::channel(
            "billing_check",
            Method::POST,
            &format!("{}/check", self.base),
            Some(&json!({
                "workspace_id":ws,"estimated_amount_nano_usd":(usd.max(0.)*1e9).round() as u64
            })),
        )
        .await
    }

    async fn push(
        &self,
        events: Vec<Value>,
        unnamed: &mut usize,
    ) -> std::result::Result<Vec<(usize, String)>, StoreError> {
        let url = format!("{}/usage-events", self.base);
        let mut batches = vec![events.into_iter().enumerate().collect::<Vec<_>>()];
        let mut parked = Vec::new();
        while let Some(mut rows) = batches.pop() {
            let payload = json!({"events":rows.iter().map(|(_,event)|event).collect::<Vec<_>>()});
            let reply = cloud::channel("billing_usage", Method::POST, &url, Some(&payload))
                .await
                .map_err(|_| StoreError::Unavailable)?;
            if reply["refused"] != true {
                continue;
            }
            let rejected = rows
                .iter()
                .position(|(_, event)| event["event_id"] == reply["event_id"]);
            if rejected.is_none() && rows.len() > 1 {
                batches.extend(rows.into_iter().rev().map(|row| vec![row]));
                continue;
            }
            if rejected.is_none() {
                *unnamed += 1;
                // Repeated anonymous rejections may indicate a protocol mismatch.
                if *unnamed > 20 {
                    return Err(StoreError::Unavailable);
                }
            }
            let (index, _) = rows.remove(rejected.unwrap_or_default());
            let code = reply["code"]
                .as_str()
                .filter(|s| {
                    !s.is_empty()
                        && s.len() <= 128
                        && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
                })
                .unwrap_or("usage_refused");
            parked.push((index, code.to_owned()));
            if !rows.is_empty() {
                batches.push(rows);
            }
        }
        if !parked.is_empty() {
            eprintln!(
                "Cloud billing refused {} usage events. Inspect parked ledger entries.",
                parked.len()
            );
        }
        Ok(parked)
    }

    async fn export(&self, store: &Store) -> std::result::Result<(), StoreError> {
        let mut unnamed = 0;
        for _ in 0..20 {
            let n = store
                .export_usage(BATCH, |events| self.push(events, &mut unnamed))
                .await?;
            if n < BATCH as usize {
                break;
            }
        }
        Ok(())
    }
}

impl Billing {
    pub(crate) fn start(store: Store) -> std::result::Result<Self, ServerError> {
        match std::env::var("BILLING_MODE").as_deref() {
            Ok("noop") | Err(std::env::VarError::NotPresent) => return Ok(Self::default()),
            Ok("cloud") => {}
            _ => {
                return Err(ServerError::Configuration(
                    "BILLING_MODE must be noop or cloud",
                ))
            }
        }
        let setting = |key| std::env::var(key).ok().filter(|s| !s.trim().is_empty());
        if setting("GRAD_INFERENCE_BASE_URL").is_some() || setting("GRAD_JUDGE_BASE_URL").is_some()
        {
            return Err(ServerError::Configuration(
                "Cloud billing requires GRAD_CLOUD_GATEWAY_URL for evaluations.",
            ));
        }
        if !setting("GRAD_CLOUD_TOKEN_URL").is_some_and(|s| cloud::base(&s).is_some())
            || setting("GRAD_CLOUD_CLIENT_ASSERTION_FILE").is_none()
            || (setting("GRAD_CLOUD_INTERNAL_AUDIENCE").is_none()
                && setting("GRAD_CLOUD_JWT_ISSUER").is_none())
        {
            return Err(ServerError::Configuration(
                "Cloud billing requires a valid GRAD_CLOUD_TOKEN_URL, GRAD_CLOUD_CLIENT_ASSERTION_FILE, and GRAD_CLOUD_INTERNAL_AUDIENCE or GRAD_CLOUD_JWT_ISSUER.",
            ));
        }
        let url = |key| {
            setting(key)
                .filter(|s| cloud::base(s).is_some())
                .ok_or(ServerError::Configuration(
                "Cloud billing requires valid GRAD_CLOUD_PRICES_URL and GRAD_CLOUD_BILLING_URL.",
            ))
        };
        let cloud = Arc::new(Cloud {
            base: url("GRAD_CLOUD_BILLING_URL")?.trim_end_matches('/').into(),
            prices_url: url("GRAD_CLOUD_PRICES_URL")?,
            prices: Default::default(),
            confirmed: tokio::sync::watch::Sender::new(None),
            export_failures: AtomicU64::default(),
            balances: Default::default(),
        });
        let worker = Arc::clone(&cloud);
        let task = tokio::spawn(async move {
            let mut failures = 0u32;
            loop {
                let _ = worker.prices().await;
                let delay = if worker.export(&store).await.is_ok() {
                    failures = 0;
                    15
                } else {
                    worker.export_failures.fetch_add(1, Ordering::Relaxed);
                    let seconds = (15u64 << failures.min(5)).min(300);
                    failures = failures.saturating_add(1);
                    eprintln!("Cloud usage export failed. Retrying in {seconds}s.");
                    seconds
                };
                tokio::time::sleep(Duration::from_secs(delay)).await;
            }
        });
        Ok(Self {
            cloud: Some(cloud),
            task: Some(task),
        })
    }

    pub(crate) fn price_age(&self) -> Option<Duration> {
        self.cloud
            .as_ref()?
            .confirmed
            .borrow()
            .map(|at| at.elapsed())
    }

    pub(crate) fn export_failures(&self) -> u64 {
        self.cloud
            .as_ref()
            .map_or(0, |cloud| cloud.export_failures.load(Ordering::Relaxed))
    }

    pub(crate) fn enabled(&self) -> bool {
        self.cloud.is_some()
    }
    pub(crate) async fn prices(&self) -> Result<Arc<Prices>> {
        match &self.cloud {
            Some(cloud) => cloud.prices().await,
            None => Ok(Arc::default()),
        }
    }

    pub(crate) async fn start_job(&self, ws: &str, usd: f64) -> Result<()> {
        let Some(cloud) = &self.cloud else {
            return Ok(());
        };
        cloud.prices().await?;
        match cloud.check(ws, usd).await {
            Ok(body) if body["allowed"] == true => Ok(()),
            Ok(body) if body["allowed"] == false => Err(denied()),
            Err(e) if e.status == StatusCode::NOT_FOUND => Err(denied()),
            _ => Err(unavailable()),
        }
    }

    pub(crate) async fn can_continue(&self, ws: &str) -> bool {
        let Some(cloud) = &self.cloud else {
            return true;
        };
        let ttl = Duration::from_secs(30);
        if let Some((_, allowed)) = cloud
            .balances
            .lock()
            .await
            .get(ws)
            .filter(|(at, _)| at.elapsed() < ttl)
        {
            return *allowed;
        }
        let allowed = !cloud
            .check(ws, 0.)
            .await
            .is_ok_and(|v| v["allowed"] == false);
        let mut cache = cloud.balances.lock().await;
        if cache.len() >= 4096 {
            cache.retain(|_, (at, _)| at.elapsed() < ttl);
        }
        if cache.len() < 4096 {
            cache.insert(ws.into(), (Instant::now(), allowed));
        }
        allowed
    }
    pub(crate) async fn token_operation(&self, ws: &str) -> Result<()> {
        if self.can_continue(ws).await {
            Ok(())
        } else {
            Err(denied())
        }
    }
}
