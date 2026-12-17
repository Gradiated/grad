//! Credentials are bound by immutable integration id at submission. Plaintext
//! exists only while probing an integration or preparing a leased worker job.
pub(crate) mod credentials;
mod integrations;
mod providers;

use crate::{
    error::{Problem, Result},
    AppState,
};
use grad_store::{Store, StoreError};
use serde_json::{json, Value};

pub(crate) fn routes() -> axum::Router<AppState> {
    integrations::routes().merge(providers::routes())
}
pub(crate) fn internal() -> axum::Router<AppState> {
    providers::internal()
}

pub(crate) fn scheduler(store: Store) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(30));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tick.tick().await;
            if store.schedule_sources().await.is_err() {
                eprintln!("Could not schedule source imports. Retrying next tick.");
            }
        }
    })
}
pub(crate) async fn bind_loggers(store: &Store, ws: &str, config: &mut Value) -> Result<()> {
    if let Some(loggers) = config.get_mut("loggers") {
        for spec in loggers
            .as_array_mut()
            .ok_or_else(|| Problem::invalid("Expected an array of loggers."))?
        {
            let kind = match spec["kind"].as_str() {
                Some(k @ ("wandb" | "mlflow")) => k,
                _ => return Err(Problem::invalid("Unsupported logger.")),
            };
            if ["host", "tracking_uri", "api_key", "integration_id"]
                .iter()
                .any(|k| spec.get(k).is_some())
            {
                return Err(Problem::invalid(
                    "Use a named integration for logger credentials and URLs.",
                ));
            }
            let record =
                integrations::pick(store, ws, Some(kind), &spec["integration"], true).await?;
            spec["integration_id"] = record["id"].clone();
            spec["integration"] = record["name"].clone();
        }
    }
    Ok(())
}
pub(crate) async fn loggers(store: &Store, ws: &str, config: &Value) -> Result<Value> {
    let mut resolved = vec![];
    for spec in config["loggers"].as_array().into_iter().flatten() {
        let (Some(kind @ ("wandb" | "mlflow")), Some(id)) =
            (spec["kind"].as_str(), spec["integration_id"].as_str())
        else {
            continue;
        };
        let binding = match integrations::resolve(store, ws, id, kind, "training logger").await {
            Ok(binding) => binding,
            Err(e) if e.status.is_server_error() => return Err(e),
            Err(_) => continue,
        };
        let Some(mut obj) = spec.as_object().cloned() else {
            continue;
        };
        for key in [
            "integration",
            "integration_id",
            "host",
            "tracking_uri",
            "api_key",
        ] {
            obj.remove(key);
        }
        obj.insert(
            if kind == "wandb" {
                "host"
            } else {
                "tracking_uri"
            }
            .into(),
            json!(binding.host),
        );
        if let Some(key) = binding.value {
            obj.insert("api_key".into(), json!(key));
        }
        resolved.push(Value::Object(obj));
    }
    Ok(Value::Array(resolved))
}
pub(super) async fn bind_hf(store: &Store, ws: &str, source: &mut Value) -> Result<()> {
    let record = integrations::pick(
        store,
        ws,
        Some("huggingface"),
        &source["integration"],
        false,
    )
    .await?;
    if !record.is_null() {
        source["integration_id"] = record["id"].clone();
        source["integration"] = record["name"].clone();
    }
    Ok(())
}
pub(super) async fn resolve_claim(s: &AppState, spec: &mut Value) -> Result<()> {
    let store = &s.store;
    let ws = spec["workspace_id"]
        .as_str()
        .ok_or(StoreError::InvalidRecord)?;
    match spec["source"]["kind"].as_str() {
        Some("hf") => {
            if let Some(id) = spec["source"]["integration_id"].as_str() {
                let binding =
                    integrations::resolve(store, ws, id, "huggingface", "repository import")
                        .await?;
                spec["source"]["token"] = json!(binding.value);
                spec["source"]
                    .as_object_mut()
                    .unwrap()
                    .remove("integration_id");
            }
        }
        Some("provider") => {
            spec["source"] = providers::resolve(s, ws, spec).await?;
        }
        _ => {}
    }
    Ok(())
}
