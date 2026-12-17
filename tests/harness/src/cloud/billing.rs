use super::{reply, Reply};
use crate::JUDGES;
use axum::{
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

const VERSION: &str = "pv_1";

#[derive(Default)]
pub(super) struct Ledger {
    pub balances: HashMap<String, i64>,
    pub events: Vec<Value>,
}

fn prices() -> BTreeMap<String, u64> {
    let mut list = BTreeMap::new();
    for (model, nano) in [
        ("test/tiny-qwen3", 1_000_000_000),
        ("test/tiny-qwen3-teacher", 2_000_000_000),
        ("test/tiny-bert", 500_000_000),
    ] {
        for kind in ["train", "inference"] {
            list.insert(format!("{kind}:{model}"), nano);
        }
    }
    for model in JUDGES {
        list.insert(format!("inference:{model}"), 3_000_000_000);
    }
    list
}

pub(super) fn catalog(headers: &HeaderMap) -> Response {
    let etag = format!("\"{VERSION}\"");
    let tags = [(header::ETAG, etag.as_str())];
    if headers
        .get(header::IF_NONE_MATCH)
        .is_some_and(|h| h == &etag)
    {
        return (StatusCode::NOT_MODIFIED, tags).into_response();
    }
    let skus: Vec<_> = prices()
        .into_iter()
        .map(|(sku, price)| {
            json!({
                "sku":sku, "unit":"token", "price_nano_usd_per_mtok":price
            })
        })
        .collect();
    (
        tags,
        axum::Json(
            json!({"price_version":VERSION, "product":"training", "placeholder":false,
          "effective_at":"1970-01-01T00:00:00.000Z", "skus":skus}),
        ),
    )
        .into_response()
}

impl Ledger {
    pub fn check(&self, workspace: &str, body: &Value) -> Reply {
        if workspace == "ws_unknown" {
            return reply(404, json!({"detail":"unknown workspace"}));
        }
        let estimate = body["estimated_amount_nano_usd"]
            .as_i64()
            .unwrap_or_default()
            .max(1);
        if self
            .balances
            .get(workspace)
            .is_some_and(|amount| *amount < estimate)
        {
            return reply(
                200,
                json!({"allowed":false,"reason":"insufficient_balance"}),
            );
        }
        reply(200, json!({"allowed":true}))
    }

    pub fn ingest(&mut self, body: &Value) -> Reply {
        let batch = body["events"]
            .as_array()
            .filter(|events| (1..=500).contains(&events.len()));
        let Some(batch) = batch else {
            return reply(422, json!({"code":"invalid_batch","detail":"1-500 events"}));
        };
        let prices = prices();
        // Validate the entire batch before charging any workspace.
        let mut pending = Vec::new();
        for event in batch {
            let id = &event["event_id"];
            let price = event["sku"].as_str().and_then(|sku| prices.get(sku));
            let amount = event["quantity"]
                .as_u64()
                .zip(price)
                .map(|(quantity, price)| {
                    (u128::from(quantity) * u128::from(*price) + 500_000) / 1_000_000
                });
            if event["price_version"] != VERSION
                || amount.is_none()
                || amount != event["amount_nano_usd"].as_u64().map(u128::from)
            {
                return reply(422, json!({"code":"price_mismatch","event_id":id}));
            }
            if let Some(seen) = self
                .events
                .iter()
                .chain(pending.iter().copied())
                .find(|e| e["event_id"] == *id)
            {
                if seen != event {
                    return reply(409, json!({"code":"event_conflict","event_id":id}));
                }
            } else {
                pending.push(event);
            }
        }
        let accepted = pending.len();
        for event in pending {
            if let Some(balance) = self
                .balances
                .get_mut(event["workspace_id"].as_str().unwrap_or_default())
            {
                *balance =
                    balance.saturating_sub(event["amount_nano_usd"].as_i64().unwrap_or(i64::MAX));
            }
            self.events.push(event.clone());
        }
        reply(
            200,
            json!({"accepted":accepted, "duplicates":batch.len()-accepted}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ingest_is_atomic_and_retries_do_not_charge_twice() {
        let mut ledger = Ledger::default();
        ledger.balances.insert("a".into(), 1_000);
        let event = json!({"workspace_id":"a", "event_id":"one", "price_version":"pv_1",
            "sku":"train:test/tiny-bert","quantity":2, "amount_nano_usd":1_000});
        let invalid = json!({"events":[event, {"event_id":"bad"}]});
        assert_eq!(ledger.ingest(&invalid).0, 422);
        assert!(ledger.events.is_empty());
        let batch = json!({"events":[event]});
        assert_eq!(ledger.ingest(&batch).1 .0["accepted"], 1);
        assert_eq!(ledger.ingest(&batch).1 .0["duplicates"], 1);
        assert_eq!(ledger.balances["a"], 0);
        let mut conflict = batch;
        conflict["events"][0]["workspace_id"] = json!("b");
        assert_eq!(ledger.ingest(&conflict).0, 409);
    }
}
