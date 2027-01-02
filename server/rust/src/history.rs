use crate::{
    auth::Principal,
    common::{cursor, position},
    error::{Problem, Result},
    AppState,
};
use axum::{
    extract::{Path, Query, State},
    routing::{get, post},
    Extension, Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/runs/{id}/resume", post(resume))
        .route("/runs/{id}/examples", get(examples))
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Resume {
    max_cost_usd: Option<f64>,
}

async fn resume(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    body: Option<Json<Resume>>,
) -> Result<Json<Value>> {
    let budget = body.and_then(|v| v.0.max_cost_usd);
    if budget.is_some_and(|n| n <= 0.0) {
        return Err(Problem::invalid("max_cost_usd must be positive."));
    }
    let ws = user.require("runs:write")?;
    if s.billing.enabled() {
        let run = s
            .store
            .run(ws, &id)
            .await?
            .ok_or_else(|| Problem::missing("Run", "run_not_found", &id))?;
        let cap = budget
            .or_else(|| run["max_cost_usd"].as_f64())
            .unwrap_or_default();
        s.billing
            .start_job(
                ws,
                (cap - run["cost_usd"].as_f64().unwrap_or_default()).max(0.),
            )
            .await?;
    }
    let run = s
        .store
        .resume_training(ws, &id, budget)
        .await
        .map_err(resume_error)?;
    Ok(Json(run))
}

fn resume_error(error: grad_store::StoreError) -> Problem {
    match error {
        grad_store::StoreError::Unsupported => Problem::new(
            axum::http::StatusCode::CONFLICT,
            "conflict",
            "Cannot resume run",
            "The latest checkpoint cannot be delivered to a training worker.",
        ),
        other => other.into(),
    }
}

#[derive(Deserialize, PartialEq, Eq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum Filter {
    Disagree,
    Cheap,
    Strong,
    QualityLost,
    Wrong,
    LowConfidence,
    Improved,
    Regressed,
    Unchanged,
}

#[derive(Default, Deserialize)]
struct Examples {
    q: Option<String>,
    cursor: Option<String>,
    limit: Option<usize>,
    fold: Option<String>,
    example_id: Option<String>,
    pick: Option<String>,
    filter: Option<Filter>,
    question: Option<String>,
    class: Option<String>,
}

impl Examples {
    fn matches(&self, e: &Value, fallback: Option<&str>) -> bool {
        let r = &e["router"];
        if self.fold.as_ref().is_some_and(|v| e["fold"] != *v)
            || self.example_id.as_ref().is_some_and(|v| e["id"] != *v)
            || self.pick.as_ref().is_some_and(|v| r["pick"] != *v)
        {
            return false;
        }
        if let Some(q) = &self.q {
            let mentions = |v: &Value| v.as_str().is_some_and(|s| s.to_lowercase().contains(q));
            if !mentions(&e["record_id"])
                && !e["messages"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|m| mentions(&m["content"]))
            {
                return false;
            }
        }
        if self.question.is_some()
            || self.class.is_some()
            || matches!(self.filter, Some(Filter::Wrong | Filter::LowConfidence))
        {
            let Some(answers) = e["decision"]["answers"].as_object() else {
                return false;
            };
            let mut selected = answers
                .iter()
                .filter(|(k, _)| self.question.as_ref().is_none_or(|q| q == *k))
                .map(|(_, a)| a);
            if self.class.as_ref().is_some_and(|label| {
                !selected.clone().any(|a| match &a["gold"] {
                    Value::String(s) => s == label,
                    other => match other {
                        Value::Bool(b) => label == if *b { "true" } else { "false" },
                        Value::Number(n) => n.as_f64() == label.parse().ok(),
                        _ => false,
                    },
                })
            }) {
                return false;
            }
            return match self.filter {
                Some(Filter::Wrong) => selected.any(|a| a["correct"] == false),
                Some(Filter::LowConfidence) => {
                    selected.any(|a| a["confidence"].as_f64().is_some_and(|p| p < 0.6))
                }
                None => selected.next().is_some(),
                _ => false,
            };
        }
        match self.filter {
            None => true,
            Some(Filter::Improved | Filter::Regressed | Filter::Unchanged) => {
                let embedding = &e["embedding"];
                match (
                    embedding["rank"].as_u64(),
                    embedding["baseline_rank"].as_u64(),
                ) {
                    (Some(a), Some(b)) => {
                        self.filter
                            == Some(if a < b {
                                Filter::Improved
                            } else if a > b {
                                Filter::Regressed
                            } else {
                                Filter::Unchanged
                            })
                    }
                    _ => false,
                }
            }
            _ if r.is_null() => false,
            Some(Filter::Disagree) => !r["oracle"].is_null() && r["pick"] != r["oracle"],
            Some(Filter::Cheap) => fallback.is_some_and(|v| r["pick"] != v),
            Some(Filter::Strong) => fallback.is_some_and(|v| r["pick"] == v),
            Some(Filter::QualityLost) => r["quality_kept"] == false,
            _ => false,
        }
    }
}

async fn examples(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Query(mut q): Query<Examples>,
) -> Result<crate::access_audit::Page> {
    let start = position(q.cursor.as_deref())?;
    let limit = q.limit.unwrap_or(50);
    if !(1..=500).contains(&limit)
        || !matches!(q.fold.as_deref(), None | Some("selection" | "report"))
    {
        return Err(Problem::invalid("Invalid example fold or limit."));
    }
    q.q = q.q.map(|s| s.to_lowercase());
    let (stored, fallback) = s
        .store
        .run_examples(user.require("runs:read")?, &id)
        .await?;
    let available = stored.is_some();
    let mut matching: Vec<_> = stored
        .iter()
        .flat_map(|v| v.as_array().into_iter().flatten())
        .filter(|e| q.matches(e, fallback.as_deref()))
        .collect();
    let total = matching.len();
    let end = start.saturating_add(limit).min(total);
    let data: Vec<_> = matching.drain(start.min(total)..end).collect();
    Ok(crate::access_audit::page(
        Json(
            json!({"run_id":id,"available":available,"total":total,"data":data,"next_cursor":(end<total).then(||cursor(end as u64))}),
        ),
        "data",
    ))
}

/// Optional per-record predictions must never prevent an otherwise valid artifact from publishing.
pub(crate) fn bounded_examples(raw: &Value) -> Option<Value> {
    let mut remaining = 4 * 1024 * 1024;
    let mut kept = Vec::new();
    for sample in raw.as_array()? {
        let valid = sample["id"]
            .as_str()
            .is_some_and(|s| (1..=64).contains(&s.len()))
            && matches!(sample["fold"].as_str(), Some("selection" | "report"))
            && sample["messages"].as_array().is_some_and(|rows| {
                rows.len() <= 24
                    && rows.iter().all(|m| {
                        m["content"]
                            .as_str()
                            .is_some_and(|s| s.chars().count() <= 4064)
                    })
            });
        if !valid {
            continue;
        }
        let size = sample.to_string().len();
        if size > 32768 || size > remaining {
            continue;
        }
        remaining -= size;
        kept.push(sample.clone());
        if kept.len() == 500 {
            break;
        }
    }
    (!kept.is_empty()).then_some(Value::Array(kept))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unavailable_checkpoint_is_a_resume_conflict() {
        let problem = resume_error(grad_store::StoreError::Unsupported);
        assert_eq!(problem.status, axum::http::StatusCode::CONFLICT);
        assert_eq!(problem.code(), "conflict");
        assert!(problem.detail().contains("latest checkpoint"));
        assert_eq!(
            resume_error(grad_store::StoreError::Unavailable).status,
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[test]
    fn publication_discards_invalid_or_oversized_samples_and_caps_the_array() {
        let sample = json!({"id":"example","fold":"selection","messages":[{"content":"hi"}]});
        assert!(bounded_examples(&Value::Null).is_none());
        assert!(bounded_examples(&json!([{}, null])).is_none());
        let mut rows = vec![sample.clone(); 501];
        rows[0]["fold"] = json!("invalid");
        rows[1]["messages"][0]["content"] = json!("x".repeat(4065));
        rows[2]["id"] = json!("");
        rows[3]["extra"] = json!("x".repeat(32768));
        assert_eq!(
            bounded_examples(&json!(rows))
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            497
        );
        assert_eq!(
            bounded_examples(&json!(vec![sample; 501]))
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            500
        );
    }

    #[test]
    fn router_filters_require_a_fallback_and_search_messages() {
        let sample = json!({"id":"a","messages":[{"content":"TEST"}],"router":{"pick":"small","oracle":"large","quality_kept":false}});
        for filter in ["cheap", "disagree", "quality_lost"] {
            let query: Examples =
                serde_json::from_value(json!({"q":"est","filter":filter})).unwrap();
            assert!(query.matches(&sample, Some("large")));
            assert!(!query.matches(&Value::Null, None));
        }
        assert!(!Examples {
            filter: Some(Filter::Cheap),
            ..Default::default()
        }
        .matches(&sample, None));
    }
    #[test]
    fn decision_scope_limits_the_answers() {
        let sample = json!({"decision":{"answers":{"a":{"gold":true,"confidence":0.4,"correct":false},"b":{"gold":false,"confidence":0.9,"correct":true}}}});
        for filter in ["wrong", "low_confidence"] {
            let mut q: Examples =
                serde_json::from_value(json!({"class":"true","filter":filter})).unwrap();
            assert!(q.matches(&sample, None));
            q.question = Some("b".into());
            assert!(!q.matches(&sample, None));
        }
    }
}
