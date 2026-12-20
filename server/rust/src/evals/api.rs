use super::{aggregate, array, conflict, invalid, plan, text};
use crate::{
    common::idempotency,
    error::{Problem, Result},
    AppState, Principal,
};
use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    Extension, Json,
};
use grad_store::{
    evals::{Guard, Page},
    Store, StoreError,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub(super) async fn load(store: &Store, ws: &str, id: &str) -> Result<Value> {
    store
        .eval_by_id(ws, id)
        .await
        .map(|row| crate::console::Resource::Eval.decorate(row))
        .map_err(|e| match e {
            StoreError::NotFound => Problem::missing("Evaluation", "eval_not_found", id),
            _ => e.into(),
        })
}

pub(super) async fn preview(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(body): Json<Value>,
) -> Result<Json<Value>> {
    Ok(Json(
        plan::prepare(&state, user.require("runs:read")?, body, false)
            .await?
            .0,
    ))
}

type Created = (StatusCode, HeaderMap, Json<Value>);

pub(super) async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Created> {
    submit(&state, user.require("runs:write")?, &headers, body, false).await
}

pub(super) async fn score(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(dataset): Path<String>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Created> {
    user.require("runs:write")?;
    crate::common::check_slug(&dataset)?;
    submit(
        &state,
        user.require("datasets:write")?,
        &headers,
        plan::score_request(&dataset, body)?,
        true,
    )
    .await
}

async fn submit(
    state: &AppState,
    ws: &str,
    headers: &HeaderMap,
    mut body: Value,
    score: bool,
) -> Result<Created> {
    let key = idempotency(headers)?;
    body.sort_all_objects();
    let digest = hex::encode(Sha256::digest(
        serde_json::to_vec(&json!([score, body])).unwrap(),
    ));
    let prior = if let Some(key) = key {
        state.store.eval_replay(ws, key, &digest).await?
    } else {
        None
    };
    let (id, replay) = if let Some(id) = prior {
        (id, true)
    } else {
        let (estimate, mut spec) = plan::prepare(state, ws, body, score).await?;
        if !score && spec["total_outputs"] == 0 {
            return Err(invalid(
                "no_eval_tasks",
                "The dataset has no usable evaluation tasks.",
            ));
        }
        state
            .billing
            .start_job(
                ws,
                estimate["estimated_cost_usd"]
                    .as_f64()
                    .ok_or_else(Problem::internal)?,
            )
            .await?;
        if super::scoring::gateway().is_some() {
            super::scoring::resolve_artifacts(ws, &mut spec).await?;
        }
        state.store.create_eval(ws, &spec, key, &digest).await?
    };
    let mut headers = HeaderMap::new();
    if replay {
        headers.insert(
            "idempotency-replayed",
            axum::http::HeaderValue::from_static("true"),
        );
    }
    Ok((
        StatusCode::ACCEPTED,
        headers,
        Json(load(&state.store, ws, &id).await?),
    ))
}

pub(super) async fn get(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    Ok(Json(
        load(&state.store, user.require("runs:read")?, &id).await?,
    ))
}

pub(super) async fn cancel(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    load(&state.store, ws, &id).await?;
    state.store.cancel_eval(ws, &id).await?;
    Ok(Json(load(&state.store, ws, &id).await?))
}

#[derive(Deserialize)]
pub(super) struct Filter {
    limit: Option<usize>,
    cursor: Option<String>,
    model: Option<String>,
    missing_scorer: Option<String>,
    fields: Option<String>,
    threshold: Option<f64>,
}

impl Filter {
    fn page(&self) -> Result<Page<'_>> {
        let limit = self.limit.unwrap_or(50);
        if !(1..=200).contains(&limit)
            || self.fields.as_ref().is_some_and(|s| s != "key")
            || self.threshold.is_some_and(|s| !(0.0..=1.0).contains(&s))
        {
            return Err(Problem::invalid(
                "Invalid pagination, field projection or failure threshold.",
            ));
        }
        Ok(Page {
            limit,
            cursor: self.cursor.as_deref(),
            model: self.model.as_deref(),
            missing: self.missing_scorer.as_deref(),
            keys_only: self.fields.is_some(),
            for_judging: false,
        })
    }
}

pub(super) async fn outputs(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Query(q): Query<Filter>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    let eval = load(&state.store, ws, &id).await?;
    let page = q.page()?;
    if page
        .missing
        .is_some_and(|s| !array(&eval["local_scorers"]).iter().any(|name| name == s))
    {
        return Err(invalid(
            "unknown_scorer",
            "This eval does not have that code scorer.",
        ));
    }
    let mut response = state.store.eval_outputs(ws, &id, &page).await?;
    for row in response["data"].as_array_mut().unwrap() {
        if page.keys_only {
            continue;
        }
        if row["score"].is_null() {
            if row["output"].is_null() && row["error"].is_string() {
                row["score"] = json!(0);
            } else if eval["mode"] == "env"
                && row["scores"].as_object().is_some_and(|s| !s.is_empty())
                && array(&eval["rubric"])
                    .iter()
                    .filter(|i| i["kind"] == "judge")
                    .all(|i| row["scores"].get(text(i, "name")).is_some())
            {
                row["score"] = json!(aggregate::combine(array(&eval["rubric"]), &row["scores"]));
            }
        }
        if let Some(Value::String(key)) = row.as_object_mut().unwrap().remove("trajectory_key") {
            row["trajectory_url"] = json!(crate::uploads::public_get_url(&state, &key).await?);
        }
        if row["trajectory"].is_null() {
            row.as_object_mut().unwrap().remove("trajectory");
        }
    }
    Ok(Json(response))
}

pub(super) async fn results(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Query(q): Query<Filter>,
) -> Result<Json<Value>> {
    outcomes(&state, user.require("runs:read")?, &id, &q, false).await
}

pub(super) async fn failures(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Query(q): Query<Filter>,
) -> Result<Json<Value>> {
    outcomes(&state, user.require("runs:read")?, &id, &q, true).await
}

async fn outcomes(
    state: &AppState,
    ws: &str,
    id: &str,
    q: &Filter,
    failures: bool,
) -> Result<Json<Value>> {
    let eval = load(&state.store, ws, id).await?;
    if eval["status"] != "completed" {
        return Err(conflict(
            "eval_not_completed",
            "Results are available after completion.",
        ));
    }
    let threshold = if failures {
        q.threshold.or_else(|| eval["pass_threshold"].as_f64())
    } else {
        None
    };
    let mut response = state
        .store
        .eval_results(ws, id, &q.page()?, threshold)
        .await?;
    if failures {
        response["eval_id"] = json!(id);
    }
    Ok(Json(response))
}

fn client_env(eval: &Value) -> Result<()> {
    if eval["mode"] != "env" {
        return Err(conflict(
            "eval_not_client_driven",
            "Only environment evaluations accept client outputs.",
        ));
    }
    Ok(())
}

pub(super) async fn post_outputs(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    let eval = load(&state.store, ws, &id).await?;
    client_env(&eval)?;
    if eval["status"] != "awaiting_outputs" {
        return Err(conflict(
            "eval_not_awaiting_outputs",
            "Evaluation does not accept outputs.",
        ));
    }
    let Some(Value::Array(rows)) = body.get_mut("outputs").map(Value::take) else {
        return Err(Problem::invalid("Expected an outputs array."));
    };
    if rows.is_empty() {
        return Err(Problem::invalid("Missing evaluation outputs."));
    }
    let guard = Guard::Client {
        workspace: ws,
        status: "awaiting_outputs",
    };
    let (accepted, generated) = insert(&state.store, ws, &eval, &guard, rows).await?;
    Ok(Json(json!({"accepted":accepted,"generated":generated})))
}

pub(super) async fn complete(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    let eval = load(&state.store, ws, &id).await?;
    client_env(&eval)?;
    match text(&eval, "status") {
        "queued" | "running" | "completed" => return Ok(Json(eval)),
        "awaiting_outputs" => {}
        _ => {
            return Err(conflict(
                "eval_not_awaiting_outputs",
                "Evaluation cannot be completed.",
            ))
        }
    }
    if eval["progress"]["generated"] != eval["progress"]["total_outputs"] {
        return Err(conflict(
            "eval_incomplete",
            "Post all expected outputs before completing this evaluation.",
        ));
    }
    let guard = Guard::Client {
        workspace: ws,
        status: "awaiting_outputs",
    };
    if array(&eval["judge_models"]).is_empty() {
        aggregate::finish(&state.store, ws, &id, &guard).await?;
    } else {
        state
            .store
            .transition_eval(&id, &guard, "queued", None, None)
            .await?;
    }
    Ok(Json(load(&state.store, ws, &id).await?))
}

pub(super) async fn post_scores(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    let eval = load(&state.store, ws, &id).await?;
    if eval["status"] != "awaiting_scores" {
        return Err(conflict(
            "eval_not_awaiting_scores",
            "Evaluation is not waiting for code scores.",
        ));
    }
    let entries = array(&body["scores"]);
    if !(1..=10000).contains(&entries.len()) {
        return Err(Problem::invalid("Expected 1 to 10000 score entries."));
    }
    for score in entries {
        if !array(&eval["local_scorers"]).contains(&score["scorer"]) {
            return Err(invalid("unknown_scorer", "Unknown code scorer."));
        }
        if text(score, "output_id").is_empty()
            || score["score"]
                .as_f64()
                .is_none_or(|n| !(0.0..=1.).contains(&n))
        {
            return Err(Problem::invalid(
                "Each score needs an output ID and a value in [0,1].",
            ));
        }
    }
    let (accepted, pending) = state
        .store
        .set_eval_scores(ws, &id, &body["scores"])
        .await?;
    let mut status = json!("awaiting_scores");
    if pending == 0 {
        if let Err(e) = aggregate::finish(
            &state.store,
            ws,
            &id,
            &Guard::Client {
                workspace: ws,
                status: "awaiting_scores",
            },
        )
        .await
        {
            if e.code() != "dataset_busy" {
                return Err(e);
            }
        }
        status = load(&state.store, ws, &id).await?["status"].clone();
    }
    Ok(Json(
        json!({"accepted":accepted,"status":status,"pending_local_scores":pending}),
    ))
}

pub(super) fn judge_cost(eval: &Value, tokens: &Value) -> Result<(u64, f64)> {
    let mut count = 0;
    let mut cost = 0.;
    if let Some(tokens) = tokens.as_object() {
        for (name, n) in tokens {
            let target = eval["judge_targets"]
                .get(name)
                .ok_or_else(|| invalid("unknown_eval_output", "Unknown judge model."))?;
            let n = n
                .as_u64()
                .filter(|&n| n <= i32::MAX as u64)
                .ok_or_else(|| Problem::invalid("Invalid judge token count."))?;
            count += n;
            cost += n as f64 * target["price_per_million_tokens"].as_f64().unwrap_or(0.) / 1e6;
        }
    }
    if count > i32::MAX as u64 {
        return Err(Problem::invalid("Too many judge tokens."));
    }
    Ok((count, cost))
}

// A legacy evaluation has no verified settings. Never promote it based on
// a later batch, which cannot attest to the protocol of earlier samples.
fn confirm_settings(eval: &Value, rows: &[Value]) -> Result<()> {
    let settings = plan::thinking_settings(&eval["env"]);
    let valid = rows.iter().all(|row| match settings {
        Some((mode, preserve)) => {
            row["thinking"].as_str() == Some(mode)
                && row["preserve_thinking"].as_bool() == Some(preserve)
        }
        None => plan::valid_thinking_fields(row),
    });

    if !valid {
        return Err(invalid(
            "eval_settings_mismatch",
            "Use valid thinking settings and confirm both fields on every output for a pinned evaluation.",
        ));
    }
    Ok(())
}

pub(super) async fn insert(
    store: &Store,
    ws: &str,
    eval: &Value,
    guard: &Guard<'_>,
    mut rows: Vec<Value>,
) -> Result<(u64, i32)> {
    let client = matches!(guard, Guard::Client { .. });
    let samples = eval["samples"].as_u64().unwrap_or(1);
    let total = eval["total_outputs"]
        .as_u64()
        .or_else(|| eval["progress"]["total_outputs"].as_u64())
        .unwrap_or_default();
    let count = total / (array(&eval["models"]).len() as u64 * samples).max(1);
    if rows.len() > 256 {
        return Err(Problem::invalid("Too many outputs."));
    }
    if client {
        confirm_settings(eval, &rows)?;
    }
    for row in &mut rows {
        if !array(&eval["models"]).contains(&row["model"])
            || row["task_index"].as_u64().is_none_or(|i| i >= count)
            || row["sample_index"].as_u64().is_none_or(|i| i >= samples)
        {
            return Err(invalid(
                "unknown_eval_output",
                "Unknown evaluation model, task or sample.",
            ));
        }
        if !(1..=512).contains(&text(row, "task_id").chars().count())
            || !row["record"].is_object()
            || !row["input"].is_array()
            || !row
                .get("output")
                .is_some_and(|s| s.is_null() || s.is_string())
            || !(row["error"].is_null() || row["error"].is_string())
            || row.get("scores").is_some_and(|s| {
                s.as_object()
                    .is_none_or(|o| o.values().any(|v| !v.is_number()))
            })
        {
            return Err(Problem::invalid("Malformed evaluation output."));
        }
        let mut tokens = 0;
        for key in ["prompt_tokens", "completion_tokens"] {
            let n = if client {
                &row["usage"][key]
            } else {
                &row[key]
            };
            let n = if n.is_null() {
                0
            } else {
                n.as_u64()
                    .filter(|&n| n <= i32::MAX as u64)
                    .ok_or_else(|| Problem::invalid("Invalid token count."))?
            };
            row[key] = json!(n);
            tokens += n;
        }
        row["cost_usd"] = if client {
            json!(0)
        } else {
            let price = eval["model_targets"][text(row, "model")]["price_per_million_tokens"]
                .as_f64()
                .unwrap_or(0.);
            let (judge_tokens, cost) = judge_cost(eval, &row["judge_tokens"])?;
            if eval["mode"] == "score" {
                // Scoring an existing response makes no generation call. Use
                // the judges' total exactly once, including for older workers
                // that already copied that total into prompt_tokens.
                row["prompt_tokens"] = json!(judge_tokens);
                row["completion_tokens"] = json!(0);
                tokens = 0;
            }
            json!(
                (cost + tokens as f64 * price / 1e6)
                    .mul_add(1e8, 0.)
                    .round()
                    / 1e8
            )
        };
        // Never allow an output to supply a storage key. Only the server can mint one.
        row.as_object_mut().unwrap().remove("trajectory_key");
        if !row["trajectory"].is_null() {
            let trajectory = &row["trajectory"];
            if !trajectory["messages"].is_array()
                || trajectory["turns"].as_u64().is_none()
                || text(trajectory, "finish_reason").is_empty()
            {
                return Err(Problem::invalid("Malformed evaluation trajectory."));
            }
            let bytes = serde_json::to_vec(trajectory).unwrap();
            if bytes.len() > 16 * 1024 {
                let key = format!(
                    "evals/{ws}/{}/trajectories/{}.json",
                    text(eval, "id"),
                    hex::encode(Sha256::digest(&bytes))
                );
                store.objects()?.put(&key, bytes).await?;
                row["trajectory"] = Value::Null;
                row["trajectory_key"] = json!(key);
            }
        }
    }
    Ok(store
        .insert_eval_outputs(text(eval, "id"), guard, rows)
        .await?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_outputs_validate_only_supplied_settings() {
        let eval = json!({"env":{}});
        for env in [
            json!({"thinking":null}),
            json!({"preserve_thinking":null}),
            json!({"thinking":null,"preserve_thinking":null}),
            json!({"thinking":"high","preserve_thinking":false}),
            json!({"thinking":"auto","preserve_thinking":1}),
        ] {
            assert!(confirm_settings(&json!({"env":env}), &[json!({})]).is_ok());
        }
        assert!(confirm_settings(
            &eval,
            &[
                json!({}),
                json!({"thinking":"on"}),
                json!({"preserve_thinking":false})
            ]
        )
        .is_ok());
        for bad in [
            json!({"thinking":"high"}),
            json!({"preserve_thinking":"false"}),
            json!({"thinking":null}),
        ] {
            assert!(confirm_settings(&eval, &[json!({}), bad]).is_err());
        }
    }

    #[test]
    fn partial_environment_pins_accept_only_the_completed_pair() {
        for (env, mode, preserve) in [
            (json!({"thinking":"off"}), "off", false),
            (json!({"preserve_thinking":true}), "auto", true),
            (
                json!({"thinking":null,"preserve_thinking":false}),
                "auto",
                false,
            ),
            (
                json!({"thinking":"on","preserve_thinking":null}),
                "on",
                false,
            ),
        ] {
            let eval = json!({"env":env});
            let row = json!({"thinking":mode,"preserve_thinking":preserve});
            assert!(confirm_settings(&eval, &[row]).is_ok());
            assert!(confirm_settings(&eval, &[env]).is_err());
            let wrong = json!({"thinking":mode,"preserve_thinking":!preserve});
            assert!(confirm_settings(&eval, &[wrong]).is_err());
        }
    }
}
