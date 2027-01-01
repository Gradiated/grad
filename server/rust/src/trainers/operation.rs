mod media;
use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use grad_store::trainers::{Operation, SubmitError};
use std::time::{Duration, Instant};

fn tensor(v: &Value, dtype: &str) -> Result<usize> {
    let bytes = v["b64"]
        .as_str()
        .filter(|_| v["dtype"] == dtype)
        .and_then(|b| STANDARD.decode(b).ok())
        .filter(|b| !b.is_empty() && b.len() % 4 == 0)
        .ok_or_else(|| {
            invalid(
                "invalid_datum",
                format!("Expected a non-empty {dtype} tensor."),
            )
        })?;
    Ok(bytes.len() / 4)
}

fn defaults(body: &mut Value, items: Value) {
    if let Some(fields) = body.as_object_mut() {
        for (k, v) in items.as_object().unwrap() {
            fields.entry(k).or_insert_with(|| v.clone());
        }
    }
}

fn datum(data: &mut Value, loss: Option<&str>, max: usize) -> Result<usize> {
    reasoning_effort(data)?;
    let Some(chat) = data.get_mut("messages") else {
        let n = tensor(&data["tokens"], "int32")?;
        if n > max {
            return Err(invalid("datum_too_long", "The tensor exceeds max_seq_len."));
        }
        let required: &[&str] = match loss {
            Some("cross_entropy" | "simpo" | "orpo") => &["weights"],
            Some("linear") => &["coefficients"],
            Some("kto") => &["weights", "ref_logprobs", "advantages"],
            Some("npo" | "kl_anchor") => &["weights", "ref_logprobs"],
            Some(_) => &["weights", "sampling_logprobs", "advantages"],
            None => &[],
        };
        for field in [
            "weights",
            "coefficients",
            "sampling_logprobs",
            "advantages",
            "ref_logprobs",
        ] {
            if (data.get(field).is_some() || required.contains(&field))
                && tensor(&data[field], "float32")? != n
            {
                return Err(invalid(
                    "invalid_datum",
                    "Per-token tensors must match the token count.",
                ));
            }
        }
        return Ok(n);
    };
    if loss.is_some_and(|l| !matches!(l, "cross_entropy" | "simpo" | "orpo")) {
        return Err(invalid(
            "invalid_datum",
            "This loss requires per-token tensors.",
        ));
    }
    let count = chat
        .as_array()
        .filter(|a| {
            !a.is_empty()
                && a.iter().all(|m| {
                    matches!(
                        m["role"].as_str(),
                        Some("assistant" | "user" | "system" | "tool")
                    )
                })
        })
        .ok_or_else(|| invalid("invalid_datum", "Provide a non-empty chat."))?
        .len();
    let n = media::token_bound(chat)
        + 64 * count
        + 1024
        + data
            .get("tools")
            .map(|v| v.to_string().len())
            .unwrap_or_default();
    defaults(data, json!({"thinking":"auto"}));
    Ok(n)
}

fn range(v: &Value, key: &str, min: f64, max: f64, strict_min: bool) -> Result<()> {
    if !v[key]
        .as_f64()
        .is_some_and(|x| x <= max && if strict_min { x > min } else { x >= min })
    {
        return Err(Problem::invalid(format!("Invalid value for {key}.")));
    }
    Ok(())
}

fn encoder_tokens(kind: &str, body: &mut Value, max: usize) -> Result<i64> {
    let backward = kind == "forward_backward";
    if backward {
        // The shared request schema defaults temperature to 1. Only loss.temp
        // controls InfoNCE. Keep retries identical when clients send the default.
        fields(body, &["data", "loss", "temperature"])?;
        if let Some(temp) = body.as_object_mut().and_then(|b| b.remove("temperature")) {
            if temp.as_f64() != Some(1.0) {
                return Err(Problem::invalid(
                    "Set loss.temp for InfoNCE and leave temperature at 1.",
                ));
            }
        }
        let loss = &body["loss"];
        fields(loss, &["type", "temp"])?;
        if loss["type"] != "infonce" {
            return Err(Problem::invalid("Encoder training requires InfoNCE."));
        }
        range(loss, "temp", grad_core::MIN_INFONCE_TEMP, 1., false)?;
    } else {
        fields(body, &["data", "weights", "temperature"])?;
        if body.get("weights").is_some_and(|w| w != "current")
            || body
                .get("temperature")
                .is_some_and(|t| t.as_f64() != Some(1.0))
        {
            return Err(Problem::invalid(
                "Encoder forward only supports current weights and the default temperature.",
            ));
        }
    }
    let rows = body["data"]
        .as_array()
        .filter(|a| (1..=512).contains(&a.len()))
        .ok_or_else(|| Problem::invalid("Expected 1 to 512 encoder inputs."))?;
    // Only the worker knows the actual tokenizer, saved prefix and truncation.
    // Reject exact duplicates here and compare token IDs before backward.
    let mut docs = std::collections::HashSet::new();
    let mut count = 0;
    // Python's str.strip also considers the four ASCII separators blank.
    let text = |v: &Value| {
        v.as_str().is_some_and(|s| {
            s.chars()
                .any(|c| !c.is_whitespace() && !matches!(c, '\u{1c}'..='\u{1f}'))
        })
    };
    for row in rows {
        if !backward {
            fields(row, &["query", "document"])?;
            if row.get("query").is_some() == row.get("document").is_some()
                || !(text(&row["query"]) || text(&row["document"]))
            {
                return Err(Problem::invalid(
                    "Expected exactly one non-empty query or document.",
                ));
            }
            count += 1;
            continue;
        }
        fields(row, &["query", "positive", "negatives"])?;
        if !text(&row["query"]) || !text(&row["positive"]) {
            return Err(Problem::invalid("Expected a query and a positive."));
        }
        docs.insert(&row["positive"]);
        count += 2;
        if let Some(v) = row.get("negatives") {
            let negatives = v
                .as_array()
                .filter(|a| a.len() <= 32 && a.iter().all(text))
                .ok_or_else(|| Problem::invalid("Expected up to 32 negative strings."))?;
            count += negatives.len();
            docs.extend(negatives);
        }
    }
    if count > 1024 || (backward && docs.len() < 2) {
        return Err(Problem::invalid(
            "Use at most 1024 texts with at least two distinct training documents.",
        ));
    }
    Ok((count * max) as i64)
}

fn prepare(kind: &str, t: &Value, body: &mut Value) -> Result<i64> {
    let max = t["max_seq_len"].as_u64().ok_or_else(Problem::internal)? as usize;
    let task = TrainerTask::from_trainer(t)?;
    if task == TrainerTask::Embedding {
        match kind {
            "forward" | "forward_backward" => return encoder_tokens(kind, body, max),
            "optim_step" | "save_state" | "export" => (),
            _ => {
                return Err(Problem::invalid(
                    "This operation requires a language model.",
                ))
            }
        }
    }
    if t["mode"] == "sample"
        && matches!(
            kind,
            "forward_backward" | "optim_step" | "save_state" | "export"
        )
    {
        return Err(invalid(
            "sample_only_trainer",
            "Sampling trainers cannot modify or save model weights.",
        ));
    }
    match kind {
        "sample" => {
            fields(
                body,
                &[
                    "prompts",
                    "num_samples",
                    "max_tokens",
                    "temperature",
                    "top_p",
                    "top_k",
                    "top_logprobs",
                    "prompt_logprobs",
                    "stop",
                    "seed",
                    "stream",
                    "weights",
                ],
            )?;
            defaults(body, json!({"num_samples":1,"temperature":1.0,"top_p":1.0}));
            let n = number(body, "num_samples", 1, 64, None)? as usize;
            let generated = number(body, "max_tokens", 1, i32::MAX, None)? as usize;
            range(body, "temperature", 0., 2., false)?;
            range(body, "top_p", 0., 1., true)?;
            if !body["top_k"].is_null() {
                number(body, "top_k", 1, 1000, None)?;
            }
            if !body["top_logprobs"].is_null() {
                number(body, "top_logprobs", 0, 20, None)?;
            }
            if !body["seed"].is_null() {
                number(body, "seed", 0, i32::MAX, None)?;
            }
            for option in ["stream", "prompt_logprobs"] {
                if body.get(option).is_some_and(|v| !v.is_boolean()) {
                    return Err(Problem::invalid(format!("{option} must be a boolean.")));
                }
            }
            if body.get("stop").is_some_and(|v| {
                !v.as_array().is_some_and(|a| {
                    a.len() <= 16
                        && a.iter().all(|v| {
                            v.is_u64()
                                || v.as_str()
                                    .is_some_and(|s| (1..=64).contains(&s.chars().count()))
                        })
                })
            }) {
                return Err(Problem::invalid(
                    "Use at most 16 stop strings or token IDs.",
                ));
            }
            let prompts = body
                .get_mut("prompts")
                .and_then(Value::as_array_mut)
                .filter(|p| (1..=1024).contains(&p.len()))
                .ok_or_else(|| Problem::invalid("Expected 1 to 1024 sample prompts."))?;
            if generated.saturating_mul(prompts.len() * n) > 1_048_576 {
                return Err(invalid(
                    "sample_too_large",
                    "Split generation across smaller sample operations.",
                ));
            }
            let mut total = 0;
            for p in prompts {
                let bound = if let Some(c) = p.get_mut("continue") {
                    if !c["messages"].as_array().is_some_and(|a| {
                        a.len() >= 2
                            && a.last().is_some_and(|m| {
                                matches!(m["role"].as_str(), Some("user" | "tool"))
                            })
                    }) {
                        return Err(invalid("invalid_continuation", "Provide the updated chat."));
                    }
                    tensor(&c["tokens"], "int32")? + datum(c, None, max)?
                } else {
                    datum(p, None, max)?
                };
                if p.get("tokens").is_some() && bound + generated > max {
                    return Err(invalid(
                        "datum_too_long",
                        "The prompt and response exceed max_seq_len.",
                    ));
                }
                total += n * (bound + generated);
            }
            Ok(total as i64)
        }
        "forward" | "forward_backward" | "render" => {
            let mut loss = None;
            if kind == "render" {
                fields(body, &["data"])?;
            } else {
                defaults(body, json!({"temperature":1.0}));
                range(body, "temperature", 0., 2., true)?;
                if kind == "forward" {
                    fields(body, &["data", "temperature", "weights"])?;
                    defaults(body, json!({"weights":"current"}));
                } else {
                    fields(body, &["data", "temperature", "loss"])?;
                    let key = body["loss"]["type"]
                        .as_str()
                        .ok_or_else(|| invalid("invalid_datum", "Choose a loss."))?
                        .to_owned();
                    let options = match key.as_str() {
                        "cross_entropy" | "linear" | "importance_sampling" => json!({}),
                        "ppo" | "cispo" => json!({"clip_low":0.2,"clip_high":0.2}),
                        "stable_reinforce" => json!({"clip_low":0.2,"clip_high":0.28,"kl_coef":0.}),
                        "dro" => json!({"beta":0.05}),
                        "simpo" => json!({"beta":2.,"gamma":0.5}),
                        "orpo" | "npo" => json!({"beta":0.1}),
                        "kto" => json!({"beta":0.1,"desirable_weight":1.,"undesirable_weight":1.}),
                        "kl_anchor" => json!({"beta":0.1,"mode":"k3"}),
                        _ => return Err(invalid("invalid_datum", "Unsupported trainer loss.")),
                    };
                    let params = &mut body["loss"];
                    if !params.as_object().is_some_and(|m| {
                        m.keys().all(|k| {
                            matches!(k.as_str(), "type" | "scale") || options.get(k).is_some()
                        })
                    }) {
                        return Err(Problem::invalid("Unknown loss parameter."));
                    }
                    defaults(params, options);
                    for (field, max, positive) in [
                        ("scale", f64::MAX, true),
                        ("clip_low", 1., false),
                        ("clip_high", 1., false),
                        ("gamma", 100., false),
                        ("kl_coef", 10., false),
                        ("desirable_weight", 100., true),
                        ("undesirable_weight", 100., true),
                        (
                            "beta",
                            if matches!(key.as_str(), "simpo" | "orpo" | "kl_anchor") {
                                100.
                            } else {
                                10.
                            },
                            key != "kl_anchor",
                        ),
                    ] {
                        if params.get(field).is_some() {
                            range(params, field, 0., max, positive)?;
                        }
                    }
                    if key == "kl_anchor" && !matches!(params["mode"].as_str(), Some("k3" | "mse"))
                    {
                        return Err(Problem::invalid("Choose k3 or mse for kl_anchor."));
                    }
                    loss = Some(key);
                }
            }
            let rows = body
                .get_mut("data")
                .and_then(Value::as_array_mut)
                .filter(|d| d.len() <= 4096)
                .ok_or_else(|| {
                    invalid("invalid_datum", "Expected a batch of at most 4096 datums.")
                })?;
            if matches!(loss.as_deref(), Some("simpo" | "orpo"))
                && (rows.len() % 2 != 0 || rows.is_empty())
            {
                return Err(invalid(
                    "invalid_datum",
                    "This loss requires chosen/rejected pairs.",
                ));
            }
            if kind == "render" && !(1..=256).contains(&rows.len()) {
                return Err(Problem::invalid("Render 1 to 256 chats."));
            }
            let mut total = 0;
            for row in rows {
                if kind == "render" && row.get("messages").is_none() {
                    return Err(invalid("invalid_datum", "Render requires chats."));
                }
                if row.get("messages").is_some() {
                    defaults(row, json!({"train_on":"last"}));
                }
                total += datum(row, loss.as_deref(), max)?;
            }
            Ok(if kind == "render" { 0 } else { total as i64 })
        }
        "optim_step" => {
            fields(
                body,
                &[
                    "lr",
                    "objective",
                    "beta1",
                    "beta2",
                    "eps",
                    "weight_decay",
                    "grad_clip_norm",
                ],
            )?;
            defaults(
                body,
                json!({"beta1":0.9,"beta2":0.95,"eps":1e-8,"weight_decay":0.,"grad_clip_norm":1.}),
            );
            if body["lr"] == "auto" {
                let default_objective = match task {
                    TrainerTask::Embedding => "embedding",
                    TrainerTask::Language => "sft",
                };
                let objective = body["objective"].as_str().unwrap_or(default_objective);
                body["lr"] = t["calibrated_lrs"][objective]
                    .as_f64()
                    .ok_or_else(|| {
                        invalid(
                            "uncalibrated_model",
                            "Set lr explicitly for this model and objective.",
                        )
                    })?
                    .into();
            }
            range(body, "lr", 0., 1., true)?;
            for k in ["beta1", "beta2"] {
                range(body, k, 0., 1. - f64::EPSILON, false)?;
            }
            for k in ["eps", "weight_decay", "grad_clip_norm"] {
                range(body, k, 0., f64::MAX, k == "eps")?;
            }
            Ok(0)
        }
        "snapshot" => {
            fields(body, &[])?;
            Ok(0)
        }
        "save_state" | "export" => {
            if kind == "save_state" {
                fields(body, &["name", "ttl_s", "metadata"])?;
                if body
                    .get("metadata")
                    .is_some_and(|m| !m.is_object() || m.to_string().len() > 16384)
                {
                    return Err(Problem::invalid(
                        "metadata must be an object of at most 16 KiB.",
                    ));
                }
            } else {
                fields(body, &["name"])?;
            }
            if body.get("name").is_some_and(|n| {
                !n.as_str()
                    .is_some_and(|s| (1..=128).contains(&s.len()) && !s.contains(char::is_control))
            }) {
                return Err(Problem::invalid("Invalid name."));
            }
            if !body["ttl_s"].is_null() {
                number(body, "ttl_s", 300, 7_776_000, None)?;
            }
            Ok(0)
        }
        _ => Err(Problem::invalid("Unknown operation.")),
    }
}

/// Native clients supply their own sequence numbers. Compatibility endpoints
/// submit independent samples and let the store allocate a sequence atomically.
pub(super) enum Submission<'a> {
    Client(&'a str),
    Endpoint,
}

fn prepare_submission(
    kind: &str,
    trainer: &Value,
    body: &mut Value,
    submission: Submission<'_>,
) -> Result<i64> {
    let tokens = prepare(kind, trainer, body)?;
    // Validate the caller's stops first. Only compatibility requests add to
    // the tokenizer defaults, which may be unknown until the worker loads.
    if matches!(submission, Submission::Endpoint)
        && (trainer["template_revision"] == "inkling2@1"
            || trainer["model"] == "thinkingmachines/inkling-2-mini")
    {
        body["include_native_stops"] = true.into();
    }
    Ok(tokens)
}

pub(super) async fn enqueue(
    state: &AppState,
    ws: &str,
    id: &str,
    submission: Submission<'_>,
    snapshot: Option<i32>,
    mut body: Value,
) -> Result<(StatusCode, Json<Value>)> {
    let trainer = load(state, ws, id).await?;
    let kind = match submission {
        Submission::Client(kind) => kind,
        Submission::Endpoint => "sample",
    };
    let (seq, client_key, deadline_s) = if matches!(submission, Submission::Endpoint) {
        match snapshot {
            None => (None, None, 0),
            Some(_) => (None, Some(uuid::Uuid::new_v4().to_string()), 900),
        }
    } else if snapshot.is_none() {
        (Some(number(&body, "seq", 1, i32::MAX, None)?), None, 0)
    } else {
        let key = body["request_key"]
            .as_str()
            .filter(|v| (1..=128).contains(&v.len()))
            .ok_or_else(|| Problem::invalid("Provide a request_key."))?;
        (
            None,
            Some(key.to_owned()),
            number(&body, "deadline_s", 1, 3600, Some(900))?,
        )
    };
    let fields = body
        .as_object_mut()
        .ok_or_else(|| Problem::invalid("Expected an operation."))?;
    if snapshot.is_some() {
        fields.remove("request_key");
        fields.remove("deadline_s");
    } else {
        fields.remove("seq");
    }
    let tokens = prepare_submission(kind, &trainer, &mut body, submission)?;
    if matches!(kind, "forward" | "forward_backward" | "sample") {
        state.billing.token_operation(ws).await?;
    }
    let media_kinds = media::validate(&trainer, &body)?;
    let mut snapshot = snapshot;
    let mut adapter = None;
    if let Some(weights) = body["weights"]
        .as_str()
        .filter(|s| !matches!(*s, "base" | "current" | "initial"))
    {
        let (source, reference) = weights
            .split_once(':')
            .ok_or_else(|| invalid("invalid_weights", "Invalid weights reference."))?;
        if kind == "forward" && source == "snapshot" {
            snapshot = Some(
                reference
                    .parse::<i32>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| invalid("invalid_weights", "Expected a snapshot sequence."))?,
            );
        } else if kind == "sample"
            && trainer["mode"] == "sample"
            && matches!(source, "checkpoint" | "artifact")
        {
            let checkpoint = source == "checkpoint";
            let mut value = state
                .store
                .trainer_adapter(ws, reference, checkpoint)
                .await
                .map_err(|e| match e {
                    StoreError::Unsupported => invalid(
                        "incompatible_adapter",
                        "This adapter cannot be delivered to a trainer worker.",
                    ),
                    _ if checkpoint => crate::checkpoints::problem(reference, e),
                    StoreError::NotFound => {
                        Problem::missing("artifact", "artifact_not_found", reference)
                    }
                    _ => e.into(),
                })?;
            if value["format"] != "peft_lora" && !(checkpoint && value["format"] == "trainer_state")
            {
                return Err(invalid(
                    "incompatible_adapter",
                    "Use a PEFT LoRA adapter or saved trainer state.",
                ));
            }
            if value["base_model"] != trainer["model"] {
                return Err(invalid(
                    "incompatible_base_model",
                    "The adapter and trainer must use the same base model.",
                ));
            }
            value["key"] = weights.into();
            adapter = Some(value);
        } else {
            return Err(invalid(
                "invalid_weights",
                "Unsupported weights for this operation.",
            ));
        }
    }
    let input = Operation {
        kind: kind.into(),
        seq,
        snapshot,
        client_key,
        deadline_s,
        tokens,
        body,
        media_kinds,
        adapter,
    };
    let (mut value, created) = state
        .store
        .submit_trainer_op(ws, id, &input)
        .await
        .map_err(|error| match error {
            SubmitError::Store(e) => Problem::from(e),
            SubmitError::Refused("invalid_media") => media::invalid_media(),
            SubmitError::Refused("media_not_found") => {
                Problem::missing("media", "media_not_found", "referenced media")
            }
            SubmitError::Refused("sample_queue_full") => Problem::new(
                StatusCode::TOO_MANY_REQUESTS,
                "sample_queue_full",
                "Sample queue full",
                "Wait for pending sample operations.",
            ),
            SubmitError::Refused("seq_conflict") => conflict(
                "seq_conflict",
                format!(
                    "Reload the trainer and retry with its next sequence number ({}).",
                    trainer["next_seq"]
                ),
            ),
            SubmitError::Refused(code) => conflict(
                code,
                match code {
                    "budget_exceeded" => {
                        "The operation's maximum token cost would exceed the trainer budget."
                    }
                    "snapshot_released" => "The snapshot is unavailable.",
                    "too_many_snapshots" => "Release a snapshot before taking another.",
                    "request_key_conflict" => {
                        "This request key already identifies a different operation."
                    }
                    _ => "The trainer is closing or no longer active.",
                },
            ),
        })?;
    resolve(state, &mut value).await?;
    Ok((
        if created {
            StatusCode::ACCEPTED
        } else {
            StatusCode::OK
        },
        Json(value),
    ))
}

pub(super) async fn submit(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Extension(kind): Extension<&'static str>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Result<(StatusCode, Json<Value>)> {
    enqueue(
        &state,
        user.require("runs:write")?,
        &id,
        Submission::Client(kind),
        None,
        body,
    )
    .await
}

pub(super) async fn sample(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path((id, seq)): Path<(String, i32)>,
    Json(body): Json<Value>,
) -> Result<(StatusCode, Json<Value>)> {
    enqueue(
        &state,
        user.require("runs:write")?,
        &id,
        Submission::Client("sample"),
        Some(seq),
        body,
    )
    .await
}

pub(super) async fn resolve(state: &AppState, op: &mut Value) -> Result<()> {
    if let Some(Value::String(key)) = op.as_object_mut().and_then(|m| m.remove("result_key")) {
        op["result_url"] = crate::uploads::public_get_url(state, &key).await?.into();
    }
    Ok(())
}

pub(super) fn deadline(seconds: f64) -> Result<Instant> {
    if !(0.0..=30.0).contains(&seconds) {
        return Err(Problem::invalid("Wait for at most 30 seconds."));
    }
    Ok(Instant::now() + Duration::from_secs_f64(seconds))
}

#[derive(Deserialize, Default)]
pub(super) struct Params {
    wait: Option<f64>,
    limit: Option<u32>,
    after_seq: Option<i32>,
    cursor: Option<String>,
}

pub(super) async fn op(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path((id, op)): Path<(String, String)>,
    Query(q): Query<Params>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    let until = deadline(q.wait.unwrap_or_default())?;
    let mut updates = state.store.updates(id.as_ref());
    loop {
        let mut row = state.store.trainer_op(ws, &id, &op).await?;
        if finished(&row) || Instant::now() >= until {
            resolve(&state, &mut row).await?;
            return Ok(Json(row));
        }
        updates
            .wait(
                until
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(500)),
            )
            .await;
    }
}

pub(super) fn finished(op: &Value) -> bool {
    matches!(op["status"].as_str(), Some("done" | "failed"))
}

async fn page(
    state: &AppState,
    ws: &str,
    id: &str,
    q: Params,
    ids: Option<&[String]>,
) -> Result<Json<Value>> {
    load(state, ws, id).await?;
    let limit = q
        .limit
        .unwrap_or(50)
        .min(if ids.is_some() { 1024 } else { 200 });
    if limit == 0 || q.after_seq.is_some_and(|seq| seq < 0) {
        return Err(Problem::invalid("Invalid page limit or sequence."));
    }
    let until = deadline(q.wait.unwrap_or_default())?;
    let mut updates = state.store.updates(id.as_ref());
    loop {
        let mut page = state
            .store
            .trainer_ops(ws, id, q.after_seq, q.cursor.as_deref(), limit, ids)
            .await?;
        let rows = page["data"].as_array_mut().ok_or_else(Problem::internal)?;
        if !rows.is_empty() || (ids.is_none() && q.after_seq.is_none()) || Instant::now() >= until {
            for op in rows {
                resolve(state, op).await?;
            }
            return Ok(Json(page));
        }
        updates
            .wait(
                until
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(500)),
            )
            .await;
    }
}

pub(super) async fn ops(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Query(q): Query<Params>,
) -> Result<Json<Value>> {
    page(&state, user.require("runs:read")?, &id, q, None).await
}

#[derive(Deserialize)]
pub(super) struct Wait {
    ids: Vec<String>,
    wait_s: Option<f64>,
}
pub(super) async fn wait(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Json(body): Json<Wait>,
) -> Result<Json<Value>> {
    if !(1..=1024).contains(&body.ids.len())
        || body.ids.iter().any(|id| !(1..=64).contains(&id.len()))
    {
        return Err(Problem::invalid("Pass 1 to 1024 operation IDs."));
    }
    let mut result = page(
        &state,
        user.require("runs:read")?,
        &id,
        Params {
            limit: Some(1024),
            wait: Some(body.wait_s.unwrap_or(20.)),
            ..Params::default()
        },
        Some(&body.ids),
    )
    .await?;
    result.0.as_object_mut().unwrap().remove("next_cursor");
    Ok(result)
}

#[cfg(test)]
mod tests;
