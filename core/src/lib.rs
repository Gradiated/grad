//! Deterministic training plans over validated dataset records.
//! All inputs, including the versioned model catalog, are local to the call.
mod decision;
mod distill;
mod media;
mod records;
mod render;
mod request;
mod router;
mod schedule;
mod validation;

use request::Request;
use serde_json::{json, Value};
use std::sync::LazyLock;
pub use validation::validate_record;

#[derive(Debug)]
pub enum PlanError {
    Invalid(String),
    Unsupported(String),
}

impl PlanError {
    pub fn is_unsupported(&self) -> bool {
        matches!(self, Self::Unsupported(_))
    }
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(detail) | Self::Unsupported(detail) => f.write_str(detail),
        }
    }
}

impl std::error::Error for PlanError {}

type Result<T> = std::result::Result<T, PlanError>;

fn invalid(detail: impl Into<String>) -> PlanError {
    PlanError::Invalid(detail.into())
}

fn unsupported(detail: impl Into<String>) -> PlanError {
    PlanError::Unsupported(detail.into())
}

static CATALOG: LazyLock<Vec<Value>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/catalog.json")).expect("checked-in model catalog")
});

/// The public model listing excludes all internal calibration fields.
pub fn models(include_dev: bool) -> Vec<Value> {
    CATALOG
        .iter()
        .filter(|model| include_dev || model["dev"] != true)
        .map(|model| {
            let mut public = model.clone();
            let fields = public.as_object_mut().unwrap();
            for key in ["profile", "dev", "chars_per_token", "param_billions"] {
                fields.remove(key);
            }
            public
        })
        .collect()
}

fn model_for(req: &Request) -> Result<&'static Value> {
    let kind = &req.recipe.kind;
    let found = CATALOG.iter().find(|m| match req.recipe.model.as_ref() {
        Some(id) => m["id"] == *id,
        None => m["default_for"]
            .as_array()
            .unwrap()
            .iter()
            .any(|k| k == kind),
    });
    let model = found.ok_or_else(|| {
        invalid(match &req.recipe.model {
            Some(id) => format!(
                "Model '{id}' is not in the trainable catalog. Run `grad models list` to see supported models."
            ),
            None => format!("No default model is configured for recipe '{kind}'. Pass recipe.model."),
        })
    })?;
    if !model["recipes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|k| k == kind)
    {
        return Err(invalid(format!(
            "Model {} does not support recipe '{kind}'",
            model["id"]
        )));
    }
    Ok(model)
}

/// Show an SFT rendering and approximate loss mask without loading model weights.
/// Exact token IDs and loss masks are determined by the trainer's tokenizer.
pub fn preview(record: &Value, model: &str) -> Result<Value> {
    let mut recipe = json!({"kind":"sft"});
    if !model.is_empty() {
        recipe["model"] = json!(model);
    }
    let req = Request::parse(&json!({"recipe":recipe,"dataset":"preview","name":"preview"}))?;
    let model = model_for(&req)?;
    media::validate(record, &req.recipe, model)?;
    let renderer = render::Renderer::new(&req.recipe, model)?;
    let chat = records::conversation(record);
    let tokens = renderer.render(&chat, render::array(&record["tools"]), true)?;
    if tokens.trained == 0 {
        return Err(invalid("Record has no trained assistant tokens"));
    }
    Ok(json!({
        "segments": tokens.segments,
        "estimated_tokens": tokens.total,
        "estimated_trained_tokens": tokens.trained,
    }))
}

/// Plan a complete version of a dataset. Callers must validate each record against
/// DatasetRecord before entry. Read and execute the same snapshot used for planning.
pub fn plan(request: &Value, records: &[Value], dataset_version: u64) -> Result<Value> {
    let req = Request::parse(request)?;
    if records.is_empty() {
        return Err(invalid("Dataset has no records"));
    }
    let model = model_for(&req)?;
    let recipe = &req.recipe;
    let adapter = recipe.adapter(model)?;
    let mut params = recipe.params(model)?;
    let optimizer = recipe
        .optimizer
        .as_ref()
        .unwrap_or(&request::Optimizer::default())
        .resolve()?;
    for record in records {
        media::validate(record, recipe, model)?;
    }
    let split = records::Split::new(&req, records);
    let mut warnings = Vec::new();
    let mut counts = match recipe.kind.as_str() {
        "decision" => decision::measure(&params, model, records, &split, &mut warnings)?,
        "router" => router::measure(recipe, model, records, &split, &mut params, &mut warnings)?,
        _ => records::measure(recipe, model, records, &split, &mut warnings)?,
    };
    let teacher = distill::resolve(
        recipe,
        model,
        &mut params,
        records,
        &split,
        &mut counts,
        &mut warnings,
    )?;
    let schedule = schedule::Schedule::resolve(recipe, model, &counts, &mut warnings)?;
    let price = model["price_per_million_tokens_usd"].as_f64().unwrap();
    let tokens = schedule.tokens;
    let cost = tokens as f64 / 1e6 * price;
    if let Some(cap) = req
        .max_cost_usd
        .filter(|&c| (cost * 1e9).round() > (c * 1e9).round())
    {
        warnings.push(format!("Estimated training cost ({}) exceeds max_cost_usd ({}); the run will stop early with status stopped_budget.",schedule::usd(cost),schedule::usd(cap)));
    }
    let train_cost = schedule::round((cost - teacher.cost).max(0.), 6);
    let cost = schedule::round(cost, 6);
    if schedule.eval_every > schedule.steps {
        warnings.push(format!("eval_every={} is more than the {} estimated steps; the held-out split is evaluated only at the end.",schedule.eval_every,schedule.steps));
    }
    let trained = if counts.tokens > 0 {
        counts.trained as f64 / counts.tokens as f64
    } else {
        0.
    };
    let memory = if adapter["quantization"] == "nf4" {
        warnings.push("QLoRA requires CUDA. Memory has not been measured for NF4 and the time estimate uses standard LoRA timings.".into());
        Value::Null
    } else {
        teacher.memory
    };
    let config = json!({
        "rule_version": "auto@2",
        "dataset": req.dataset,
        "dataset_version": dataset_version,
        "name": req.name,
        "recipe_kind": recipe.kind,
        "model": model["id"],
        "template_revision": model["template_revision"],
        "adapter": adapter,
        "lr": schedule.lr,
        "lr_source": schedule.lr_source,
        "batch_size": schedule.batch,
        "epochs": recipe.epochs.unwrap_or(1),
        "schedule": recipe.schedule.as_deref().unwrap_or("linear"),
        "warmup": recipe.warmup.unwrap_or(0.03),
        "train_on": recipe.train_on.as_deref().unwrap_or("last"),
        "thinking": recipe.thinking.as_deref().unwrap_or("auto"),
        "preserve_thinking": recipe.preserve_thinking.unwrap_or(false),
        "reduction": recipe.reduction.as_deref().unwrap_or("per_example"),
        "select": recipe.select.as_deref().unwrap_or("best"),
        "checkpoint_every_steps": schedule.checkpoint_every,
        "eval_every_steps": schedule.eval_every,
        "optimizer": optimizer,
        "checkpoint_ttl_days": recipe.checkpoint_ttl_days.unwrap_or(30),
        "split": split.summary(),
        "label_eval_id": null,
        "base_artifact": null,
        "recipe_params": params,
    });
    Ok(json!({
        "resolved_config": config,
        "dataset_version": dataset_version,
        "usable_records": counts.usable,
        "total_records": records.len(),
        "estimated_steps": schedule.steps,
        "estimated_tokens": tokens,
        "estimated_cost_usd": cost,
        "estimated_duration_s": schedule.duration,
        "min_gpu_memory_gb": memory,
        "price_per_million_tokens": model["price_per_million_tokens_usd"],
        "trained_token_fraction": schedule::round(trained, 4),
        "labeling": null,
        "teacher": teacher.summary,
        "cost_breakdown": {
            "train_usd": train_cost,
            "teacher_usd": teacher.cost,
            "eval_usd": 0,
        },
        "router_summary": counts.router_summary,
        "warnings": warnings,
    }))
}
