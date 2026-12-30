//! Deterministic training plans over validated dataset records.
//! All inputs, including the versioned model catalog, are local to the call.
mod catalog;
pub use catalog::Catalog;
mod decision;
mod distill;
mod media;
mod observation;
pub use media::{record_has_images, ImageEstimate};
pub use observation::{device_config, same_report_float};
mod records;
mod render;
mod request;
mod router;
mod schedule;
mod validation;

pub use records::prepare_dpo_snapshot;
use request::Request;
pub use request::{MIN_INFONCE_TEMP, RECIPE_KINDS};
use serde_json::{json, Value};
use std::sync::LazyLock;
pub use validation::{validate_project_slug, validate_record};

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

static CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    Catalog(
        serde_json::from_str(include_str!("../data/catalog.json"))
            .expect("checked-in model catalog"),
    )
});

/// Sizing metadata for local memory planning and download estimates.
pub struct ModelSize {
    pub parameter_billions: f64,
    pub weights_gb: f64,
}

pub fn model_size(id: &str) -> Option<ModelSize> {
    let model = CATALOG.0.iter().find(|m| m["id"] == id)?;
    Some(ModelSize {
        parameter_billions: model["param_billions"].as_f64()?,
        weights_gb: model["profile"]["weights_gb"].as_f64()?,
    })
}

pub fn models(include_dev: bool) -> Vec<Value> {
    Catalog::configured(include_dev, None)
        .expect("built-in catalog")
        .public()
}

pub fn preview_options(record: &Value, recipe: &Value) -> Result<Value> {
    CATALOG.preview_options(record, recipe)
}

pub fn plan(request: &Value, records: &[Value], dataset_version: u64) -> Result<Value> {
    CATALOG.plan(request, records, dataset_version)
}

/// For local dataset validation, count the source rows in each DPO group
/// and report any skipped examples before computing a training schedule.
pub fn plan_for_validation(request: &Value, records: &[Value]) -> Result<Value> {
    let mut req = training_request(request, None)?;
    req.recipe.validate_dpo_rows = req.recipe.dpo_v5;
    req.recipe.local_snapshot = true;
    CATALOG.plan_inner(req, records, 1, None, None)
}

/// Plan direct training from the same parsed rows the CLI serializes for
/// the trainer. Unlike an independently loaded dataset, the snapshot cannot
/// retain oversized integer spellings lost during JSON parsing.
pub fn plan_local_snapshot(
    request: &Value,
    records: &[Value],
    saved_rule: Option<&str>,
) -> Result<Value> {
    let mut req = training_request(request, saved_rule)?;
    req.recipe.local_snapshot = true;
    CATALOG.plan_inner(req, records, 1, saved_rule, None)
}

pub fn plan_with_rule(
    request: &Value,
    records: &[Value],
    dataset_version: u64,
    saved_rule: Option<&str>,
) -> Result<Value> {
    CATALOG.plan_with_rule(request, records, dataset_version, saved_rule)
}

pub fn plan_with_labels(request: Value, records: &[Value], dataset_version: u64) -> Result<Value> {
    CATALOG.plan_with_labels(request, records, dataset_version)
}

impl Catalog {
    fn model_for(&self, req: &Request) -> Result<&Value> {
        let kind = &req.recipe.kind;
        let found = self.0.iter().find(|m| match req.recipe.model.as_ref() {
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
}

/// Show an SFT rendering and approximate loss mask without loading model weights.
/// Exact token IDs and loss masks are determined by the trainer's tokenizer.
pub fn preview(record: &Value, model: &str) -> Result<Value> {
    let mut recipe = json!({"kind":"sft"});
    if !model.is_empty() {
        recipe["model"] = json!(model);
    }
    preview_options(record, &recipe)
}

impl Catalog {
    /// Show the full template and loss mask before the trainer applies its context limit.
    pub fn preview_options(&self, record: &Value, recipe: &Value) -> Result<Value> {
        let mut req =
            Request::parse(&json!({"recipe":recipe,"dataset":"preview","name":"preview"}))?;
        req.recipe.sft_v3 = req.recipe.kind == "sft";
        req.recipe.dpo_v5 = req.recipe.kind == "dpo";
        let model = self.model_for(&req)?;
        req.recipe.image_grid = media::validate(record, &req.recipe, model)?;
        let recipe = &req.recipe;
        // A preview is bounded by the requested number of rows. Do not infer
        // folds, candidate sets, or training schedules from that prefix.
        if recipe.kind != "sft" {
            let (total, trained) = match recipe.kind.as_str() {
                "router" => {
                    let tokens = router::preview(record, recipe, model)?;
                    (tokens, tokens)
                }
                "dpo" | "reward"
                    if record["group_id"].is_string()
                        && matches!(record["role"].as_str(), Some("chosen" | "rejected")) =>
                {
                    // The other side of a preference pair may be outside the preview.
                    let chat = records::conversation(record);
                    let tokens = render::Renderer::new(recipe, model)?.chat(&chat, &[])?;
                    if tokens.trained == 0 {
                        return Err(invalid("Record has no trained assistant tokens"));
                    }
                    (tokens.total, tokens.trained)
                }
                kind => {
                    let rows = std::slice::from_ref(record);
                    let split = records::Split::new(&req, rows);
                    let params = recipe.params(model)?;
                    let counts = if kind == "decision" {
                        decision::measure(&params, model, rows, &split, &mut vec![])?
                    } else {
                        records::measure(recipe, model, rows, &split, &mut vec![])?
                    };
                    (counts.tokens, counts.trained)
                }
            };
            return Ok(json!({
                "template_revision": model["template_revision"],
                "model": model["id"],
                "estimated_tokens": total,
                "estimated_trained_tokens": trained,
            }));
        }
        let renderer = render::Renderer::new(&req.recipe, model)?;
        let chat = records::conversation(record);
        let tokens = renderer.render(&chat, render::array(&record["tools"]), true)?;
        if tokens.trained == 0 {
            return Err(invalid("Record has no trained assistant tokens"));
        }
        Ok(json!({
            "template_revision": model["template_revision"],
            "model": model["id"],
            "segments": tokens.segments,
            "estimated_tokens": tokens.total,
            "estimated_trained_tokens": tokens.trained,
        }))
    }

    /// Plan a complete version of a dataset. Callers must validate each record against
    /// DatasetRecord before entry. Read and execute the same snapshot used for planning.
    pub fn plan(&self, request: &Value, records: &[Value], dataset_version: u64) -> Result<Value> {
        self.plan_with_rule(request, records, dataset_version, None)
    }

    /// Recompute a saved run from its inputs for resume or idempotent replay.
    /// Callers must still compare the complete result with the original identity.
    pub fn plan_with_rule(
        &self,
        request: &Value,
        records: &[Value],
        dataset_version: u64,
        saved_rule: Option<&str>,
    ) -> Result<Value> {
        let req = training_request(request, saved_rule)?;
        self.plan_inner(req, records, dataset_version, saved_rule, None)
    }

    /// Plan student training against the pinned prompts of a server-side labeling
    /// evaluation. The server prices and schedules that evaluation separately.
    pub fn plan_with_labels(
        &self,
        request: Value,
        records: &[Value],
        dataset_version: u64,
    ) -> Result<Value> {
        self.plan_with_labels_and_rule(request, records, dataset_version, None)
    }

    pub fn plan_with_labels_and_rule(
        &self,
        mut request: Value,
        records: &[Value],
        dataset_version: u64,
        saved_rule: Option<&str>,
    ) -> Result<Value> {
        if !matches!(saved_rule, None | Some("auto@2" | "auto@4")) {
            return Err(invalid("Unsupported saved labeling rule"));
        }
        let router =
            request["recipe"]["kind"] == "router" && request["recipe"]["rubric"].is_array();
        if router {
            request["recipe"]["rubric"] = json!("rubric");
        }
        let mut req = Request::parse(&request)?;
        req.recipe.labelled = router;
        if !router && !req.recipe.off_policy() {
            return Err(invalid("Expected an off-policy teacher or router rubric"));
        }
        self.plan_inner(req, records, dataset_version, saved_rule, None)
    }

    fn plan_inner(
        &self,
        mut req: Request,
        records: &[Value],
        dataset_version: u64,
        saved_rule: Option<&str>,
        snapshot: Option<Snapshot<'_>>,
    ) -> Result<Value> {
        if records.is_empty() {
            return Err(invalid("Dataset has no records"));
        }
        let model = self.model_for(&req)?;
        // Keep both the original schedule and the original media counts on replay.
        let has_images = if let Some(source) = &snapshot {
            source.has_images
        } else {
            let mut images = false;
            for record in records {
                images |= media::validate(record, &req.recipe, model)?;
            }
            images
        };
        req.recipe.image_grid = has_images
            && matches!(
                saved_rule,
                None | Some("auto@4" | schedule::DPO_RULE_VERSION)
            );
        if saved_rule == Some("auto@4") && !has_images {
            return Err(invalid(format!(
                "Unsupported saved {} rule 'auto@4' without image records",
                req.recipe.kind.to_ascii_uppercase()
            )));
        }
        let recipe = &req.recipe;
        let adapter = recipe.adapter(model)?;
        let mut params = recipe.params(model)?;
        let optimizer = recipe
            .optimizer
            .as_ref()
            .unwrap_or(&request::Optimizer::default())
            .resolve()?;
        let split = records::Split::new(&req, records);
        let mut warnings = Vec::new();
        let local = snapshot.is_some();
        let mut counts = match recipe.kind.as_str() {
            "sft" if local => records::measure_rows(
                recipe,
                model,
                records,
                &split,
                &mut warnings,
                snapshot.map(|s| s.rows),
            )?,
            "decision" => decision::measure(&params, model, records, &split, &mut warnings)?,
            "router" => {
                router::measure(recipe, model, records, &split, &mut params, &mut warnings)?
            }
            _ => records::measure(recipe, model, records, &split, &mut warnings)?,
        };
        let teacher = distill::resolve(
            recipe,
            (model, &self.0),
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
        let mut config = json!({
            "rule_version": schedule.rule_version,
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
        if let Some(effort) = &recipe.reasoning_effort {
            config["reasoning_effort"] = json!(effort);
        }
        let mut plan = json!({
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
        });
        if local {
            plan["local_data"] = json!({"longest_tokens":counts.longest, "longest_capped_tokens":counts.longest.min(counts.limit),"estimated_truncated":counts.truncated,
                "has_images":has_images,"parameters_b":model["param_billions"]});
        }
        Ok(plan)
    }
}

/// A private, validated JSONL snapshot. Keep only the split keys between passes.
/// The same split, token accounting and schedule code serves in-memory requests.
pub fn plan_sft_snapshot(
    request: &Value,
    path: &std::path::Path,
    saved_rule: Option<&str>,
) -> Result<Value> {
    use std::io::BufRead;
    let req = training_request(request, saved_rule)?;
    if req.recipe.kind != "sft" {
        return Err(invalid("Expected an SFT recipe"));
    }
    let model = CATALOG.model_for(&req)?;
    let rows = || -> Result<_> {
        let file = std::fs::File::open(path).map_err(|e| invalid(e.to_string()))?;
        Ok(std::io::BufReader::new(file).lines().map(|line| {
            let line = line.map_err(|e| invalid(e.to_string()))?;
            serde_json::from_str::<Value>(&line).map_err(|e| invalid(e.to_string()))
        }))
    };
    let mut heads = Vec::new();
    let mut media = false;
    for row in rows()? {
        let mut row = row?;
        media |= media::validate(&row, &req.recipe, model)?;
        let object = row
            .as_object_mut()
            .ok_or_else(|| invalid("Expected a record"))?;
        object.retain(|key, _| matches!(key.as_str(), "id" | "session_id" | "group_id"));
        heads.push(row);
    }
    CATALOG.plan_inner(
        req,
        &heads,
        1,
        saved_rule,
        Some(Snapshot {
            has_images: media,
            rows: &mut rows()?,
        }),
    )
}

fn training_request(request: &Value, saved_rule: Option<&str>) -> Result<Request> {
    let mut req = Request::parse(request)?;
    req.recipe.sft_v3 = match (req.recipe.kind.as_str(), saved_rule) {
        ("sft", Some("auto@3")) => true,
        ("dpo", Some(schedule::DPO_RULE_VERSION)) | (_, Some("auto@2")) => false,
        (kind, None | Some("auto@4")) => kind == "sft",
        (kind, Some(rule)) => {
            return Err(invalid(format!(
                "Unsupported saved {} rule '{rule}'. Use the original Grad version and recipe to reproduce this plan.",
                kind.to_ascii_uppercase()
            )))
        }
    };
    req.recipe.dpo_v5 =
        req.recipe.kind == "dpo" && matches!(saved_rule, None | Some(schedule::DPO_RULE_VERSION));
    if req.recipe.off_policy() {
        return Err(unsupported(
            "Off-policy distillation requires an inference endpoint and labeling eval",
        ));
    }
    Ok(req)
}

struct Snapshot<'a> {
    has_images: bool,
    rows: &'a mut dyn Iterator<Item = Result<Value>>,
}
