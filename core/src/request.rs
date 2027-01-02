use crate::{invalid, unsupported, Result};
use serde::Deserialize;
use serde_json::{json, Value};

// Keep the inverse temperature bounded before computing float32 gradients.
pub const MIN_INFONCE_TEMP: f64 = 1e-6;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub name: String,
    pub dataset: String,
    pub recipe: Recipe,
    pub split: Option<Split>,
    pub max_cost_usd: Option<f64>,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Split {
    pub strategy: Option<String>,
    pub eval_fraction: Option<f64>,
    pub seed: Option<i64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    #[serde(skip)]
    pub labelled: bool,
    // Chosen by the planner, never by a field in a caller's recipe.
    #[serde(skip)]
    pub sft_v3: bool,
    #[serde(skip)]
    pub dpo_v5: bool,
    #[serde(skip)]
    pub validate_dpo_rows: bool,
    #[serde(skip)]
    pub image_grid: bool,
    pub kind: String,
    pub model: Option<String>,
    pub seed: Option<i64>,
    pub adapter: Option<Adapter>,
    pub lr: Option<Value>,
    pub lr_scale: Option<f64>,
    pub batch_size: Option<usize>,
    pub epochs: Option<usize>,
    pub schedule: Option<String>,
    pub warmup: Option<f64>,
    pub train_on: Option<String>,
    pub thinking: Option<String>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
    pub reduction: Option<String>,
    pub select: Option<String>,
    pub checkpoint_ttl_days: Option<u32>,
    pub eval_every: Option<Value>,
    pub optimizer: Option<Optimizer>,
    pub loss: Option<Loss>,
    pub beta: Option<f64>,
    pub rubric: Option<String>,
    pub temp: Option<f64>,
    pub max_seq_len: Option<usize>,
    pub query_prefix: Option<String>,
    pub doc_prefix: Option<String>,
    pub matryoshka_dims: Option<Vec<usize>>,
    pub pool: Option<Pool>,
    pub validator: Option<String>,
    pub validator_pattern: Option<String>,
    pub group_size: Option<usize>,
    pub max_tokens: Option<usize>,
    pub system_prompt: Option<String>,
    pub temperature: Option<f64>,
    pub kl_coef: Option<f64>,
    pub advantage: Option<String>,
    pub clip_low: Option<f64>,
    pub clip_high: Option<f64>,
    pub skip_zero_var: Option<bool>,
    pub max_steps: Option<usize>,
    pub context_text: Option<String>,
    pub teacher: Option<String>,
    pub rollout: Option<Rollout>,
    pub num_tokens: Option<usize>,
    pub max_new_tokens: Option<usize>,
    pub slot_token: Option<String>,
    pub questions: Option<Value>,
    pub candidates: Option<Vec<String>>,
    pub models: Option<Vec<String>>,
    pub max_quality_drop: Option<f64>,
    pub pricing: Option<std::collections::BTreeMap<String, f64>>,
    pub fallback: Option<String>,
    pub score_range: Option<[f64; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rollout {
    kind: String,
    pub max_new_tokens: Option<Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adapter {
    kind: String,
    quantization: Option<String>,
    num_tokens: Option<usize>,
    rank: Option<u32>,
    alpha: Option<u32>,
    merge_on_export: Option<bool>,
    train_multimodal_projector: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pool {
    kind: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Loss {
    clip_low: Option<f64>,
    clip_high: Option<f64>,
    top_k: Option<usize>,
    kind: String,
    reduction: Option<String>,
    beta: Option<f64>,
    temp: Option<f64>,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Optimizer {
    kind: Option<String>,
    betas: Option<[f64; 2]>,
    weight_decay: Option<f64>,
    grad_clip: Option<f64>,
}

fn slug(s: &str) -> bool {
    s.len() <= 64
        && s.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
        && s.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || ".-_".contains(c))
}

fn choice(field: &str, v: Option<&str>, options: &[&str]) -> Result<()> {
    if v.is_some_and(|s| !options.contains(&s)) {
        return Err(invalid(format!(
            "{field} must be one of {}",
            options.join(", ")
        )));
    }
    Ok(())
}

fn reject_nulls(value: &Value) -> Result<()> {
    if let Some(fields) = value.as_object() {
        for (field, child) in fields {
            if child.is_null() {
                return Err(invalid(format!("{field} cannot be null")));
            }
            if field != "questions" {
                reject_nulls(child)?;
            }
        }
    }
    Ok(())
}

/// Every recipe a run may use.
pub const RECIPE_KINDS: [&str; 9] = [
    "sft",
    "dpo",
    "reward",
    "embedding",
    "grpo",
    "cartridge",
    "distill",
    "router",
    "decision",
];

impl Request {
    pub fn parse(raw: &Value) -> Result<Self> {
        let recipe = &raw["recipe"];
        let kind = recipe["kind"]
            .as_str()
            .ok_or_else(|| invalid("recipe.kind is required"))?;
        if !RECIPE_KINDS.contains(&kind) {
            return Err(invalid(format!("Unknown recipe '{kind}'")));
        }
        for (field, _) in recipe.as_object().unwrap() {
            let allowed = match field.as_str() {
                "validator" | "validator_pattern" | "system_prompt" | "group_size"
                | "max_tokens" | "temperature" | "advantage" | "kl_coef" | "clip_low"
                | "clip_high" | "skip_zero_var" | "max_steps" => kind == "grpo",
                "context_text" | "teacher" => matches!(kind, "distill" | "cartridge"),
                "rollout" => kind == "distill",
                "questions" => kind == "decision",
                "pricing" | "models" | "candidates" | "score_range" | "fallback"
                | "max_quality_drop" => kind == "router",
                "max_seq_len" => matches!(kind, "router" | "decision" | "embedding"),
                "num_tokens" | "max_new_tokens" | "slot_token" => kind == "cartridge",
                _ => true,
            };
            if !allowed {
                return Err(invalid(format!(
                    "recipe.{field} does not apply to recipe '{kind}'"
                )));
            }
        }
        if recipe.get("evals").is_some() || recipe.get("loggers").is_some() {
            return Err(unsupported(
                "Checkpoint evals and integrations require the server",
            ));
        }
        if recipe["model"].as_str().is_some_and(|id| id.contains('@')) {
            return Err(unsupported(
                "Continued training requires the artifact registry",
            ));
        }
        reject_nulls(raw)?;
        let mut req: Self =
            serde_json::from_value(raw.clone()).map_err(|e| invalid(e.to_string()))?;
        if !slug(&req.dataset) || !slug(&req.name) {
            return Err(invalid(
                "Invalid dataset or name: expected a lowercase slug of 1–64 characters",
            ));
        }
        if req.max_cost_usd.is_some_and(|cost| cost <= 0.) {
            return Err(invalid("max_cost_usd must be positive"));
        }
        if let Some(split) = &req.split {
            choice(
                "split.strategy",
                split.strategy.as_deref(),
                &["by_session", "by_group", "random"],
            )?;
            if split
                .eval_fraction
                .is_some_and(|f| !(0.0..=0.5).contains(&f))
            {
                return Err(invalid("split.eval_fraction must be between 0 and 0.5"));
            }
            if split.seed.is_some_and(|s| s.unsigned_abs() > (1 << 53) - 1) {
                return Err(invalid("split.seed must be a safe integer"));
            }
        }
        let r = &mut req.recipe;
        if r.seed.is_some_and(|s| !(0..(1_i64 << 53)).contains(&s)) {
            return Err(invalid("recipe.seed must be a non-negative safe integer"));
        }
        if let Some(adapter) = r.adapter.as_ref().filter(|a| a.quantization.is_some()) {
            if adapter.quantization.as_deref() != Some("nf4") {
                return Err(invalid("adapter.quantization must be 'nf4'"));
            }
            if kind != "sft" || adapter.kind != "lora" {
                return Err(invalid("NF4 quantization requires SFT with a LoRA adapter"));
            }
            if adapter.merge_on_export == Some(true)
                || adapter.train_multimodal_projector == Some(true)
            {
                return Err(invalid(
                    "NF4 training requires adapter-only export and a frozen multimodal projector",
                ));
            }
        }
        if let Some(model) = &mut r.model {
            if model.is_empty() || model.encode_utf16().count() > 160 {
                return Err(invalid("recipe.model must have 1–160 characters"));
            }
            *model = model.trim().to_lowercase();
        }
        choice(
            "recipe.schedule",
            r.schedule.as_deref(),
            &["linear", "cosine", "constant"],
        )?;
        choice("recipe.select", r.select.as_deref(), &["best", "last"])?;
        choice(
            "recipe.train_on",
            r.train_on.as_deref(),
            &["last", "all_assistant"],
        )?;
        choice(
            "recipe.thinking",
            r.thinking.as_deref(),
            &["auto", "on", "off"],
        )?;
        choice(
            "recipe.reasoning_effort",
            r.reasoning_effort.as_deref(),
            &["low", "medium", "xhigh"],
        )?;
        if r.batch_size.is_some_and(|n| !(1..=4096).contains(&n)) {
            return Err(invalid("recipe.batch_size must be between 1 and 4096"));
        }
        if r.epochs.is_some_and(|n| !(1..=20).contains(&n)) {
            return Err(invalid("recipe.epochs must be between 1 and 20"));
        }
        if r.warmup.is_some_and(|n| !(0.0..=0.5).contains(&n)) {
            return Err(invalid("recipe.warmup must be between 0 and 0.5"));
        }
        if r.checkpoint_ttl_days
            .is_some_and(|n| !(1..=365).contains(&n))
        {
            return Err(invalid(
                "recipe.checkpoint_ttl_days must be between 1 and 365",
            ));
        }
        if r.lr_scale.is_some_and(|n| n <= 0. || n > 100.)
            || r.lr
                .as_ref()
                .is_some_and(|v| v != "auto" && v.as_f64().is_none_or(|n| n <= 0.))
        {
            return Err(invalid(
                "Expected a positive recipe.lr or 'auto', and 0 < lr_scale <= 100",
            ));
        }
        if r.eval_every
            .as_ref()
            .is_some_and(|v| v != "auto" && v.as_u64().is_none_or(|n| n == 0 || n >= (1 << 53)))
        {
            return Err(invalid(
                "recipe.eval_every must be a positive integer or 'auto'",
            ));
        }
        if kind == "embedding"
            && (r.train_on.is_some()
                || r.thinking.is_some()
                || r.reasoning_effort.is_some()
                || r.preserve_thinking.is_some()
                || r.reduction.is_some()
                || r.adapter.is_some())
        {
            return Err(invalid(
                "Embedding training does not accept LLM or adapter settings",
            ));
        }
        if kind != "embedding"
            && (r.temp.is_some()
                || r.query_prefix.is_some()
                || r.doc_prefix.is_some()
                || r.matryoshka_dims.is_some()
                || r.pool.is_some())
        {
            return Err(invalid("Embedding settings require the embedding recipe"));
        }
        if kind != "dpo" && r.beta.is_some() {
            return Err(invalid("recipe.beta requires the dpo recipe"));
        }
        if r.rubric.as_ref().is_some_and(|s| {
            !matches!(kind, "reward" | "router") || !(1..=80).contains(&s.encode_utf16().count())
        }) {
            return Err(invalid("recipe.rubric must name a score for a reward run"));
        }
        if let Some(loss) = &r.loss {
            if (loss.clip_low.is_some() || loss.clip_high.is_some()) && kind != "grpo"
                || loss.top_k.is_some() && !matches!(kind, "distill" | "cartridge")
            {
                return Err(invalid("Unexpected loss parameters"));
            }
            match (kind, loss.kind.as_str()) {
                ("grpo", "grpo") | ("distill" | "cartridge", "top_k_kl_distill")
                    if loss.reduction.is_none() && loss.beta.is_none() && loss.temp.is_none() => {}
                ("sft", "cross_entropy") if loss.beta.is_none() && loss.temp.is_none() => {}
                ("dpo", "dpo") if loss.reduction.is_none() && loss.temp.is_none() => {}
                ("embedding", "infonce") if loss.reduction.is_none() && loss.beta.is_none() => {}
                _ => return Err(invalid(format!("Invalid loss for recipe '{kind}'"))),
            }
            r.reduction = combine(r.reduction.take(), loss.reduction.clone(), "reduction")?;
            r.beta = combine(r.beta, loss.beta, "beta")?;
            r.clip_low = combine(r.clip_low, loss.clip_low, "clip_low")?;
            r.clip_high = combine(r.clip_high, loss.clip_high, "clip_high")?;
            r.temp = combine(r.temp, loss.temp, "temp")?;
        }
        choice(
            "recipe.reduction",
            r.reduction.as_deref(),
            &["per_token", "per_example"],
        )?;
        if r.beta.is_some_and(|n| n <= 0.) {
            return Err(invalid("Loss beta must be positive"));
        }
        if r.temp.is_some_and(|n| n < MIN_INFONCE_TEMP) {
            return Err(invalid(format!(
                "InfoNCE temp must be at least {MIN_INFONCE_TEMP}"
            )));
        }
        Ok(req)
    }
}

fn combine<T: PartialEq>(direct: Option<T>, nested: Option<T>, field: &str) -> Result<Option<T>> {
    if direct.is_some() && nested.is_some() && direct != nested {
        return Err(invalid(format!(
            "recipe.{field} conflicts with recipe.loss.{field}"
        )));
    }
    Ok(direct.or(nested))
}

impl Recipe {
    pub fn adapter(&self, model: &Value) -> Result<Value> {
        if model["template_revision"] == "inkling2@1"
            && self
                .adapter
                .as_ref()
                .is_some_and(|a| a.quantization.is_some())
        {
            return Err(invalid(
                "Inkling requires its original mixed precision checkpoint and does not support NF4",
            ));
        }
        if matches!(self.kind.as_str(), "router" | "decision") {
            if self.adapter.as_ref().is_some_and(|a| {
                a.kind != "frozen_head"
                    || a.rank.is_some()
                    || a.alpha.is_some()
                    || a.merge_on_export.is_some()
                    || a.train_multimodal_projector.is_some()
                    || a.num_tokens.is_some()
            }) {
                return Err(invalid(
                    "Router and decision recipes train a frozen_head adapter",
                ));
            }
            return Ok(json!({"kind":"frozen_head"}));
        }
        if self.kind == "cartridge" {
            if !model["adapters"]
                .as_array()
                .unwrap()
                .iter()
                .any(|a| a == "prefix_kv")
            {
                return Err(invalid("Model does not support a prefix_kv adapter"));
            }
            if self.adapter.as_ref().is_some_and(|a| {
                a.kind != "prefix_kv"
                    || a.rank.is_some()
                    || a.alpha.is_some()
                    || a.merge_on_export.is_some()
                    || a.train_multimodal_projector.is_some()
            }) {
                return Err(invalid("Cartridge recipes use a prefix_kv adapter"));
            }
            let n = self
                .adapter
                .as_ref()
                .map(|a| a.num_tokens.unwrap_or(256))
                .or(self.num_tokens)
                .unwrap_or(256);
            if !(16..=4096).contains(&n) {
                return Err(invalid("adapter.num_tokens must be between 16 and 4096"));
            }
            return Ok(json!({"kind":"prefix_kv","num_tokens":n}));
        }
        if self.kind == "embedding" {
            return Ok(json!({"kind":"encoder_full"}));
        }
        let adapter = self.adapter.as_ref();
        if adapter.is_some_and(|a| a.kind != "lora" || a.num_tokens.is_some())
            || !model["adapters"]
                .as_array()
                .is_some_and(|a| a.iter().any(|k| k == "lora"))
        {
            return Err(invalid("Expected a model supporting the lora adapter"));
        }
        let rank = adapter.and_then(|a| a.rank).unwrap_or(32);
        let alpha = adapter.and_then(|a| a.alpha).unwrap_or(32);
        if model["template_revision"] == "inkling2@1" && rank > 32 {
            return Err(invalid("Inkling supports LoRA rank at most 32"));
        }
        if !(1..=256).contains(&rank) || !(1..=512).contains(&alpha) {
            return Err(invalid("LoRA rank must be 1–256 and alpha 1–512"));
        }
        let projector = adapter
            .and_then(|a| a.train_multimodal_projector)
            .unwrap_or(false);
        if projector
            && !model["modalities"]
                .as_array()
                .is_some_and(|m| m.iter().any(|v| v != "text"))
        {
            return Err(invalid(
                "Training the multimodal projector requires a multimodal model",
            ));
        }
        let merge = adapter.and_then(|a| a.merge_on_export).unwrap_or(false);
        if matches!(self.kind.as_str(), "sft" | "distill")
            && merge
            && model["profile"]["weights_gb"]
                .as_f64()
                .is_some_and(|gb| gb * 1e9 > 5. * 1024_f64.powi(3))
        {
            return Err(invalid(
                "Merged model exceeds the 5 GiB artifact limit. Merge the adapter after training.",
            ));
        }
        let mut settings = json!({
            "kind": "lora",
            "rank": rank,
            "alpha": alpha,
            "merge_on_export": merge,
            "train_multimodal_projector": projector,
        });
        if let Some(mode) = adapter.and_then(|a| a.quantization.as_ref()) {
            settings["quantization"] = json!(mode);
        }
        Ok(settings)
    }

    pub fn params(&self, model: &Value) -> Result<Value> {
        let mut params = json!({});
        match self.kind.as_str() {
            "grpo" => return self.grpo_params(model),
            "router" | "decision" => {
                let max = model["max_context_tokens"].as_u64().unwrap() as usize;
                let limit = self.max_seq_len.unwrap_or(8192.min(max));
                if !(16..=max).contains(&limit) {
                    return Err(invalid(
                        "recipe.max_seq_len exceeds model context or is below 16",
                    ));
                }
                params["max_seq_len"] = json!(limit);
                if let Some(q) = &self.questions {
                    params["questions"] = crate::decision::normalize(q)?;
                }
            }
            "distill" | "cartridge" => return self.teacher_params(),
            "dpo" => params["loss"] = json!({"kind":"dpo","beta":self.beta.unwrap_or(0.1)}),
            "reward" => {
                if let Some(r) = &self.rubric {
                    params["rubric"] = json!(r);
                }
            }
            "embedding" => {
                let pool = self
                    .pool
                    .as_ref()
                    .map(|p| p.kind.as_str())
                    .or_else(|| model["default_pooling"].as_str())
                    .unwrap_or("mean");
                choice(
                    "recipe.pool.kind",
                    Some(pool),
                    &["mean", "cls", "last_token"],
                )?;
                params["pool"] = json!(pool);
                params["loss"] = json!({"kind":"infonce","temp":self.temp.unwrap_or(0.05)});
                if let Some(n) = self.max_seq_len {
                    if n < 16 || n > model["max_context_tokens"].as_u64().unwrap() as usize {
                        return Err(invalid(
                            "recipe.max_seq_len must be between 16 and the encoder context length",
                        ));
                    }
                    params["max_seq_len"] = json!(n);
                }
                for (key, prefix) in [
                    ("query_prefix", &self.query_prefix),
                    ("doc_prefix", &self.doc_prefix),
                ] {
                    if let Some(s) = prefix {
                        if s.encode_utf16().count() > 512 {
                            return Err(invalid(format!("{key} exceeds 512 characters")));
                        }
                        params[key] = json!(s);
                    }
                }
                if let Some(dims) = &self.matryoshka_dims {
                    let mut sorted = dims.clone();
                    sorted.sort_unstable();
                    sorted.dedup();
                    if sorted.len() != dims.len()
                        || !(1..=16).contains(&sorted.len())
                        || sorted.iter().any(|n| !(16..=8192).contains(n))
                    {
                        return Err(invalid(
                            "Expected 1–16 distinct matryoshka_dims between 16 and 8192",
                        ));
                    }
                    params["matryoshka_dims"] = json!(sorted);
                }
            }
            _ => {}
        }
        Ok(params)
    }
}

impl Recipe {
    pub fn off_policy(&self) -> bool {
        self.kind == "distill"
            && self
                .rollout
                .as_ref()
                .is_some_and(|r| r.kind == "off_policy")
    }

    fn teacher_params(&self) -> Result<Value> {
        let distill = self.kind == "distill";
        let top_k = self
            .loss
            .as_ref()
            .and_then(|l| l.top_k)
            .unwrap_or(if distill { 32 } else { 20 });
        if !(1..=256).contains(&top_k) {
            return Err(invalid("recipe.loss.top_k must be between 1 and 256"));
        }
        let mut params = json!({"loss":{"kind":"top_k_kl_distill","top_k":top_k}});
        if let Some(teacher) = &self.teacher {
            if !(1..=160).contains(&teacher.encode_utf16().count()) {
                return Err(invalid("Expected a teacher model id"));
            }
            params["teacher"] = json!(teacher.trim().to_lowercase());
        }
        if let Some(context) = &self.context_text {
            if context.encode_utf16().count() > 4_000_000 {
                return Err(invalid("Context exceeds four million characters"));
            }
            params["context_text"] = json!(context);
        }
        if distill {
            if let Some(rollout) = &self.rollout {
                if !matches!(rollout.kind.as_str(), "on_policy" | "off_policy")
                    || rollout.max_new_tokens.as_ref().is_some_and(|v| {
                        (rollout.kind != "on_policy" || v != "auto")
                            && v.as_u64().is_none_or(|n| !(1..=8192).contains(&n))
                    })
                {
                    return Err(invalid("Expected on_policy or off_policy rollout with 1 to 8192 max_new_tokens. Only on_policy accepts auto."));
                }
            }
            if self.teacher.is_none() {
                return Err(invalid("Distillation requires a teacher model"));
            }
        } else {
            if self.context_text.as_ref().is_none_or(String::is_empty) {
                return Err(invalid("Cartridge recipes need recipe.context_text"));
            }
            if let Some(max) = self.max_new_tokens {
                if !(1..=8192).contains(&max) {
                    return Err(invalid("Expected 1–8192 max_new_tokens"));
                }
                params["max_new_tokens"] = json!(max);
            }
            if let Some(n) = self.num_tokens {
                if !(16..=4096).contains(&n) {
                    return Err(invalid("recipe.num_tokens must be between 16 and 4096"));
                }
                params["num_tokens"] = json!(n);
            }
            if let Some(slot) = &self.slot_token {
                if !(1..=64).contains(&slot.encode_utf16().count()) {
                    return Err(invalid("Expected a slot token of 1–64 characters"));
                }
                params["slot_token"] = json!(slot);
            }
        }
        Ok(params)
    }

    fn grpo_params(&self, model: &Value) -> Result<Value> {
        let validator = match self.validator.as_deref().unwrap_or("exact_match") {
            "math" => "math_equivalence",
            "json_valid" => "json",
            v => v,
        };
        choice(
            "validator",
            Some(validator),
            &[
                "exact_match",
                "contains",
                "math_equivalence",
                "final_number",
                "choice",
                "json",
                "json_fenced",
                "non_empty",
                "regex",
            ],
        )?;
        choice(
            "advantage",
            self.advantage.as_deref(),
            &["group_std", "dr_grpo", "rloo"],
        )?;
        if self.group_size.is_some_and(|n| !(2..=64).contains(&n))
            || self.max_steps.is_some_and(|n| !(1..=100_000).contains(&n))
        {
            return Err(invalid(
                "Expected group_size in 2–64 and max_steps in 1–100000",
            ));
        }
        let max = self.max_tokens.unwrap_or(1024);
        if !(1..=8192).contains(&max)
            || max >= model["max_context_tokens"].as_u64().unwrap() as usize
        {
            return Err(invalid(
                "recipe.max_tokens must be 1–8192 and less than the model context",
            ));
        }
        if self.temperature.is_some_and(|n| n <= 0. || n > 2.)
            || self.kl_coef.is_some_and(|n| !(0.0..=10.).contains(&n))
            || [self.clip_low, self.clip_high]
                .into_iter()
                .flatten()
                .any(|n| !(0.0..=1.).contains(&n))
        {
            return Err(invalid(
                "Invalid GRPO temperature, KL coefficient or clipping parameter",
            ));
        }
        let mut params = json!({
            "validator":validator,"max_tokens":max,"group_size":self.group_size.unwrap_or(8),
            "temperature":self.temperature.unwrap_or(1.),"kl_coef":self.kl_coef.unwrap_or(0.04),
            "advantage":self.advantage.as_deref().unwrap_or("group_std"),"skip_zero_var":self.skip_zero_var.unwrap_or(true),
            "loss":{"kind":"grpo","clip_low":self.clip_low.unwrap_or(0.2),"clip_high":self.clip_high.unwrap_or(0.2)}
        });
        if (validator == "regex") != self.validator_pattern.is_some() {
            return Err(invalid(
                "recipe.validator_pattern must be provided exactly for the regex validator",
            ));
        }
        if let Some(pattern) = &self.validator_pattern {
            if !(1..=256).contains(&pattern.encode_utf16().count())
                || regex::Regex::new(pattern).is_err()
            {
                return Err(invalid("Invalid recipe.validator_pattern"));
            }
            params["validator_pattern"] = json!(pattern);
        }
        if let Some(system) = &self.system_prompt {
            if !(1..=16384).contains(&system.encode_utf16().count()) {
                return Err(invalid("Invalid recipe.system_prompt length"));
            }
            params["system_prompt"] = json!(system);
        }
        if let Some(steps) = self.max_steps {
            params["max_steps"] = json!(steps);
        }
        Ok(params)
    }
}

impl Optimizer {
    pub fn resolve(&self) -> Result<Value> {
        choice("recipe.optimizer.kind", self.kind.as_deref(), &["adamw"])?;
        let betas = self.betas.unwrap_or([0.9, 0.95]);
        if betas.iter().any(|n| !(0.0..1.0).contains(n))
            || self.weight_decay.is_some_and(|n| !(0.0..=1.0).contains(&n))
            || self.grad_clip.is_some_and(|n| !(0.0..=1000.0).contains(&n))
        {
            return Err(invalid("Invalid AdamW betas, weight_decay or grad_clip"));
        }
        Ok(
            json!({"kind":"adamw","betas":betas,"weight_decay":self.weight_decay.unwrap_or(0.),"grad_clip":self.grad_clip.unwrap_or(1.)}),
        )
    }
}
