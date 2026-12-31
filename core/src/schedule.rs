use crate::{invalid, records::Counts, request::Recipe, Result};
use serde_json::Value;

const RECOMMENDED_STEPS: usize = 100;

pub(crate) const DPO_RULE_VERSION: &str = "auto@5";

pub struct Schedule {
    pub rule_version: &'static str,
    pub batch: usize,
    pub lr: f64,
    pub lr_source: String,
    pub steps: usize,
    pub tokens: usize,
    pub duration: usize,
    pub checkpoint_every: usize,
    pub eval_every: usize,
}

pub fn round(value: f64, digits: usize) -> f64 {
    format!("{value:.digits$}").parse().unwrap()
}

pub fn usd(value: f64) -> String {
    let digits = if value == 0. || value >= 0.01 {
        2
    } else {
        (1. - value.log10().floor()).min(8.) as usize
    };
    format!("${value:.digits$}")
}

impl Schedule {
    pub fn resolve(
        r: &Recipe,
        model: &Value,
        counts: &Counts,
        warnings: &mut Vec<String>,
    ) -> Result<Self> {
        let kind = r.kind.as_str();
        let items = counts.items;
        let epochs = r.epochs.unwrap_or(1);
        let rule_version = if r.dpo_v5 {
            DPO_RULE_VERSION
        } else if r.image_grid {
            "auto@4"
        } else if r.sft_v3 {
            "auto@3"
        } else {
            "auto@2"
        };
        let batch = match (r.batch_size, kind) {
            (Some(batch), _) => batch,
            (None, "sft") if r.sft_v3 => {
                // Count the partial batch at the end of each epoch, just as the trainer does.
                (8..=128)
                    .rev()
                    .step_by(8)
                    .find(|&size| items.div_ceil(size) * epochs >= RECOMMENDED_STEPS)
                    .unwrap_or(8)
            }
            (None, "embedding") => 128,
            (None, "grpo") => (items / 4).clamp(4, 32),
            _ => (items / 4).clamp(8, 128),
        };
        let scale = r.lr_scale.unwrap_or(1.);
        let (lr, mut lr_source) = if let Some(rate) = r.lr.as_ref().and_then(Value::as_f64) {
            (rate * scale, "explicit".to_owned())
        } else {
            let rate = model["calibrated_lrs"][kind]
                .as_f64()
                .ok_or_else(|| invalid("No calibrated learning rate for recipe"))?;
            let rate = rate * ((batch as f64 / 128.).sqrt() * scale);
            let name = model["id"].as_str().unwrap();
            (
                format!("{rate:.2e}").parse().unwrap(),
                format!("{rule_version}: calibrated for {name} at batch 128, sqrt batch scaling"),
            )
        };
        if !lr.is_finite() || lr <= 0. {
            return Err(invalid(
                "Resolved learning rate must be finite and positive",
            ));
        }
        let embedding = kind == "embedding";
        let remainder = items % batch;
        let used = if embedding && items > batch && remainder < batch.min(8) {
            items - remainder
        } else {
            items
        };
        let per_epoch = used.div_ceil(batch).max(1);
        let fixed = matches!(kind, "router" | "decision");
        if kind == "router" {
            lr_source = "unused: the router's MLP head trains at its own learning rates (3e-4 and 1e-3, early-stopped)".to_owned();
            let mut ignored = Vec::new();
            if r.lr.as_ref().is_some_and(|v| v != "auto") || scale != 1. {
                ignored.push("recipe.lr");
            }
            if epochs != 1 {
                ignored.push("recipe.epochs");
            }
            if r.batch_size.is_some() {
                ignored.push("recipe.batch_size");
            }
            if !ignored.is_empty() {
                warnings.push(format!("The router recipe ignores {}: it encodes each prompt once and trains its MLP head with its own schedule (AdamW at learning rates 3e-4 and 1e-3, early-stopped on held-out prompts). Omit them.",ignored.join(", ")));
            }
        }
        let raw_steps = if fixed { 1 } else { per_epoch * epochs };
        let steps = r.max_steps.unwrap_or(raw_steps).min(raw_steps);
        if !fixed && steps < RECOMMENDED_STEPS && r.max_steps.is_none() {
            let suffix = |n| if n == 1 { "" } else { "s" };
            let total = if epochs == 1 {
                String::new()
            } else {
                format!(" ({steps} over {epochs} epochs)")
            };
            if r.sft_v3 && r.batch_size.is_none() {
                warnings.push(format!("With {items} training example{} and the minimum automatic batch size of {batch}, Grad estimates {per_epoch} step{} per epoch{total}, below the {RECOMMENDED_STEPS} steps we recommend. Add epochs or training examples.", suffix(items), suffix(per_epoch)));
            } else {
                let reach = items * epochs / RECOMMENDED_STEPS;
                let advice = if reach >= if embedding { 16 } else { 1 } && reach < batch {
                    format!("use batch_size={reach} (or add epochs or data)")
                } else if embedding {
                    "add more epochs or more training examples (contrastive InfoNCE needs in-batch negatives; keep batch_size >= 16)".to_owned()
                } else {
                    "consider more data, more epochs or a smaller batch_size".to_owned()
                };
                warnings.push(format!("{items} training example{} at batch {batch} is {per_epoch} step{} per epoch{total}, below the {RECOMMENDED_STEPS} steps we recommend; {advice}.",suffix(items),suffix(per_epoch)));
            }
        }
        if counts.truncated > 0 {
            let truncated = counts.truncated;
            let limit = counts.limit;
            warnings.push(if kind == "decision" {
                format!(
                    "{truncated} training records have a question prompt over {limit} tokens and will be skipped (raise recipe.max_seq_len, up to {}).",
                    model["max_context_tokens"]
                )
            } else if r.sft_v3 {
                format!("{truncated} training records are estimated to exceed {limit} tokens. The trainer truncates them if needed.")
            } else {
                format!("{truncated} training records exceed {limit} tokens and will be truncated.")
            });
        }
        let checkpoint_every = if embedding {
            steps.div_ceil(4).clamp(10, 50).min(steps)
        } else {
            (steps / 10).clamp(1, 20)
        };
        let eval_every = r
            .eval_every
            .as_ref()
            .and_then(Value::as_u64)
            .map_or_else(|| steps.div_ceil(4).max(20).min(steps), |n| n as usize);
        let profile = &model["profile"];
        let speed = match kind {
            "decision" => 3.,
            "router" => 7.,
            "dpo" | "reward" => 0.75,
            "grpo" => 0.25,
            "cartridge" => 0.5,
            "distill" => 0.35,
            _ => 1.,
        };
        let rate = profile["train_tokens_per_s"].as_f64().unwrap() * speed;
        let tokens = counts.billable.unwrap_or_else(|| {
            if fixed {
                counts.tokens
            } else if steps < raw_steps {
                let processed = (steps / per_epoch) * used + used.min((steps % per_epoch) * batch);
                (counts.tokens as f64 * (processed as f64 / used as f64)).round() as usize
            } else {
                counts.tokens * epochs
            }
        });
        let train = tokens as f64 / rate;
        let eval =
            (steps.div_ceil(eval_every) + 1) as f64 * counts.eval_tokens as f64 / (3. * rate);
        let checkpoints = steps.div_ceil(checkpoint_every) as f64 + ((train + eval) / 300.).floor();
        let duration = (profile["load_s"].as_f64().unwrap()
            + train
            + eval
            + checkpoints * profile["checkpoint_s"].as_f64().unwrap())
        .ceil() as usize;
        Ok(Self {
            rule_version,
            batch,
            lr,
            lr_source,
            steps,
            tokens,
            duration,
            checkpoint_every,
            eval_every,
        })
    }
}
