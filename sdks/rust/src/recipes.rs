//! Recipe names. Build a recipe with [`RecipeSpec::new`] and set the fields
//! you need; unset parameters keep the server's documented `"auto"` defaults.
//!
//! [`RecipeSpec::new`]: crate::RecipeSpec::new

use crate::models::{
    AdapterSpec, RecipeKind, RecipeSpec, RecipeSpecAdvantage, RecipeSpecValidator, RolloutSpec,
    RolloutSpecKind,
};

/// Parse a managed recipe name as written in the docs and CLI (`sft`, `decision-model`, `grpo`, ...).
pub fn parse_kind(name: &str) -> Option<RecipeKind> {
    Some(
        match name.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "sft" => RecipeKind::Sft,
            "dpo" => RecipeKind::Dpo,
            "router" => RecipeKind::Router,
            "decision" | "decision-model" => RecipeKind::Decision,
            "cartridge" | "cartridges" => RecipeKind::Cartridge,
            "embedding" | "embeddings" => RecipeKind::Embedding,
            "distill" | "distillation" => RecipeKind::Distill,
            "reward" | "reward-model" => RecipeKind::Reward,
            "grpo" => RecipeKind::Grpo,
            _ => return None,
        },
    )
}

/// Recipe names accepted by [`parse_kind`], for help and error messages.
pub const RECIPE_NAMES: &str =
    "sft, dpo, router, decision-model (decision), cartridge, embedding, distill, reward-model (reward), grpo";

/// Builder for a server-managed verifiable RL (`grpo`) [`RecipeSpec`].
#[derive(Debug, Clone)]
pub struct GRPORecipe {
    spec: RecipeSpec,
}

impl Default for GRPORecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl GRPORecipe {
    pub fn new() -> Self {
        Self {
            spec: RecipeSpec::new(RecipeKind::Grpo),
        }
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.spec.model = Some(model.into());
        self
    }

    pub fn adapter(mut self, adapter: AdapterSpec) -> Self {
        self.spec.adapter = Some(adapter);
        self
    }

    pub fn validator(mut self, validator: RecipeSpecValidator) -> Self {
        self.spec.validator = Some(validator);
        self
    }

    pub fn validator_pattern(mut self, pattern: impl Into<String>) -> Self {
        self.spec.validator_pattern = Some(pattern.into());
        self
    }

    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.spec.system_prompt = Some(prompt.into());
        self
    }

    pub fn group_size(mut self, group_size: i64) -> Self {
        self.spec.group_size = Some(group_size);
        self
    }

    pub fn max_tokens(mut self, max_tokens: i64) -> Self {
        self.spec.max_tokens = Some(max_tokens);
        self
    }

    pub fn temperature(mut self, temperature: f64) -> Self {
        self.spec.temperature = Some(temperature);
        self
    }

    pub fn advantage(mut self, advantage: RecipeSpecAdvantage) -> Self {
        self.spec.advantage = Some(advantage);
        self
    }

    pub fn kl_coef(mut self, kl_coef: f64) -> Self {
        self.spec.kl_coef = Some(kl_coef);
        self
    }

    pub fn clip_low(mut self, clip_low: f64) -> Self {
        self.spec.clip_low = Some(clip_low);
        self
    }

    pub fn clip_high(mut self, clip_high: f64) -> Self {
        self.spec.clip_high = Some(clip_high);
        self
    }

    pub fn skip_zero_var(mut self, skip_zero_var: bool) -> Self {
        self.spec.skip_zero_var = Some(skip_zero_var);
        self
    }

    pub fn max_steps(mut self, max_steps: i64) -> Self {
        self.spec.max_steps = Some(max_steps);
        self
    }

    pub fn batch_size(mut self, batch_size: i64) -> Self {
        self.spec.batch_size = Some(batch_size);
        self
    }

    pub fn epochs(mut self, epochs: i64) -> Self {
        self.spec.epochs = Some(epochs);
        self
    }

    pub fn lr(mut self, lr: f64) -> Self {
        self.spec.lr = Some(serde_json::json!(lr));
        self
    }

    pub fn into_spec(self) -> RecipeSpec {
        self.spec
    }
}

impl From<GRPORecipe> for RecipeSpec {
    fn from(recipe: GRPORecipe) -> Self {
        recipe.spec
    }
}

/// DistillRecipe rollout: the student writes each answer (up to `max_new_tokens`, `None` =
/// "auto") and the teacher scores those tokens.
pub fn on_policy(max_new_tokens: Option<u32>) -> RolloutSpec {
    RolloutSpec {
        kind: RolloutSpecKind::OnPolicy,
        max_new_tokens: max_new_tokens.map(serde_json::Value::from),
    }
}

/// DistillRecipe rollout: the teacher answers each prompt once through the inference
/// endpoint (a labeling eval) and the student trains on those answers.
pub fn off_policy(max_new_tokens: Option<u32>) -> RolloutSpec {
    RolloutSpec {
        kind: RolloutSpecKind::OffPolicy,
        max_new_tokens: max_new_tokens.map(serde_json::Value::from),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::RecipeSpec;

    #[test]
    fn documented_names_parse_and_unset_fields_are_not_sent() {
        assert_eq!(parse_kind("decision-model"), Some(RecipeKind::Decision));
        assert_eq!(parse_kind("decision"), Some(RecipeKind::Decision));
        assert_eq!(parse_kind("SFT"), Some(RecipeKind::Sft));
        assert_eq!(parse_kind("grpo"), Some(RecipeKind::Grpo));
        assert_eq!(parse_kind("nope"), None);
        let grpo: RecipeSpec = GRPORecipe::new()
            .model("qwen/qwen3-8b")
            .validator(RecipeSpecValidator::Math)
            .group_size(8)
            .kl_coef(0.04)
            .clip_high(0.28)
            .advantage(RecipeSpecAdvantage::DrGrpo)
            .into();
        let gv = serde_json::to_value(grpo).unwrap();
        assert_eq!(
            gv,
            serde_json::json!({
                "kind": "grpo",
                "model": "qwen/qwen3-8b",
                "validator": "math",
                "group_size": 8,
                "kl_coef": 0.04,
                "clip_high": 0.28,
                "advantage": "dr_grpo"
            })
        );
        assert_eq!(parse_kind("reward-model"), Some(RecipeKind::Reward));
        assert_eq!(parse_kind("distillation"), Some(RecipeKind::Distill));
        assert_eq!(
            serde_json::to_value(on_policy(None)).unwrap(),
            serde_json::json!({"kind": "on_policy"})
        );
        assert_eq!(
            serde_json::to_value(off_policy(Some(64))).unwrap(),
            serde_json::json!({"kind": "off_policy", "max_new_tokens": 64})
        );
        let v = serde_json::to_value(RecipeSpec::new(RecipeKind::Dpo).model("sft@1")).unwrap();
        assert_eq!(v, serde_json::json!({"kind": "dpo", "model": "sft@1"}));
    }
}
