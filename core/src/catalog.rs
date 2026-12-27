use crate::{invalid, Result, CATALOG};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// A server's complete, immutable planner input. Public listings omit throughput
/// and token calibration. Configuring one server cannot affect another.
pub struct Catalog(pub(super) Vec<Value>);

#[derive(Deserialize)]
struct Extra {
    id: String,
    family: String,
    adapters: Vec<String>,
    calibrated_lrs: BTreeMap<String, f64>,
    price_per_million_tokens_usd: f64,
    hf_repo: Option<String>,
    max_context_tokens: Option<u32>,
    min_gpu_memory_gb: Option<f64>,
    chars_per_token: Option<f64>,
    param_billions: Option<f64>,
    default_pooling: Option<String>,
    default_for: Option<Vec<String>>,
    modalities: Option<Vec<String>>,
    template_revision: Option<String>,
}

impl Catalog {
    pub fn configured(dev: bool, extra: Option<&str>) -> Result<Self> {
        let mut entries: Vec<_> = CATALOG
            .0
            .iter()
            .filter(|m| dev || m["dev"] != true)
            .cloned()
            .collect();
        let fallback = CATALOG
            .0
            .iter()
            .find(|m| m["id"] == "qwen/qwen3.5-9b")
            .expect("built-in calibration");
        let models: Vec<Extra> = serde_json::from_str(extra.unwrap_or("[]"))
            .map_err(|_| invalid("Invalid GRAD_EXTRA_MODELS_JSON"))?;
        // Preserve the embedding default of installations that supplied their
        // own encoder before the built-in catalog had one.
        if models.iter().any(|m| {
            m.default_for
                .as_ref()
                .is_some_and(|kinds| kinds.iter().any(|k| k == "embedding"))
        }) {
            for entry in &mut entries {
                if let Some(kinds) = entry["default_for"].as_array_mut() {
                    kinds.retain(|kind| kind != "embedding");
                }
            }
        }
        for m in models {
            let id = m.id.trim().to_lowercase();
            if id.is_empty()
                || id.len() > 160
                || id.contains('@')
                || m.max_context_tokens == Some(0)
                || m.price_per_million_tokens_usd <= 0.
                || m.chars_per_token.is_some_and(|v| v <= 0.)
                || m.min_gpu_memory_gb.is_some_and(|v| v <= 0.)
                || m.param_billions.is_some_and(|v| v <= 0.)
                || m.calibrated_lrs.is_empty()
                || m.calibrated_lrs.values().any(|v| *v <= 0.)
            {
                return Err(invalid("Invalid model calibration"));
            }
            let profile = CATALOG.0.iter().find(|v| v["id"] == id).unwrap_or(fallback);
            let recipes: Vec<_> = m.calibrated_lrs.keys().collect();
            let entry = json!({"id":id,"hf_repo":m.hf_repo,"family":m.family,"adapters":m.adapters,
                "recipes":recipes,"default_for":m.default_for.unwrap_or_default(),"default_pooling":m.default_pooling,
                "calibrated_lrs":m.calibrated_lrs,"modalities":m.modalities.unwrap_or_else(||vec!["text".into()]),
                "template_revision":m.template_revision.as_deref().unwrap_or("qwen3@3"),
                "max_context_tokens":m.max_context_tokens.unwrap_or(32768),"min_gpu_memory_gb":m.min_gpu_memory_gb,
                "price_per_million_tokens_usd":m.price_per_million_tokens_usd,"param_billions":m.param_billions,
                "chars_per_token":m.chars_per_token.unwrap_or(4.),"profile":profile["profile"]});
            if let Some(old) = entries.iter_mut().find(|v| v["id"] == id) {
                *old = entry;
            } else {
                entries.push(entry);
            }
        }
        Ok(Self(entries))
    }

    /// Devices can report built-in models even when the server does not
    /// offer them for managed training, plus the server's custom models.
    pub fn recognizes_device_model(&self, id: &str) -> bool {
        self.0
            .iter()
            .chain(&CATALOG.0)
            .any(|model| model["id"] == id)
    }

    pub fn public(&self) -> Vec<Value> {
        self.0
            .iter()
            .cloned()
            .map(|mut model| {
                let fields = model.as_object_mut().expect("checked catalog entry");
                for key in ["profile", "dev", "chars_per_token", "param_billions"] {
                    fields.remove(key);
                }
                model
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_embedding_default_replaces_the_builtin() {
        let extra = json!([{"id":"custom","family":"encoder","adapters":["encoder_full"],
            "calibrated_lrs":{"embedding":0.001},"price_per_million_tokens_usd":1, "default_for":["embedding"]}]);
        let catalog = Catalog::configured(false, Some(&extra.to_string())).unwrap();
        let defaults: Vec<_> = catalog
            .0
            .iter()
            .filter(|m| m["default_for"] == json!(["embedding"]))
            .map(|m| &m["id"])
            .collect();
        assert_eq!(defaults, [&json!("custom")]);
    }

    #[test]
    fn extra_models_are_local_to_the_server() {
        let extra = json!([{"id":"CUSTOM","family":"llm","adapters":["lora"],"calibrated_lrs":{"sft":0.001},"price_per_million_tokens_usd":1}]);
        let catalog = Catalog::configured(false, Some(&extra.to_string())).unwrap();
        let public = catalog.public();
        assert!(catalog.recognizes_device_model("custom"));
        assert!(catalog.recognizes_device_model("test/tiny-qwen3"));
        assert!(!public.iter().any(|m| m["id"] == "test/tiny-qwen3"));
        assert!(!catalog.recognizes_device_model("unknown"));
        let m = public.iter().find(|m| m["id"] == "custom").unwrap();
        assert_eq!(m["recipes"], json!(["sft"]));
        assert!(m.get("profile").is_none());
        assert!(!CATALOG.0.iter().any(|m| m["id"] == "custom"));
        assert!(Catalog::configured(false, Some("{}")).is_err());
    }
}
