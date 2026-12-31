//! Only reproducibility metadata belongs in a device report. Deliberately
//! rebuild nested objects so future trainer features stay private by default.
use serde_json::{json, Value};

pub fn device_config(config: &Value) -> Option<Value> {
    if config["recipe_kind"] != "sft" || !config["name"].is_string() || !config["model"].is_string()
    {
        return None;
    }
    let mut result = json!({"recipe_kind":"sft","dataset":"local","dataset_version":0,
        "label_eval_id":null,"base_artifact":null,"recipe_params":{}});
    if let Some(seed) = config.get("seed") {
        result["seed"] = json!(seed.as_u64().filter(|s| *s < (1 << 53))?);
    }
    for field in [
        "rule_version",
        "name",
        "model",
        "template_revision",
        "lr",
        "lr_source",
        "batch_size",
        "epochs",
        "schedule",
        "warmup",
        "train_on",
        "thinking",
        "preserve_thinking",
        "reduction",
        "select",
        "checkpoint_every_steps",
        "eval_every_steps",
        "checkpoint_ttl_days",
        "reasoning_effort",
    ] {
        if let Some(value) = config.get(field) {
            if value.is_object() || value.is_array() {
                return None;
            }
            result[field] = value.clone();
        }
    }
    for (field, keys) in [
        (
            "adapter",
            &[
                "kind",
                "rank",
                "alpha",
                "merge_on_export",
                "train_multimodal_projector",
            ][..],
        ),
        ("optimizer", &["kind", "weight_decay", "grad_clip"][..]),
        (
            "split",
            &[
                "strategy",
                "eval_fraction",
                "seed",
                "train_records",
                "eval_records",
            ][..],
        ),
    ] {
        result[field] = json!({});
        for &key in keys {
            if let Some(value) = config[field].get(key) {
                if value.is_object() || value.is_array() {
                    return None;
                }
                result[field][key] = value.clone();
            }
        }
    }
    if let Some(betas) = config["optimizer"]["betas"].as_array() {
        if betas.len() != 2 || !betas.iter().all(Value::is_number) {
            return None;
        }
        result["optimizer"]["betas"] = json!(betas);
    }
    Some(result)
}

/// A device report may cross several JSON boundaries (log, receipt, API and
/// database). Allow a few representable values of rounding drift, without
/// imposing an absolute tolerance on very small learning rates.
pub fn same_report_float(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a == b || a.to_bits().abs_diff(b.to_bits()) <= 8,
        _ => a == b,
    }
}

#[test]
fn metric_rounding_is_relative_and_preserves_absence() {
    assert!(same_report_float(
        Some(0.09090909090909091),
        Some(0.09090909090909093)
    ));
    assert!(!same_report_float(Some(1e-12), Some(2e-12)));
    assert!(!same_report_float(None, Some(0.0)));
}

#[test]
fn report_omits_raw_inputs_paths_integrations_and_unknown_fields() {
    let config = json!({"recipe_kind":"sft","model":"tiny","name":"support","dataset":"private",
        "loggers":[{"integration_id":"private"}],"recipe_params":{"instructions":"private"},
        "seed":0,"split":{"seed":42,"examples":["private"]},"adapter":{"path":"private"}});
    let result = device_config(&config).unwrap();
    assert!(!result.to_string().contains("private"));
    assert_eq!(result["seed"], 0);
    assert_eq!(result["split"]["seed"], 42);
    assert_eq!(device_config(&result), Some(result));
}
