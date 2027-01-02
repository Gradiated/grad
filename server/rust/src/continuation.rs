//! Pin a registry alias once, before the pure planner resolves training defaults.
use crate::{
    error::{Problem, Result},
    AppState,
};
use serde_json::{json, Map, Value};

pub(crate) async fn pin(
    state: &AppState,
    ws: &str,
    recipe: &mut Map<String, Value>,
) -> Result<Option<Value>> {
    let Some(reference) = recipe
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| s.contains('@'))
    else {
        return Ok(None);
    };
    let artifact = state
        .store
        .training_artifact(ws, reference)
        .await
        .map_err(base_error)?
        .ok_or_else(|| Problem::missing("artifact", "artifact_not_found", reference))?;
    apply(recipe, &artifact).map(Some)
}

fn base_error(error: grad_store::StoreError) -> Problem {
    match error {
        grad_store::StoreError::Unsupported => {
            Problem::invalid("The starting artifact cannot be delivered to a training worker.")
        }
        other => other.into(),
    }
}

fn apply(recipe: &mut Map<String, Value>, artifact: &Value) -> Result<Value> {
    let kind = recipe.get("kind").and_then(Value::as_str);
    match (
        kind,
        artifact["format"].as_str(),
        artifact["recipe_kind"].as_str(),
    ) {
        (Some("embedding"), Some("encoder_safetensors"), Some("embedding"))
            if !recipe.contains_key("adapter") => {}
        (
            Some("sft" | "dpo" | "grpo"),
            Some("peft_lora"),
            Some("sft" | "dpo" | "grpo" | "rl" | "trainer"),
        ) => {
            let adapter = &artifact["manifest"]["adapter"];
            crate::runs::check_managed_adapter(adapter)?;
            if adapter["kind"] != "lora"
                || !adapter["rank"].is_u64()
                || !adapter["alpha"].is_u64()
                || adapter["merge_on_export"] == true
            {
                return Err(Problem::invalid(
                    "Continued training requires an unmerged LoRA with a recorded rank and alpha.",
                ));
            }
            let projector = adapter["train_multimodal_projector"] == true;
            let mut inherited = json!({"kind":"lora","rank":adapter["rank"],"alpha":adapter["alpha"],"train_multimodal_projector":projector,"merge_on_export":false});
            if let Some(request) = recipe.get("adapter") {
                if request["kind"] != "lora"
                    || request["rank"] != adapter["rank"]
                    || request["alpha"] != adapter["alpha"]
                    || (request["train_multimodal_projector"] == true) != projector
                {
                    return Err(Problem::invalid(
                        "Omit recipe.adapter or match the starting LoRA adapter exactly.",
                    ));
                }
                inherited = request.clone();
            }
            recipe.insert("adapter".into(), inherited);
        }
        _ => {
            return Err(Problem::invalid(
                "The starting artifact is incompatible with this recipe.",
            ))
        }
    }
    recipe.insert("model".into(), artifact["base_model"].clone());
    Ok(
        json!({"id":artifact["id"],"sha256":artifact["sha256"],"recipe_kind":artifact["recipe_kind"],"format":artifact["format"]}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unavailable_base_format_is_a_validation_error() {
        let problem = base_error(grad_store::StoreError::Unsupported);
        assert_eq!(problem.status, axum::http::StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(problem.code(), "validation_error");
        assert!(problem.detail().contains("training worker"));
        assert_eq!(
            base_error(grad_store::StoreError::Unavailable).status,
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[test]
    fn continuation_inherits_adapter_and_pins_digest() {
        let mut recipe = json!({"kind":"dpo","model":"tiny@latest"});
        let mut base = json!({"id":"tiny@1","base_model":"tiny","format":"peft_lora","recipe_kind":"sft","sha256":"digest",
            "manifest":{"adapter":{"kind":"lora","rank":4,"alpha":8}}});
        let pinned = apply(recipe.as_object_mut().unwrap(), &base).unwrap();
        assert_eq!(pinned["id"], "tiny@1");
        assert_eq!(pinned["sha256"], "digest");
        assert_eq!(recipe["model"], "tiny");
        assert_eq!(recipe["adapter"]["rank"], 4);
        assert!(apply(recipe.as_object_mut().unwrap(), &base).is_ok());
        recipe["adapter"]["rank"] = 8.into();
        assert!(apply(recipe.as_object_mut().unwrap(), &base).is_err());
        base["manifest"]["adapter"]["merge_on_export"] = true.into();
        assert!(apply(recipe.as_object_mut().unwrap(), &base).is_err());
        let mut recipe = json!({"kind":"embedding"});
        assert!(apply(recipe.as_object_mut().unwrap(), &base).is_err());
        base["format"] = "encoder_safetensors".into();
        base["recipe_kind"] = "embedding".into();
        assert!(apply(recipe.as_object_mut().unwrap(), &base).is_ok());
    }
}
