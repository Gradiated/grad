//! Live projection for the API's signed run links. Only the API checks the
//! share signature. Its service token is valid on the private listener only.
use super::*;
use axum::{
    extract::{Path, State},
    http::header::CACHE_CONTROL,
    response::IntoResponse,
};

const METRICS: &[&str] = &[
    "loss",
    "eval_loss",
    "reward",
    "correct_tokens",
    "incorrect_tokens",
    "distill_tokens",
    "truncation_rate",
    "error_rate",
];
const SCORES: &[&str] = &[
    "eval_loss",
    "eval_token_accuracy",
    "preference_accuracy",
    "reward_margin",
    "eval_reward",
    "eval_pass_at_1",
    "eval_kl",
    "mrr",
];

fn numbers(row: &Value, fields: &[&str]) -> Value {
    Value::Object(
        fields
            .iter()
            .filter_map(|&k| {
                row.get(k)
                    .filter(|v| v.is_number())
                    .map(|v| (k.to_string(), v.clone()))
            })
            .collect(),
    )
}

fn project(run: &Value, points: &Value, interactive: bool) -> Value {
    let config = if interactive {
        run
    } else {
        &run["resolved_config"]
    };
    let recipe = if interactive {
        if run["mode"] == "sample" {
            "Sampler"
        } else {
            "Interactive training"
        }
    } else {
        run["recipe_kind"].as_str().unwrap_or_default()
    };
    let metrics: Vec<_> = points
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|point| {
            let mut row = numbers(
                if interactive {
                    &point["metrics"]
                } else {
                    point
                },
                METRICS,
            );
            if row.as_object()?.is_empty() {
                return None;
            }
            row["step"] = point["step"].as_u64()?.into();
            Some(row)
        })
        .collect();
    json!({
        "workspace_id": run["workspace_id"], "id": run["id"], "name": run["name"], "model": config["model"], "recipe": recipe,
        "status": run["status"], "step": run[if interactive {"step"} else {"current_step"}],
        "total_steps": run["total_steps"], "learning_rate": config["lr"].as_f64(),
        "adapter": config["adapter"]["kind"].as_str(), "batch_size": config["batch_size"].as_u64(),
        "epochs": config["epochs"].as_f64(), "metrics": metrics,
        "scores": numbers(&run["eval_report"], SCORES)
    })
}

pub(super) async fn read(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((ws, id)): Path<(String, String)>,
) -> Result<impl IntoResponse> {
    crate::cloud::service(
        state.cloud.as_deref(),
        &headers,
        crate::cloud::ServiceRoute::SharedRun {
            workspace: &ws,
            id: &id,
        },
    )
    .await?;
    let missing = || Problem::missing("run", "run_not_found", &id);
    let response = if id.starts_with("trn_") {
        let (owner, mut trainer) = state.store.trainer_with_workspace(&ws, &id).await?;
        trainer["workspace_id"] = owner.into();
        project(&trainer, &trainer["logged_metrics"], true)
    } else if id.starts_with("run_") {
        let run = state.store.run(&ws, &id).await?.ok_or_else(missing)?;
        let history = state
            .store
            .metric_curve(&ws, &id, None, 240, None)
            .await?
            .ok_or_else(missing)?;
        project(&run, &history["data"], false)
    } else {
        return Err(missing());
    };
    if response["workspace_id"] != ws || response["id"] != id {
        return Err(missing());
    }
    Ok(([(CACHE_CONTROL, "no-store")], Json(response)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_selected_fields_are_visible() {
        let run = json!({"workspace_id":"a","id":"run_id","current_step":3,"error":"private","resolved_config":{"model":"base","loggers":["private"]},"eval_report":{"eval_loss":0.1,"examples":["private"]}});
        let out = project(
            &run,
            &json!([{"step":3,"loss":0.2,"answer":"private"}]),
            false,
        );
        assert_eq!(out["workspace_id"], "a");
        assert_eq!(out["metrics"], json!([{"step":3,"loss":0.2}]));
        assert_eq!(out["scores"], json!({"eval_loss":0.1}));
        assert!(!out.to_string().contains("private"));
        let trainer = json!({"workspace_id":"b","id":"trn_id","model":"small","step":2});
        let out = project(
            &trainer,
            &json!([{"step":2,"metrics":{"reward":1,"secret":1}},{"step":3,"metrics":{"other":2}}]),
            true,
        );
        assert_eq!(out["metrics"], json!([{"step":2,"reward":1}]));
        assert_eq!(out["workspace_id"], "b");
        assert_eq!(out["model"], "small");
    }
}
