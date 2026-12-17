//! A labeling eval is part of the run plan, but its targets and billing pins
//! stay private. It must not publish serving artifacts while previewing costs.
use super::{array, invalid, plan, scoring, text, AppState, Problem, Result};
use serde_json::{json, Value};

pub(crate) struct Labeling {
    estimate: Value,
    spec: Value,
}

impl Labeling {
    pub(crate) async fn prepare(
        state: &AppState,
        ws: &str,
        request: &Value,
        version: u64,
    ) -> Result<Option<Self>> {
        let r = &request["recipe"];
        let mut body = json!({"dataset":request["dataset"],"dataset_version":version,"samples":1,"temperature":0});
        let suffix = match text(r, "kind") {
            "distill" if r["rollout"]["kind"] == "off_policy" => {
                let teacher = r["teacher"].as_str().ok_or_else(|| {
                    invalid(
                        "distill_teacher_required",
                        "A distillation run needs a teacher model.",
                    )
                })?;
                body["models"] = json!([teacher]);
                if let Some(max) = r["rollout"]["max_new_tokens"].as_u64() {
                    body["max_tokens"] = json!(max);
                }
                "teacher"
            }
            "router" if r["rubric"].is_array() => {
                if array(&r["rubric"])
                    .iter()
                    .any(|item| item["kind"] == "code")
                {
                    return Err(invalid("scorer_sandbox_unavailable","Use judge or validator items, or score records first and pass a score name."));
                }
                if array(&r["models"]).len() < 2 {
                    return Err(invalid(
                        "router_candidates_required",
                        "A router labeling eval needs at least two candidate models.",
                    ));
                }
                body["models"] = r["models"].clone();
                body["rubric"] = r["rubric"].clone();
                "labels"
            }
            _ => return Ok(None),
        };
        body["name"] = json!(format!("{}-{suffix}", text(request, "name"))
            .chars()
            .take(64)
            .collect::<String>());
        let (estimate, spec) = plan::prepare(state, ws, body, false).await?;
        if spec["total_outputs"] == 0 {
            return Err(invalid(
                "no_eval_tasks",
                "The dataset has no usable evaluation tasks.",
            ));
        }
        Ok(Some(Self { estimate, spec }))
    }

    pub(crate) fn add_cost(&self, plan: &mut Value) -> Result<()> {
        let price = self.estimate["estimated_cost_usd"]
            .as_f64()
            .ok_or_else(Problem::internal)?;
        let calls = &self.estimate["estimated_model_calls"];
        let judges = &self.estimate["estimated_judge_calls"];
        plan["labeling"] = json!({"estimated_model_calls":calls,"estimated_judge_calls":judges,"estimated_cost_usd":price});
        plan["cost_breakdown"]["eval_usd"] = json!(price);
        let training = plan["estimated_cost_usd"]
            .as_f64()
            .ok_or_else(Problem::internal)?;
        plan["estimated_cost_usd"] = json!(((training + price) * 1e6).round() / 1e6);
        plan["warnings"].as_array_mut().ok_or_else(Problem::internal)?.push(json!(format!("Before training, a labeling eval makes {calls} model calls and {judges} judge calls for about ${price:.4}. Evaluations are billed separately from max_cost_usd.")));
        Ok(())
    }

    pub(crate) fn spec(&self) -> &Value {
        &self.spec
    }

    pub(crate) async fn publish(mut self, ws: &str) -> Result<Value> {
        if scoring::gateway().is_some() {
            scoring::resolve_artifacts(ws, &mut self.spec).await?;
        }
        Ok(self.spec)
    }
}
