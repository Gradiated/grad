//! Expand a grid or a sequence of trial groups into ordinary run requests.

use super::{build_request, set_path, RunFile};
use crate::output::{CliError, CliResult};
use grad_sdk::{AdapterSpecKind, PlanRunRequest, RecipeKind, SplitSpecStrategy};
use serde_json::{json, Map, Value};

pub(crate) const MAX_RUNS: usize = 100;

// Only hyperparameters belong in the public list of trial values. In particular,
// free-form recipe fields can contain prompts or integration settings.
fn validate_axis(key: &str, values: &[Value]) -> CliResult<()> {
    for (i, value) in values.iter().enumerate() {
        // Keep offline counts within the bounds of the recipe and split specs.
        let integer = value.as_i64();
        let number = value.as_f64();
        let valid = match key {
            "schedule" => matches!(value.as_str(), Some("linear" | "cosine" | "constant")),
            "seed" => integer.is_some_and(|n| (0..(1_i64 << 53)).contains(&n)),
            "split.seed" => integer.is_some_and(|n| n.unsigned_abs() < (1 << 53)),
            "epochs" => matches!(integer, Some(1..=20)),
            "batch_size" => matches!(integer, Some(1..=4096)),
            "group_size" => matches!(integer, Some(2..=64)),
            "adapter.rank" => matches!(integer, Some(1..=256)),
            "adapter.alpha" => matches!(integer, Some(1..=512)),
            "lr" => value == "auto" || number.is_some_and(|n| n > 0.0),
            "lr_scale" => number.is_some_and(|n| n > 0.0 && n <= 100.0),
            "warmup" => number.is_some_and(|n| (0.0..=0.5).contains(&n)),
            "optimizer.weight_decay" => number.is_some_and(|n| (0.0..=1.0).contains(&n)),
            "optimizer.grad_clip" => number.is_some_and(|n| (0.0..=1000.0).contains(&n)),
            "beta" => number.is_some_and(|n| n > 0.0),
            "temperature" => number.is_some_and(|n| n > 0.0 && n <= 2.0),
            "kl_coef" => number.is_some_and(|n| (0.0..=10.0).contains(&n)),
            _ => {
                return Err(CliError::usage(format!(
                    "Unsupported sweep parameter '{key}'"
                )))
            }
        };
        if !valid {
            return Err(CliError::usage(format!(
                "Invalid value at sweep.{key}[{i}]"
            )));
        }
    }
    Ok(())
}

pub fn expand(base: RunFile, grid: Value) -> CliResult<Vec<(Value, PlanRunRequest)>> {
    let name = base.name.as_deref().unwrap_or_default();
    if name.len() > 60
        || !name.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
        || !name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || ".-_".contains(c))
    {
        return Err(CliError::usage(
            "A sweep needs a lowercase run name of 1–60 characters to leave room for -001",
        ));
    }
    let mut trials = Vec::new();
    match &grid {
        Value::Array(groups) if groups.is_empty() => {
            return Err(CliError::usage("sweep needs at least one configuration"));
        }
        Value::Array(groups) => {
            for group in groups {
                append_group(&base, group, true, &mut trials)?;
            }
        }
        _ => append_group(&base, &grid, false, &mut trials)?,
    }
    Ok(trials)
}

fn append_group(
    base: &RunFile,
    group: &Value,
    allow_scalars: bool,
    trials: &mut Vec<(Value, PlanRunRequest)>,
) -> CliResult<()> {
    let grid = group
        .as_object()
        .filter(|m| !m.is_empty())
        .ok_or_else(|| CliError::usage("Each sweep configuration must be a non-empty mapping"))?;
    if ["lr", "learning_rate", "lr_scale"]
        .iter()
        .filter(|&&key| grid.contains_key(key))
        .count()
        > 1
    {
        return Err(CliError::usage(
            "Sweep only one of lr, learning_rate and lr_scale",
        ));
    }

    let mut count = 1;
    let mut axes = Vec::new();
    for (key, raw) in grid {
        let key = if key == "learning_rate" {
            "lr"
        } else {
            key.as_str()
        };
        let values = match raw {
            Value::Array(values) if !values.is_empty() => values.as_slice(),
            _ if allow_scalars && !raw.is_array() => std::slice::from_ref(raw),
            _ => {
                return Err(CliError::usage(format!(
                    "sweep.{key} must be a non-empty list"
                )))
            }
        };
        if values.len() > (MAX_RUNS - trials.len()) / count {
            return Err(CliError::usage(format!(
                "A sweep can contain at most {MAX_RUNS} runs"
            )));
        }
        count *= values.len();
        validate_axis(key, values)?;
        if let Some((parent, _)) = key.split_once('.') {
            let obj = match parent {
                "split" => base.split.as_ref(),
                _ => base.params.get(parent),
            };
            if obj.is_some_and(|obj| !obj.is_object()) {
                return Err(CliError::usage(format!(
                    "Expected a mapping for '{parent}'"
                )));
            }
        }
        axes.push((key, values));
    }

    // Enumerate in file order with the last axis varying fastest.
    for index in 0..count {
        let mut run = base.clone();
        let mut selected = Map::new();
        let mut stride = count;
        for &(key, values) in &axes {
            stride /= values.len();
            let value = &values[index / stride % values.len()];
            selected.insert(key.into(), value.clone());
            if key == "split.seed" {
                run.split.get_or_insert_with(|| json!({}))["seed"] = value.clone();
            } else {
                if key.starts_with("adapter.") {
                    run.params
                        .entry("adapter")
                        .or_insert_with(|| json!({"kind":"lora"}));
                }
                // DPO accepts beta in either location. Override an inherited
                // loss.beta without sending conflicting values to the planner.
                if key == "beta" {
                    if let Some(loss) = run.params.get_mut("loss").and_then(Value::as_object_mut) {
                        loss.remove("beta");
                    }
                }
                set_path(&mut run.params, key, value.clone());
            }
        }
        let mut request = build_request(run)?;
        // Paired recipes default to by_group only when split is absent. Adding
        // split.seed alone must not separate members of a preference group.
        if base.split.is_none()
            && matches!(request.recipe.kind, RecipeKind::Dpo | RecipeKind::Reward)
        {
            if let Some(split) = &mut request.split {
                split.strategy = Some(SplitSpecStrategy::ByGroup);
            }
        }
        if matches!(
            request.recipe.kind,
            RecipeKind::Router | RecipeKind::Decision
        ) {
            return Err(CliError::usage(
                "Sweeps are unavailable for fixed-schedule router and decision recipes",
            ));
        }
        let kind = &request.recipe.kind;
        if let Some(key) = selected.keys().find(|key| match key.as_str() {
            "beta" => *kind != RecipeKind::Dpo,
            "temperature" | "group_size" | "kl_coef" => *kind != RecipeKind::Grpo,
            "adapter.rank" | "adapter.alpha" => {
                matches!(kind, RecipeKind::Embedding | RecipeKind::Cartridge)
                    || request
                        .recipe
                        .adapter
                        .as_ref()
                        .is_some_and(|a| a.kind != AdapterSpecKind::Lora)
            }
            _ => false,
        }) {
            return Err(CliError::usage(format!(
                "Sweep parameter '{key}' does not apply to this {kind} recipe"
            )));
        }
        // Compare effective typed requests before assigning unique names. lr is
        // a number-or-auto union, so normalize integers just as the planner does.
        if let Some(rate) = request.recipe.lr.as_ref().and_then(Value::as_f64) {
            request.recipe.lr = Some(json!(rate));
        }
        if let Some((_, previous)) = trials
            .iter()
            .find(|(_, other)| other.recipe == request.recipe && other.split == request.split)
        {
            return Err(CliError::usage(format!(
                "Duplicate sweep configuration at trial {} matches {}",
                trials.len() + 1,
                previous.name
            )));
        }
        request.name = format!("{}-{:03}", request.name, trials.len() + 1);
        trials.push((Value::Object(selected), request));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainfile::parse_str;
    use std::path::Path;

    fn base() -> RunFile {
        parse_str(
            Path::new("train.yaml"),
            "dataset: demo\nname: study\nrecipe: sft\nsplit: {strategy: random, seed: 77, eval_fraction: 0.2}\n",
        ).unwrap()
    }

    #[test]
    fn grid_preserves_split_and_other_settings() {
        let mut file = base();
        file.params
            .insert("adapter".into(), json!({"kind":"lora","alpha":16}));
        let grid =
            json!({"seed":[42,123,999],"learning_rate":[0.0001,0.0002],"adapter.rank":[8,16]});
        let trials = expand(file, grid).unwrap();
        assert_eq!(trials.len(), 12);
        for (i, (selected, req)) in trials.iter().enumerate() {
            let seed = [42, 123, 999][i / 4];
            let lr = [0.0001, 0.0002][i / 2 % 2];
            let rank = [8, 16][i % 2];
            assert_eq!(req.name, format!("study-{:03}", i + 1));
            assert_eq!(
                selected,
                &json!({"seed": seed, "lr": lr, "adapter.rank": rank})
            );
            assert_eq!(
                json!(req.recipe),
                json!({"kind":"sft","seed": seed,"lr": lr,"adapter":{"kind":"lora","alpha":16,"rank":rank}})
            );
            assert_eq!(
                json!(req.split),
                json!({"strategy":"random","seed":77,"eval_fraction":0.2})
            );
        }
    }

    #[test]
    fn varying_split_seed_preserves_strategy_and_defaults_to_lora_for_rank() {
        let trials = expand(base(), json!({"split.seed":[1,2],"adapter.rank":[4]})).unwrap();
        let req = &trials[1].1;
        assert_eq!(json!(req.recipe.adapter), json!({"kind":"lora","rank":4}));
        assert_eq!(
            json!(req.split),
            json!({"strategy":"random","seed":2,"eval_fraction":0.2})
        );
    }

    #[test]
    fn split_seed_preserves_implicit_grouping_for_preference_recipes() {
        for recipe in ["dpo", "reward-model"] {
            let mut file = base();
            file.recipe = Some(recipe.into());
            let grid = json!([{"split.seed":[4,5]}, {"seed":6}]);
            let explicit = expand(file.clone(), grid.clone()).unwrap();
            assert_eq!(json!(explicit[0].1.split)["strategy"], "random");
            file.split = None;
            let implicit = expand(file, grid).unwrap();
            assert_eq!(
                json!(implicit[1].1.split),
                json!({"strategy":"by_group","seed":5})
            );
            assert!(implicit[2].1.split.is_none());
        }
    }

    #[test]
    fn selected_configurations_only_run_the_listed_pairs() {
        let trials = expand(
            base(),
            json!([
                {"lr":0.0001, "adapter.rank":8},
                {"lr":0.0002, "adapter.rank":16},
            ]),
        )
        .unwrap();
        assert_eq!(trials.len(), 2);
        assert_eq!(trials[0].0, json!({"lr":0.0001,"adapter.rank":8}));
        assert_eq!(trials[1].0, json!({"lr":0.0002,"adapter.rank":16}));
        assert_eq!(trials[1].1.name, "study-002");
    }

    #[test]
    fn crosses_arrays_within_groups_without_leaking_settings_or_resetting_names() {
        let trials = expand(
            base(),
            json!([
                {"adapter.rank":8, "epochs":[1,2], "seed":[42,123]},
                {"lr":0.0002, "seed":[42,123]},
            ]),
        )
        .unwrap();
        assert_eq!(trials.len(), 6);
        assert_eq!(trials[3].0, json!({"adapter.rank":8,"epochs":2,"seed":123}));
        assert_eq!(trials[4].0, json!({"lr":0.0002,"seed":42}));
        assert_eq!(trials[4].1.recipe.adapter, None);
        assert_eq!(trials[4].1.recipe.epochs, None);
        assert_eq!(trials[5].1.name, "study-006");
    }

    #[test]
    fn rejects_overlapping_groups_after_applying_base_defaults() {
        let mut file = base();
        file.params.insert("epochs".into(), json!(2));
        let groups = json!([
            {"lr":[0.5, 1], "seed":42},
            {"epochs":2, "seed":[1,42], "learning_rate":1.0},
        ]);
        assert!(expand(file, groups)
            .unwrap_err()
            .message
            .contains("study-002"));
    }

    #[test]
    fn nested_axes_preserve_siblings_and_reject_non_mapping_parents() {
        let mut file = base();
        file.split = None;
        file.params
            .insert("optimizer".into(), json!({"grad_clip": 0.1}));
        let grid = json!({"split.seed":[10], "optimizer.weight_decay":[0.0,0.5]});
        let trials = expand(file.clone(), grid.clone()).unwrap();
        let req = &trials[1].1;
        assert_eq!(json!(req.split), json!({"seed":10}));
        assert_eq!(
            json!(req.recipe.optimizer),
            json!({"grad_clip":0.1,"weight_decay":0.5})
        );
        file.params.insert("optimizer".into(), json!("adamw"));
        assert!(expand(file, grid).is_err());
    }

    #[test]
    fn rejects_invalid_and_duplicate_axes() {
        for grid in [
            json!(null),
            json!({}),
            json!([]),
            json!([{}]),
            json!([{"epochs":1}, false]),
            json!([{"epochs":[]}]),
            json!([{"epochs":null}]),
            json!({"epochs":[]}),
            json!({"lr":0.1}),
            json!({"epochs":[null]}),
            json!({"seed":[1,"2"]}),
            json!({"lr":[{}]}),
            json!({"epochs":[[1]]}),
            json!({"lr":[1,1.0]}),
            json!({"lr":[1],"learning_rate":[2]}),
            json!({"lr":[1],"lr_scale":[2]}),
            json!({"adapter.rnak":[8]}),
            json!({"system_prompt":["some text"]}),
            json!({"max_cost_usd":[1.0]}),
        ] {
            assert!(expand(base(), grid.clone()).is_err(), "{grid}");
        }
    }

    #[test]
    fn checks_axis_ranges_before_counting_runs() {
        let max_seed = (1_i64 << 53) - 1;
        let cases = [
            ("seed", json!([0, max_seed]), json!([-1, max_seed + 1])),
            (
                "split.seed",
                json!([-max_seed, max_seed]),
                json!([-max_seed - 1, max_seed + 1]),
            ),
            ("epochs", json!([1, 20]), json!([0, 21])),
            ("batch_size", json!([1, 4096]), json!([0, 4097])),
            ("adapter.rank", json!([1, 256]), json!([0, 257])),
            ("adapter.alpha", json!([1, 512]), json!([0, 513])),
            ("lr_scale", json!([0.1, 100]), json!([0, 101])),
            ("warmup", json!([0, 0.5]), json!([-0.1, 0.51])),
            ("optimizer.weight_decay", json!([0, 1]), json!([-0.1, 1.1])),
            ("optimizer.grad_clip", json!([0, 1000]), json!([-0.1, 1001])),
            ("beta", json!([0.1, 1]), json!([-1, 0])),
            ("temperature", json!([0.1, 2]), json!([0, 2.1])),
            ("kl_coef", json!([0, 10]), json!([-0.1, 11])),
            ("group_size", json!([2, 64]), json!([1, 65])),
        ];
        for (key, valid, invalid) in cases {
            validate_axis(key, valid.as_array().unwrap()).unwrap();
            for value in invalid.as_array().unwrap() {
                assert!(
                    validate_axis(key, std::slice::from_ref(value)).is_err(),
                    "{key}: {value}"
                );
            }
        }
    }

    #[test]
    fn checks_recipe_specific_sweep_axes() {
        for (recipe, grid) in [
            (
                "grpo",
                json!({"temperature":[0.5], "group_size":[2], "kl_coef":[0.1]}),
            ),
            ("dpo", json!({"beta":[0.1]})),
        ] {
            assert!(expand(base(), grid.clone()).is_err());
            let mut file = base();
            file.recipe = Some(recipe.into());
            assert!(expand(file, grid).is_ok());
        }
        for recipe in ["cartridge", "embedding"] {
            let mut file = base();
            file.recipe = Some(recipe.into());
            assert!(expand(file, json!({"adapter.rank":[8]})).is_err());
        }
        let mut file = base();
        file.params
            .insert("adapter".into(), json!({"kind":"prefix_kv"}));
        assert!(expand(file, json!({"adapter.alpha":[8]})).is_err());
    }

    #[test]
    fn sweeping_beta_overrides_a_nested_dpo_loss_only_in_that_group() {
        let mut file = base();
        file.recipe = Some("dpo".into());
        file.params
            .insert("loss".into(), json!({"kind":"dpo", "beta":0.2}));
        let trials = expand(file, json!([{"beta":0.3}, {"seed":42}])).unwrap();
        let swept = &trials[0].1.recipe;
        assert_eq!(swept.beta, Some(0.3));
        assert_eq!(json!(swept.loss), json!({"kind":"dpo"}));
        assert_eq!(
            json!(trials[1].1.recipe.loss),
            json!({"kind":"dpo","beta":0.2})
        );
    }

    #[test]
    fn bounds_the_product_and_generated_name() {
        let values: Vec<_> = (1..=10).collect();
        let grid = json!({"epochs":values,"batch_size":values});
        let mut file = base();
        file.name = Some("a".repeat(60));
        let trials = expand(file.clone(), grid.clone()).unwrap();
        assert_eq!(trials[99].1.name, format!("{}-100", "a".repeat(60)));
        let groups = json!([{"seed":7}, grid]);
        assert!(expand(base(), groups).unwrap_err().message.contains("100"));
        file.name = Some("a".repeat(61));
        assert!(expand(file, grid.clone()).is_err());
        let mut oversized = grid;
        oversized["lr"] = json!([0.1, 0.2]);
        assert!(expand(base(), oversized)
            .unwrap_err()
            .message
            .contains("100"));
    }
}
