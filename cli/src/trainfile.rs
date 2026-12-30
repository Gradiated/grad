//! The flat run-config YAML used by `grad train -f` and written by
//! `grad runs get RUN --yaml`:
//!
//! ```yaml
//! dataset: support-prod        # or {name: support-prod}
//! name: support-router
//! recipe: router               # recipe kind (decision-model, reward-model, ... accepted)
//! model: qwen/qwen3-0.6b
//! adapter: {kind: lora, rank: 64}
//! split: {strategy: by_session, eval_fraction: 0.1, seed: 42}
//! max_cost_usd: 20
//! context: {file: ./docs.md}   # cartridge: read into context_text
//! ```
//!
//! Every other top-level key is a recipe parameter. Unknown keys are errors so
//! a typo (`lerning_rate`) never trains silently with the default.

pub mod sweep;

use grad_sdk::{
    recipes, AdapterSpec, EvalRubricItem, LoggerSpec, LossSpec, OptimizerSpec, PlanRunRequest,
    PoolingSpec, RecipeEval, RecipeSpec, RolloutSpec, Run, SplitSpec,
};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

use crate::output::{CliError, CliResult};

/// Recipe parameters accepted at the top level of a run file: every
/// `RecipeSpec` property (generated from the OpenAPI schema) except `kind`.
fn recipe_keys() -> impl Iterator<Item = &'static str> {
    RecipeSpec::FIELDS.iter().copied().filter(|k| *k != "kind")
}

fn is_recipe_key(k: &str) -> bool {
    recipe_keys().any(|r| r == k)
}

fn is_set_key(k: &str) -> bool {
    is_recipe_key(k) || k == "split"
}

/// The fields of a nested recipe object (`adapter`: AdapterSpec's, every
/// variant's); None for a free-form map (`pricing`) or a scalar.
fn nested_fields(parent: &str) -> Option<&'static [&'static str]> {
    Some(match parent {
        "adapter" => AdapterSpec::FIELDS,
        "optimizer" => OptimizerSpec::FIELDS,
        "loss" => LossSpec::FIELDS,
        "rollout" => RolloutSpec::FIELDS,
        "pool" => PoolingSpec::FIELDS,
        "evals" => RecipeEval::FIELDS,
        "loggers" => LoggerSpec::FIELDS,
        "rubric" => EvalRubricItem::FIELDS,
        "split" => SplitSpec::FIELDS,
        _ => return None,
    })
}

/// Dotted paths (under `at`) of the keys in `raw` that its typed round trip
/// `kept` lost: serde drops a field the schema doesn't declare, so a typo
/// (`adapter.merge_on_exprot`) would train with the default.
fn lost_keys(raw: &Value, kept: &Value, at: &str, out: &mut Vec<String>) {
    let under = |k: &str| {
        if at.is_empty() {
            k.to_string()
        } else {
            format!("{}.{}", at, k)
        }
    };
    match (raw, kept) {
        (Value::Object(r), Value::Object(k)) => {
            for (key, v) in r {
                match k.get(key) {
                    Some(kv) => lost_keys(v, kv, &under(key), out),
                    None if !v.is_null() => out.push(under(key)),
                    None => {}
                }
            }
        }
        (Value::Array(r), Value::Array(k)) => {
            for (i, (rv, kv)) in r.iter().zip(k).enumerate() {
                lost_keys(rv, kv, &under(&i.to_string()), out);
            }
        }
        _ => {}
    }
}

/// `unknown recipe field 'adapter.merge_on_exprot' (did you mean 'adapter.merge_on_export'?)`
/// for each lost key; `root` lists the top level's fields.
pub fn unknown_fields(what: &str, lost: &[String], root: &'static [&'static str]) -> String {
    lost.iter()
        .map(|path| {
            let (parent_path, leaf) = path.rsplit_once('.').unwrap_or(("", path));
            let parent = parent_path
                .rsplit('.')
                .find(|s| s.parse::<usize>().is_err())
                .unwrap_or("");
            let fields = if parent.is_empty() {
                Some(root)
            } else {
                nested_fields(parent)
            };
            let hint = fields
                .and_then(|f| closest(leaf, f.iter().copied()))
                .map(|c| match parent_path {
                    "" => format!(" (did you mean '{}'?)", c),
                    p => format!(" (did you mean '{}.{}'?)", p, c),
                })
                .unwrap_or_default();
            format!("unknown {} field '{}'{}", what, path, hint)
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Refuses `raw` when its typed form `T` would lose a key (see `lost_keys`).
pub fn check_kept<T: serde::Serialize>(
    what: &str,
    raw: &Value,
    typed: &T,
    root: &'static [&'static str],
) -> CliResult<()> {
    let kept = serde_json::to_value(typed).unwrap_or(Value::Null);
    let mut lost = Vec::new();
    lost_keys(raw, &kept, "", &mut lost);
    if lost.is_empty() {
        Ok(())
    } else {
        Err(CliError::usage(unknown_fields(what, &lost, root)))
    }
}

const RUN_KEYS: &[&str] = &[
    "dataset",
    "dataset_snapshot",
    "name",
    "recipe",
    "split",
    "sweep",
    "max_cost_usd",
    "context",
];

/// A parsed run file: run-level fields plus recipe parameters.
#[derive(Debug, Default, Clone)]
pub struct RunFile {
    pub dataset: Option<String>,
    pub dataset_snapshot: Option<grad_sdk::DatasetSnapshot>,
    pub name: Option<String>,
    pub recipe: Option<String>,
    pub split: Option<Value>,
    pub sweep: Option<Value>,
    pub max_cost_usd: Option<f64>,
    pub params: Map<String, Value>,
}

fn yaml_to_json(path: &Path, raw: &str) -> CliResult<Value> {
    let v: serde_norway::Value = serde_norway::from_str(raw)
        .map_err(|e| CliError::usage(format!("{}: invalid YAML: {}", path.display(), e)))?;
    serde_json::to_value(v)
        .map_err(|e| CliError::usage(format!("{}: unsupported YAML value: {}", path.display(), e)))
}

fn closest<'a>(key: &str, options: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let mut best: Option<(&str, usize)> = None;
    for o in options {
        let d = strsim(key, o);
        if d <= 3 && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((o, d));
        }
    }
    best.map(|(o, _)| o)
}

/// Levenshtein distance (small inputs only).
fn strsim(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Parse a run file. Relative `context.file` paths resolve against the file's directory.
pub fn parse(path: &Path) -> CliResult<RunFile> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| CliError::usage(format!("{}: {}", path.display(), e)))?;
    parse_str(path, &raw)
}

pub fn parse_str(path: &Path, raw: &str) -> CliResult<RunFile> {
    let v = yaml_to_json(path, raw)?;
    let Value::Object(map) = v else {
        return Err(CliError::usage(format!(
            "{}: expected a mapping of run settings (dataset, name, recipe, ...)",
            path.display()
        )));
    };
    let base_dir = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut rf = RunFile::default();
    for (k, val) in map {
        match k.as_str() {
            "dataset" => match val {
                Value::String(s) => rf.dataset = Some(s),
                Value::Object(m) => {
                    if let Some(f) = m.keys().find(|k| *k != "name") {
                        return Err(CliError::usage(format!(
                            "{}: dataset.{} is not supported in v0; filter the records before pushing them, then reference the dataset by name",
                            path.display(), f
                        )));
                    }
                    rf.dataset = m.get("name").and_then(Value::as_str).map(str::to_string);
                }
                other => {
                    return Err(CliError::usage(format!(
                        "{}: dataset must be a name, got {}",
                        path.display(),
                        other
                    )))
                }
            },
            "dataset_snapshot" => {
                let snapshot: grad_sdk::DatasetSnapshot = serde_json::from_value(val.clone())
                    .map_err(|_| CliError::usage("dataset_snapshot requires id and version"))?;
                if snapshot.id.is_empty()
                    || snapshot.version < 1
                    || val.as_object().is_none_or(|m| m.len() != 2)
                {
                    return Err(CliError::usage(
                        "dataset_snapshot requires an ID and a positive version",
                    ));
                }
                rf.dataset_snapshot = Some(snapshot);
            }
            "name" => rf.name = val.as_str().map(str::to_string),
            "recipe" => match val {
                Value::String(s) => rf.recipe = Some(s),
                Value::Object(m) => {
                    // Nested form: recipe: {kind: sft, lr: ...}
                    for (rk, rv) in m {
                        if rk == "kind" {
                            rf.recipe = rv.as_str().map(str::to_string);
                        } else {
                            rf.params.insert(rk, rv);
                        }
                    }
                }
                other => {
                    return Err(CliError::usage(format!(
                        "{}: recipe must be a name like sft or router, got {}",
                        path.display(),
                        other
                    )))
                }
            },
            "split" => rf.split = Some(val),
            "sweep" => rf.sweep = Some(val),
            "max_cost_usd" => {
                rf.max_cost_usd = Some(val.as_f64().ok_or_else(|| {
                    CliError::usage(format!("{}: max_cost_usd must be a number", path.display()))
                })?)
            }
            "context" => match val {
                Value::String(s) => {
                    rf.params.insert("context_text".into(), Value::String(s));
                }
                Value::Object(m) => {
                    if let Some(f) = m.get("file").and_then(Value::as_str) {
                        let p = base_dir.join(f);
                        let text = std::fs::read_to_string(&p).map_err(|e| {
                            CliError::usage(format!(
                                "{}: context.file {}: {}",
                                path.display(),
                                p.display(),
                                e
                            ))
                        })?;
                        rf.params.insert("context_text".into(), Value::String(text));
                    } else if let Some(t) = m.get("text") {
                        rf.params.insert("context_text".into(), t.clone());
                    } else {
                        return Err(CliError::usage(format!(
                            "{}: context needs file or text",
                            path.display()
                        )));
                    }
                }
                _ => {
                    return Err(CliError::usage(format!(
                        "{}: context must be text or {{file: PATH}}",
                        path.display()
                    )))
                }
            },
            other if is_recipe_key(other) => {
                rf.params.insert(k, val);
            }
            other => {
                let all = RUN_KEYS.iter().copied().chain(recipe_keys());
                let hint = closest(other, all)
                    .map(|c| format!(" (did you mean '{}'?)", c))
                    .unwrap_or_default();
                return Err(CliError::usage(format!(
                    "{}: unknown setting '{}'{}",
                    path.display(),
                    other,
                    hint
                )));
            }
        }
    }
    Ok(rf)
}

/// Parse `KEY=VALUE` with VALUE as a YAML scalar/flow value. KEY is a recipe
/// parameter, `split`, or a dotted path into one (`adapter.merge_on_export=true`,
/// `split.seed=42`), the same fields a run file takes.
pub fn parse_set(spec: &str) -> CliResult<(String, Value)> {
    let (k, v) = spec
        .split_once('=')
        .ok_or_else(|| CliError::usage(format!("--set expects KEY=VALUE, got '{}'", spec)))?;
    let k = k.trim().to_string();
    let val = yaml_to_json(Path::new("--set"), v)?;
    let known = match k.split_once('.') {
        None => is_set_key(&k),
        Some((parent, field)) => {
            is_set_key(parent) && nested_fields(parent).is_none_or(|f| f.contains(&field))
        }
    };
    if !known {
        let hint = match k.split_once('.') {
            Some((parent, field)) => nested_fields(parent)
                .and_then(|f| closest(field, f.iter().copied()))
                .map(|c| format!("{}.{}", parent, c)),
            // A nested field set at the top (`merge_on_export`, `eval_fraction`) names its parent.
            None => recipe_keys()
                .chain(std::iter::once("split"))
                .find(|r| nested_fields(r).is_some_and(|f| f.contains(&k.as_str())))
                .map(|r| format!("{}.{}", r, k))
                .or_else(|| {
                    closest(&k, recipe_keys().chain(std::iter::once("split"))).map(str::to_string)
                }),
        }
        .map(|c| format!(" (did you mean '{}'?)", c))
        .unwrap_or_default();
        let kind = if k == "split" || k.starts_with("split.") {
            "split"
        } else {
            "recipe"
        };
        return Err(CliError::usage(format!(
            "--set: unknown {} parameter '{}'{}",
            kind, k, hint
        )));
    }
    Ok((k, val))
}

/// Set `path` in `params`: a recipe parameter, or `PARENT.FIELD` (split at the
/// first dot, so `pricing.qwen/qwen3.5-9b` works) merged into that mapping.
pub fn set_path(params: &mut Map<String, Value>, path: &str, val: Value) {
    let Some((parent, field)) = path.split_once('.') else {
        params.insert(path.into(), val);
        return;
    };
    let slot = params.entry(parent).or_insert_with(|| json!({}));
    if !slot.is_object() {
        *slot = json!({});
    }
    slot[field] = val;
}

/// Apply a parsed `--set` override to `rf`, routing `split` and `split.<field>`
/// onto `rf.split` and recipe parameters onto `rf.params`.
pub fn apply_set(rf: &mut RunFile, path: &str, val: Value) -> CliResult<()> {
    if path == "split" {
        rf.split = Some(val);
    } else if let Some(field) = path.strip_prefix("split.") {
        let mut split = match rf.split.take() {
            None => json!({}),
            Some(v) if v.is_object() => v,
            Some(other) => {
                return Err(CliError::usage(format!(
                    "invalid split: expected mapping, got {}",
                    other
                )));
            }
        };
        split[field] = val;
        rf.split = Some(split);
    } else {
        set_path(&mut rf.params, path, val);
    }
    Ok(())
}

/// Assemble a typed request; field types are checked by the SDK model.
pub fn build_request(rf: RunFile) -> CliResult<PlanRunRequest> {
    if rf.sweep.is_some() {
        return Err(CliError::usage(
            "Expand the sweep before building a single run",
        ));
    }
    let dataset = rf
        .dataset
        .ok_or_else(|| CliError::usage("missing --dataset (or `dataset:` in the run file)"))?;
    let name = rf
        .name
        .ok_or_else(|| CliError::usage("missing --name (or `name:` in the run file)"))?;
    let recipe_name = rf
        .recipe
        .ok_or_else(|| CliError::usage("missing --recipe (or `recipe:` in the run file)"))?;
    let kind = recipes::parse_kind(&recipe_name).ok_or_else(|| {
        CliError::usage(format!(
            "unknown recipe '{}'; expected one of {}",
            recipe_name,
            recipes::RECIPE_NAMES
        ))
    })?;
    let mut params = rf.params;
    params.insert("kind".into(), Value::String(kind.as_str().into()));
    let recipe: RecipeSpec = match serde_json::from_value(Value::Object(params.clone())) {
        Ok(r) => r,
        Err(e) => {
            // Name the parameter: serde's message alone says only "expected f64".
            let bad = params.iter().find(|(k, v)| {
                k.as_str() != "kind"
                    && serde_json::from_value::<RecipeSpec>(
                        json!({"kind": kind.as_str(), k.as_str(): v}),
                    )
                    .is_err()
            });
            return Err(CliError::usage(match bad {
                Some((k, v)) => format!("invalid recipe parameter '{}' = {}: {}", k, v, e),
                None => format!("invalid recipe parameter: {}", e),
            }));
        }
    };
    check_kept(
        "recipe",
        &Value::Object(params),
        &recipe,
        RecipeSpec::FIELDS,
    )?;
    let split: Option<SplitSpec> = match rf.split {
        None => None,
        Some(v) => {
            let split = serde_json::from_value(v.clone())
                .map_err(|e| CliError::usage(format!("invalid split: {}", e)))?;
            check_kept("split", &v, &split, SplitSpec::FIELDS)?;
            Some(split)
        }
    };
    Ok(PlanRunRequest {
        project: None,
        dataset_snapshot: rf.dataset_snapshot,
        dataset,
        name,
        recipe,
        split,
        max_cost_usd: rf.max_cost_usd,
    })
}

/// Export a run's resolved configuration as a run file (round-trips through `parse`:
/// planning the file again resolves the same config).
pub fn export(run: &Run) -> CliResult<String> {
    let rc = &run.resolved_config;
    let resolved = serde_json::to_value(rc).unwrap_or(Value::Null);
    let mut m = serde_norway::Mapping::new();
    // Only nulls and empty strings are unset; a zero or false is a real value (`warmup: 0`).
    let mut put = |k: &str, v: Value| {
        if !(v.is_null() || v.as_str() == Some("")) {
            if let Ok(y) = serde_norway::to_value(&v) {
                m.insert(serde_norway::Value::String(k.into()), y);
            }
        }
    };
    let or = |a: &str, b: &str| Value::String(if a.is_empty() { b } else { a }.to_string());
    put("dataset", or(&rc.dataset, &run.dataset_name));
    if !run.dataset_id.is_empty() && run.dataset_version > 0 {
        put(
            "dataset_snapshot",
            json!({"id":run.dataset_id,"version":run.dataset_version}),
        );
    }
    put("name", or(&rc.name, &run.name));
    put("recipe", Value::String(rc.recipe_kind.to_string()));
    for k in recipe_keys() {
        let v = match k {
            // Continued training starts from an artifact: name it (the version the run
            // used), not its base model.
            "model" => match &rc.base_artifact {
                Some(base) => Value::String(base.id.clone()),
                None => Value::String(rc.model.clone()),
            },
            // `auto` resolves to the checkpoint interval; only a chosen value is kept.
            "eval_every" if rc.eval_every_steps != rc.checkpoint_every_steps => {
                serde_json::json!(rc.eval_every_steps)
            }
            "eval_every" => Value::Null,
            // An encoder trains in full: the only adapter it has, and not one a recipe names.
            "adapter" if resolved["adapter"]["kind"] == "encoder_full" => Value::Null,
            // LLM-only chat/loss settings do not apply to embedding runs.
            "train_on" | "thinking" | "preserve_thinking" | "reasoning_effort" | "reduction"
                if rc.recipe_kind.as_str() == "embedding" =>
            {
                Value::Null
            }
            // Resolved as the pooling kind; the recipe takes {kind: ...}.
            "pool" => match rc.recipe_params.get(k) {
                Some(Value::String(kind)) => serde_json::json!({ "kind": kind }),
                other => other.cloned().unwrap_or(Value::Null),
            },
            _ => resolved
                .get(k)
                .or_else(|| rc.recipe_params.get(k))
                .cloned()
                .unwrap_or(Value::Null),
        };
        put(k, v);
    }
    if !rc.split.strategy.as_str().is_empty() {
        put(
            "split",
            serde_json::json!({
                "strategy": rc.split.strategy,
                "eval_fraction": rc.split.eval_fraction,
                "seed": rc.split.seed,
            }),
        );
    }
    if let Some(c) = run.max_cost_usd {
        put("max_cost_usd", serde_json::json!(c));
    }
    let body = serde_norway::to_string(&serde_norway::Value::Mapping(m))
        .map_err(|e| CliError::general("encode_error", e.to_string()))?;
    Ok(format!(
        "# grad train -f <this file>  (exported from run {}, defaults rule {})\n{}",
        run.id, rc.rule_version, body
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn p(raw: &str) -> CliResult<RunFile> {
        parse_str(Path::new("recipe.yaml"), raw)
    }

    #[test]
    fn parses_the_documented_shapes() {
        let rf = p("dataset:\n  name: diff-merge-prod\nname: fast-diff-merge\nrecipe: sft\nmodel: qwen/qwen3-8b\nadapter:\n  kind: lora\n  rank: 64\n").unwrap();
        let req = build_request(rf).unwrap();
        assert_eq!(req.dataset, "diff-merge-prod");
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(
            v["recipe"],
            json!({"kind": "sft", "model": "qwen/qwen3-8b", "adapter": {"kind": "lora", "rank": 64}})
        );

        let rf = p("dataset: t\nname: t\nrecipe: decision-model\nsplit: {strategy: random, eval_fraction: 0.2}\nmax_cost_usd: 5\n").unwrap();
        let req = build_request(rf).unwrap();
        assert_eq!(req.recipe.kind.as_str(), "decision");
        assert_eq!(req.max_cost_usd, Some(5.0));
        assert_eq!(
            req.split.unwrap().strategy,
            Some(grad_sdk::SplitSpecStrategy::Random)
        );

        let rf = p("dataset: d\nname: n\nrecipe: {kind: dpo, beta: 0.2}\n").unwrap();
        assert_eq!(build_request(rf).unwrap().recipe.beta, Some(0.2));
    }

    #[test]
    fn rejects_typos_filters_and_bad_types() {
        let e = p("dataset: d\nname: n\nrecipe: sft\nlerning_rate: 1\n").unwrap_err();
        assert!(
            e.message.contains("unknown setting 'lerning_rate'"),
            "{}",
            e.message
        );
        let e = p("dataset: d\nname: n\nrecip: sft\n").unwrap_err();
        assert!(e.message.contains("did you mean 'recipe'"), "{}", e.message);
        let e = p("dataset:\n  name: d\n  filter: {scores: {x: '>=1'}}\nname: n\nrecipe: sft\n")
            .unwrap_err();
        assert!(e.message.contains("not supported in v0"), "{}", e.message);
        let e = build_request(p("dataset: d\nname: n\nrecipe: sft\nepochs: two\n").unwrap())
            .unwrap_err();
        assert!(
            e.message
                .contains("invalid recipe parameter 'epochs' = \"two\""),
            "{}",
            e.message
        );
        let e = build_request(p("dataset: d\nname: n\nrecipe: magic\n").unwrap()).unwrap_err();
        assert!(e.message.contains("unknown recipe 'magic'"));
        assert!(build_request(p("name: n\nrecipe: sft\n").unwrap()).is_err());
        assert!(p("- a\n- b\n").is_err());
        assert!(p("dataset: [\n").is_err());
        assert!(p("dataset: d\ncontext: {}\n").is_err());
    }

    #[test]
    fn set_flags_parse_yaml_values() {
        assert_eq!(
            parse_set("lr_scale=0.5").unwrap(),
            ("lr_scale".into(), json!(0.5))
        );
        assert_eq!(parse_set("models=[a, b]").unwrap().1, json!(["a", "b"]));
        assert_eq!(parse_set("thinking=auto").unwrap().1, json!("auto"));
        assert!(parse_set("nope").is_err());
        assert!(parse_set("warmpu=1")
            .unwrap_err()
            .message
            .contains("warmup"));
    }

    #[test]
    fn set_flags_take_nested_recipe_fields() {
        let (k, v) = parse_set("adapter.merge_on_export=true").unwrap();
        let mut params = Map::new();
        set_path(&mut params, "adapter", json!({"kind": "lora", "rank": 64}));
        set_path(&mut params, &k, v);
        assert_eq!(
            params["adapter"],
            json!({"kind": "lora", "rank": 64, "merge_on_export": true})
        );
        let rf = RunFile {
            dataset: Some("d".into()),
            name: Some("n".into()),
            recipe: Some("sft".into()),
            params,
            ..Default::default()
        };
        let adapter = build_request(rf).unwrap().recipe.adapter.unwrap();
        assert_eq!(adapter.merge_on_export, Some(true));

        // Free-form fields take any key; a typo in a declared one is refused.
        let (k, v) = parse_set("pricing.qwen/qwen3.5-9b=0.4").unwrap();
        let mut params = Map::new();
        set_path(&mut params, &k, v);
        assert_eq!(params["pricing"], json!({"qwen/qwen3.5-9b": 0.4}));
        assert!(parse_set("adapter.merge_on_exprot=true").is_err());
        let e = parse_set("merge_on_export=true").unwrap_err();
        assert!(
            e.message.contains("did you mean 'adapter.merge_on_export'"),
            "{}",
            e.message
        );
    }

    #[test]
    fn set_flags_override_split_fields() {
        // Preserve existing strategy and eval_fraction when overriding split.seed.
        let mut rf = p(
            "dataset: d\nname: n\nrecipe: sft\nsplit: {strategy: by_session, eval_fraction: 0.1, seed: 123}\n",
        )
        .unwrap();
        let (k, v) = parse_set("split.seed=42").unwrap();
        apply_set(&mut rf, &k, v).unwrap();
        let split = build_request(rf).unwrap().split.unwrap();
        assert_eq!(split.seed, Some(42));
        assert_eq!(split.strategy, Some(grad_sdk::SplitSpecStrategy::BySession));
        assert_eq!(split.eval_fraction, Some(0.1));

        // Works when the run file omits split entirely.
        let mut rf = p("dataset: d\nname: n\nrecipe: sft\n").unwrap();
        let (k, v) = parse_set("split.seed=42").unwrap();
        apply_set(&mut rf, &k, v).unwrap();
        let split = build_request(rf).unwrap().split.unwrap();
        assert_eq!(split.seed, Some(42));
        assert_eq!(split.strategy, None);
        assert_eq!(split.eval_fraction, None);

        // Reject invalid split field and suggest close matches without falling back to top-level `split`.
        let e = parse_set("split.foo=1").unwrap_err();
        assert!(
            e.message.contains("unknown split parameter 'split.foo'"),
            "{}",
            e.message
        );
        let e = parse_set("split.xy=1").unwrap_err();
        assert!(
            e.message.contains("unknown split parameter 'split.xy'"),
            "{}",
            e.message
        );
        assert!(!e.message.contains("did you mean 'split'"), "{}", e.message);
        let e = parse_set("split.sed=42").unwrap_err();
        assert!(
            e.message.contains("did you mean 'split.seed'"),
            "{}",
            e.message
        );
        let e = parse_set("eval_fraction=0.2").unwrap_err();
        assert!(
            e.message.contains("did you mean 'split.eval_fraction'"),
            "{}",
            e.message
        );
        // Top-level `seed` is now a recipe key and stays distinct from `split.seed`.
        assert_eq!(parse_set("seed=42").unwrap(), ("seed".into(), json!(42)));

        // Non-object `split` in YAML fails clearly instead of being silently overwritten.
        let mut rf = p("dataset: d\nname: n\nrecipe: sft\nsplit: \"by_session\"\n").unwrap();
        let e = apply_set(&mut rf, "split.seed", json!(42)).unwrap_err();
        assert!(e.message.contains("invalid split"), "{}", e.message);

        // Invalid seed value is rejected during request validation.
        let mut rf = p("dataset: d\nname: n\nrecipe: sft\n").unwrap();
        let (k, v) = parse_set("split.seed=abc").unwrap();
        apply_set(&mut rf, &k, v).unwrap();
        let e = build_request(rf).unwrap_err();
        assert!(e.message.contains("invalid split"), "{}", e.message);
    }

    #[test]
    fn run_files_refuse_nested_typos_the_typed_request_would_drop() {
        let err = |raw: &str| build_request(p(raw).unwrap()).unwrap_err().message;
        let base = "dataset: d\nname: n\nrecipe: sft\n";

        assert_eq!(
            err(&format!("{}adapter: {{merge_on_exprot: true}}\n", base)),
            "unknown recipe field 'adapter.merge_on_exprot' (did you mean 'adapter.merge_on_export'?)"
        );
        assert_eq!(
            err("dataset: d\nname: n\nrecipe: {kind: sft, optimizer: {weight_decy: 0.1}}\n"),
            "unknown recipe field 'optimizer.weight_decy' (did you mean 'optimizer.weight_decay'?)"
        );
        assert_eq!(
            err(&format!(
                "{}evals: [{{dataset: gsm8k, rubric: [{{name: a, kind: regex, pattern: x, flag: i}}]}}]\n",
                base
            )),
            "unknown recipe field 'evals.0.rubric.0.flag' (did you mean 'evals.0.rubric.0.flags'?)"
        );
        assert_eq!(
            err(&format!("{}split: {{strategy: random, sed: 1}}\n", base)),
            "unknown split field 'sed' (did you mean 'seed'?)"
        );

        // Free-form maps and every declared nested field still go through.
        let ok = build_request(
            p(&format!(
                "{}adapter: {{kind: lora, rank: 8, merge_on_export: true}}\npricing: {{qwen/qwen3-8b: 0.4}}\nsplit: {{strategy: random, seed: 1}}\n",
                base
            ))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(ok.recipe.adapter.unwrap().merge_on_export, Some(true));
    }

    #[test]
    fn export_round_trips() {
        let run: Run = serde_json::from_value(json!({
            "id": "run_1", "dataset_id":"ds_orig", "dataset_version":3, "name": "support-router", "recipe_kind": "router", "max_cost_usd": 20.0,
            "resolved_config": {
                "rule_version": "auto@1", "dataset": "support-prod", "name": "support-router",
                "recipe_kind": "router", "model": "qwen/qwen3-0.6b",
                "adapter": {"kind": "lora", "rank": 32, "alpha": 32, "merge_on_export": false},
                "lr": 0.0005, "batch_size": 128, "epochs": 1, "schedule": "cosine", "warmup": 0.03,
                "train_on": "last", "thinking": "auto", "preserve_thinking": false,
                "reduction": "per_example", "select": "best", "checkpoint_every_steps": 50,
                "checkpoint_ttl_days": 30,
                "split": {"strategy": "by_session", "eval_fraction": 0.15, "seed": 42, "train_records": 9, "eval_records": 1},
                "recipe_params": {"models": ["a", "b"], "max_quality_drop": 0.02, "internal": 1}
            }
        }))
        .unwrap();
        let yaml = export(&run).unwrap();
        assert!(yaml.starts_with("# grad train -f"));
        assert!(yaml.contains("recipe: router"));
        assert!(!yaml.contains("internal"));
        let req = build_request(parse_str(Path::new("x.yaml"), &yaml).unwrap()).unwrap();
        assert_eq!(req.dataset, "support-prod");
        let pin = req.dataset_snapshot.unwrap();
        assert_eq!(pin.id, "ds_orig");
        assert_eq!(pin.version, 3);
        assert_eq!(
            req.recipe.models,
            Some(vec!["a".to_string(), "b".to_string()])
        );
        assert_eq!(req.recipe.lr, Some(json!(0.0005)));
        assert_eq!(req.max_cost_usd, Some(20.0));
        assert_eq!(req.split.unwrap().eval_fraction, Some(0.15));
    }

    #[test]
    fn export_keeps_zero_values_and_the_starting_artifact() {
        // r8 code-quality P1: `warmup: 0` was dropped (the re-plan used the default) and a
        // continued-training run re-planned from its base model, losing the adapter.
        let run: Run = serde_json::from_value(json!({
            "id": "run_2", "name": "support-sft-2", "recipe_kind": "sft", "max_cost_usd": 0.0,
            "resolved_config": {
                "rule_version": "auto@1", "dataset": "support-prod", "name": "support-sft-2",
                "recipe_kind": "sft", "model": "qwen/qwen3-0.6b",
                "adapter": {"kind": "lora", "rank": 16, "alpha": 32, "merge_on_export": false},
                "lr": 0.0002, "batch_size": 8, "epochs": 1, "schedule": "constant", "warmup": 0.0,
                "train_on": "all", "thinking": "auto", "preserve_thinking": false,
                "reduction": "per_example", "select": "last", "checkpoint_ttl_days": 0,
                "split": {"strategy": "random", "eval_fraction": 0.1, "seed": 0, "train_records": 9, "eval_records": 1},
                "base_artifact": {"id": "support-sft@2026-11-27-1", "recipe_kind": "sft", "format": "peft_lora", "sha256": "ab"},
                "recipe_params": {}
            }
        }))
        .unwrap();
        let yaml = export(&run).unwrap();
        let req = build_request(parse_str(Path::new("x.yaml"), &yaml).unwrap()).unwrap();
        assert_eq!(
            req.recipe.model.as_deref(),
            Some("support-sft@2026-11-27-1"),
            "{}",
            yaml
        );
        assert_eq!(req.recipe.warmup, Some(0.0), "{}", yaml);
        assert_eq!(req.recipe.checkpoint_ttl_days, Some(0));
        assert_eq!(req.recipe.preserve_thinking, Some(false));
        assert_eq!(req.max_cost_usd, Some(0.0));
        assert_eq!(req.split.unwrap().seed, Some(0));
    }

    /// Each trainer config in resolved-configs.json exports to the pinned
    /// request in exported-runs.json. Regenerate with GRAD_UPDATE_FIXTURES=1.
    #[test]
    fn export_round_trips_every_recipe_kind() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/wire");
        let configs: Map<String, Value> = serde_json::from_str(
            &std::fs::read_to_string(dir.join("resolved-configs.json")).unwrap(),
        )
        .unwrap();
        let mut exported = Map::new();
        for (kind, rc) in &configs {
            let run: Run = serde_json::from_value(json!({
                "id": "run_1", "name": "run", "recipe_kind": kind, "resolved_config": rc,
            }))
            .unwrap();
            let yaml = export(&run).unwrap();
            let req = build_request(parse_str(Path::new("x.yaml"), &yaml).unwrap())
                .unwrap_or_else(|e| panic!("{}: {:?}\n{}", kind, e, yaml));
            exported.insert(kind.clone(), serde_json::to_value(&req).unwrap());
        }
        let serialized = format!("{}\n", serde_json::to_string_pretty(&exported).unwrap());
        let fixture = dir.join("exported-runs.json");
        if std::env::var("GRAD_UPDATE_FIXTURES").as_deref() == Ok("1") {
            std::fs::write(&fixture, &serialized).unwrap();
        }
        assert_eq!(
            serialized,
            std::fs::read_to_string(&fixture).unwrap_or_default(),
            "stale {} (GRAD_UPDATE_FIXTURES=1)",
            fixture.display()
        );
    }

    #[test]
    fn context_file_is_read_relative_to_the_run_file() {
        let dir = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join(format!("grad-trainfile-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("docs.md"), "the docs").unwrap();
        let f = dir.join("c.yaml");
        std::fs::write(
            &f,
            "dataset: d\nname: n\nrecipe: cartridge\ncontext:\n  file: ./docs.md\n",
        )
        .unwrap();
        let req = build_request(parse(&f).unwrap()).unwrap();
        assert_eq!(req.recipe.context_text.as_deref(), Some("the docs"));
        std::fs::write(&f, "dataset: d\ncontext:\n  file: ./missing.md\n").unwrap();
        assert!(parse(&f).is_err());
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(strsim("kitten", "sitting"), 3);
    }
}
