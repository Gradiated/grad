//! Dataset operations over a pinned version. Reuse the training renderer for
//! previews and keep every downloadable file behind an expiring grant.
use super::missing;
use crate::{
    common::{check_slug, List},
    error::{Problem, Result},
    uploads, AppState, Principal,
};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    Extension, Json,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

pub(super) async fn delete(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
) -> Result<StatusCode> {
    if !s
        .store
        .delete_dataset(user.require("datasets:write")?, &name)
        .await?
    {
        return Err(missing(&name));
    }
    Ok(StatusCode::NO_CONTENT)
}

pub(super) async fn versions(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    Query(q): Query<List>,
) -> Result<Json<Value>> {
    Ok(Json(
        s.store
            .versions(user.require("datasets:read")?, &name, &q.query()?)
            .await?,
    ))
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct Export {
    pub version: Option<u64>,
    pub format: Option<String>,
    #[serde(default)]
    pub include_raw: bool,
}
async fn files(s: &AppState, mut export: Value) -> Result<Json<Value>> {
    for file in export["files"].as_array_mut().into_iter().flatten() {
        let key = file
            .as_object_mut()
            .and_then(|f| f.remove("key"))
            .ok_or_else(Problem::internal)?;
        let key = key.as_str().ok_or_else(Problem::internal)?;
        if let Err(grad_store::StoreError::NotFound) = s.store.objects()?.head(key).await {
            return Err(Problem::new(
                StatusCode::GONE,
                "export_expired",
                "Export expired",
                "Create a new export.",
            ));
        }
        file["url"] = json!(uploads::public_get_url(s, key).await?);
    }
    Ok(Json(export))
}
pub(super) async fn export(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    Json(body): Json<Export>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("datasets:read")?;
    let ds = s
        .store
        .preview_records(ws, &name, body.version)
        .await?
        .ok_or_else(|| missing(&name))?;
    let format = body.format.as_deref().unwrap_or("jsonl");
    if !matches!(format, "jsonl" | "parquet") {
        return Err(Problem::invalid("Expected jsonl or parquet."));
    }
    let export = s
        .store
        .create_export(ws, ds, format, body.include_raw)
        .await?;
    Ok((StatusCode::ACCEPTED, files(&s, export).await?))
}
pub(super) async fn get_export(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path((name, id)): Path<(String, String)>,
) -> Result<Json<Value>> {
    let job = s
        .store
        .export(user.require("datasets:read")?, &name, &id)
        .await?
        .ok_or_else(|| Problem::missing("export", "export_not_found", &id))?;
    files(&s, job).await
}

pub(super) async fn render(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    Json(body): Json<Value>,
) -> Result<crate::access_audit::Page> {
    let ws = user.require("datasets:read")?;
    let ds = s
        .store
        .preview_records(ws, &name, None)
        .await?
        .ok_or_else(|| missing(&name))?;
    let result = render_records(ds, body, &s.catalog, &s.models)?;
    Ok(crate::access_audit::page(result, "examples"))
}

pub(crate) fn render_records(
    ds: grad_store::DatasetRecords,
    mut body: Value,
    catalog: &grad_core::Catalog,
    models: &[Value],
) -> Result<Json<Value>> {
    let name = ds.name;
    let opts = body
        .as_object_mut()
        .ok_or_else(|| Problem::invalid("Expected rendering options."))?;
    let limit = opts
        .remove("limit")
        .unwrap_or(json!(3))
        .as_u64()
        .filter(|n| (1..=20).contains(n))
        .ok_or_else(|| Problem::invalid("Limit must be 1 to 20."))? as usize;
    if opts.keys().any(|k| {
        !matches!(
            k.as_str(),
            "model" | "train_on" | "thinking" | "preserve_thinking" | "reasoning_effort"
        )
    }) {
        return Err(Problem::invalid("Unknown rendering option."));
    }
    opts.insert("kind".into(), json!("sft"));
    let mut examples = Vec::new();
    let mut model = body["model"]
        .as_str()
        .unwrap_or("qwen/qwen3.5-9b")
        .to_owned();
    let mut template = Value::Null;
    for record in ds.records {
        let preview = match catalog.preview_options(&record, &body) {
            Ok(v) => v,
            Err(e) if e.to_string().contains("no trained assistant tokens") => continue,
            Err(e) => return Err(Problem::invalid(e.to_string())),
        };
        model = preview["model"].as_str().unwrap_or_default().into();
        template = preview["template_revision"].clone();
        let spans = preview["segments"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|s| json!({"text":s["text"],"trained":s["train"],"tokens":s["estimated_tokens"]}))
            .collect::<Vec<_>>();
        let total = preview["estimated_tokens"].as_u64().unwrap_or(0);
        let trained = preview["estimated_trained_tokens"].as_u64().unwrap_or(0);
        examples.push(json!({"record_id":record["id"],"template_revision":template,"total_tokens":total,
            "trained_tokens":trained,"trained_fraction":trained as f64/total.max(1) as f64,"spans":spans}));
        if examples.len() == limit {
            break;
        }
    }
    if template.is_null() {
        template = models
            .iter()
            .find(|m| m["id"] == model)
            .ok_or_else(|| Problem::invalid("Unknown base model."))?["template_revision"]
            .clone();
    }
    Ok(Json(
        json!({"dataset":name,"model":model,"template_revision":template,"token_counts":"estimated","examples":examples}),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    size: usize,
    #[serde(default)]
    seed: u32,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Filter {
    name: Option<String>,
    pub(crate) version: Option<u64>,
    scores: Option<BTreeMap<String, Value>>,
    metadata: Option<BTreeMap<String, Value>>,
    created_after: Option<String>,
    created_before: Option<String>,
    ids: Option<HashSet<String>>,
    sample: Option<Sample>,
}
fn bound(s: &str) -> Result<OffsetDateTime> {
    let text = if s.len() == 10 {
        format!("{s}T00:00:00Z")
    } else {
        s.to_owned()
    };
    OffsetDateTime::parse(&text, &Rfc3339)
        .map_err(|_| Problem::invalid("Expected ISO timestamp or date."))
}
fn condition(input: &Value) -> Result<(&str, f64)> {
    if let Some(n) = input.as_f64() {
        return Ok(("==", n));
    }
    let text = input.as_str().unwrap_or_default().trim();
    let op = [">=", "<=", "!=", "==", ">", "<"]
        .into_iter()
        .find(|op| text.starts_with(op))
        .unwrap_or_default();
    let n = text[op.len()..]
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())
        .ok_or_else(|| Problem::invalid("Invalid score condition."))?;
    Ok((op, n))
}
fn compare(actual: f64, op: &str, n: f64) -> bool {
    match op {
        ">=" => actual >= n,
        "<=" => actual <= n,
        ">" => actual > n,
        "<" => actual < n,
        "!=" => actual != n,
        _ => actual == n,
    }
}

pub(super) async fn filter(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    Json(body): Json<Value>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("datasets:write")?;
    check_slug(&name)?;
    let input = Filter::parse(&body)?;
    if let Some(target) = &input.name {
        check_slug(target)?;
        s.require_non_canary(ws, target).await?;
    }
    let ds = s
        .store
        .preview_records(ws, &name, input.version)
        .await?
        .ok_or_else(|| missing(&name))?;
    let source_id = ds.id.clone();
    let requested = input.name.clone();
    let (target, view, rows) = input.apply(ds, body)?;
    if requested.is_none() {
        s.require_non_canary(ws, &target).await?;
    }
    // Hosted views created before source IDs were recorded used a different
    // generated name. Check the original publication before reusing one.
    let legacy = json!({"source":name,"version":view["version"],"filter":view["filter"]});
    let prior = requested.unwrap_or_else(|| filter_name(&name, &legacy));
    if let Some(saved) = s
        .store
        .legacy_view(ws, &prior, &source_id, &legacy, &rows)
        .await?
    {
        return Ok((StatusCode::OK, Json(saved)));
    }
    let (created, view) = s.store.save_view(ws, &target, &view, &rows).await?;
    Ok((
        if created {
            StatusCode::CREATED
        } else {
            StatusCode::OK
        },
        Json(view),
    ))
}

fn filter_name(name: &str, view: &Value) -> String {
    let digest = hex::encode(Sha256::digest(view.to_string()));
    format!("{}-f-{}", &name[..name.len().min(49)], &digest[..12])
}

impl Filter {
    pub(crate) fn parse(body: &Value) -> Result<Self> {
        let input: Filter = serde_json::from_value(body.clone())
            .map_err(|_| Problem::invalid("Invalid dataset filters."))?;
        if input.version == Some(0)
            || input.ids.as_ref().is_some_and(|ids| ids.len() > 200000)
            || input.sample.as_ref().is_some_and(|sample| {
                !(1..=100_000_000).contains(&sample.size) || sample.seed > i32::MAX as u32
            })
        {
            return Err(Problem::invalid("Invalid filter bounds."));
        }
        Ok(input)
    }
    pub(crate) fn apply(
        self,
        mut ds: grad_store::DatasetRecords,
        mut body: Value,
    ) -> Result<(String, Value, Vec<Value>)> {
        let input = self;
        let name = ds.name;
        let before = input.created_before.as_deref().map(bound).transpose()?;
        let after = input.created_after.as_deref().map(bound).transpose()?;
        let scores = input
            .scores
            .as_ref()
            .into_iter()
            .flatten()
            .map(|(key, v)| Ok((key, condition(v)?)))
            .collect::<Result<Vec<_>>>()?;
        if let Some(options) = body.as_object_mut() {
            options.remove("name");
            options.remove("version");
        }
        body.sort_all_objects();
        let view = json!({"source":name,"source_id":ds.id,"version":ds.version,"filter":body});
        let target = input.name.unwrap_or_else(|| filter_name(&name, &view));
        check_slug(&target)?;
        ds.records.retain(|r| {
            if input
                .ids
                .as_ref()
                .is_some_and(|ids| !ids.contains(r["id"].as_str().unwrap_or_default()))
            {
                return false;
            }
            if !scores.iter().all(|(k, (op, n))| {
                r["scores"][k.as_str()]
                    .as_f64()
                    .is_some_and(|actual| compare(actual, op, *n))
            }) {
                return false;
            }
            if input
                .metadata
                .as_ref()
                .is_some_and(|m| !m.iter().all(|(k, v)| r["metadata"][k.as_str()] == *v))
            {
                return false;
            }
            if before.is_some() || after.is_some() {
                let Some(time) = r["timestamp"].as_str().and_then(|v| bound(v).ok()) else {
                    return false;
                };
                if before.is_some_and(|b| time >= b) || after.is_some_and(|a| time < a) {
                    return false;
                }
            }
            true
        });
        if let Some(sample) = input.sample {
            ds.records
                .sort_by_cached_key(|r| Sha256::digest(format!("{}:{}", sample.seed, r["id"])));
            ds.records.truncate(sample.size);
        }
        Ok((target, view, ds.records))
    }
}
