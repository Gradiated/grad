use crate::{
    common::idempotency,
    error::{Problem, Result},
    AppState, Principal,
};
use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    Extension, Json,
};
use serde::Deserialize;
use serde_json::{json, Value};

fn valid_name(name: &str) -> Result<&str> {
    let name = name.trim();
    if !(1..=200).contains(&name.chars().count())
        || name.chars().any(char::is_control)
        || name.contains(['\u{2028}', '\u{2029}'])
    {
        return Err(Problem::invalid(
            "Expected a project name of 1 to 200 characters.",
        ));
    }
    Ok(name)
}

pub(crate) async fn resolve(
    state: &AppState,
    ws: &str,
    name: Option<&Value>,
) -> Result<Option<String>> {
    let selected = name
        .filter(|value| !value.is_null())
        .map(|value| {
            valid_name(
                value
                    .as_str()
                    .ok_or_else(|| Problem::invalid("Expected project to be a string."))?,
            )
        })
        .transpose()?;
    let project = state.store.resolve_project(ws, selected).await?;
    if selected.is_some() && project.is_none() {
        return Err(Problem::invalid(
            "Unknown project. Check grad projects list.",
        ));
    }
    // Pin the sole project before publishing labels. Only an empty workspace
    // needs the insert trigger to assign a project.
    Ok(project)
}

pub(super) async fn list(
    Query(query): Query<crate::common::List>,
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    let name = query.name.as_deref().map(valid_name).transpose()?;
    let projects = state.store.projects(ws, name).await?;
    let mut body = json!({"projects": projects});
    if let Some(name) = name {
        body["matched_name"] = name.into();
    }
    Ok(Json(body))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Create {
    name: String,
    origin: Option<String>,
    repository: Option<String>,
    directory: Option<String>,
    git_ref: Option<String>,
}

pub(super) async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(body): Json<Create>,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    let ws = user.require("runs:write")?;
    let mut input = json!({"origin":body.origin,"repository":body.repository,"directory":body.directory,"git_ref":body.git_ref});
    input.as_object_mut().unwrap().retain(|_, v| !v.is_null());
    for (field, limit) in [
        ("origin", 160),
        ("repository", 180),
        ("directory", 256),
        ("git_ref", 128),
    ] {
        if let Some(value) = input.get(field) {
            let Some(s) = value.as_str().filter(|s| {
                !s.trim().is_empty() && s.len() <= limit && !s.chars().any(char::is_control)
            }) else {
                return Err(Problem::invalid(format!("Invalid project {field}.")));
            };
            if matches!(field, "repository" | "directory" | "git_ref" | "origin")
                && (s.split('/').any(|v| matches!(v, "" | "." | ".."))
                    || !s
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"-_./".contains(&b))
                    || (field == "repository" && s.split('/').count() != 2))
            {
                return Err(Problem::invalid(format!("Invalid project {field}.")));
            }
        }
    }
    if input.get("repository").is_none()
        && (input.get("directory").is_some() || input.get("git_ref").is_some())
    {
        return Err(Problem::invalid("A directory or ref needs a repository."));
    }
    let (project, replayed) = state
        .store
        .create_project_with_source(ws, valid_name(&body.name)?, idempotency(&headers)?, &input)
        .await?
        .ok_or_else(|| {
            Problem::new(
                StatusCode::CONFLICT,
                "project_exists",
                "Project exists",
                "Choose another project name.",
            )
        })?;
    let mut response_headers = HeaderMap::new();
    if replayed {
        response_headers.insert("idempotent-replayed", HeaderValue::from_static("true"));
    }
    Ok((StatusCode::CREATED, response_headers, Json(project)))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Move {
    project: String,
}

pub(super) async fn move_run(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Json(body): Json<Move>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    let name = valid_name(&body.project)?;
    let matches = state.store.projects(ws, Some(name)).await?;
    let project = matches
        .first()
        .ok_or_else(|| Problem::invalid("Unknown project. Check grad projects list."))?;
    let project_id = project["id"].as_str().ok_or_else(Problem::internal)?;
    if !state.store.move_run(ws, &id, project_id).await? {
        return Err(if id.starts_with("trn_") {
            Problem::missing("trainer", "trainer_not_found", &id)
        } else {
            Problem::missing("run", "run_not_found", &id)
        });
    }
    Ok(Json(json!({"project": project["name"]})))
}

type Write = (HeaderMap, Json<Value>);

fn response((result, replayed): (Value, bool)) -> Write {
    (crate::datasets::replay_headers(replayed), Json(result))
}

#[derive(Deserialize)]
pub(super) struct Selection {
    run_id: Option<String>,
}

pub(super) async fn runs(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(project): Path<String>,
    Query(q): Query<Selection>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    Ok(Json(
        state
            .store
            .project_runs(ws, &project, q.run_id.as_deref())
            .await?,
    ))
}

pub(crate) async fn destination(
    state: &AppState,
    ws: &str,
    input: &Value,
) -> Result<Option<String>> {
    if let Some(value) = input.get("project_id") {
        if !input["project"].is_null() {
            return Err(Problem::invalid(
                "Select a project by name or ID, not both.",
            ));
        }
        let id = value
            .as_str()
            .filter(|v| v.starts_with("prj_"))
            .ok_or_else(|| Problem::invalid("Expected a project ID."))?;
        return Ok(Some(state.store.project_id(ws, id).await?));
    }
    resolve(state, ws, input.get("project")).await
}

pub(crate) fn validate_launch(input: &Value) -> Result<()> {
    if let Some(launch) = input.get("launch") {
        if !launch.is_object() || launch.to_string().len() > 900_000 {
            return Err(Problem::invalid(
                "Expected private launch inputs up to 900 KB.",
            ));
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Publish {
    run_ids: Vec<String>,
    checkpoint_id: Option<String>,
    final_artifact: Option<String>,
    #[serde(default)]
    reviewed: bool,
    #[serde(default)]
    listed: bool,
    #[serde(default)]
    compare_parent: bool,
}

pub(super) async fn publish(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(p): Json<Publish>,
) -> Result<Write> {
    let ws = user.require("admin")?;
    if p.compare_parent && (p.run_ids.len() != 1 || p.checkpoint_id.is_some() || p.listed) {
        return Err(Problem::invalid(
            "Parent comparisons are unlisted and view-only. Select the child alone.",
        ));
    }
    if !(1..=8).contains(&p.run_ids.len())
        || (p.final_artifact.is_some() && p.checkpoint_id.is_none())
    {
        return Err(Problem::invalid(
            "Choose one to eight runs. A final artifact requires a checkpoint.",
        ));
    }
    if p.checkpoint_id.is_some() {
        user.require("artifacts:read")?;
        user.require("artifacts:write")?;
        if !p.reviewed || p.run_ids.len() != 1 {
            return Err(Problem::invalid("Review the source, state and redistribution rights for one run before enabling forks."));
        }
    }
    Ok(response(
        state
            .store
            .publish_runs(
                ws,
                &user.actor,
                &p.run_ids,
                p.checkpoint_id.as_deref(),
                p.final_artifact.as_deref(),
                p.listed,
                p.compare_parent,
                idempotency(&headers)?,
            )
            .await?,
    ))
}

pub(super) async fn revoke(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Write> {
    Ok(response(
        state
            .store
            .revoke_publication(
                user.require("admin")?,
                &user.actor,
                &id,
                idempotency(&headers)?,
            )
            .await?,
    ))
}

#[derive(Deserialize)]
pub(super) struct Import {
    publication_id: String,
}

pub(super) async fn import(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Path(project): Path<String>,
    Json(p): Json<Import>,
) -> Result<Write> {
    user.require("artifacts:write")?;
    Ok(response(
        state
            .store
            .import_publication(
                user.require("runs:write")?,
                &user.actor,
                &project,
                &p.publication_id,
                idempotency(&headers)?,
            )
            .await?,
    ))
}

#[derive(Deserialize, Default)]
#[serde(default)]
pub(super) struct Read {
    source: bool,
}

type Public = ([(axum::http::HeaderName, &'static str); 1], Json<Value>);
fn public(v: Value) -> Public {
    ([(axum::http::header::CACHE_CONTROL, "no-store")], Json(v))
}

pub(super) async fn read(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(q): Query<Read>,
) -> Result<Public> {
    Ok(public(state.store.publication(&id, q.source).await?))
}

pub(super) async fn discover(
    State(state): State<AppState>,
    Path((owner, project)): Path<(String, String)>,
) -> Result<Public> {
    let ws = namespace(owner);
    Ok(public(state.store.public_project(&ws, &project).await?))
}
fn namespace(owner: String) -> String {
    let aliases = std::env::var("GRAD_PUBLIC_NAMESPACES")
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .unwrap_or_default();
    aliases[&owner].as_str().unwrap_or(&owner).to_owned()
}

pub(super) async fn catalog(
    State(state): State<AppState>,
    Path(owner): Path<String>,
) -> Result<Public> {
    Ok(public(state.store.public_catalog(&namespace(owner)).await?))
}

pub(super) async fn links(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
) -> Result<Public> {
    Ok(public(
        state.store.publications(user.require("admin")?).await?,
    ))
}

fn local_admin<'a>(s: &AppState, user: &'a Principal) -> Result<&'a str> {
    if s.cloud.is_some() {
        return Err(Problem::unsupported(
            "State archive interchange requires a self-hosted server.",
        ));
    }
    user.require("admin")
}

pub(super) async fn export_state(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Public> {
    let ws = local_admin(&s, &user)?;
    Ok(public(s.store.export_state(ws, &id).await?))
}
pub(super) async fn import_state(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Write> {
    let ws = local_admin(&s, &user)?;
    Ok(response(
        s.store
            .import_state(ws, &body, idempotency(&headers)?)
            .await?,
    ))
}
