use crate::{
    auth::Principal,
    common::{check_slug, idempotency},
    error::{Problem, Result},
    AppState,
};
use axum::{
    extract::{Path, Query, State},
    http::HeaderMap,
    Extension, Json,
};
use serde::Deserialize;
use serde_json::Value;

type Write = (HeaderMap, Json<Value>);

fn response((result, replayed): (Value, bool)) -> Write {
    (crate::datasets::replay_headers(replayed), Json(result))
}

pub(super) async fn list(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
) -> Result<Json<Value>> {
    Ok(Json(
        state.store.projects(user.require("runs:read")?).await?,
    ))
}

pub(super) async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(input): Json<Value>,
) -> Result<Write> {
    let ws = user.require("runs:write")?;
    let slug = input["slug"].as_str().unwrap_or_default();
    if check_slug(slug).is_err() || slug.starts_with("prj_") {
        return Err(Problem::invalid(
            "Use a lowercase project slug, up to 64 characters. The prj_ prefix is reserved.",
        ));
    }
    for (field, limit) in [
        ("name", 128),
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
    Ok(response(
        state
            .store
            .create_project(ws, &input, idempotency(&headers)?)
            .await?,
    ))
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

pub(super) async fn resolve(state: &AppState, ws: &str, input: &mut Value) -> Result<()> {
    if let Some(value) = input.get("project_id") {
        let reference = value
            .as_str()
            .ok_or_else(|| Problem::invalid("Expected a project ID or slug."))?;
        input["project_id"] = state.store.project_id(ws, reference).await?.into();
    }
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
