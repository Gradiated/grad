use crate::{
    error::{Problem, Result},
    AppState, Principal,
};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    Extension, Json,
};
use serde::Deserialize;
use serde_json::{json, Value};

fn valid_name(name: &str) -> Result<&str> {
    grad_core::validate_project_slug(name).map_err(Problem::invalid)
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
    let name = query.name.as_deref();
    // Legacy clients look up their saved display name before listing runs.
    if name.is_some_and(|value| valid_name(value).is_err()) {
        return Ok(Json(json!({"projects": []})));
    }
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
}

pub(super) async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(body): Json<Create>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("runs:write")?;
    let project = state
        .store
        .create_project(ws, valid_name(&body.name)?)
        .await?
        .ok_or_else(|| {
            Problem::new(
                StatusCode::CONFLICT,
                "project_exists",
                "Project exists",
                "Choose another project name or use grad projects link to link the existing project.",
            )
        })?;
    Ok((StatusCode::CREATED, Json(project)))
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
