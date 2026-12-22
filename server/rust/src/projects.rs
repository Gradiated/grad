use crate::{
    error::{Problem, Result},
    AppState, Principal,
};
use axum::{
    extract::{Path, State},
    Extension, Json,
};
use serde::Deserialize;
use serde_json::{json, Value};

fn valid_name(name: &str) -> Result<&str> {
    let name = name.trim();
    if !(1..=200).contains(&name.chars().count()) || name.chars().any(char::is_control) {
        return Err(Problem::invalid(
            "Expected a project name of 1 to 200 characters.",
        ));
    }
    Ok(name)
}

pub(crate) async fn resolve(state: &AppState, ws: &str, name: Option<&Value>) -> Result<String> {
    let selected = name
        .map(|value| valid_name(value.as_str().unwrap_or_default()))
        .transpose()?;
    state.store.resolve_project(ws, selected).await?.ok_or_else(|| {
        if selected.is_none() {
            Problem::invalid("Select a project. Use grad projects list, then grad projects link NAME or --project NAME.")
        } else {
            Problem::invalid("Unknown project. Check grad projects list.")
        }
    })
}

pub(super) async fn list(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
) -> Result<Json<Value>> {
    let projects = state.store.projects(user.require("runs:read")?).await?;
    Ok(Json(json!({"projects": projects})))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Create {
    name: String,
}

pub(super) async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: axum::http::HeaderMap,
    Json(body): Json<Create>,
) -> Result<(axum::http::StatusCode, Json<Value>)> {
    let ws = user.require("runs:write")?;
    let project = state
        .store
        .create_project(
            ws,
            valid_name(&body.name)?,
            crate::common::idempotency(&headers)?,
        )
        .await?
        .ok_or_else(|| {
            Problem::new(
                axum::http::StatusCode::CONFLICT,
                "project_exists",
                "Project exists",
                "Choose another project name.",
            )
        })?;
    Ok((axum::http::StatusCode::CREATED, Json(project)))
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
    let name = Value::String(body.project);
    let project = resolve(&state, ws, Some(&name)).await?;
    if !state.store.move_run(ws, &id, &project).await? {
        return Err(Problem::missing("run", "run_not_found", &id));
    }
    Ok(Json(json!({"project": name})))
}
