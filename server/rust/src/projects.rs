use crate::{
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
}

pub(super) async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(body): Json<Create>,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    let ws = user.require("runs:write")?;
    let (project, replayed) = state
        .store
        .create_project(
            ws,
            valid_name(&body.name)?,
            crate::common::idempotency(&headers)?,
        )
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
