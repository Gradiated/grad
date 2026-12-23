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

use axum::{
    routing::{get, put},
    Router,
};
use std::future::Future;

/// Project operations required by the HTTP surface. Neither implementation
/// exposes a database connection to a route.
pub(crate) trait Projects: Clone + Send + Sync + 'static {
    fn list(&self, ws: &str, name: Option<&str>)
        -> impl Future<Output = Result<Vec<Value>>> + Send;
    fn create(&self, ws: &str, name: &str) -> impl Future<Output = Result<Option<Value>>> + Send;
    fn move_run(
        &self,
        ws: &str,
        id: &str,
        project: &str,
    ) -> impl Future<Output = Result<bool>> + Send;
}

impl Projects for grad_store::Store {
    async fn list(&self, ws: &str, name: Option<&str>) -> Result<Vec<Value>> {
        Ok(self.projects(ws, name).await?)
    }
    async fn create(&self, ws: &str, name: &str) -> Result<Option<Value>> {
        Ok(self.create_project(ws, name).await?)
    }
    async fn move_run(&self, ws: &str, id: &str, project: &str) -> Result<bool> {
        Ok(self.move_run(ws, id, project).await?)
    }
}

pub(crate) fn routes<S: Clone + Send + Sync + 'static, P: Projects>(store: P) -> Router<S> {
    Router::new()
        .route("/projects", get(list::<P>).post(create::<P>))
        .route("/run-projects/{id}", put(move_run::<P>))
        .with_state(store)
}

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

async fn list<P: Projects>(
    Query(query): Query<crate::common::List>,
    State(store): State<P>,
    Extension(user): Extension<Principal>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    let name = query.name.as_deref();
    // Legacy clients look up their saved display name before listing runs.
    if name.is_some_and(|value| valid_name(value).is_err()) {
        return Ok(Json(json!({"projects": []})));
    }
    let projects = store.list(ws, name).await?;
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

async fn create<P: Projects>(
    State(store): State<P>,
    Extension(user): Extension<Principal>,
    Json(body): Json<Create>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("runs:write")?;
    let project = store.create(ws, valid_name(&body.name)?)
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

async fn move_run<P: Projects>(
    State(store): State<P>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Json(body): Json<Move>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    let name = valid_name(&body.project)?;
    let matches = store.list(ws, Some(name)).await?;
    let project = matches
        .first()
        .ok_or_else(|| Problem::invalid("Unknown project. Check grad projects list."))?;
    let project_id = project["id"].as_str().ok_or_else(Problem::internal)?;
    if !store.move_run(ws, &id, project_id).await? {
        return Err(if id.starts_with("trn_") {
            Problem::missing("trainer", "trainer_not_found", &id)
        } else {
            Problem::missing("run", "run_not_found", &id)
        });
    }
    Ok(Json(json!({"project": project["name"]})))
}
