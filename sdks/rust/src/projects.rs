//! Gradiated workspace projects live in the product API on the training origin.
use crate::{transport::Req, util, Client, Error, Result};
use reqwest::Method;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TrainingProject {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Deserialize)]
pub struct Assignment {
    pub run_id: String,
    pub project_id: String,
}

#[derive(Debug, Deserialize)]
pub struct ProjectIndex {
    pub projects: Vec<TrainingProject>,
    pub assignments: Vec<Assignment>,
}

pub struct WorkspaceProjects<'a> {
    client: &'a Client,
    path: String,
}

impl Client {
    /// Bind subsequent project operations to the authenticated workspace.
    pub async fn workspace_projects(&self) -> Result<WorkspaceProjects<'_>> {
        let ws = self.whoami().await?.workspace_id;
        util::check_path_param("workspace", &ws)?;
        Ok(WorkspaceProjects {
            client: self,
            path: format!("/api/v1/workspaces/{}", util::encode_segment(&ws)),
        })
    }
}

impl WorkspaceProjects<'_> {
    pub async fn list(&self) -> Result<ProjectIndex> {
        self.client
            .t()
            .json(Req::get(format!("{}/training-projects", self.path)))
            .await
    }

    pub async fn create(&self, name: &str) -> Result<TrainingProject> {
        let req = Req::new(Method::POST, format!("{}/training-projects", self.path));
        self.client.t().json(req.json(json!({"name":name}))).await
    }

    /// Initial assignments preserve any newer move if the launch is replayed.
    pub async fn assign(
        &self,
        run: &str,
        project: &TrainingProject,
        initial: bool,
    ) -> Result<TrainingProject> {
        if !run.starts_with("run_") && !run.starts_with("trn_") {
            return Err(Error::InvalidInput("Expected a run_ or trn_ ID.".into()));
        }
        util::check_path_param("run", run)?;
        let req = Req::new(
            Method::PUT,
            format!(
                "{}/training-runs/{}/project",
                self.path,
                util::encode_segment(run)
            ),
        );
        self.client
            .t()
            .json(req.json(json!({"project_id":project.id,"initial":initial})))
            .await
    }
}
