//! Projects in the authenticated Grad workspace.
use crate::{transport::Req, util, Client, Result};
use reqwest::Method;
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Project {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Deserialize)]
pub struct ProjectList {
    pub projects: Vec<Project>,
    pub matched_name: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct RunProject {
    pub project: String,
}

pub struct Projects<'a>(&'a Client);

impl Client {
    pub fn projects(&self) -> Projects<'_> {
        Projects(self)
    }
}

impl Projects<'_> {
    pub async fn list(&self) -> Result<ProjectList> {
        self.list_named(None).await
    }

    pub async fn list_named(&self, name: Option<&str>) -> Result<ProjectList> {
        self.0
            .t()
            .json(Req::get("/v1/projects").opt_param("name", name))
            .await
    }

    pub async fn create(&self, name: &str) -> Result<Project> {
        let req = Req::new(Method::POST, "/v1/projects");
        self.0.t().json(req.json(json!({"name":name}))).await
    }

    pub async fn move_run(&self, run: &str, name: &str) -> Result<RunProject> {
        util::check_path_param("run", run)?;
        let req = Req::new(
            Method::PUT,
            format!("/v1/run-projects/{}", util::encode_segment(run)),
        );
        self.0.t().json(req.json(json!({"project":name}))).await
    }
}
