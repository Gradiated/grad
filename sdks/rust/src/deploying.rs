//! `Client::deploy`: the SDK form of `grad deploy`, on the routes in [`crate::deploy`].

use std::time::{Duration, Instant};

use crate::deploy::ModelVersion;
use crate::error::{Error, Result};
use crate::{Artifact, ArtifactFormat, Client, DeploymentMode};

/// Options for [`Client::deploy`].
#[derive(Debug, Clone)]
pub struct DeployOptions {
    /// Model to publish under (default the artifact's name).
    pub model: Option<String>,
    /// Version name (default the artifact's version).
    pub version: Option<String>,
    /// Make it the production version (default true).
    pub promote: bool,
    /// Wait for serving to test the version (default true), up to `timeout`.
    pub wait: bool,
    pub timeout: Duration,
    pub poll_interval: Duration,
}

impl Default for DeployOptions {
    fn default() -> Self {
        DeployOptions {
            model: None,
            version: None,
            promote: true,
            wait: true,
            timeout: Duration::from_secs(900),
            poll_interval: Duration::from_secs(10),
        }
    }
}

/// A deployed version. `status`: `serving` (promoted), `available` (tested, not promoted: call
/// it as `model@version`) or `pending` (not tested yet; deploy again to keep waiting).
#[derive(Debug, Clone, PartialEq)]
pub struct Deployment {
    pub model: String,
    pub version: String,
    pub id: String,
    pub status: String,
    pub created: bool,
    pub artifact: String,
    /// The shape: `decision`, `router` or `chat`.
    pub kind: String,
    /// `model@version`: pass it to `Client::decision`/`Client::router` to call this version.
    pub reference: String,
    /// The gateway model id for raw calls: `org/model` once serving, else `org/model/version`.
    pub served_as: String,
    pub info: ModelVersion,
}

fn deploy_error(code: &str, message: String) -> Error {
    crate::contracts::model_error(
        crate::contracts::ModelErrorKind::Unavailable,
        code,
        message,
        None,
    )
}

impl Client {
    /// Deploy an artifact on Gradiated Cloud, as `grad deploy` does: `reference` is an artifact
    /// (`name@version`, `name@latest`), a run (id or name: its artifact) or an artifact name. It
    /// publishes (idempotent), waits for serving to test the version, and promotes it.
    /// Errors: code `deploy_unavailable` (self-hosted), `run_has_no_artifact`, `deploy_rejected`,
    /// `deploy_timeout` ([`Error::Model`]), or the API error.
    pub async fn deploy(&self, reference: &str, options: DeployOptions) -> Result<Deployment> {
        self.t().require_workspace_key()?;
        let me = self.whoami().await?;
        if !matches!(me.deployment_mode, DeploymentMode::Cloud) {
            return Err(deploy_error("deploy_unavailable", format!("deploy is Gradiated Cloud only: this is a {} grad server, which trains models but doesn't serve them. Download the artifact and serve it yourself: docs/ARTIFACT_FORMATS.md has a reference loader for every format", me.deployment_mode.as_str())));
        }
        let artifact = self.deploy_artifact(reference.trim()).await?;
        let model = options
            .model
            .clone()
            .unwrap_or_else(|| artifact.name.clone());
        let cred = self.deployments().credential().await?;
        let deadline = Instant::now() + options.timeout;
        let timed_out = || {
            deploy_error("deploy_timeout", format!("no serving capacity could test the version within {:?}; deploy {} again: it returns the same version and tests it again", options.timeout, reference))
        };
        let rejected = |v: &ModelVersion, detail: Option<&str>| {
            deploy_error("deploy_rejected", format!("serving rejected version '{}'{}. Check that the artifact was trained with the current recipe, then retrain if needed", v.name, detail.map(|d| format!(": {}", d)).unwrap_or_default()))
        };

        let (mut version, created, outcome) = loop {
            let p = self
                .deployments()
                .publish(
                    &cred.workspace_id,
                    &model,
                    &artifact.id,
                    options.version.as_deref(),
                )
                .await?;
            let q = p.version.qualification.clone().unwrap_or_default();
            match q.outcome.as_str() {
                "rejected" => return Err(rejected(&p.version, q.detail.as_deref())),
                "pending" if options.wait => {
                    if Instant::now() >= deadline {
                        return Err(timed_out());
                    }
                    tokio::time::sleep(options.poll_interval).await;
                }
                outcome => break (p.version, p.created, outcome.to_string()),
            }
        };
        let mut status = if outcome == "passed" {
            "available"
        } else {
            "pending"
        };
        while options.promote && status != "serving" {
            match self
                .deployments()
                .promote(&cred.workspace_id, &model, &version.id)
                .await
            {
                Ok(_) => {
                    version.is_production = true;
                    status = "serving";
                    break;
                }
                Err(e) if e.status() == 409 => {
                    return Err(rejected(&version, e.api().map(|b| b.detail.as_str())))
                }
                Err(e) if e.status() == 503 && options.wait => {
                    if Instant::now() >= deadline {
                        return Err(timed_out());
                    }
                    tokio::time::sleep(options.poll_interval).await;
                }
                Err(e) if e.status() == 503 => {
                    status = "pending";
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        let kind = match artifact.format {
            ArtifactFormat::DecisionBundle => "decision",
            ArtifactFormat::RouterBundle => "router",
            _ => "chat",
        };
        let served = format!("{}/{}", cred.organization_slug, model);
        Ok(Deployment {
            reference: format!("{}@{}", model, version.name),
            served_as: if status == "serving" {
                served
            } else {
                format!("{}/{}", served, version.name)
            },
            model,
            version: version.name.clone(),
            id: version.id.clone(),
            status: status.into(),
            created,
            artifact: artifact.id.clone(),
            kind: kind.into(),
            info: version,
        })
    }

    async fn deploy_artifact(&self, reference: &str) -> Result<Artifact> {
        if reference.is_empty() {
            return Err(Error::InvalidInput("deploy takes an artifact (\"name@version\"), a run id or name, or an artifact name".into()));
        }
        if reference.contains('@') {
            return self.artifacts().get(reference).await;
        }
        match self.runs().get(reference).await {
            Ok(run) => match run.artifact_id {
                Some(id) => self.artifacts().get(&id).await,
                None => Err(deploy_error("run_has_no_artifact", format!("run '{}' has no artifact to deploy (status {}): a run releases one when it completes", reference, run.status.as_str()))),
            },
            Err(Error::NotFound(_)) => self.artifacts().get(&format!("{}@latest", reference)).await,
            Err(e) => Err(e),
        }
    }
}
