//! Gradiated Cloud deployments: publish a grad artifact as a version of a served model, and
//! promote a version to production. These are the routes the console's Deploy uses; they exist
//! on Gradiated Cloud only (a self-hosted server has no serving). `grad deploy` drives them.
//!
//! The SDK calls them with an API key. The `grad` CLI with a `grad login` session calls
//! grad-server's `/v1/deployments/*` instead (same bodies and answers), because its
//! access token is for grad only: [`Client::deployments_via_grad_server`].

use reqwest::Method;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::transport::Req;
use crate::util::encode_segment as seg;
use crate::Client;

/// `GET /api/v1/credentials/current`: the workspace and organization a Cloud credential acts in.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CloudCredential {
    pub workspace_id: String,
    #[serde(deserialize_with = "null_as_empty")]
    pub workspace_name: String,
    #[serde(deserialize_with = "null_as_empty")]
    pub organization_name: String,
    /// Prefixes the organization's model names: `<slug>/<model>` serves its production version,
    /// `<slug>/<model>/<version>` one version.
    pub organization_slug: String,
}

/// grad-server's identity route answers `null` for a name the product doesn't know.
fn null_as_empty<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?.unwrap_or_default())
}

/// The serving check a publish ran: `passed` (loaded and tested on serving capacity),
/// `rejected` (the runtime refused it) or `pending` (no capacity could test it yet).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Qualification {
    pub outcome: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// A version of a model served on Gradiated Cloud.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelVersion {
    pub id: String,
    pub name: String,
    /// The model this version belongs to. Grad login responses still use `task`.
    #[serde(alias = "model")]
    pub task: String,
    pub base_model_id: String,
    /// `available` or `unavailable`.
    pub status: String,
    pub is_production: bool,
    pub created_at: String,
    /// What the version serves (format, source artifact, and for decision models the questions).
    pub adapter: Value,
    /// Set by a publish: the serving check it ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qualification: Option<Qualification>,
}

/// A model served on Gradiated Cloud, with its production version.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ServedModel {
    pub id: String,
    pub name: String,
    pub base_model_id: Option<String>,
    pub production_version_id: Option<String>,
}

/// A one-hour hidden inference key (`grad_…`) minted for the CLI deploy playground.
#[derive(Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlaygroundCredential {
    pub secret: String,
    pub expires_at: String,
}

impl std::fmt::Debug for PlaygroundCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlaygroundCredential")
            .field("secret", &"[REDACTED]")
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

/// A publish's version, and whether this call created it (`false`: the artifact was already
/// published, and its version is returned, its serving check run again).
#[derive(Debug, Clone, PartialEq)]
pub struct Published {
    pub version: ModelVersion,
    pub created: bool,
}

/// Gradiated Cloud deployments (see the module docs).
#[derive(Clone, Copy)]
pub struct Deployments<'a> {
    pub(crate) c: &'a Client,
    /// grad-server's `/v1/deployments/*` (the CLI's login) instead of the Cloud API's routes.
    pub(crate) via_grad: bool,
}

impl Deployments<'_> {
    /// `GET /api/v1/credentials/current`.
    pub async fn credential(&self) -> Result<CloudCredential> {
        let path = if self.via_grad {
            "/v1/deployments/identity"
        } else {
            "/api/v1/credentials/current"
        };
        self.c.t().json(Req::get(path)).await
    }

    /// List models in a Cloud workspace using an API key.
    #[doc(hidden)]
    pub async fn list_models(&self, workspace_id: &str) -> Result<Vec<ServedModel>> {
        self.list(format!("/api/v1/workspaces/{}/models", seg(workspace_id)))
            .await
    }

    /// List a model's versions using an API key.
    #[doc(hidden)]
    pub async fn list_versions(
        &self,
        workspace_id: &str,
        model: &str,
    ) -> Result<Vec<ModelVersion>> {
        self.list(format!("{}/versions", self.model_path(workspace_id, model)))
            .await
    }

    async fn list<T: serde::de::DeserializeOwned>(&self, path: String) -> Result<Vec<T>> {
        #[derive(Deserialize)]
        struct List<T> {
            data: Vec<T>,
        }
        Ok(self.c.t().json::<List<T>>(Req::get(path)).await?.data)
    }

    /// Read a served model's production version pointer.
    #[doc(hidden)]
    pub async fn model(&self, workspace_id: &str, model: &str) -> Result<ServedModel> {
        self.c
            .t()
            .json(Req::get(self.model_path(workspace_id, model)))
            .await
    }

    /// Read an exact version by name or ID.
    #[doc(hidden)]
    pub async fn version(
        &self,
        workspace_id: &str,
        model: &str,
        version: &str,
    ) -> Result<ModelVersion> {
        self.c
            .t()
            .json(Req::get(format!(
                "{}/versions/{}",
                self.model_path(workspace_id, model),
                seg(version)
            )))
            .await
    }

    fn model_path(&self, workspace_id: &str, model: &str) -> String {
        if self.via_grad {
            format!("/v1/deployments/models/{}", seg(model))
        } else {
            format!(
                "/api/v1/workspaces/{}/models/{}",
                seg(workspace_id),
                seg(model)
            )
        }
    }

    /// `POST /api/v1/workspaces/{workspace}/models/{model}/versions`: publish `artifact`
    /// (`name@version` or `name@latest`) as a version of `model`, creating the model on first
    /// publish. `version` names the version (default: the artifact's version). Publishing an
    /// artifact again returns its existing version.
    pub async fn publish(
        &self,
        workspace_id: &str,
        model: &str,
        artifact: &str,
        version: Option<&str>,
    ) -> Result<Published> {
        let mut body = json!({ "artifact": artifact });
        if let Some(name) = version {
            body["name"] = json!(name);
        }
        let path = if self.via_grad {
            // The workspace is the login's own.
            format!("/v1/deployments/models/{}/versions", seg(model))
        } else {
            format!(
                "/api/v1/workspaces/{}/models/{}/versions",
                seg(workspace_id),
                seg(model)
            )
        };
        let resp = self
            .c
            .t()
            .send(&Req::new(Method::POST, path).json(body))
            .await?;
        let created = resp.status().as_u16() == 201;
        let url = resp.url().to_string();
        let version = resp
            .json::<ModelVersion>()
            .await
            .map_err(|e| Error::Decode {
                method: "POST".into(),
                url,
                message: e.to_string(),
            })?;
        Ok(Published { version, created })
    }

    /// `POST /v1/deployments/playground-credential`: mint a one-hour hidden `grad_` inference
    /// key for the signed-in `grad login` user so the interactive deploy playground can chat
    /// with the deployed model immediately.
    #[doc(hidden)]
    pub async fn playground_credential(&self) -> Result<PlaygroundCredential> {
        self.c
            .t()
            .json(Req::new(
                Method::POST,
                "/v1/deployments/playground-credential",
            ))
            .await
    }

    /// `PUT /api/v1/workspaces/{workspace}/models/{model}/production`: make `version` (its name
    /// or id) the production version. 409: the serving runtime rejected it; 503: no serving
    /// capacity could test it yet (try again).
    pub async fn promote(
        &self,
        workspace_id: &str,
        model: &str,
        version: &str,
    ) -> Result<ServedModel> {
        let path = if self.via_grad {
            format!("/v1/deployments/models/{}/production", seg(model))
        } else {
            format!(
                "/api/v1/workspaces/{}/models/{}/production",
                seg(workspace_id),
                seg(model)
            )
        };
        self.c
            .t()
            .json(Req::new(Method::PUT, path).json(json!({ "version_id": version })))
            .await
    }
}

impl Client {
    /// Gradiated Cloud deployments: publish artifacts as served model versions and promote them.
    pub fn deployments(&self) -> Deployments<'_> {
        Deployments {
            c: self,
            via_grad: false,
        }
    }

    /// The `grad` CLI's deployments with a `grad login` session: grad-server's
    /// `/v1/deployments/*`, which exchange the login for the product. Not for SDK users,
    /// whose API keys call the Cloud API directly ([`Client::deployments`]).
    #[doc(hidden)]
    pub fn deployments_via_grad_server(&self) -> Deployments<'_> {
        Deployments {
            c: self,
            via_grad: true,
        }
    }
}
