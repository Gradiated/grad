//! Commands share a scoped connection. Only the Cloud transport can acquire
//! credentials. A local session owns its worker until the operation completes.
use super::*;
use crate::{
    native::{self, history::Session},
    tui::playground,
};
use grad_sdk::config::DEFAULT_BASE_URL;
use serde_json::Value;

#[derive(Clone)]
pub(super) enum Connection {
    Local(reqwest::Client, String),
    Cloud(reqwest::Client, crate::oauth::InferenceAuth),
}

/// Validate the destination before reading stdin. A Cloud route can never
/// carry a local file or a local runtime option.
pub(super) enum Route<'a> {
    Local(&'a ModelRef, &'a DownloadArgs),
    Cloud,
}
impl<'a> Route<'a> {
    pub fn resolve(target: Target, model: &'a ModelRef, opts: &'a DownloadArgs) -> CliResult<Self> {
        match target {
            Target::Local => Ok(Self::Local(model, opts)),
            Target::Cloud
                if matches!(model, ModelRef::Catalog(_))
                    && opts.engine.is_none()
                    && opts.device.is_none()
                    && !opts.offline
                    && opts.context.is_none()
                    && opts.quantization.is_none()
                    && opts.max_download_gb.is_none() =>
            {
                Ok(Self::Cloud)
            }
            Target::Cloud => Err(CliError::usage(
                "Local files, trained models and runtime options require --local",
            )),
            Target::Server => Err(CliError::usage(
                "Server profiles require --local or --cloud",
            )),
        }
    }

    pub async fn run<T>(
        self,
        ctx: &Ctx,
        usage: Usage,
        operation: impl AsyncFnOnce(Connection) -> CliResult<T>,
    ) -> CliResult<T> {
        match self {
            Self::Cloud => {
                let auth =
                    cloud::credentials(ctx, &grad_sdk::ConfigFile::load(&auth::config_path()?)?)?;
                operation(Connection::Cloud(cloud::client()?, auth)).await
            }
            Self::Local(model, opts) => {
                let spec = native::prepare(ctx, model, opts, usage).await?;
                let access = native::Access::Session {
                    owner: std::process::id(),
                };
                native::with_worker(
                    ctx,
                    spec,
                    access,
                    operation(Connection::Local(
                        native::client()?,
                        model.pinned().to_owned(),
                    )),
                )
                .await
            }
        }
    }
}

impl Connection {
    pub fn address(&self, requested: &str) -> Value {
        match self {
            Self::Local(_, key) => json!(key),
            Self::Cloud(..) => json!(requested),
        }
    }

    pub fn client(&self) -> &reqwest::Client {
        match self {
            Self::Local(http, _) | Self::Cloud(http, _) => http,
        }
    }
    pub fn base(&self) -> &'static str {
        match self {
            Self::Local(..) => native::BASE,
            Self::Cloud(..) => DEFAULT_BASE_URL,
        }
    }
    pub async fn token(&self) -> CliResult<Option<String>> {
        Ok(match self {
            Self::Local(..) => None,
            Self::Cloud(_, auth) => Some(auth.token().await?),
        })
    }
    pub async fn complete(&self, model: &str, mut body: Value) -> CliResult<Answer> {
        body["model"] = self.address(model);
        body["stream"] = json!(false);
        let (target, result) = if let Some(token) = self.token().await? {
            (
                Target::Cloud,
                cloud::chat(self.client(), self.base(), &token, body).await?,
            )
        } else {
            let res = self
                .client()
                .post(format!("{}/v1/chat/completions", self.base()))
                .json(&body)
                .send()
                .await
                .map_err(native::err)?;
            if !res.status().is_success() {
                return Err(native::err(format!("Generation failed ({})", res.status())));
            }
            (
                Target::Local,
                res.json::<Value>().await.map_err(native::err)?,
            )
        };
        let first = &result["choices"][0];
        let text = first["message"]["content"]
            .as_str()
            .ok_or_else(|| CliError::general("inference_response", "Missing response text"))?;
        Ok(Answer {
            model: model.into(),
            target,
            text: text.into(),
            usage: result["usage"].clone(),
            finish_reason: first["finish_reason"].as_str().map(str::to_owned),
        })
    }

    pub async fn interactive(self, id: &str, session: Option<Session>) -> CliResult {
        let endpoint = format!("{}/v1/chat/completions", self.base());
        let (http, surface, call_as) = match self {
            Self::Local(http, key) => (http, playground::Surface::Local, key),
            Self::Cloud(http, auth) => (http, playground::Surface::Cloud(auth), id.into()),
        };
        let cfg = playground::PlaygroundConfig {
            served: id.into(),
            call_as,
            surface,
            endpoint,
            chat_template_kwargs: Some(json!({"enable_thinking":false})),
        };
        playground::run_session(cfg, http, session).await
    }
}
