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
    Cloud(reqwest::Client, crate::oauth::InferenceAuth, String),
}

/// Validate the destination before reading stdin. A Cloud route can never
/// carry a local file or a local runtime option.
pub(super) enum Route<'a> {
    Local(ModelRef, &'a DownloadArgs),
    Cloud(
        String,
        crate::oauth::InferenceAuth,
        Option<Box<workspace::PrivateModel>>,
    ),
}
impl<'a> Route<'a> {
    pub async fn resolve(
        ctx: &Ctx,
        target: Target,
        raw: &str,
        opts: &'a DownloadArgs,
        resume: bool,
    ) -> CliResult<Self> {
        if target == Target::Local {
            return Ok(Self::Local(
                if resume {
                    model_ref(raw)?
                } else {
                    workspace::local_model(ctx, raw, opts).await?
                },
                opts,
            ));
        }
        target.generation()?;
        if ModelRef::file(raw)?.is_some()
            || opts.engine.is_some()
            || opts.device.is_some()
            || opts.offline
            || opts.context.is_some()
            || opts.quantization.is_some()
            || opts.max_download_gb.is_some()
        {
            return Err(CliError::usage(
                "Local files and runtime options require --local",
            ));
        }
        let base = raw.contains('/').then(|| canonical(raw)).transpose()?;
        let (auth, client) =
            cloud::access(ctx, &grad_sdk::ConfigFile::load(&auth::config_path()?)?)?;
        if let Some(id) = base {
            return Ok(Self::Cloud(id, auth, None));
        }
        let login = matches!(auth, crate::oauth::InferenceAuth::Login(_));
        let model = workspace::PrivateModel::resolve(client, login, raw).await?;
        Ok(Self::Cloud(
            model.artifact.id.clone(),
            auth,
            Some(Box::new(model)),
        ))
    }
    pub fn id(&self) -> &str {
        match self {
            Self::Local(m, _) => m.id(),
            Self::Cloud(id, ..) => id,
        }
    }
    pub fn pinned(&self) -> &str {
        match self {
            Self::Local(m, _) => m.pinned(),
            Self::Cloud(id, ..) => id,
        }
    }
    pub fn binding(&self) -> Option<String> {
        match self {
            Self::Cloud(_, _, Some(model)) => Some(model.binding()),
            _ => None,
        }
    }
    pub async fn run<T>(
        self,
        ctx: &Ctx,
        usage: Usage,
        operation: impl AsyncFnOnce(Connection) -> CliResult<T>,
    ) -> CliResult<T> {
        match self {
            Self::Cloud(id, auth, model) => {
                let address = match model {
                    Some(model) => {
                        ctx.out
                            .note(format!("Cloud · {id} · standard inference pricing"));
                        model.address().await?
                    }
                    None => id,
                };
                operation(Connection::Cloud(cloud::client()?, auth, address)).await
            }
            Self::Local(model, opts) => {
                let spec = native::prepare(ctx, &model, opts, usage).await?;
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
    pub fn address(&self) -> Value {
        match self {
            Self::Local(_, key) | Self::Cloud(_, _, key) => json!(key),
        }
    }

    pub fn client(&self) -> &reqwest::Client {
        match self {
            Self::Local(http, _) | Self::Cloud(http, ..) => http,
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
            Self::Cloud(_, auth, _) => Some(auth.token().await?),
        })
    }
    pub async fn complete(&self, model: &str, mut body: Value) -> CliResult<Answer> {
        body["model"] = self.address();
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
            Self::Cloud(http, auth, key) => (http, playground::Surface::Cloud(auth), key),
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
