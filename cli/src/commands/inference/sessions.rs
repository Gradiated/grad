use super::*;
use crate::{
    cli::{ChatArgs, CodingAgent},
    native::{self, assets, history::Session},
    tui::playground,
};
use grad_sdk::config::DEFAULT_BASE_URL;
use serde_json::{json, Value};
use std::path::PathBuf;

pub(super) fn model_ref(id: &str) -> CliResult<String> {
    if id.ends_with(".gguf") || id.ends_with(".grad.tar.gz") {
        return Ok(native::file_id(std::path::Path::new(id))?
            .to_string_lossy()
            .into_owned());
    }
    canonical(id)
}
pub async fn serve(
    ctx: &Ctx,
    path: PathBuf,
    port: u16,
    detach: bool,
    download: DownloadArgs,
) -> CliResult {
    if path.is_dir() {
        return Err(CliError::usage(
            "Expected a model ID, GGUF or local bundle file",
        ));
    }
    if port == 0 {
        return Err(CliError::usage("Specify a nonzero port"));
    }
    let model = model_ref(&path.to_string_lossy())?;
    let spec = assets::prepare(ctx, &model, &download, assets::Usage::Text).await?;
    let owner = (!detach).then(std::process::id);
    let _lease = owner.map(|_| native::Lease(model.clone()));
    native::load(spec.clone(), Some(port), owner).await?;
    let endpoint = format!("http://127.0.0.1:{port}");
    ctx.out
        .line(format!("Serving {model} ({}) on {endpoint}/v1", spec.quant));
    ctx.out.done(&json!({"model":model,"endpoint":endpoint,"detached":detach,"quantization":spec.quant,"context":spec.context}))?;
    if !detach {
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
            if !native::running(&model).await? {
                break;
            }
        }
    }
    Ok(())
}
pub(super) async fn complete(
    http: reqwest::Client,
    base: &str,
    token: Option<&str>,
    body: Value,
) -> CliResult<Value> {
    if let Some(key) = token {
        return cloud::chat(&http, base, key, body).await;
    }
    let request = http.post(format!("{base}/v1/chat/completions")).json(&body);
    let response = request.send().await.map_err(native::err)?;
    if !response.status().is_success() {
        return Err(native::err(format!(
            "Generation failed ({})",
            response.status()
        )));
    }
    response.json().await.map_err(native::err)
}

async fn connect(
    ctx: &Ctx,
    target: Target,
    model: &str,
    opts: &DownloadArgs,
    usage: assets::Usage,
) -> CliResult<(reqwest::Client, &'static str, Option<cloud::Credentials>)> {
    if target == Target::Cloud {
        if std::path::Path::new(model).is_absolute()
            || opts.offline
            || opts.context.is_some()
            || opts.quantization.is_some()
            || opts.max_download_gb.is_some()
        {
            return Err(CliError::usage(
                "Local files and runtime options require --local",
            ));
        }
        let auth = cloud::credentials(ctx, &grad_sdk::ConfigFile::load(&auth::config_path()?)?)?;
        Ok((cloud::client()?, DEFAULT_BASE_URL, Some(auth)))
    } else {
        native::load(
            assets::prepare(ctx, model, opts, usage).await?,
            None,
            Some(std::process::id()),
        )
        .await?;
        Ok((native::client()?, native::BASE, None))
    }
}
pub async fn chat(ctx: &Ctx, args: ChatArgs) -> CliResult {
    if args.list {
        return native::history::list(ctx, args.search);
    }
    let target = target::current(ctx, &args.target)?.generation()?;
    let mut session = if let Some(id) = args.resume {
        let session = Session::load(&id, target.name())?;
        if session.target != target.name() {
            return Err(CliError::usage(format!(
                "Resume this chat with --{} to keep its messages on the original target.",
                session.target
            )));
        }
        session
    } else {
        Session::new(
            model_ref(
                args.model
                    .as_deref()
                    .ok_or_else(|| CliError::usage("Provide a model or use --resume"))?,
            )?,
            target.name(),
        )?
    };
    let prompt = if !std::io::stdin().is_terminal()
        || ctx.global.is_non_interactive()
        || !std::io::stdout().is_terminal()
    {
        if std::io::stdin().is_terminal() {
            return Err(CliError::usage(
                "Pipe a UTF-8 message to stdin for non-interactive chat.",
            ));
        }
        Some(read_prompt(None).await?)
    } else {
        None
    };
    let id = session.model.clone();
    let _lease = (target == Target::Local).then(|| native::Lease(id.clone()));
    let (http, base, auth) = connect(ctx, target, &id, &args.download, assets::Usage::Text).await?;
    let (key, oauth) = match auth {
        Some(cloud::Credentials::Login(session)) => (None, Some(session)),
        Some(cloud::Credentials::ApiKey(key)) => (Some(key), None),
        None => (None, None),
    };
    if let Some(prompt) = prompt {
        session
            .messages
            .push(json!({"role":"user","content":prompt}));
        let token = match oauth {
            Some(login) => Some(login.token().await?),
            None => key,
        };
        let answer = complete(
            http,
            base,
            token.as_deref(),
            json!({"model":id,"messages":session.messages,"max_tokens":1024,"stream":false}),
        )
        .await?;
        let text = answer["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| native::err("Missing response text"))?;
        session
            .messages
            .push(json!({"role":"assistant","content":text}));
        if !args.ephemeral {
            session.save(&session.messages)?
        }
        ctx.out.line(text);
        return ctx.out.done(&json!({"id":(!args.ephemeral).then_some(session.id),"model":id,"text":text,"usage":answer["usage"]}));
    }
    let cfg = playground::PlaygroundConfig {
        served: id.clone(),
        call_as: id.clone(),
        version: target.name().into(),
        status: "ready".into(),
        artifact_id: id.clone(),
        format: "chat".into(),
        base_model: id,
        endpoint: format!("{base}/v1/chat/completions"),
        chat_template_kwargs: Some(json!({"enable_thinking":false})),
        auth_is_api_key: key.is_some(),
        auth_token: key,
        curl: String::new(),
        python: String::new(),
    };
    playground::run_session(cfg, oauth, http, (!args.ephemeral).then_some(session)).await
}

pub async fn launch(
    ctx: &Ctx,
    agent: CodingAgent,
    model: String,
    target: TargetArgs,
    download: DownloadArgs,
    args: Vec<String>,
) -> CliResult {
    let model = model_ref(&model)?;
    let target = target::current(ctx, &target)?.generation()?;
    let _lease = (target == Target::Local).then(|| native::Lease(model.clone()));
    let (http, base, credentials) =
        connect(ctx, target, &model, &download, assets::Usage::Agent).await?;
    let connection = native::bridge(
        http,
        base,
        &model,
        credentials.map(|c| match c {
            cloud::Credentials::Login(l) => native::Token::Login(l),
            cloud::Credentials::ApiKey(k) => native::Token::Key(k),
        }),
    )
    .await?;
    let url = &connection.url;
    let key = &connection.key;
    let mut cmd = match agent {
        CodingAgent::Codex => {
            let mut cmd = tokio::process::Command::new("codex");
            cmd.env("GRAD_SESSION_TOKEN",key).args(["-c","model_provider=\"grad\"","-c",&format!("model_providers.grad={{ name = \"Grad\", base_url = \"{url}/v1\", env_key = \"GRAD_SESSION_TOKEN\", wire_api = \"responses\" }}"),"--model",&model]);
            cmd
        }
        CodingAgent::Claude => {
            let mut cmd = tokio::process::Command::new("claude");
            cmd.env_remove("ANTHROPIC_API_KEY")
                .env("ANTHROPIC_AUTH_TOKEN", key)
                .env("ANTHROPIC_BASE_URL", url)
                .arg("--model")
                .arg(&model);
            for k in [
                "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                "ANTHROPIC_DEFAULT_OPUS_MODEL",
                "ANTHROPIC_DEFAULT_SONNET_MODEL",
            ] {
                cmd.env(k, &model);
            }
            cmd
        }
        CodingAgent::Opencode => {
            let mut cmd = tokio::process::Command::new("opencode");
            let config = json!({"provider":{"grad":{"npm":"@ai-sdk/openai-compatible","name":"Grad","options":{"baseURL":format!("{url}/v1"),"apiKey":key},"models":{(model.clone()):{"name":model}}}}});
            cmd.env("OPENCODE_CONFIG_CONTENT", config.to_string())
                .args(["--model", &format!("grad/{model}")]);
            cmd
        }
    };
    cmd.env_remove(grad_sdk::config::ENV_API_KEY)
        .env_remove(grad_sdk::config::ENV_API_KEY_ALT)
        .env_remove("GRADIATED_TOKEN");
    let status = cmd.args(args).kill_on_drop(true).status().await?;
    if !status.success() {
        return Err(CliError::silent_exit(status.code().unwrap_or(1)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn piped_cloud_chat_uses_standard_options_and_auth_errors() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let router = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|axum::Json(body): axum::Json<Value>| async move {
                assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
                axum::http::StatusCode::FORBIDDEN
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let err = complete(
            cloud::client().unwrap(),
            &base,
            Some("fixture"),
            json!({"model":"fixture","messages":[]}),
        )
        .await
        .unwrap_err();
        server.abort();
        assert_eq!(err.code, "inference_auth");
    }
}
