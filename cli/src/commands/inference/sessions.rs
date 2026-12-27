use super::*;
use crate::{
    cli::{ChatArgs, CodingAgent},
    native::{self, history::Session},
};
use std::path::PathBuf;

pub async fn serve(
    ctx: &Ctx,
    path: PathBuf,
    port: u16,
    detach: bool,
    download: DownloadArgs,
) -> CliResult {
    // Existing bundle clients require the Python server and its "local" alias.
    let raw = path
        .to_str()
        .ok_or_else(|| CliError::usage("Model paths must be UTF-8"))?;
    let native_options = detach
        || download.engine.is_some()
        || download.device.is_some()
        || download.context.is_some()
        || download.quantization.is_some();
    if raw.ends_with(".tar.gz") && !(raw.ends_with(".grad.tar.gz") && native_options) {
        if native_options || download.max_download_gb.is_some() {
            return Err(CliError::usage(
                "These options require a catalog model, GGUF or native Grad bundle",
            ));
        }
        return crate::direct::run(
            ctx,
            json!({"action":"serve","bundle":path,"port":port,"offline":download.offline}),
        )
        .await;
    }
    if raw.ends_with(".grad.tar.gz") && !path.is_file() {
        return Err(CliError::usage(format!("Bundle file not found: {raw}")));
    }
    if path.is_dir() && (raw.contains('/') || matches!(raw, "." | "..")) {
        return Err(CliError::usage(
            "Expected a model ID, GGUF or local bundle file",
        ));
    }
    if port == 0 {
        return Err(CliError::usage("Specify a nonzero port"));
    }
    let source = workspace::local_model(ctx, raw, &download).await?;
    let model = source.id();
    let spec = native::prepare(ctx, &source, &download, Usage::Serve).await?;
    let access = native::Access::Serve {
        port,
        named: model != source.pinned(),
        owner: (!detach).then(std::process::id),
    };
    let execution = spec.execution;
    let quant = spec.quant.clone();
    let context = spec.context;
    let version = spec.version.clone();
    let base = spec.base.clone();
    let serve = async {
        let endpoint = format!("http://127.0.0.1:{port}");
        ctx.out
            .line(format!("Serving {model} ({quant}) on {endpoint}/v1"));
        ctx.out.done(&json!({
            "model":model,"version":version,"base_model":base, "endpoint":endpoint, "detached":detach,
            "engine":execution.engine(),"device":execution.device(),"quantization":quant, "context":context
        }))?;
        if !detach {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                if !native::running(model).await? {
                    break;
                }
            }
        }
        Ok(())
    };
    native::with_worker(ctx, spec, access, serve).await
}

pub async fn chat(ctx: &Ctx, args: ChatArgs) -> CliResult {
    if args.list {
        return native::history::list(ctx, args.search);
    }
    let target = target::current(ctx, &args.target)?.generation()?;
    let saved = args
        .resume
        .as_deref()
        .map(|id| Session::load(id, target.name()))
        .transpose()?;
    if let Some(session) = &saved {
        if session.target != target.name() {
            return Err(CliError::usage(format!(
                "Resume this chat with --{} to keep its messages on the original target.",
                session.target
            )));
        }
    }
    let raw = saved
        .as_ref()
        .map(|s| s.model.as_str())
        .or(args.model.as_deref())
        .ok_or_else(|| CliError::usage("Provide a model or use --resume"))?;
    let route = Route::resolve(ctx, target, raw, &args.download, saved.is_some()).await?;
    let mut session = match saved {
        Some(s) => {
            if s.binding != route.binding() || s.model != route.pinned() {
                return Err(CliError::usage("This chat is pinned to a different workspace or model version. Restore the original profile to resume."));
            }
            s
        }
        None => {
            let mut session = Session::new(route.pinned().to_owned(), target.name())?;
            session.binding = route.binding();
            session
        }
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

    let id = route.id().to_owned();
    route
        .run(ctx, Usage::Text, async |connection| {
            let Some(prompt) = prompt else {
                return connection
                    .interactive(&id, (!args.ephemeral).then_some(session))
                    .await;
            };
            session
                .messages
                .push(json!({"role":"user","content":prompt}));
            let body = json!({"messages":session.messages,"max_tokens":1024});
            let answer = connection.complete(&id, body).await?;
            session
                .messages
                .push(json!({"role":"assistant","content":answer.text}));
            if !args.ephemeral {
                session.save(&session.messages)?;
            }
            ctx.out.line(&answer.text);
            ctx.out.done(&json!({
                "id":(!args.ephemeral).then_some(session.id), "model":id, "version":session.model,
                "text":answer.text, "usage":answer.usage
            }))
        })
        .await
}

pub async fn launch(
    ctx: &Ctx,
    agent: CodingAgent,
    model: String,
    target: ComputeArgs,
    download: DownloadArgs,
    args: Vec<String>,
) -> CliResult {
    let target = target::current(ctx, &target)?.generation()?;
    let route = Route::resolve(ctx, target, &model, &download, false).await?;
    let id = route.id().to_owned();
    route
        .run(ctx, Usage::Agent, async |client| {
            let bridge = bridge::bridge(client, &id).await?;
            run_agent(ctx, agent, &id, &bridge, args).await
        })
        .await
}

async fn run_agent(
    ctx: &Ctx,
    agent: CodingAgent,
    model: &str,
    connection: &bridge::Bridge,
    args: Vec<String>,
) -> CliResult {
    let url = &connection.url;
    let key = &connection.key;
    let mut cmd = match agent {
        CodingAgent::Codex => {
            let mut cmd = tokio::process::Command::new("codex");
            let provider = format!(
                r#"model_providers.grad={{ name = "Grad", base_url = "{url}/v1", env_key = "GRAD_SESSION_TOKEN", wire_api = "responses" }}"#
            );
            cmd.env("GRAD_SESSION_TOKEN", key).args([
                "-c",
                r#"model_provider="grad""#,
                "-c",
                &provider,
                "--model",
                model,
            ]);
            cmd
        }
        CodingAgent::Claude => {
            let mut cmd = tokio::process::Command::new("claude");
            cmd.env_remove("ANTHROPIC_API_KEY")
                .env("ANTHROPIC_AUTH_TOKEN", key)
                .env("ANTHROPIC_BASE_URL", url)
                .arg("--model")
                .arg(model);
            for k in [
                "ANTHROPIC_DEFAULT_HAIKU_MODEL",
                "ANTHROPIC_DEFAULT_OPUS_MODEL",
                "ANTHROPIC_DEFAULT_SONNET_MODEL",
            ] {
                cmd.env(k, model);
            }
            cmd
        }
        CodingAgent::Opencode => {
            let mut cmd = tokio::process::Command::new("opencode");
            let config = json!({"provider":{"grad":{
                "npm":"@ai-sdk/openai-compatible", "name":"Grad",
                "options":{"baseURL":format!("{url}/v1"),"apiKey":key},
                "models":{(model):{"name":model}}
            }}});
            cmd.env("OPENCODE_CONFIG_CONTENT", config.to_string())
                .args(["--model", &format!("grad/{model}")]);
            cmd
        }
    };
    cmd.env_remove(grad_sdk::config::ENV_API_KEY)
        .env_remove(grad_sdk::config::ENV_API_KEY_ALT)
        .env_remove("GRADIATED_TOKEN");
    let status = ctx.run_foreground(cmd.args(args)).await?;
    if !status.success() {
        #[cfg(unix)]
        if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(&status) {
            return Err(CliError::silent_exit(128 + signal));
        }
        return Err(CliError::silent_exit(status.code().unwrap_or(1)));
    }
    Ok(())
}
