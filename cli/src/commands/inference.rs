//! One-shot text generation. Local runs never construct an authenticated client.
use super::{auth, data, Ctx};
use crate::cli::{DownloadArgs, InferArgs, InferenceTarget, ModelsCmd, TargetArgs};
use crate::output::{CliError, CliResult};
use grad_sdk::{
    config::{self, DEFAULT_BASE_URL, DEFAULT_PROFILE},
    ConfigFile,
};
use serde_json::{json, Value};
use std::io::{IsTerminal, Read};

fn key_present(ctx: &Ctx) -> bool {
    ctx.global.api_key.is_some()
        || [config::ENV_API_KEY, config::ENV_API_KEY_ALT]
            .iter()
            .any(|k| std::env::var(k).is_ok_and(|v| !v.trim().is_empty()))
}

fn choice(
    ctx: &Ctx,
    args: &TargetArgs,
    file: &ConfigFile,
) -> CliResult<(&'static str, &'static str)> {
    if args.local {
        return Ok(("local", "flag"));
    }
    if args.cloud {
        return Ok(("cloud", "flag"));
    }
    if let Some(name) = ctx.global.profile.as_deref() {
        let profile = file
            .profiles
            .get(name)
            .ok_or_else(|| CliError::usage("Unknown profile. Use --local or grad login."))?;
        if profile
            .base_url
            .as_deref()
            .unwrap_or(DEFAULT_BASE_URL)
            .trim_end_matches('/')
            != DEFAULT_BASE_URL
        {
            return Err(CliError::usage("This server profile does not support direct inference. Use --local for the direct runtime."));
        }
        return Ok(("cloud", "profile"));
    }
    if ctx.global.base_url.is_some()
        || std::env::var(config::ENV_BASE_URL).is_ok_and(|u| !u.is_empty())
    {
        if ctx.client_sync()?.base_url().trim_end_matches('/') != DEFAULT_BASE_URL {
            return Err(CliError::usage(
                "Inference requires a Cloud endpoint or --local",
            ));
        }
        return Ok(("cloud", "endpoint"));
    }
    match file.extra.get("inference_target").and_then(Value::as_str) {
        Some("local") => return Ok(("local", "saved")),
        Some("cloud") => return Ok(("cloud", "saved")),
        Some(_) => {
            return Err(CliError::usage(
                "Invalid saved target. Run grad target local or grad target cloud.",
            ))
        }
        None => {}
    }
    if key_present(ctx) {
        return Ok(("cloud", "api_key"));
    }
    if file.profiles.get(DEFAULT_PROFILE).is_some_and(|p| {
        p.has_credentials() && p.base_url.as_deref().unwrap_or(DEFAULT_BASE_URL) == DEFAULT_BASE_URL
    }) {
        return Ok(("cloud", "login"));
    }
    Ok(("local", "default"))
}

pub fn target(ctx: &Ctx, selected: Option<InferenceTarget>) -> CliResult {
    let path = auth::config_path()?;
    let _lock = selected.map(|_| ConfigFile::lock(&path)).transpose()?;
    let mut file = ConfigFile::load(&path)?;
    if let Some(t) = selected {
        let name = match t {
            InferenceTarget::Local => "local",
            InferenceTarget::Cloud => {
                let cloud = cloud_context(ctx, &file)?;
                let (client, login) = cloud.client_with_login()?;
                if login.is_none() && client.resolved_config().api_key.is_none() {
                    return Err(login_required());
                }
                "cloud"
            }
        };
        file.extra.insert("inference_target".into(), json!(name));
        file.save(&path)?;
    }
    let (target, source) = choice(ctx, &TargetArgs::default(), &file)?;
    ctx.out.line(format!("{target} ({source})"));
    ctx.out
        .done(&json!({"target":target,"source":source,"saved":file.extra.get("inference_target")}))
}

fn catalog() -> Vec<Value> {
    grad_core::inference_models()
}

fn canonical(id: &str) -> CliResult<String> {
    let id = id.trim().to_ascii_lowercase();
    if !catalog().iter().any(|m| m["id"] == id) {
        return Err(CliError::general(
            "unknown_model",
            format!("Unsupported inference model '{id}'"),
        )
        .hint("Run grad models list --local"));
    }
    Ok(id)
}

pub fn inspect(
    ctx: &Ctx,
    args: &TargetArgs,
    id: Option<String>,
    query: Option<String>,
    recipe: Option<String>,
) -> CliResult {
    let file = ConfigFile::load(&auth::config_path()?)?;
    let (target, _) = choice(ctx, args, &file)?;
    let id = id.as_deref().map(canonical).transpose()?;
    let mut rows = Vec::new();
    for m in catalog() {
        let name = m["id"].as_str().unwrap();
        if id.as_ref().is_some_and(|s| s != name)
            || query
                .as_ref()
                .is_some_and(|q| !name.contains(&q.to_ascii_lowercase()))
            || recipe.as_ref().is_some_and(|r| {
                !m["recipes"]
                    .as_array()
                    .is_some_and(|v| v.contains(&json!(r)))
            })
        {
            continue;
        }
        let limit = if target == "cloud" {
            32768
        } else {
            m["max_context_tokens"].as_u64().unwrap_or_default()
        };
        let installed = crate::local::data_dir()?
            .join("inference")
            .join(name)
            .join("current.json")
            .is_file();
        ctx.out.line(format!(
            "{name}  {target}  context {limit}{}",
            if installed && target == "local" {
                "  cached"
            } else {
                ""
            }
        ));
        rows.push(json!({
            "id":name, "target":target, "max_context_tokens":limit,
            "cached_locally":installed, "operations":["infer"],
            "streaming":false, "modalities":["text"],
            "estimated_weights_gb":m["profile"]["weights_gb"]
        }));
    }
    if id.is_some() {
        ctx.out.done(
            &rows
                .first()
                .ok_or_else(|| CliError::usage("No matching model"))?,
        )
    } else {
        ctx.out.done(&rows)
    }
}

// Keep existing training catalog calls for configured servers and recipe queries.
fn direct_catalog(ctx: &Ctx) -> CliResult<bool> {
    if ctx.global.profile.is_some()
        || ctx.global.base_url.is_some()
        || std::env::var_os(config::ENV_BASE_URL).is_some()
    {
        return Ok(false);
    }
    let file = ConfigFile::load(&auth::config_path()?)?;
    if file.extra.get("inference_target").is_none()
        && (file.default_profile.is_some() || file.profiles.contains_key(DEFAULT_PROFILE))
    {
        return Ok(false);
    }
    Ok(choice(ctx, &TargetArgs::default(), &file)?.0 == "local")
}

pub async fn models(ctx: &Ctx, a: ModelsCmd) -> CliResult {
    match a {
        ModelsCmd::List { target, recipe }
            if target.local || target.cloud || (recipe.is_none() && direct_catalog(ctx)?) =>
        {
            inspect(ctx, &target, None, None, recipe)
        }
        ModelsCmd::Get { target, model }
            if target.local
                || target.cloud
                || (canonical(&model).is_ok() && direct_catalog(ctx)?) =>
        {
            inspect(ctx, &target, Some(model), None, None)
        }
        ModelsCmd::Search { query } => {
            inspect(ctx, &TargetArgs::default(), None, Some(query), None)
        }
        ModelsCmd::Pull { model, download } => {
            local(
                ctx,
                json!({"action":"pull","model":canonical(&model)?}),
                Some(download),
            )
            .await
        }
        ModelsCmd::Recommend {} => local(ctx, json!({"action":"recommend"}), None).await,
        ModelsCmd::Remove { model, yes } => {
            local(
                ctx,
                json!({"action":"remove","model":canonical(&model)?,"yes":yes}),
                None,
            )
            .await
        }
        ModelsCmd::Prune { yes } => local(ctx, json!({"action":"prune","yes":yes}), None).await,
        ModelsCmd::Get { model, .. } => data::get_model(ctx, model.to_ascii_lowercase()).await,
        ModelsCmd::List { recipe, .. } => data::list_models(ctx, recipe).await,
    }
}

fn login_required() -> CliError {
    CliError::general(
        "inference_auth",
        "Cloud inference requires credentials with inference access",
    )
    .hint("Run grad login or set GRADIATED_API_KEY")
}

fn cloud_context(ctx: &Ctx, file: &ConfigFile) -> CliResult<Ctx> {
    let mut global = ctx.global.clone();
    if global.profile.is_none() && file.profiles.contains_key(DEFAULT_PROFILE) && !key_present(ctx)
    {
        global.profile = Some(DEFAULT_PROFILE.into());
    }
    let cloud = Ctx::new(global, crate::output::Out::new(ctx.out.json));
    if cloud.client_sync()?.base_url().trim_end_matches('/') != DEFAULT_BASE_URL {
        return Err(CliError::usage("Refusing to send Cloud inference to a non-Cloud endpoint. Check your profile and GRADIATED_BASE_URL."));
    }
    Ok(cloud)
}

async fn cloud(
    ctx: &Ctx,
    file: &ConfigFile,
    model: &str,
    prompt: &str,
    max: u32,
    temp: f64,
) -> CliResult {
    let cloud = cloud_context(ctx, file)?;
    let (client, login) = cloud.client_with_login()?;
    if client.base_url().trim_end_matches('/') != DEFAULT_BASE_URL {
        return Err(CliError::usage(
            "The selected endpoint changed. Verify the Cloud profile.",
        ));
    }
    let token = match login {
        Some(binding) if binding.request_inference => {
            std::sync::Arc::new(crate::oauth::InferenceSession::new(
                cloud.global.clone(),
                binding,
            ))
            .token()
            .await?
        }
        Some(_) => return Err(login_required()),
        None => client
            .resolved_config()
            .api_key
            .clone()
            .ok_or_else(login_required)?,
    };
    let result = complete(DEFAULT_BASE_URL, &token, model, prompt, max, temp).await?;
    ctx.out.line(result["text"].as_str().unwrap_or_default());
    ctx.out.done(&result)
}

async fn complete(
    endpoint: &str,
    token: &str,
    model: &str,
    prompt: &str,
    max: u32,
    temp: f64,
) -> CliResult<Value> {
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .timeout(std::time::Duration::from_secs(180))
        .build()
        .map_err(|_| CliError::general("cloud_client", "Cannot initialize inference client"))?;
    let payload = json!({
        "model": model,
        "messages": [{"role":"user","content":prompt}],
        "temperature":temp, "max_tokens":max, "stream":false,
        "chat_template_kwargs":{"enable_thinking":false}
    });
    let resp = http
        .post(format!("{endpoint}/v1/chat/completions"))
        .bearer_auth(token)
        .json(&payload)
        .send()
        .await
        .map_err(|_| {
            CliError::general(
                "inference_transport",
                "Cloud response unavailable. Usage unknown. Request was not retried.",
            )
        })?;
    if matches!(resp.status().as_u16(), 401 | 403) {
        return Err(login_required());
    }
    if !resp.status().is_success() {
        return Err(CliError::general(
            "inference_http",
            format!("Cloud inference returned {}", resp.status()),
        ));
    }
    let invalid = || CliError::general("inference_response", "Invalid Cloud chat response");
    let result: Value = resp.json().await.map_err(|_| invalid())?;
    let first = &result["choices"][0];
    let text = first["message"]["content"].as_str().ok_or_else(invalid)?;
    Ok(json!({
        "target":"cloud","model":model,"text":text,
        "usage":result["usage"],"finish_reason":first["finish_reason"]
    }))
}

pub async fn infer(ctx: &Ctx, args: InferArgs) -> CliResult {
    let model = canonical(&args.model)?;
    if !(0.0..=2.0).contains(&args.temperature) {
        return Err(CliError::usage("Temperature must be between 0 and 2"));
    }
    let file = ConfigFile::load(&auth::config_path()?)?;
    let (target, _) = choice(ctx, &args.target, &file)?;
    if target == "cloud" && (args.download.offline || args.download.max_download_gb.is_some()) {
        return Err(CliError::usage("Local download options require --local"));
    }
    let prompt = match args.prompt {
        Some(p) => p,
        None if std::io::stdin().is_terminal() => {
            return Err(CliError::usage(
                "Provide a prompt argument or pipe UTF-8 text to stdin",
            ))
        }
        None => {
            let mut p = String::new();
            std::io::stdin().take(4_194_305).read_to_string(&mut p)?;
            p
        }
    };
    if prompt.trim().is_empty() || prompt.len() > 4_194_304 {
        return Err(CliError::usage("Provide a non-empty prompt up to 4 MiB"));
    }
    if target == "cloud" {
        return cloud(
            ctx,
            &file,
            &model,
            &prompt,
            args.max_tokens,
            args.temperature,
        )
        .await;
    }
    let request = json!({
        "action":"infer","model":model,"prompt":prompt,
        "max_tokens":args.max_tokens,"temperature":args.temperature
    });
    local(ctx, request, Some(args.download)).await
}

async fn local(ctx: &Ctx, mut req: Value, download: Option<DownloadArgs>) -> CliResult {
    if let Some(d) = download {
        if d.max_download_gb.is_some_and(|n| !n.is_finite() || n < 0.) {
            return Err(CliError::usage("--max-download-gb must be nonnegative"));
        }
        req["offline"] = json!(d.offline);
        req["max_download_gb"] = json!(d.max_download_gb);
    }
    let mut estimates = json!({});
    for model in catalog() {
        let id = model["id"].as_str().unwrap();
        let billions = model["param_billions"]
            .as_f64()
            .expect("catalog parameter count");
        estimates[id] = json!(billions);
    }
    req["estimates"] = estimates;
    req["cache"] = json!(crate::local::data_dir()?.join("inference"));
    req["progress"] = json!(
        if ctx.global.plain && !ctx.out.json && !ctx.global.non_interactive {
            "plain"
        } else if ctx.global.is_non_interactive()
            || !std::io::stdout().is_terminal()
            || !std::io::stderr().is_terminal()
        {
            "json"
        } else {
            "tty"
        }
    );
    let runtime = if matches!(req["action"].as_str(), Some("remove" | "prune")) {
        req["device"] = json!("cpu");
        grad_runtime::Runtime::Preview
    } else {
        grad_runtime::Runtime::Standard
    };
    let result = crate::direct::invoke(ctx, &req, runtime)
        .await?
        .ok_or_else(|| CliError::general("runtime_output", "Missing inference result"))?;
    if let Some(code) = result["error"].as_str() {
        return Err(CliError::general(
            code,
            result["message"]
                .as_str()
                .unwrap_or("Local inference failed"),
        ));
    }
    ctx.out.line(
        result["text"]
            .as_str()
            .or_else(|| result["summary"].as_str())
            .unwrap_or_default(),
    );
    ctx.out.done(&result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn cloud_request_and_response_use_one_shot_contract() {
        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", server.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let (mut stream, _) = server.accept().await.unwrap();
            let mut buf = Vec::new();
            loop {
                assert!(stream.read_buf(&mut buf).await.unwrap() > 0);
                if let Some((headers, body)) = String::from_utf8_lossy(&buf).split_once("\r\n\r\n")
                {
                    if let Ok(v) = serde_json::from_str::<Value>(body) {
                        assert!(headers.starts_with("POST /v1/chat/completions "));
                        assert!(headers
                            .to_ascii_lowercase()
                            .contains("authorization: bearer fixture"));
                        assert_eq!(v["messages"][0]["content"], "Hello");
                        assert_eq!(v["max_tokens"], 32);
                        assert_eq!(v["stream"], false);
                        break;
                    }
                }
            }
            let body = r#"{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}],"usage":{"total_tokens":12}}"#;
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
        });
        let result = complete(&endpoint, "fixture", "qwen/qwen3.5-0.8b", "Hello", 32, 0.)
            .await
            .unwrap();
        task.await.unwrap();
        assert_eq!(result["text"], "hi");
        assert_eq!(result["usage"]["total_tokens"], 12);
        assert_eq!(result["target"], "cloud");
    }
}
