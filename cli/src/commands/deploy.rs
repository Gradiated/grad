//! `grad deploy`: publish an artifact on Gradiated Cloud as a version of a served model, wait
//! until serving has loaded and tested it, promote it, and print how to call it.
//!
//! The routes are the console's Deploy (see grad_sdk::deploy). Publishing is idempotent (the
//! same artifact returns its version and tests it again), so waiting re-publishes while the
//! check is `pending`, then promotes, retrying while no serving capacity could test it (503).

use std::time::{Duration, Instant};

use grad_sdk::{Artifact, ArtifactFormat, Client, DeploymentMode, Error as SdkError, ModelVersion};
use serde_json::{json, Value};

use super::Ctx;
use crate::cli::DeployArgs;
use crate::output::{
    is_model_name_taken, CliError, CliResult, EXIT_CONFLICT, EXIT_ERROR, EXIT_UNAVAILABLE,
    EXIT_USAGE,
};
use crate::tui;
use crate::tui::inline::{highlight_curl, kv_lines, sanitize_inline_text, Paint, Spinner};
use crate::tui::playground::PlaygroundConfig;

mod examples;
mod smoke;

/// Seconds between attempts while serving can't test the version yet. GRAD_DEPLOY_POLL_MS
/// shortens it (tests).
fn poll_interval() -> Duration {
    std::env::var("GRAD_DEPLOY_POLL_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(Duration::from_secs(10))
}

/// The artifact a reference names: `name@version` or `name@latest` (an artifact id), else a
/// run (id or name) and its released artifact, else an artifact name (its latest version).
async fn resolve(c: &Client, reference: &str) -> CliResult<Artifact> {
    if reference.contains('@') {
        return Ok(c.artifacts().get(reference).await?);
    }
    match c.runs().get(reference).await {
        Ok(run) => match run.artifact_id {
            Some(id) => Ok(c.artifacts().get(&id).await?),
            None => Err(CliError::new(
                EXIT_CONFLICT,
                "run_has_no_artifact",
                format!(
                    "Run '{}' has no artifact to deploy (status {}): a run releases one when it completes.",
                    reference,
                    run.status.as_str()
                ),
            )),
        },
        Err(SdkError::NotFound(_)) => Ok(c.artifacts().get(&format!("{}@latest", reference)).await?),
        Err(e) => Err(e.into()),
    }
}

fn rejected(version: &str, detail: Option<&str>) -> CliError {
    CliError::new(
        EXIT_CONFLICT,
        "deploy_rejected",
        format!(
            "Serving rejected version '{}'{}",
            version,
            detail.map(|d| format!(": {}", d)).unwrap_or_default()
        ),
    )
    .hint("Check that the artifact was trained with the current recipe (`grad artifacts get REF`), then retrain if needed.")
}

fn timed_out(args: &DeployArgs) -> CliError {
    let hint = if args.smoke_state.is_some() {
        "Retry the same smoke command or pass a longer --timeout. The published version is reused."
            .to_owned()
    } else {
        format!(
            "Run `grad deploy {}` again: it returns the same version and tests it again (or pass --timeout).",
            args.reference
        )
    };
    CliError::new(
        EXIT_ERROR,
        "deploy_timeout",
        format!(
            "No serving capacity could test the version within {}s.",
            args.timeout
        ),
    )
    .hint(hint)
}

pub(crate) fn shell_quote(arg: &str) -> String {
    if !arg.is_empty()
        && arg.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'@' | b'.' | b'_' | b'/' | b':' | b'-')
        })
    {
        return arg.to_string();
    }
    format!("'{}'", arg.replace('\'', "'\\''"))
}

fn push_global_target_flags(parts: &mut Vec<String>, global: &crate::cli::Global) {
    if let Some(p) = global.profile.as_deref().filter(|s| !s.trim().is_empty()) {
        parts.push("--profile".to_string());
        parts.push(shell_quote(p));
    }
    if let Some(u) = global.base_url.as_deref().filter(|s| !s.trim().is_empty()) {
        parts.push("--base-url".to_string());
        parts.push(shell_quote(u));
    }
}

fn api_key_reminder(global: &crate::cli::Global) -> &'static str {
    if global.api_key.is_some() {
        " (re-include your --api-key flag)"
    } else {
        ""
    }
}

fn artifact_download_command(
    global: &crate::cli::Global,
    artifact_id: &str,
    model: &str,
) -> String {
    let mut parts = vec!["grad".to_string()];
    push_global_target_flags(&mut parts, global);
    parts.push("artifacts".to_string());
    parts.push("download".to_string());
    parts.push(shell_quote(artifact_id));
    parts.push("--output".to_string());
    parts.push(shell_quote(&format!("./{model}")));
    parts.join(" ")
}

fn retry_deploy_command(
    global: &crate::cli::Global,
    a: &DeployArgs,
    artifact_id: &str,
    override_model: Option<&str>,
    override_version: Option<&str>,
) -> String {
    let mut parts = vec!["grad".to_string()];
    push_global_target_flags(&mut parts, global);
    parts.push("deploy".to_string());
    parts.push(shell_quote(artifact_id));
    if let Some(m) = override_model {
        parts.push("--model".to_string());
        parts.push(if m.starts_with('<') && m.ends_with('>') {
            m.to_string()
        } else {
            shell_quote(m)
        });
    } else if let Some(m) = &a.model {
        parts.push("--model".to_string());
        parts.push(shell_quote(m));
    }
    if let Some(v) = override_version {
        parts.push("--version".to_string());
        parts.push(if v.starts_with('<') && v.ends_with('>') {
            v.to_string()
        } else {
            shell_quote(v)
        });
    } else if let Some(v) = &a.version {
        parts.push("--version".to_string());
        parts.push(shell_quote(v));
    }
    if a.no_promote {
        parts.push("--no-promote".to_string());
    }
    if a.promote {
        parts.push("--promote".to_string());
    }
    if let Some(smoke) = &a.smoke_state {
        parts.push("--smoke-state".to_string());
        parts.push(shell_quote(&smoke.display().to_string()));
    }
    if a.no_wait {
        parts.push("--no-wait".to_string());
    }
    if a.timeout != 900 {
        parts.push("--timeout".to_string());
        parts.push(a.timeout.to_string());
    }
    if a.no_playground {
        parts.push("--no-playground".to_string());
    }
    parts.join(" ")
}

fn deploy_error(
    e: SdkError,
    global: &crate::cli::Global,
    args: &DeployArgs,
    artifact: &Artifact,
    model: &str,
    org_slug: &str,
) -> CliError {
    let served = format!("{}/{}", org_slug, model);
    let key_note = api_key_reminder(global);
    if let Some(b) = e.api() {
        if is_model_name_taken(b) {
            let hosted = b
                .detail
                .to_ascii_lowercase()
                .contains("already has a hosted model");
            let mut err = CliError::from(e);
            let headline = if hosted {
                format!(
                    "Model name '{}' is already used by a hosted model in your organization.",
                    served
                )
            } else {
                format!(
                    "Model name '{}' is already used by another workspace in your organization.",
                    served
                )
            };
            err.human = Some((headline, None));
            let cmd = retry_deploy_command(global, args, &artifact.id, Some("<other-name>"), None);
            return err.hint(format!(
                "Model names are shared across workspaces in your organization ({org_slug}/<name>). Re-run with a different name{key_note}:\n  {cmd}"
            ));
        }
        match b.code.as_str() {
            "base_model_not_servable" => {
                let download_cmd = artifact_download_command(global, &artifact.id, model);
                let serve_note = match artifact.format {
                    ArtifactFormat::PeftLora | ArtifactFormat::MergedSafetensors => {
                        "Download the artifact to serve it on your own vLLM or SGLang GPU"
                    }
                    _ => "Download the artifact to serve it elsewhere",
                };
                return CliError::from(e).hint(format!(
                    "{serve_note}{key_note}:\n  {download_cmd}\nOr train on one of the hosted base models listed above."
                ));
            }
            "format_not_servable" | "format_not_servable_yet" => {
                let download_cmd = artifact_download_command(global, &artifact.id, model);
                return CliError::from(e).hint(format!(
                    "Download the artifact to serve it elsewhere{key_note}:\n  {download_cmd}"
                ));
            }
            "version_name_taken" => {
                let cmd = retry_deploy_command(
                    global,
                    args,
                    &artifact.id,
                    Some(model),
                    Some("<other-version>"),
                );
                return CliError::from(e)
                    .hint(format!("Pass a different version name{key_note}:\n  {cmd}"));
            }
            "model_base_mismatch" => {
                let cmd =
                    retry_deploy_command(global, args, &artifact.id, Some("<new-name>"), None);
                return CliError::from(e).hint(format!(
                    "Each deployed model serves one base model. Deploy under a new model name{key_note}:\n  {cmd}"
                ));
            }
            _ => {}
        }
    }
    CliError::from(e)
}

pub async fn deploy(ctx: &Ctx, a: DeployArgs) -> CliResult {
    let out = &ctx.out;
    crate::oauth::ensure_fresh_token(ctx).await?;
    let (c, login) = ctx.client_with_login()?;
    let me = c.whoami().await?;
    if !matches!(me.deployment_mode, DeploymentMode::Cloud) {
        return Err(CliError::new(
            EXIT_UNAVAILABLE,
            "deploy_unavailable",
            format!(
                "grad deploy is Gradiated Cloud only: {} is a {} grad server, which trains models but doesn't serve them.",
                c.base_url(),
                me.deployment_mode.as_str()
            ),
        )
        .hint("Download the artifact (`grad artifacts download REF --output DIR`) and serve it yourself: docs/ARTIFACT_FORMATS.md has a reference loader for every format."));
    }

    let artifact = resolve(&c, &a.reference).await?;
    if artifact.format == ArtifactFormat::DecisionBundle
        && artifact.manifest.get("calibrated") == Some(&Value::Bool(false))
    {
        return Err(CliError::new(
            EXIT_CONFLICT,
            "artifact_uncalibrated",
            format!(
                "{} is uncalibrated (its manifest says calibrated: false): it was promoted from a checkpoint, whose heads have no fitted temperatures, or trained without a held-out selection fold. Gradiated Cloud doesn't serve uncalibrated decision models.",
                artifact.id
            ),
        )
        .hint("Deploy the run's final artifact (`grad deploy RUN`), or retrain with held-out data (split.eval_fraction > 0)."));
    }
    let smoke = if let Some(path) = a.smoke_state.as_deref() {
        let key = c
            .resolved_config()
            .api_key
            .as_deref()
            .filter(|_| me.auth_kind == "api_key");
        let Some(key) = key else {
            return Err(CliError::new(
                EXIT_USAGE,
                "smoke_api_key_required",
                "Pinned inference needs a Gradiated API key. Use an API-key profile with --smoke-state.",
            ));
        };
        Some((smoke::Smoke::prepare(path, &artifact)?, key))
    } else {
        None
    };
    let model = a.model.clone().unwrap_or_else(|| artifact.name.clone());
    // A `grad login` session deploys through grad-server (its token is for grad only);
    // an API key calls the Cloud API's routes directly.
    let via_login = login.is_some();
    let deployments = || {
        if via_login {
            c.deployments_via_grad_server()
        } else {
            c.deployments()
        }
    };
    let cred = deployments().credential().await?;
    let deadline = Instant::now() + Duration::from_secs(a.timeout);
    let wait = !a.no_wait;
    let served = format!("{}/{}", cred.organization_slug, model);
    let paint_err = Paint::for_stderr(out, ctx.global.plain);
    let spinner = Spinner::start(
        out,
        ctx.global.plain,
        format!(
            "Publishing {} {} {}",
            sanitize_inline_text(&artifact.id),
            paint_err.dim("→"),
            sanitize_inline_text(&served)
        ),
    );
    if !spinner.is_active() {
        out.note(format!(
            "Publishing {} as a version of {}",
            artifact.id, served
        ));
    }

    // Publish, again while serving couldn't test it yet: each publish tests the version.
    let (mut version, created) = loop {
        let p = match deployments()
            .publish(
                &cred.workspace_id,
                &model,
                &artifact.id,
                a.version.as_deref(),
            )
            .await
        {
            Ok(p) => p,
            Err(e) => {
                spinner.finish();
                return Err(deploy_error(
                    e,
                    &ctx.global,
                    &a,
                    &artifact,
                    &model,
                    &cred.organization_slug,
                ));
            }
        };
        let q = p.version.qualification.clone().unwrap_or_default();
        match q.outcome.as_str() {
            "rejected" => {
                spinner.finish();
                return Err(rejected(&p.version.name, q.detail.as_deref()));
            }
            "pending" if wait && Instant::now() < deadline => {
                if spinner.is_active() {
                    spinner.set_message("Waiting for serving capacity to load and test it…");
                } else {
                    out.note("Waiting for serving capacity to load and test it...");
                }
                tokio::time::sleep(poll_interval()).await;
            }
            "pending" if wait => {
                spinner.finish();
                return Err(timed_out(&a));
            }
            _ => break (p.version, p.created),
        }
    };
    let tested = version
        .qualification
        .as_ref()
        .map(|q| q.outcome.clone())
        .unwrap_or_default();

    let mut status = if tested == "passed" {
        "available"
    } else {
        "pending"
    };
    let pinned = format!("{}/{}", served, version.name);
    let will_promote = a.promote || (a.smoke_state.is_none() && !a.no_promote);
    let smoke_result = if let Some((smoke, key)) = smoke {
        if a.version.as_deref() != Some(version.name.as_str()) || tested != "passed" {
            spinner.finish();
            return Err(CliError::new(
                EXIT_CONFLICT,
                "deploy_smoke_target_unavailable",
                format!(
                    "The published version {pinned} is not the requested, tested smoke target."
                ),
            ));
        }
        if spinner.is_active() {
            spinner.set_message(if will_promote {
                "Running serving smoke check & promoting to production"
            } else {
                "Running serving smoke check"
            });
        }
        Some(
            match smoke.run(c.base_url(), key, &pinned, deadline).await {
                Ok(res) => res,
                Err(e) => {
                    spinner.finish();
                    return Err(e);
                }
            },
        )
    } else {
        None
    };
    if will_promote {
        if spinner.is_active() {
            spinner.set_message("Promoting to production");
        }
        loop {
            match deployments()
                .promote(&cred.workspace_id, &model, &version.id)
                .await
            {
                Ok(_) => {
                    version.is_production = true;
                    status = "production";
                    break;
                }
                Err(e) if e.status() == 409 => {
                    spinner.finish();
                    return Err(rejected(&version.name, Some(&e.to_string())));
                }
                Err(e) if e.status() == 503 && wait && Instant::now() < deadline => {
                    if spinner.is_active() {
                        spinner.set_message(
                            "Waiting for serving capacity to test it before promoting…",
                        );
                    } else {
                        out.note("Waiting for serving capacity to test it before promoting...");
                    }
                    tokio::time::sleep(poll_interval()).await;
                }
                Err(e) if e.status() == 503 && wait => {
                    spinner.finish();
                    return Err(timed_out(&a));
                }
                Err(e) if e.status() == 503 => {
                    status = "pending";
                    break;
                }
                Err(e) => {
                    spinner.finish();
                    return Err(deploy_error(
                        e,
                        &ctx.global,
                        &a,
                        &artifact,
                        &model,
                        &cred.organization_slug,
                    ));
                }
            }
        }
    }
    spinner.finish();

    let call_as = if status == "production" && smoke_result.is_none() {
        &served
    } else {
        &pinned
    };
    let endpoint = examples::endpoint_url(c.base_url(), &artifact);
    let (curl, python) = examples::call_snippets(c.base_url(), call_as, &artifact);

    if should_open_playground(
        &a,
        &artifact,
        status,
        tui::enabled(out.json, ctx.global.is_non_interactive()) && !is_ci_env(),
    ) {
        let oauth = login
            .filter(|binding| binding.request_inference)
            .map(|binding| {
                std::sync::Arc::new(crate::oauth::InferenceSession::new(
                    ctx.global.clone(),
                    binding,
                ))
            });
        let auth_token = if via_login && oauth.is_none() {
            // Existing profiles cannot acquire an unapproved OAuth resource.
            // Keep the old credential path only until their next device login.
            match deployments().playground_credential().await {
                Ok(pg) => Some(pg.secret),
                Err(_) => {
                    out.warn("Could not obtain a legacy playground credential. Run grad login to grant inference access or use /key.");
                    None
                }
            }
        } else if via_login {
            // The SDK stores the training bearer in its resolved API key field.
            None
        } else {
            c.resolved_config().api_key.clone()
        }
        .filter(|key| !key.trim().is_empty());
        let auth_is_api_key = oauth.is_none();
        let options = examples::chat_options(&artifact);
        let pg_cfg = PlaygroundConfig {
            served: served.clone(),
            call_as: call_as.to_string(),
            version: version.name.clone(),
            status: status.to_string(),
            artifact_id: artifact.id.clone(),
            format: artifact.format.to_string(),
            base_model: artifact.base_model.clone(),
            endpoint: endpoint.clone(),
            chat_template_kwargs: options.kwargs,
            replay_reasoning: options.replay_reasoning,
            auth_token,
            auth_is_api_key,
            curl: curl.clone(),
            python: python.clone(),
        };
        if let Err(err) = tui::playground::run(pg_cfg, oauth).await {
            out.warn(format!(
                "interactive playground closed early: {}",
                err.message
            ));
        }
    }

    let paint = Paint::for_out(out, ctx.global.plain);
    for line in format_deploy_lines(
        &DeploySummary {
            reference: &a.reference,
            served: &served,
            pinned: &pinned,
            version: &version.name,
            created,
            artifact: &artifact,
            endpoint: &endpoint,
            status,
            smoked: smoke_result.is_some(),
            call_as,
            curl: &curl,
            python: &python,
        },
        paint,
    ) {
        out.line(line);
    }
    let mut result = json!({
        "model": served,
        "pinned_model": pinned,
        "version": version_json(&version),
        "created": created,
        "status": status,
        "artifact": artifact.id,
        "call": { "model": call_as, "curl": curl, "python": python },
    });
    if let Some(smoke) = smoke_result {
        result["smoke"] = smoke;
    }
    out.done(&result)
}

fn is_ci_env() -> bool {
    std::env::var("CI").ok().is_some_and(|v| {
        !v.is_empty()
            && !matches!(
                v.to_ascii_lowercase().as_str(),
                "0" | "false" | "f" | "no" | "n" | "off"
            )
    })
}

fn is_chat_artifact(artifact: &Artifact) -> bool {
    !matches!(
        artifact.format,
        ArtifactFormat::DecisionBundle | ArtifactFormat::RouterBundle
    )
}

fn should_open_playground(
    args: &DeployArgs,
    artifact: &Artifact,
    status: &str,
    tui_enabled: bool,
) -> bool {
    tui_enabled
        && !args.no_playground
        && is_chat_artifact(artifact)
        && matches!(status, "production" | "available")
}

struct DeploySummary<'a> {
    reference: &'a str,
    served: &'a str,
    pinned: &'a str,
    version: &'a str,
    created: bool,
    artifact: &'a Artifact,
    endpoint: &'a str,
    status: &'a str,
    smoked: bool,
    call_as: &'a str,
    curl: &'a str,
    python: &'a str,
}

fn format_deploy_lines(s: &DeploySummary<'_>, paint: Paint) -> Vec<String> {
    let mut lines = Vec::new();
    let headline = match s.status {
        "production" => format!(
            "  {} {} {}",
            paint.green("✓"),
            paint.bold(s.served),
            paint.green("live in production")
        ),
        "available" if s.smoked => format!(
            "  {} {} {}",
            paint.green("✓"),
            paint.bold(s.pinned),
            paint.green("passed smoke check")
        ),
        "available" => format!(
            "  {} {} {}",
            paint.green("✓"),
            paint.bold(s.served),
            paint.cyan("tested on serving")
        ),
        _ => format!(
            "  {} {} {}",
            paint.yellow("•"),
            paint.bold(s.served),
            paint.yellow("pending serving check")
        ),
    };
    lines.push(String::new());
    lines.push(headline);
    lines.push(String::new());

    let version_note = if s.created {
        "(new)"
    } else {
        "(already published)"
    };
    let artifact_meta = if s.artifact.base_model.is_empty() {
        format!("({})", s.artifact.format)
    } else {
        format!("({} · {})", s.artifact.format, s.artifact.base_model)
    };
    let rows = vec![
        ("model", s.served.to_string()),
        (
            "version",
            format!("{} {}", s.version, paint.dim(version_note)),
        ),
        (
            "artifact",
            format!("{} {}", s.artifact.id, paint.dim(artifact_meta)),
        ),
        ("endpoint", paint.cyan(s.endpoint)),
    ];
    lines.extend(kv_lines(&rows, paint));

    match s.status {
        "production" => {}
        "available" if s.smoked => {
            lines.push(String::new());
            lines.push(format!(
                "  {}",
                paint.dim("Add --promote to the smoke command to make this version production.")
            ));
        }
        "available" => {
            lines.push(String::new());
            lines.push(format!(
                "  {}",
                paint.dim(format!(
                    "Promote it with `grad deploy {}` (without --no-promote), or call it pinned as {}.",
                    s.reference, s.pinned
                ))
            ));
        }
        _ => {
            lines.push(String::new());
            lines.push(format!(
                "  {}",
                paint.dim(format!(
                    "Serving hasn't tested it yet: run `grad deploy {}` again to wait for it.",
                    s.reference
                ))
            ));
        }
    }

    lines.push(String::new());
    lines.push(format!("  {}", paint.dim("Call it:")));
    let highlighted = highlight_curl(s.curl, s.call_as, paint);
    for line in highlighted.lines() {
        lines.push(format!("    {line}"));
    }

    if !s.python.is_empty() {
        lines.push(String::new());
        lines.push(format!("  {}", paint.dim("Python:")));
        lines.push(String::new());
        for line in s.python.lines() {
            lines.push(line.to_string());
        }
    }

    lines
}

fn version_json(v: &ModelVersion) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat_example_body(curl: &str) -> Value {
        let data = curl
            .split_once("-d '")
            .unwrap()
            .1
            .strip_suffix('\'')
            .unwrap();
        serde_json::from_str(data).unwrap()
    }

    #[test]
    fn chat_snippets_follow_explicit_thinking_modes() {
        for (manifest, expected) in [
            (json!({}), None),
            (json!({"thinking": "auto"}), None),
            (
                json!({"template_revision":"qwen3.5@1", "preserve_thinking":true}),
                None,
            ),
            (
                json!({"template_revision":"qwen3.8@1", "thinking":"on", "preserve_thinking":false}),
                Some(true),
            ),
            (
                json!({"template_revision":"qwen3.8@1", "reasoning_effort":"invalid", "preserve_thinking":"true"}),
                None,
            ),
            (json!({"thinking": "on"}), Some(true)),
            (json!({"thinking": "off"}), Some(false)),
            (
                json!({"thinking": "off", "template_revision": "qwen3.8@1", "reasoning_effort": "low"}),
                Some(false),
            ),
        ] {
            let artifact: Artifact = serde_json::from_value(json!({
                "format": "peft_lora",
                "manifest": manifest,
            }))
            .unwrap();
            let (curl, python) =
                examples::call_snippets("https://api.gradiated.com", "acme/chat", &artifact);
            let body = chat_example_body(&curl);
            if let Some(enabled) = expected {
                assert_eq!(
                    body["chat_template_kwargs"],
                    json!({"enable_thinking": enabled})
                );
                assert!(python.contains("\n    extra_body={\n"));
                assert!(python.contains(r#""chat_template_kwargs": {"#));
                let flag = if enabled { "True" } else { "False" };
                assert!(python.contains(&format!(r#""enable_thinking": {flag}"#)));
            } else {
                assert!(body.get("chat_template_kwargs").is_none());
                assert!(!python.contains("extra_body"));
            }
        }
    }

    #[test]
    fn chat_snippets_apply_reasoning_options_independently() {
        for (manifest, expected) in [
            (
                json!({"template_revision":"gemma4@1", "preserve_thinking":true}),
                json!({"preserve_thinking":true}),
            ),
            (
                json!({"template_revision":"qwen3.6@1", "preserve_thinking":true, "reasoning_effort":"low"}),
                json!({"preserve_thinking":true}),
            ),
            (
                json!({"template_revision":"qwen3.8@1", "thinking":"auto", "reasoning_effort":"low"}),
                json!({"reasoning_effort":"low"}),
            ),
            (
                json!({"template_revision":"qwen3.8@1", "reasoning_effort":"medium"}),
                json!({"reasoning_effort":"medium"}),
            ),
            (
                json!({"template_revision":"qwen3.8@1", "thinking":"on", "reasoning_effort":"xhigh", "preserve_thinking":true}),
                json!({"enable_thinking":true, "reasoning_effort":"xhigh", "preserve_thinking":true}),
            ),
        ] {
            let artifact: Artifact = serde_json::from_value(json!({
                "format": "peft_lora", "manifest": manifest,
            }))
            .unwrap();
            let (curl, python) =
                examples::call_snippets("https://api.gradiated.com", "acme/chat", &artifact);
            let body = chat_example_body(&curl);
            assert_eq!(body["chat_template_kwargs"], expected);
            if let Some(effort) = expected.get("reasoning_effort") {
                assert!(python.contains(&format!(r#""reasoning_effort": {effort}"#)));
            } else {
                assert!(!python.contains("reasoning_effort"));
            }
            assert_eq!(
                python.contains(r#""preserve_thinking": True"#),
                expected.get("preserve_thinking").is_some()
            );
        }
    }

    #[test]
    fn playground_replay_follows_the_training_template() {
        use crate::tui::playground::ReasoningReplay::{Always, Never, WithAnswer};
        for (revision, preserve, expected) in [
            ("qwen3.8@1", None, Always),
            ("qwen3.8@1", Some(false), Always),
            ("qwen3.8@2", None, Always),
            ("qwen3.6@1", None, Never),
            ("qwen3.6@1", Some(true), Always),
            ("qwen3.5@1", Some(true), WithAnswer),
            ("qwen3@3", Some(true), WithAnswer),
            ("systemone@1", Some(true), WithAnswer),
            ("gemma4@1", Some(true), Never),
            ("gemma4-e@1", Some(true), Never),
        ] {
            let mut artifact: Artifact = serde_json::from_value(json!({
                "format": "peft_lora", "base_model": "qwen/qwen3.8-27b",
                "manifest": {"template_revision": revision}
            }))
            .unwrap();
            if let Some(value) = preserve {
                artifact
                    .manifest
                    .insert("preserve_thinking".into(), json!(value));
            }
            assert_eq!(
                examples::chat_options(&artifact).replay_reasoning,
                expected,
                "{revision}"
            );
        }
    }

    #[test]
    fn legacy_manifest_uses_catalog_or_explicit_preservation() {
        use crate::tui::playground::ReasoningReplay::{Always, Never};
        let artifact: Artifact = serde_json::from_value(json!({
            "format": "peft_lora", "base_model": "Qwen/Qwen3.8-27B",
            "manifest": {"reasoning_effort":"low"}
        }))
        .unwrap();
        let options = examples::chat_options(&artifact);
        assert_eq!(options.replay_reasoning, Always);
        assert_eq!(options.kwargs, Some(json!({"reasoning_effort":"low"})));

        for base in ["google/gemma-4-E2B-it", "google/gemma-4-31b-it"] {
            let retired: Artifact = serde_json::from_value(json!({
                "format": "peft_lora", "base_model": base,
                "manifest": {"template_revision":" ", "preserve_thinking":true}
            }))
            .unwrap();
            assert_eq!(examples::chat_options(&retired).replay_reasoning, Never);
        }

        let retired: Artifact = serde_json::from_value(json!({
            "format":"peft_lora", "base_model":"Qwen/Qwen3-8B",
            "manifest":{"preserve_thinking":true}
        }))
        .unwrap();
        let options = examples::chat_options(&retired);
        assert_eq!(
            options.replay_reasoning,
            crate::tui::playground::ReasoningReplay::WithAnswer
        );
        assert!(options.kwargs.is_none());

        let legacy: Artifact = serde_json::from_value(json!({
            "format": "peft_lora", "base_model": "custom/legacy",
            "manifest": {"preserve_thinking":true}
        }))
        .unwrap();
        let options = examples::chat_options(&legacy);
        assert_eq!(options.replay_reasoning, Always);
        assert_eq!(options.kwargs, Some(json!({"preserve_thinking":true})));
    }

    #[test]
    fn chat_snippets_escape_python_strings() {
        let artifact: Artifact = serde_json::from_value(json!({
            "format": "peft_lora",
        }))
        .unwrap();
        let (_, python) =
            examples::call_snippets(r#"https://example.com/a"b"#, r"acme/a\b", &artifact);
        assert!(python.contains(r#"base_url="https://example.com/a\"b/v1""#));
        assert!(python.contains(r#"model="acme/a\\b""#));
    }

    #[test]
    fn deploy_summary_matches_demo_layout() {
        let artifact: Artifact = serde_json::from_value(json!({
            "id": "yoda@2026-12-08-1",
            "name": "yoda",
            "version": "2026-12-08-1",
            "base_model": "qwen/qwen3-0.6b",
            "recipe_kind": "sft",
            "format": "peft_lora"
        }))
        .unwrap();
        let endpoint = examples::endpoint_url("https://api.gradiated.com", &artifact);
        let (curl, python) =
            examples::call_snippets("https://api.gradiated.com", "acme/yoda", &artifact);
        let summary = DeploySummary {
            reference: "yoda@latest",
            served: "acme/yoda",
            pinned: "acme/yoda/2026-12-08-1",
            version: "2026-12-08-1",
            created: true,
            artifact: &artifact,
            endpoint: &endpoint,
            status: "production",
            smoked: false,
            call_as: "acme/yoda",
            curl: &curl,
            python: &python,
        };

        let plain = format_deploy_lines(&summary, Paint::plain()).join("\n");
        assert!(
            plain.contains("  ✓ acme/yoda live in production"),
            "{plain}"
        );
        assert!(plain.contains("    model     acme/yoda"), "{plain}");
        assert!(
            plain.contains("    version   2026-12-08-1 (new)"),
            "{plain}"
        );
        assert!(
            plain.contains("    artifact  yoda@2026-12-08-1 (peft_lora · qwen/qwen3-0.6b)"),
            "{plain}"
        );
        assert!(
            plain.contains("    endpoint  https://api.gradiated.com/v1/chat/completions"),
            "{plain}"
        );
        assert!(
            plain.contains("  Call it:\n    curl https://api.gradiated.com/v1/chat/completions"),
            "{plain}"
        );
        assert!(
            plain.contains("      -d '{\"model\":\"acme/yoda\""),
            "{plain}"
        );
        assert!(
            plain.contains("\nimport os\nfrom openai import OpenAI\n"),
            "python snippet must be printed at column 0:\n{plain}"
        );

        let colored = format_deploy_lines(&summary, Paint::colored()).join("\n");
        assert!(
            colored.contains("\x1b[32mlive in production\x1b[0m"),
            "{colored}"
        );
        assert!(
            colored.contains("\x1b[36mhttps://api.gradiated.com/v1/chat/completions\x1b[0m"),
            "{colored}"
        );
        assert!(
            colored.contains("\x1b[33m$GRADIATED_API_KEY\x1b[0m"),
            "{colored}"
        );
    }

    #[test]
    fn deploy_error_formats_model_name_conflict_and_unservable_base_clearly() {
        let args = |reference: &str| DeployArgs {
            reference: reference.into(),
            model: None,
            version: None,
            no_promote: false,
            promote: false,
            smoke_state: None,
            no_wait: false,
            timeout: 900,
            no_playground: false,
        };
        let artifact: Artifact = serde_json::from_value(json!({
            "id": "yoda@2026-12-10-1",
            "name": "yoda",
            "version": "2026-12-10-1",
            "base_model": "qwen/qwen3-0.6b",
            "recipe_kind": "sft",
            "format": "peft_lora"
        }))
        .unwrap();
        let taken = SdkError::Conflict(Box::new(grad_sdk::ApiErrorBody {
            status: 409,
            code: "conflict".into(),
            title: "Conflict".into(),
            detail: "Another workspace in this organization has a model with this name.".into(),
            request_id: Some("req_1".into()),
            errors: None,
            method: "POST".into(),
            url: "https://api.gradiated.com/v1/deployments/models/yoda/versions".into(),
            retry_after: None,
            problem: None,
        }));
        let mut global = crate::cli::Global {
            base_url: Some("https://staging.example".into()),
            api_key: Some("grad_live_secret_do_not_echo".into()),
            profile: Some("staging".into()),
            json: false,
            plain: false,
            non_interactive: false,
        };
        let mut safe_args = args("yoda@2026-12-10-1");
        safe_args.version = Some("v1".into());
        safe_args.no_promote = true;
        safe_args.smoke_state = Some(std::path::PathBuf::from("state files/smoke.json"));
        safe_args.timeout = 3600;
        let err = deploy_error(taken, &global, &safe_args, &artifact, "yoda", "acme");
        let (headline, context) = err.human.as_ref().unwrap();
        assert!(
            context.is_none(),
            "known deploy error should omit HTTP context: {context:?}"
        );
        assert!(
            headline.contains("acme/yoda") && headline.contains("another workspace"),
            "{headline}"
        );
        let hint = err.hint.as_deref().unwrap();
        assert!(
            hint.contains("grad --profile staging --base-url https://staging.example deploy yoda@2026-12-10-1 --model <other-name> --version v1 --no-promote --smoke-state 'state files/smoke.json' --timeout 3600"),
            "{hint}"
        );
        assert!(
            hint.contains("--api-key") && !hint.contains("grad_live_secret_do_not_echo"),
            "must remind about --api-key without echoing the secret: {hint}"
        );

        let version_taken = SdkError::Conflict(Box::new(grad_sdk::ApiErrorBody {
            status: 409,
            code: "version_name_taken".into(),
            title: "Conflict".into(),
            detail: "Version already exists.".into(),
            request_id: Some("req_v".into()),
            errors: None,
            method: "POST".into(),
            url: "https://api.gradiated.com/v1/deployments/models/yoda/versions".into(),
            retry_after: None,
            problem: None,
        }));
        let err = deploy_error(
            version_taken,
            &global,
            &safe_args,
            &artifact,
            "yoda",
            "acme",
        );
        let hint = err.hint.as_deref().unwrap();
        assert!(
            hint.contains("grad --profile staging --base-url https://staging.example deploy yoda@2026-12-10-1 --model yoda --version <other-version> --no-promote --smoke-state 'state files/smoke.json' --timeout 3600"),
            "{hint}"
        );

        let unservable = SdkError::Validation(Box::new(grad_sdk::ApiErrorBody {
            status: 422,
            code: "base_model_not_servable".into(),
            title: "The artifact cannot be published".into(),
            detail: "No Gradiated Cloud serving pool hosts adapters for Qwen/Qwen3-0.6B. Hosted adapter base models: deepseek/deepseek-v4.1-flash-1017, z-ai/glm-5.3-flash.".into(),
            request_id: Some("req_2".into()),
            errors: None,
            method: "POST".into(),
            url: "https://api.gradiated.com/v1/deployments/models/wahle/versions".into(),
            retry_after: None,
            problem: None,
        }));
        // Even when the user passed a run ID as `reference`, the download hint uses the resolved artifact ID
        // and preserves the target server/profile flags.
        global.api_key = None;
        let run_args = args("run_123");
        let err = deploy_error(unservable, &global, &run_args, &artifact, "wahle", "acme");
        let (_, context) = err.human.as_ref().unwrap();
        assert!(
            context.is_none(),
            "known deploy error should omit HTTP context: {context:?}"
        );
        let hint = err.hint.as_deref().unwrap();
        assert!(
            hint.contains("grad --profile staging --base-url https://staging.example artifacts download yoda@2026-12-10-1 --output ./wahle"),
            "{hint}"
        );
        assert!(hint.contains("vLLM or SGLang"), "{hint}");
    }

    #[test]
    fn playground_opens_only_for_interactive_ready_chat_deploys() {
        let make_artifact = |format: &str| -> Artifact {
            serde_json::from_value(json!({
                "id": "yoda@2026-12-14-1",
                "name": "yoda",
                "version": "2026-12-14-1",
                "base_model": "qwen/qwen3.5-0.8b",
                "recipe_kind": "sft",
                "format": format
            }))
            .unwrap()
        };
        let mut args = DeployArgs {
            reference: "yoda@latest".into(),
            model: None,
            version: None,
            no_promote: false,
            promote: false,
            smoke_state: None,
            no_wait: false,
            timeout: 900,
            no_playground: false,
        };
        let lora = make_artifact("peft_lora");
        let decision = make_artifact("decision_bundle");
        let router = make_artifact("router_bundle");

        assert!(should_open_playground(&args, &lora, "production", true));
        assert!(should_open_playground(&args, &lora, "available", true));
        assert!(!should_open_playground(&args, &lora, "pending", true));
        assert!(!should_open_playground(&args, &lora, "production", false));
        assert!(!should_open_playground(
            &args,
            &decision,
            "production",
            true
        ));
        assert!(!should_open_playground(&args, &router, "production", true));

        args.no_playground = true;
        assert!(!should_open_playground(&args, &lora, "production", true));
    }
}
