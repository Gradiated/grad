//! Workspace lookup always resolves an immutable artifact before acting on it.
//! Local workers and the Cloud gateway use different addresses for that artifact.
use super::*;
use crate::native::{bundle, library};
use grad_sdk::{Artifact, ArtifactFormat, Client, Deployments};

fn reference(raw: &str) -> CliResult<String> {
    let (name, version) = raw.trim().split_once('@').unwrap_or((raw, "latest"));
    let name = library::workspace_name(name)?;
    if version.is_empty()
        || !version
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    {
        return Err(CliError::usage("Use NAME or NAME@VERSION"));
    }
    Ok(format!("{name}@{version}"))
}

pub(super) async fn show(ctx: &Ctx, client: &Client, raw: &str) -> CliResult<Artifact> {
    let artifact = lookup(client, raw).await?;
    ctx.out.line(format!(
        "{}  {}  {}  {} bytes",
        artifact.id, artifact.format, artifact.base_model, artifact.size_bytes
    ));
    Ok(artifact)
}

pub(super) async fn lookup(client: &Client, raw: &str) -> CliResult<Artifact> {
    let requested = reference(raw)?;
    let artifact = client.artifacts().get(&requested).await?;
    if artifact.id != format!("{}@{}", artifact.name, artifact.version)
        || artifact.version == "latest"
        || artifact.version.is_empty()
        || (requested != artifact.id && requested != format!("{}@latest", artifact.name))
        || artifact.workspace_id.is_empty()
        || artifact.sha256.len() != 64
        || !artifact.sha256.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(CliError::general(
            "artifact_identity",
            "Workspace returned an inconsistent model version",
        ));
    }
    if !matches!(
        artifact.format,
        ArtifactFormat::PeftLora | ArtifactFormat::MergedSafetensors
    ) {
        return Err(CliError::usage(
            "This artifact is not a text model. Use grad artifacts download to retrieve it.",
        ));
    }
    Ok(artifact)
}

pub(super) async fn local_model(ctx: &Ctx, raw: &str, opts: &DownloadArgs) -> CliResult<ModelRef> {
    resolve_local(ctx, raw, opts, false).await
}

pub(super) async fn pull(ctx: &Ctx, raw: &str, opts: &DownloadArgs) -> CliResult<ModelRef> {
    resolve_local(ctx, raw, opts, true).await
}

async fn resolve_local(
    ctx: &Ctx,
    raw: &str,
    opts: &DownloadArgs,
    pull: bool,
) -> CliResult<ModelRef> {
    if raw.contains('/') || raw.ends_with(".gguf") || raw.ends_with(".grad.tar.gz") || opts.offline
    {
        return model_ref(raw);
    }
    let local = model_ref(raw);
    // A standalone version can have the same date as a workspace release.
    // Device digest pins are unambiguous. A bare name honors its local pin.
    match raw.split_once('@') {
        Some((_, version))
            if version.len() == 64 && version.bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            return local
        }
        None if !matches!(&local,Err(e) if e.code=="unknown_model") => return local,
        _ => {}
    }
    if crate::local::selected(&ctx.global)? {
        return local;
    }
    let (client, login) = ctx.client_with_login()?;
    if login.is_none() && client.resolved_config().api_key.is_none() {
        return local;
    }
    let remote = match lookup(&client, raw).await {
        Ok(remote) => remote,
        Err(e)
            if local.is_ok()
                && ctx.global.profile.is_none()
                && !target::explicit_endpoint(ctx)
                && !target::key_present(ctx)
                && e.exit == crate::output::EXIT_NOT_FOUND =>
        {
            return local
        }
        Err(e) if local.is_ok() => {
            return Err(e.hint("Use --offline to select the standalone version on this device."))
        }
        Err(e) => return Err(e),
    };
    let artifact =
        bundle::fetch(ctx, &client, &remote, opts.max_download_gb.is_some(), pull).await?;
    Ok(ModelRef::Trained {
        id: if raw.contains('@') {
            artifact.id.clone()
        } else {
            artifact.name.clone()
        },
        artifact: Box::new(artifact),
    })
}

pub(super) struct PrivateModel {
    client: Client,
    login: bool,
    pub artifact: Artifact,
}
impl PrivateModel {
    pub async fn resolve(client: Client, login: bool, raw: &str) -> CliResult<Self> {
        let artifact = lookup(&client, raw).await?;
        if artifact.format != ArtifactFormat::PeftLora {
            return Err(CliError::usage(
                "Cloud chat requires a supported LoRA. Use --local for merged weights.",
            ));
        }
        Ok(Self {
            client,
            login,
            artifact,
        })
    }

    pub fn binding(&self) -> String {
        format!("{}:{}", self.artifact.workspace_id, self.artifact.sha256)
    }

    // Publication is idempotent and only creates a version. Production
    // promotion is exclusively an explicit grad deploy operation.
    pub async fn address(&self) -> CliResult<String> {
        let api = if self.login {
            self.client.deployments_via_grad_server()
        } else {
            self.client.deployments()
        };
        private_address(api, &self.artifact).await
    }
}
async fn private_address(api: Deployments<'_>, artifact: &Artifact) -> CliResult<String> {
    let cred = api.credential().await?;
    if cred.workspace_id != artifact.workspace_id || cred.organization_slug.is_empty() {
        return Err(CliError::usage(
            "The selected model belongs to a different workspace.",
        ));
    }
    let version = api
        .publish(&cred.workspace_id, &artifact.name, &artifact.id, None)
        .await?
        .version;
    if version.name.is_empty()
        || version.name.contains('/')
        || version
            .adapter
            .pointer("/source/sha256")
            .and_then(|v| v.as_str())
            != Some(artifact.sha256.as_str())
        || version
            .adapter
            .pointer("/source/artifact_id")
            .and_then(|s| s.as_str())
            != Some(&artifact.id)
    {
        return Err(CliError::general(
            "artifact_identity",
            "Cloud did not confirm the requested model version",
        ));
    }
    match version.qualification.as_ref().map(|q| q.outcome.as_str()) {
        Some("passed") => Ok(format!(
            "{}/{}/{}",
            cred.organization_slug, artifact.name, version.name
        )),
        Some("pending") => Err(CliError::general(
            "model_pending",
            format!(
                "{} is saved. Cloud validation is still pending. Retry shortly or use --local.",
                artifact.id
            ),
        )),
        _ => Err(CliError::general(
            "model_unavailable",
            "Cloud could not serve this version. Use --local or grad artifacts download.",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        routing::{get, post},
        Json, Router,
    };
    use serde_json::Value;
    use std::sync::{Arc, Mutex};

    #[tokio::test]
    async fn private_chat_pins_the_workspace_and_digest_and_never_promotes() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = requests.clone();
        let router = Router::new()
            .route(
                "/v1/artifacts/{id}",
                get(|| async {
                    Json(json!({
                        "name":"demo","version":"v1","id":"demo@v1","workspace_id":"ws",
                        "format":"peft_lora","sha256":"f".repeat(64)
                    }))
                }),
            )
            .route(
                "/api/v1/credentials/current",
                get(|| async { Json(json!({"workspace_id":"ws","organization_slug":"gradtest"})) }),
            )
            .route(
                "/api/v1/workspaces/ws/models/demo/versions",
                post(move |Json(body): Json<Value>| {
                    log.lock().unwrap().push(body);
                    async {
                        Json(json!({"name":"pinned","qualification":{"outcome":"passed"},
                    "adapter":{"source":{"artifact_id":"demo@v1","sha256":"f".repeat(64)}}}))
                    }
                }),
            );
        let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let client = Client::builder()
            .base_url(&base)
            .api_key("fixture")
            .build()
            .unwrap();
        assert!(lookup(&client, "demo@v2").await.is_err());
        let mut model = PrivateModel::resolve(client, false, "Demo").await.unwrap();
        let binding = model.binding();
        assert_eq!(model.address().await.unwrap(), "gradtest/demo/pinned");
        model.artifact.workspace_id = "other".into();
        assert_ne!(model.binding(), binding);
        assert!(model.address().await.is_err());
        assert_eq!(
            requests.lock().unwrap().as_slice(),
            [json!({"artifact":"demo@v1"})]
        );
        model.artifact.workspace_id = "ws".into();
        model.artifact.sha256 = "e".repeat(64);
        assert_ne!(model.binding(), binding);
        assert!(model.address().await.is_err());
        task.abort();
    }
}
