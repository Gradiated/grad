//! Only the per-user manager owns worker processes. Control routes never bind TCP.
pub mod assets;
pub mod bundle;
mod calibration;
pub use calibration::reservation_path;
#[cfg(unix)]
pub use calibration::{exclusive as calibration_lease, optimize, reserve_worker as training_lease};
mod engine;
pub use engine::{Execution, HARDWARE};
pub mod history;
#[cfg(unix)]
mod launch;
pub mod library;
#[cfg(unix)]
mod manager;
mod memory;
mod model;
mod plan;
mod protocol;
#[cfg(unix)]
mod transport;

use model::lookup_id;
pub use model::ModelRef;
use plan::Snapshot;
pub use plan::{prepare, snapshot, Usage};
pub(crate) use protocol::error as protocol_error;

use crate::{
    commands::Ctx,
    output::{CliError, CliResult},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Spec {
    #[serde(default)]
    pub adapter: Option<PathBuf>,
    #[serde(default)]
    pub base: Option<String>,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub execution: Execution,
    pub binary: PathBuf,
    // A launch preference only. Older clients omit it and start untuned workers.
    #[serde(default)]
    pub managed: bool,
    pub model: String,
    pub path: PathBuf,
    pub quant: String,
    pub context: u32,
}
impl Spec {
    fn estimated_bytes(&self, bytes: u64) -> u64 {
        memory::estimate(
            self.base.as_ref().unwrap_or(&self.model),
            bytes,
            self.context,
        )
    }
}

pub(crate) fn err(e: impl std::fmt::Display) -> CliError {
    CliError::general("native_runtime", e.to_string())
}
#[cfg(unix)]
use std::{os::unix::fs::DirBuilderExt, process::Stdio};
#[cfg(not(unix))]
fn unsupported() -> CliError {
    CliError::usage(
        "The local inference manager requires Linux or macOS. Use --cloud for hosted inference.",
    )
}
pub fn root() -> CliResult<PathBuf> {
    let p = crate::local::data_dir()?.join("inference-v2");
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    builder.mode(0o700);
    builder.recursive(true).create(&p)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if p.symlink_metadata()?.permissions().mode() & 0o077 != 0 {
            return Err(err("Local inference directory must be private (0700)"));
        }
    }
    Ok(p)
}
#[cfg(unix)]
fn socket() -> CliResult<PathBuf> {
    // Keep the socket name short even for long macOS home directories.
    use sha2::{Digest, Sha256};
    let hash = hex::encode(Sha256::digest(root()?.as_os_str().as_encoded_bytes()));
    let dir = Path::new("/tmp").join(format!(
        "grad-{}-{}",
        rustix::process::getuid().as_raw(),
        &hash[..20]
    ));
    match fs::DirBuilder::new().mode(0o700).create(&dir) {
        Ok(()) => (),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => (),
        Err(e) => return Err(e.into()),
    }
    use std::os::unix::fs::MetadataExt;
    let m = dir.symlink_metadata()?;
    if !m.is_dir() || m.uid() != rustix::process::getuid().as_raw() || m.mode() & 0o077 != 0 {
        return Err(err("Insecure runtime socket directory"));
    }
    Ok(dir.join("manager.sock"))
}
#[cfg(unix)]
fn client_at(path: &Path) -> CliResult<reqwest::Client> {
    reqwest::Client::builder()
        .unix_socket(path.to_owned())
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(err)
}
pub fn client() -> CliResult<reqwest::Client> {
    #[cfg(unix)]
    {
        client_at(&socket()?)
    }
    #[cfg(not(unix))]
    {
        Err(unsupported())
    }
}
#[cfg(not(unix))]
async fn start() -> CliResult {
    Err(unsupported())
}
#[cfg(not(unix))]
pub async fn status(_: &Ctx, _: Option<String>, _: bool) -> CliResult {
    Err(unsupported())
}
pub const BASE: &str = "http://localhost";
#[cfg(unix)]
pub fn daemon() -> std::process::ExitCode {
    match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(manager::run())
    {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(_) => std::process::ExitCode::FAILURE,
    }
}
#[cfg(unix)]
async fn start() -> CliResult {
    let path = socket()?;
    if tokio::net::UnixStream::connect(&path).await.is_ok() {
        return Ok(());
    }
    let mut cmd = std::process::Command::new(std::env::current_exe()?);
    use std::os::unix::process::CommandExt;
    cmd.arg("__inference_manager")
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    launch::isolate(&mut cmd);
    let mut child = cmd.spawn()?;
    for _ in 0..100 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        if tokio::net::UnixStream::connect(&path).await.is_ok() {
            std::thread::spawn(move || child.wait());
            return Ok(());
        }
        if child.try_wait()?.is_some_and(|s| !s.success()) {
            break;
        }
    }
    Err(err("Could not start the local model manager"))
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Control {
    Plan {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        wait_for: Option<String>,
    },
    #[serde(
        alias = "load_sm103",
        alias = "load_gpu",
        alias = "load_planned",
        alias = "load_adapter",
        alias = "load_named"
    )]
    Load {
        worker_env: std::collections::BTreeMap<String, String>,
        spec: Spec,
        access: Access,
    },
    List,
    StopAll,
    Stop {
        model: String,
    },
    Release {
        model: String,
        owner: u32,
    },
}
const SM103_UNSUPPORTED: &str = "sm103_unsupported";
const MANAGER_DRAINING: &str = "manager_draining";

async fn control(op: Control) -> CliResult<Value> {
    send_control(client()?, op).await
}

async fn send_control(mut http: reqwest::Client, op: Control) -> CliResult<Value> {
    // Older managers ignore unknown spec fields. Fail closed instead of
    // starting an MLX executable with llama-server arguments.
    let mut payload = serde_json::to_value(&op).map_err(err)?;
    if let Control::Load { spec, access, .. } = &op {
        // Older managers cannot compare CUDA masks for this release hash,
        // even when the caller selected the cached executable explicitly.
        payload["op"] = json!(
            if assets::engine_key(&spec.binary) == Some("cuda-sm103-x64") {
                "load_sm103"
            } else if assets::gpu::is_gpu_binary(&spec.binary) {
                "load_gpu"
            } else if matches!(access, Access::Serve { named: true, .. }) {
                "load_named"
            } else if spec.version.is_some() || spec.adapter.is_some() {
                "load_adapter"
            } else if spec.execution != Execution::LlamaCpp {
                "load_planned"
            } else {
                "load"
            }
        );
    }
    // Retry once if the idle manager disappears or explicitly declines a
    // load before admission. A stop --all cancellation is always final.
    let mut retried = false;
    let url = format!("{BASE}/control");
    loop {
        match http.post(&url).json(&payload).send().await {
            Ok(response) => {
                if response.status() == 422
                    && matches!(op, Control::Load { .. })
                    && payload["op"] != "load"
                {
                    let code = if payload["op"] == "load_sm103" {
                        SM103_UNSUPPORTED
                    } else {
                        "native_runtime"
                    };
                    return Err(CliError::general(code, "A previous Grad manager is active. Stop its models and let the manager exit, then retry."));
                }
                let v: Value = response.json().await.map_err(err)?;
                let Some(error) = v["error"].as_str() else {
                    return Ok(v);
                };
                // Only a local 422 above can trigger protocol negotiation.
                let code = v["code"]
                    .as_str()
                    .filter(|c| *c != SM103_UNSUPPORTED)
                    .unwrap_or("native_runtime");
                if retried || !matches!(op, Control::Load { .. }) || code != MANAGER_DRAINING {
                    return Err(CliError::general(code, error));
                }
            }
            Err(e) if e.is_connect() || e.is_request() => match op {
                Control::Plan { .. } if e.is_connect() => return Ok(Value::Null),
                Control::StopAll if e.is_connect() => return Ok(json!([])),
                Control::List if retried && e.is_connect() => return Ok(json!([])),
                Control::Load { .. } | Control::Plan { .. } | Control::List if !retried => {}
                _ => return Err(err(e)),
            },
            Err(e) => return Err(err(e)),
        }
        if matches!(op, Control::Load { .. }) {
            start().await?;
            // Never reuse a pooled connection to the draining manager.
            http = client()?;
        }
        retried = true;
    }
}
#[cfg(unix)]
#[tokio::test]
async fn attach_plan_retries_a_disconnect_and_preserves_cancellation() {
    use tokio::{io::AsyncReadExt, net::UnixListener};
    for restart in [false, true] {
        let dir = tempfile::tempdir_in("/tmp").unwrap();
        let path = dir.path().join("manager.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let request = send_control(
            client_at(&path).unwrap(),
            Control::Plan {
                wait_for: Some("bundle".into()),
            },
        );
        let manager = tokio::spawn(async move {
            let (mut peer, _) = listener.accept().await.unwrap();
            peer.read_u8().await.unwrap();
            if !restart {
                // The idle manager unlinks the socket before closing connections.
                fs::remove_file(path).unwrap();
                return;
            }
            drop(peer);
            let app = axum::Router::new().route(
                "/control",
                axum::routing::post(|| async {
                    axum::Json(json!({"error":"Model startup cancelled by grad stop --all"}))
                }),
            );
            axum::serve(listener, app).await.unwrap();
        });
        let response = tokio::time::timeout(Duration::from_secs(3), request)
            .await
            .unwrap();
        manager.abort();
        if restart {
            assert!(response.unwrap_err().message.contains("grad stop --all"));
        } else {
            assert_eq!(response.unwrap(), Value::Null);
        }
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub enum Access {
    Session {
        owner: u32,
    },
    Serve {
        port: u16,
        owner: Option<u32>,
        #[serde(default)]
        named: bool,
    },
}
impl Access {
    fn owner(self) -> Option<u32> {
        match self {
            Self::Session { owner } => Some(owner),
            Self::Serve { owner, .. } => owner,
        }
    }
}

async fn load_worker(
    http: reqwest::Client,
    mut spec: Spec,
    access: Access,
    replan: impl std::future::Future<Output = CliResult<Spec>>,
) -> CliResult<Spec> {
    let submit = async |spec: &Spec| {
        send_control(
            http.clone(),
            Control::Load {
                worker_env: assets::worker_env(spec)?,
                spec: spec.clone(),
                access,
            },
        )
        .await
    };
    if let Err(error) = submit(&spec).await {
        // An older manager may have won startup during downloads. A 422
        // rejects the opcode before admission, so it is safe to replan once.
        // Only Grad-managed executables may switch builds.
        if !spec.managed || error.code != SM103_UNSUPPORTED {
            return Err(error);
        }
        spec = replan.await?;
        submit(&spec).await?;
    }
    Ok(spec)
}

#[cfg(unix)]
#[tokio::test]
async fn load_replans_when_an_older_manager_wins_startup() {
    use axum::{http::StatusCode, routing::post, Json, Router};
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let socket = dir.path().join("manager.sock");
    let listener = tokio::net::UnixListener::bind(&socket).unwrap();
    let (tx, mut requests) = tokio::sync::mpsc::unbounded_channel();
    let app = Router::new().route(
        "/control",
        post(move |Json(op): Json<Value>| {
            let status = if op["op"] == "load_sm103" {
                StatusCode::UNPROCESSABLE_ENTITY
            } else {
                StatusCode::OK
            };
            tx.send(op).unwrap();
            async move { (status, Json(Value::Null)) }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let spec = |key| {
        let mut spec = assets::gpu::test_spec(dir.path(), key, "");
        spec.execution = Execution::CompactCpu;
        spec
    };
    let sm103 = spec("cuda-sm103-x64");
    let access = Access::Session { owner: 42 };
    let mut explicit = sm103.clone();
    explicit.managed = false;
    explicit.execution = Execution::LlamaCpp;
    let refused = load_worker(client_at(&socket).unwrap(), explicit, access, async {
        panic!("an explicit executable must not be replaced")
    })
    .await
    .unwrap_err();
    assert!(refused.message.contains("previous Grad manager"));
    let request = requests.try_recv().unwrap();
    assert_eq!(request["op"], "load_sm103");
    assert_eq!(request["spec"]["managed"], false);

    let admitted = load_worker(client_at(&socket).unwrap(), sm103, access, async {
        Ok(spec("cuda-x64"))
    })
    .await
    .unwrap();
    server.abort();
    let first = requests.recv().await.unwrap();
    let retry = requests.recv().await.unwrap();
    assert_eq!(first["op"], "load_sm103");
    assert_eq!(retry["op"], "load_gpu");
    assert_eq!(retry["access"], first["access"]);
    assert_eq!(retry["spec"]["binary"], json!(admitted.binary));
    assert_eq!(assets::engine_key(&admitted.binary), Some("cuda-x64"));
}

/// Keep ownership scoped to the operation, including errors and Ctrl+C.
/// The manager also reaps dead PIDs when a client exits without releasing.
pub async fn with_worker<T>(
    ctx: &Ctx,
    source: &ModelRef,
    opts: &crate::cli::DownloadArgs,
    usage: Usage,
    access: Access,
    task: impl AsyncFnOnce(Spec) -> CliResult<T>,
) -> CliResult<T> {
    let plan = || prepare(ctx, source, opts, usage);
    let spec = plan().await?;
    let loading = format!(
        "Loading {} · {} · {} · {} token context…",
        model::version_name(&spec.model).unwrap_or(&spec.model),
        spec.execution.engine(),
        spec.quant,
        spec.context
    );
    let load = async {
        start().await?;
        load_worker(client()?, spec, access, plan()).await
    };
    tokio::pin!(load);
    let spec = tokio::select! {
        result = &mut load => result,
        _ = tokio::time::sleep(Duration::from_millis(350)), if crate::download::mode(ctx) != crate::download::Mode::Json => {
            ctx.out.note(loading);
            load.await
        }
    }?;
    let model = spec.model.clone();
    let task = task(spec);
    #[cfg(unix)]
    let result = {
        let mut shutdown = ctx.shutdown.subscribe();
        tokio::select! {
            r=task=>r,
            signal=shutdown.recv()=>match signal {
                Ok(rustix::process::Signal::TERM)=>Err(CliError::silent_exit(143)),
                _=>Err(CliError::interrupted("interrupted".to_owned())),
            },
        }
    };
    #[cfg(not(unix))]
    let result = task.await;
    if let Some(owner) = access.owner() {
        let _ = tokio::time::timeout(
            Duration::from_secs(2),
            control(Control::Release { model, owner }),
        )
        .await;
    }
    result
}
#[cfg(unix)]
pub async fn status(ctx: &Ctx, stop: Option<String>, all: bool) -> CliResult {
    if stop.as_deref().is_some_and(|s| s.trim().is_empty()) {
        return Err(CliError::usage("Provide a model ID or use grad stop --all"));
    }
    let v = if tokio::net::UnixStream::connect(socket()?).await.is_err() {
        if stop.is_some() {
            return Err(err("Model is not running"));
        }
        json!([])
    } else {
        control(match stop {
            Some(model) => Control::Stop {
                model: lookup_id(model),
            },
            None if all => Control::StopAll,
            None => Control::List,
        })
        .await?
    };
    if let Some(rows) = v.as_array() {
        if rows.is_empty() {
            ctx.out.line("No local models running")
        }
        for r in rows {
            ctx.out.line(format!(
                "{}  {}  {} ({})  context {}  pid {}  {}",
                r["model"].as_str().unwrap_or_default(),
                r["quantization"].as_str().unwrap_or_default(),
                r["engine"].as_str().unwrap_or("llama-cpp"),
                r["device"].as_str().unwrap_or("auto"),
                r["context"],
                r["pid"],
                r["endpoint"].as_str().unwrap_or("private")
            ));
            let mut details = Vec::new();
            if let (Some(n), Some(total)) =
                (r["offloaded_layers"].as_u64(), r["total_layers"].as_u64())
            {
                details.push(format!("{n}/{total} layers on GPU"));
            }
            if let (Some(active), Some(queued)) =
                (r["active_requests"].as_u64(), r["queued_requests"].as_u64())
            {
                details.push(format!("{active} active · {queued} queued"));
                if let Some(n) = r["slots"].as_u64().filter(|n| *n > 1) {
                    details.push(format!("{n} slots"));
                }
            }
            if !details.is_empty() {
                ctx.out.line(format!("  {}", details.join(" · ")));
            }
            if let Some(version) = r["version"].as_str() {
                ctx.out.line(format!(
                    "  {version} · {}",
                    r["base_model"].as_str().unwrap_or("merged")
                ));
            }
        }
    }
    ctx.out.done(&v)
}
pub fn logs(ctx: &Ctx, model: Option<String>) -> CliResult {
    let model = model.map(lookup_id);
    let path = root()?.join("events.jsonl");
    let bytes = if path.exists() {
        fs::read_to_string(path)?
    } else {
        String::new()
    };
    let rows: Vec<Value> = bytes
        .lines()
        .rev()
        .filter_map(|s| serde_json::from_str::<Value>(s).ok())
        .filter(|v| {
            model.as_deref().is_none_or(|filter| {
                v["model"]
                    .as_str()
                    .is_some_and(|id| id == filter || model::version_name(id) == Some(filter))
            })
        })
        .take(100)
        .collect();
    for row in rows.iter().rev() {
        ctx.out.line(row.to_string())
    }
    ctx.out.done(&rows)
}

pub async fn running(id: &str) -> CliResult<bool> {
    let rows = control(Control::List).await?;
    Ok(rows.as_array().is_some_and(|v| {
        v.iter()
            .any(|r| r["model"] == id && r["endpoint"].is_string())
    }))
}
