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
    Plan,
    #[serde(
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
async fn control(op: Control) -> CliResult<Value> {
    let http = client()?;
    // Older managers ignore unknown spec fields. Fail closed instead of
    // starting an MLX executable with llama-server arguments.
    let mut payload = serde_json::to_value(&op).map_err(err)?;
    if matches!(&op, Control::Load {spec,..} if assets::gpu::is_gpu_binary(&spec.binary)) {
        payload["op"] = json!("load_gpu");
    } else if matches!(
        &op,
        Control::Load {
            access: Access::Serve { named: true, .. },
            ..
        }
    ) {
        payload["op"] = json!("load_named");
    } else if matches!(&op, Control::Load{spec,..} if spec.version.is_some() || spec.adapter.is_some())
    {
        payload["op"] = json!("load_adapter");
    } else if matches!(&op, Control::Load{spec,..} if spec.execution!=Execution::LlamaCpp) {
        payload["op"] = json!("load_planned");
    }
    let send = || http.post(format!("{BASE}/control")).json(&payload).send();
    // An idle manager may exit between the socket probe and the first request.
    // Retry transport failures only, never a response from the manager or a generation.
    let response = match send().await {
        Ok(response) => response,
        Err(e) if e.is_connect() || e.is_request() => {
            match op {
                Control::Load { .. } => start().await?,
                Control::StopAll if e.is_connect() => return Ok(json!([])),
                Control::List => {}
                _ => return Err(err(e)),
            }
            match send().await {
                Err(e) if e.is_connect() && matches!(op, Control::List) => return Ok(json!([])),
                other => other.map_err(err)?,
            }
        }
        Err(e) => return Err(err(e)),
    };
    if response.status() == 422
        && matches!(
            payload["op"].as_str(),
            Some("load_gpu" | "load_planned" | "load_adapter" | "load_named")
        )
    {
        return Err(err("A previous Grad manager is active. Stop its models and let the manager exit, then retry."));
    }
    let v: Value = response.json().await.map_err(err)?;
    if let Some(error) = v["error"].as_str() {
        return Err(err(error));
    }
    Ok(v)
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

/// Keep ownership scoped to the operation, including errors and Ctrl+C.
/// The manager also reaps dead PIDs when a client exits without releasing.
pub async fn with_worker<T>(
    ctx: &Ctx,
    spec: Spec,
    access: Access,
    task: impl std::future::Future<Output = CliResult<T>>,
) -> CliResult<T> {
    let loading = format!(
        "Loading {} · {} · {} · {} token context…",
        model::version_name(&spec.model).unwrap_or(&spec.model),
        spec.execution.engine(),
        spec.quant,
        spec.context
    );
    let model = spec.model.clone();
    let load = async {
        start().await?;
        control(Control::Load {
            worker_env: assets::worker_env(&spec)?,
            spec,
            access,
        })
        .await
    };
    tokio::pin!(load);
    tokio::select! {
        result = &mut load => { result?; }
        _ = tokio::time::sleep(Duration::from_millis(350)), if crate::download::mode(ctx) != crate::download::Mode::Json => {
            ctx.out.note(loading);
            load.await?;
        }
    }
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
