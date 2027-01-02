//! Local integration stack shared by the SDK, CLI and worker live suites.
//! Stdout is a single JSON record. Closing stdin or signalling the process
//! stops the workers, API replicas and test containers.
mod cloud;
mod containers;
mod inference;
mod langfuse;
mod proxy;

use axum::Router;
use base64::{engine::general_purpose::STANDARD, Engine};
use clap::Parser;
use containers::Services;
pub use containers::{bucket, Bucket, TestBucket};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env, io,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{
    net::TcpListener,
    process::{Child, Command},
    time::{sleep, timeout},
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub const METRICS_TOKEN: &str = "grad_e2e_metrics_token";

/// Configure the in-process server in single-test integration binaries.
pub fn enable_test_metrics() {
    env::remove_var("METRICS_PORT");
    env::set_var("METRICS_ENABLED", "true");
    env::set_var("METRICS_TOKEN", METRICS_TOKEN);
}

const API_KEY: &str = "grad_e2e_admin_key";
const TRAINER_KEY: &str = "grad_e2e_trainer_key";
const ORCHESTRATOR_KEY: &str = "grad_e2e_orchestrator_key";
// Synthetic identity for the local Cloud fixture's independent CPU worker.
const IMPORT_FIXTURE: &str = "grad-test-import-worker";
const CLOUD_WORKSPACE_ID: &str = "0198ae5a-2529-7c1a-801b-dc9d5f876a90";
const JUDGES: [&str; 3] = [
    "anthropic/claude-sonnet-5-5",
    "anthropic/claude-opus-5-5",
    "openai/gpt-6.1-sol",
];

#[derive(Parser)]
pub struct Args {
    #[arg(skip)]
    pub load_jobs: Option<usize>,
    #[arg(long)]
    cloud: bool,
    #[arg(long, default_value = "api_key", value_parser = ["api_key", "none"])]
    auth: String,
    #[arg(long, default_value = "none", value_parser = ["none", "reference", "torch"])]
    worker: String,
    #[arg(long)]
    online: bool,
    #[arg(long)]
    database_url: Option<String>,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u16).range(1..))]
    replicas: u16,
    #[arg(long, default_value_t = 0)]
    drop_worker_ack_every: usize,
}

async fn listen(router: Router) -> Result<String> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let url = format!("http://{}", listener.local_addr()?);
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, router).await {
            eprintln!("test fixture: {e}")
        }
    });
    Ok(url)
}

fn native_server() -> Result<PathBuf> {
    let path = match env::var_os("GRAD_TEST_NATIVE_SERVER") {
        Some(path) => PathBuf::from(path),
        None => {
            env::current_exe()?.with_file_name(format!("grad-server{}", env::consts::EXE_SUFFIX))
        }
    };
    if !path.is_file() {
        return Err(
            "Build grad-server alongside grad-test-stack or set GRAD_TEST_NATIVE_SERVER".into(),
        );
    }
    Ok(path.canonicalize()?)
}

#[derive(Serialize)]
struct Replica {
    url: String,
    pid: u32,
}

#[derive(Default)]
struct Processes(Vec<Child>);
impl Processes {
    fn spawn(&mut self, cmd: &mut Command) -> Result<&mut Child> {
        let child = cmd
            .stdin(Stdio::null())
            .stdout(io::stderr())
            .kill_on_drop(true)
            .spawn()?;
        self.0.push(child);
        Ok(self.0.last_mut().unwrap())
    }

    async fn stop(&mut self) {
        #[cfg(unix)]
        for child in self.0.iter_mut().rev() {
            use rustix::process::{kill_process, Pid, Signal};
            if let Some(pid) = child.id().and_then(|id| Pid::from_raw(id as i32)) {
                let _ = kill_process(pid, Signal::TERM);
            }
        }
        let _ = timeout(Duration::from_secs(10), async {
            for child in self.0.iter_mut().rev() {
                let _ = child.wait().await;
            }
        })
        .await;
        for mut child in self.0.drain(..) {
            if child.id().is_some() {
                let _ = child.kill().await;
            }
        }
    }

    async fn replica(&mut self, cmd: &mut Command) -> Result<(Replica, String)> {
        let public = TcpListener::bind(("127.0.0.1", 0)).await?;
        let internal = TcpListener::bind(("127.0.0.1", 0)).await?;
        let addr = public.local_addr()?;
        let private = internal.local_addr()?;
        drop((public, internal));
        let child = self.spawn(
            cmd.env("PORT", addr.port().to_string())
                .env("INTERNAL_PORT", private.port().to_string()),
        )?;
        let pid = child.id().unwrap();
        let url = format!("http://{addr}");
        let client = reqwest::Client::builder().no_proxy().build()?;
        timeout(Duration::from_secs(60), async {
            loop {
                if let Some(status) = child.try_wait()? {
                    return Result::Err(format!("grad-server exited: {status}").into());
                }
                if client
                    .get(format!("{url}/health/ready"))
                    .send()
                    .await
                    .is_ok_and(|r| r.status().is_success())
                {
                    return Ok(());
                }
                sleep(Duration::from_millis(150)).await;
            }
        })
        .await
        .map_err(|_| "grad-server did not become ready in 60s")??;
        Ok((Replica { url, pid }, format!("http://{private}")))
    }
}

fn server_command(
    native: &Path,
    services: &Services,
    scratch: &Path,
    auth: &str,
) -> Result<Command> {
    let mut secret = [0; 32];
    getrandom::fill(&mut secret)?;
    let judges: Vec<_> = JUDGES
        .map(|id| json!({"id":id,"price_per_million_tokens_usd":3}))
        .into();
    let orchestrators = json!([{
        "label": "e2e",
        "sha256": hex::encode(Sha256::digest(ORCHESTRATOR_KEY)),
        "kinds": ["train", "import"],
    }]);
    let mut cmd = Command::new(native);
    cmd.env("HOST", "127.0.0.1")
        .env("DATABASE_URL", &services.database)
        .env("REDIS_URL", &services.redis)
        .env("S3_BUCKET", services.s3.bucket)
        .env("S3_ENDPOINT", &services.s3.endpoint)
        .env_remove("S3_PUBLIC_ENDPOINT")
        .env("S3_REGION", services.s3.region)
        .env("AWS_ACCESS_KEY_ID", &services.s3.access_key_id)
        .env("AWS_SECRET_ACCESS_KEY", &services.s3.secret_access_key)
        .env_remove("AWS_SESSION_TOKEN")
        .env("GRAD_DEV_MODELS", "1")
        .env("GRAD_STORAGE_DIR", scratch.join("storage"))
        .env("GRAD_JUDGE_MODELS_JSON", serde_json::to_string(&judges)?)
        .env_remove("METRICS_PORT")
        .env("METRICS_ENABLED", "true")
        .env("METRICS_TOKEN", METRICS_TOKEN)
        .env("TRAINER_API_KEY", TRAINER_KEY)
        .env("GRAD_WORKER_AUTH", "static,lease")
        .env("GRAD_ORCHESTRATOR_KEYS_JSON", orchestrators.to_string())
        .env("MAINTENANCE_INTERVAL_MS", "500")
        .env("GRAD_SECRETS_KEY", STANDARD.encode(secret))
        .env("SOURCE_SYNC_INTERVAL_SECONDS", "0")
        .env("AUTH_MODE", auth);
    Ok(cmd)
}

async fn tiny_models(python: &Path, trainer: &Path, scratch: &Path) -> Result<Value> {
    let out = Command::new(python)
        .args([
            "-c",
            r#"
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, 'tests')
from fixtures import tiny_models as t
t.ensure_tiny_models()
t.atexit.unregister(t.shutil.rmtree)
loras=t.build_tiny_loras(Path(tempfile.mkdtemp(prefix='grad-tiny-lora-')))
print(json.dumps({'paths':json.loads(os.environ['GRAD_MODEL_PATHS']),**loras}))
"#,
        ])
        .env("TMPDIR", scratch)
        .env("PYTHONPATH", ".")
        .current_dir(trainer)
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .output()
        .await?;
    if !out.status.success() {
        return Err("building tiny models failed".into());
    }
    Ok(serde_json::from_str(
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .last()
            .ok_or("missing tiny models")?,
    )?)
}

async fn launch(
    args: &Args,
    scratch: &Path,
    services: &Services,
    cloud: Option<&cloud::Cloud>,
    inference: &str,
    processes: &mut Processes,
) -> Result<Value> {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()?;
    let trainer = repo.join("server/trainer");
    let native = native_server()?;
    let langfuse = langfuse::start().await?;
    let mut server = server_command(&native, services, scratch, &args.auth)?;
    if let Some(jobs) = args.load_jobs {
        server.env(
            "GRAD_MAX_RUNNING_PER_WORKSPACE_TRAIN",
            jobs.max(8).to_string(),
        );
    }
    let workspace = if let Some(cloud) = cloud {
        server
            .env(
                "TRAINER_KEYS_JSON",
                json!([{
                    "sha256":hex::encode(Sha256::digest(IMPORT_FIXTURE)),
                    "kinds":["import"]
                }])
                .to_string(),
            )
            .env_remove("GRAD_INFERENCE_BASE_URL")
            .envs(&cloud.env);
        CLOUD_WORKSPACE_ID
    } else {
        server
            .env("ADMIN_API_KEY_HASH", hex::encode(Sha256::digest(API_KEY)))
            .env("GRAD_INFERENCE_BASE_URL", inference);
        "ws_e2e"
    };
    server
        .env("DEFAULT_WORKSPACE_ID", workspace)
        .current_dir(repo.join("server"));
    let mut replicas = Vec::new();
    let mut internal = None;
    for _ in 0..args.replicas {
        let (replica, url) = processes.replica(&mut server).await?;
        replicas.push(replica);
        internal.get_or_insert(url);
    }
    let base = &replicas[0].url;
    let fault = proxy::start(vec![base.clone()], 0).await?;
    let worker_url = if replicas.len() > 1 || args.drop_worker_ack_every > 0 {
        proxy::start(
            replicas.iter().map(|r| r.url.clone()).collect(),
            args.drop_worker_ack_every,
        )
        .await?
    } else {
        base.clone()
    };
    let worker_env = [
        ("GRAD_SERVER_URL", worker_url.as_str()),
        ("TRAINER_API_KEY", TRAINER_KEY),
        ("GRAD_POLL_INTERVAL_S", "0.2"),
    ];
    let mut eval = Command::new(&native);
    eval.args(["worker", "--kinds", "eval"])
        .env_remove("GRAD_WORKER_TOKEN")
        .env_remove("GRAD_WORKER_TOKEN_FILE")
        .envs(worker_env)
        .env("GRAD_WORKER_ID", "harness-eval-worker")
        .env("GRAD_LEASE_SECONDS", "30");
    if let Some(c) = cloud {
        eval.env("GRAD_CLOUD_GATEWAY_URL", &c.env["GRAD_CLOUD_GATEWAY_URL"])
            .env("GRAD_CLOUD_GATEWAY_TOKEN", &c.gateway_token);
    } else {
        eval.env("GRAD_INFERENCE_BASE_URL", inference)
            .env("GRAD_INFERENCE_API_KEY", "sk-fake-inference");
    }
    let eval_pid = processes.spawn(&mut eval)?.id();
    let python = env::var_os("GRAD_TRAINER_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("python3"));
    let tiny = if args.worker == "torch" {
        tiny_models(&python, &trainer, scratch).await?
    } else {
        json!({"paths":{}})
    };
    let mut worker = Command::new(python);
    worker
        .args(["-m", "grad_trainer.worker"])
        .env_remove("GRAD_WORKER_TOKEN")
        .env_remove("GRAD_WORKER_TOKEN_FILE")
        .current_dir(trainer)
        .envs(worker_env)
        .env("PYTHONPATH", ".")
        .env("GRAD_WORKDIR", scratch.join("worker"));
    if args.worker == "none" {
        worker
            .env("GRAD_WORKER_KINDS", "dataset")
            .env("GRAD_WORKER_ID", "harness-fold-worker")
            .env("GRAD_TRAINER_BACKEND", "reference")
            .env("GRAD_WORKER_GPU", "none");
    } else {
        worker
            .env("GRAD_TRAINER_BACKEND", &args.worker)
            .env("GRAD_MODEL_PATHS", tiny["paths"].to_string())
            .env("GRAD_SOURCES_EGRESS_ALLOW", "127.0.0.1/32")
            .env("GRAD_SOURCES_SETTLE_SECONDS", "0");
        if !args.online {
            worker.env("GRAD_OFFLINE", "1").env("HF_HUB_OFFLINE", "1");
        }
    }
    if args.cloud {
        if args.worker != "none" {
            worker.env("GRAD_WORKER_KINDS", "train,trainer");
            processes.spawn(&mut worker)?;
            worker
                .env_remove("GRAD_WORKER_METRICS_PORT")
                .env("GRAD_WORKER_KINDS", "import,dataset");
        }
        // With --worker none, run folds only as before.
        worker
            .env("TRAINER_API_KEY", IMPORT_FIXTURE)
            .env("GRAD_WORKER_GPU", "none")
            .env("GRAD_WORKER_ID", "harness-import-worker")
            .env("GRAD_WORKDIR", scratch.join("import-worker"));
    }
    processes.spawn(&mut worker)?;
    let ui = (!args.cloud && repo.join("server/ui/dist/index.html").exists())
        .then(|| format!("{base}/"));
    let record = json!({
        "base_url": base,
        "api_key": API_KEY,
        "trainer_key": TRAINER_KEY,
        "internal_url": internal,
        "orchestrator_key": ORCHESTRATOR_KEY,
        "inference_url": inference,
        "cloud_url": cloud.map(|c| &c.url),
        "workspace_id": workspace,
        "mode": if args.cloud { "cloud" } else { "self_hosted" },
        "worker": args.worker,
        "model_paths": tiny["paths"],
        "tiny_lora": tiny["lora"],
        "tiny_lora_invalid": tiny["lora_invalid"],
        "fault_url": fault,
        "worker_url": worker_url,
        "replicas": replicas,
        "eval_worker_pid": eval_pid,
        "langfuse_url": langfuse,
        "langfuse_secret": langfuse::SECRET,
        "s3": services.s3,
        "ui_url": ui,
    });
    Ok(record)
}

/// Both binaries should free their disposable containers on normal termination.
pub async fn termination() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).expect("install SIGTERM listener");
        tokio::select! {
            _ = term.recv() => (),
            _ = tokio::signal::ctrl_c() => (),
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}

/// Keep the same fixtures, startup and teardown for SDK tests and SSE measurements.
pub async fn with_stack<F>(
    mut args: Args,
    shutdown: impl std::future::Future<Output = ()>,
    run: impl FnOnce(Value, String) -> F,
) -> Result<()>
where
    F: std::future::Future<Output = Result<()>>,
{
    let mut scratch = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        scratch.permissions(std::fs::Permissions::from_mode(0o700));
    }
    let scratch = scratch.prefix("grad-stack-").tempdir()?;
    let mut processes = Processes::default();
    let mut services = None;
    let mut cloud = None;
    let stack = async {
        let inference = inference::start().await?;
        let resources = Services::start(
            scratch.path(),
            args.database_url.take(),
            args.load_jobs.is_some(),
        )
        .await?;
        if args.cloud {
            cloud = Some(cloud::start(&resources.database, &inference, scratch.path()).await?);
        }
        let services = services.insert(resources);
        let record = launch(
            &args,
            scratch.path(),
            services,
            cloud.as_ref(),
            &inference,
            &mut processes,
        )
        .await?;
        run(record, services.database.clone()).await
    };
    let result = tokio::select! {
        biased;
        _ = shutdown => Ok(()),
        result = stack => result,
    };
    processes.stop().await;
    if let Some(c) = cloud {
        c.close().await;
    }
    result
}
