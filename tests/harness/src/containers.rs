//! Only disposable, loopback-bound fixtures are owned by this process.
use crate::Result;
use serde::Serialize;
use serde_json::json;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};
use tokio::time::{sleep, timeout};
use uuid::Uuid;

const POSTGRES: &str =
    "postgres:17-alpine@sha256:f9cf3e1f0066f0eb0c48707d864f0ac5941e9ff454a072077d97a4d278d07d73";
const S3: &str = "chrislusf/seaweedfs:4.47@sha256:ce9e796f1fe6f06968f4c04bdaf8f678dad9c8acdfef3d244133d71bfa6bf882";
const VALKEY: &str = "valkey/valkey:8.1.9-alpine3.24@sha256:4934d214fd7e091d4ee77b398945b3fd62c6dd0ac71d8b79e2e3cbad8364f3b1";
const LABEL: &str = "io.gradiated.test-stack=1";

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Bucket {
    pub endpoint: String,
    pub bucket: &'static str,
    pub region: &'static str,
    pub access_key_id: String,
    pub secret_access_key: String,
}

struct Container(String);

impl Drop for Container {
    fn drop(&mut self) {
        let _ = Command::new("docker")
            .args(["rm", "-f", "-v", &self.0])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

fn docker(cmd: &mut Command) -> Result<String> {
    let output = cmd.output()?;
    if !output.status.success() {
        return Err(format!("Docker failed: {}", String::from_utf8_lossy(&output.stderr)).into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

// SIGKILL bypasses Drop. Limit recovery to containers explicitly marked by this harness.
pub fn reap_stale() -> Result<()> {
    let ids =
        docker(Command::new("docker").args(["ps", "-aq", "--filter", &format!("label={LABEL}")]))?;
    if ids.is_empty() {
        return Ok(());
    }
    let entries = docker(
        Command::new("docker")
            .args(["inspect", "--format", "{{.Id}} {{.Created}}"])
            .args(ids.lines()),
    )?;
    for line in entries.lines() {
        if let Some((id, created)) = line.split_once(' ') {
            if OffsetDateTime::now_utc() - OffsetDateTime::parse(created, &Rfc3339)?
                > time::Duration::hours(2)
            {
                drop(Container(id.into()));
            }
        }
    }
    Ok(())
}

async fn start(
    name: &str,
    port: u16,
    options: &[&str],
    health: &str,
    image: &str,
    args: &[&str],
) -> Result<(Container, String)> {
    let id = docker(
        Command::new("docker")
            .args([
                "run",
                "-d",
                "--rm",
                "--label",
                LABEL,
                "--name",
                &format!("{name}-{}", std::process::id()),
                "-p",
                &format!("127.0.0.1::{port}"),
            ])
            .args(options)
            .arg(image)
            .args(args),
    )?;
    let container = Container(id);
    let addr = docker(Command::new("docker").args(["port", &container.0, &format!("{port}/tcp")]))?;
    timeout(Duration::from_secs(60), async {
        loop {
            let ok = tokio::process::Command::new("docker")
                .args(["exec", &container.0, "sh", "-ec", health])
                .kill_on_drop(true)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await?;
            if ok.success() {
                return std::io::Result::Ok(());
            }
            sleep(Duration::from_millis(200)).await;
        }
    })
    .await
    .map_err(|_| format!("{name} did not become ready in 60s"))??;
    Ok((container, addr))
}

pub struct Services {
    pub database: String,
    pub redis: String,
    pub s3: Bucket,
    _containers: Vec<Container>,
}

impl Services {
    pub async fn start(root: &Path, database: Option<String>, instrument: bool) -> Result<Self> {
        let _ = reap_stale();
        let mut containers = Vec::new();
        let database = if let Some(url) = database {
            url
        } else {
            let password = Uuid::new_v4().simple().to_string();
            let mut options = vec!["-c", "max_connections=300", "-c", "fsync=off"];
            if instrument {
                options.extend(["-c", "shared_preload_libraries=pg_stat_statements"]);
            }
            let (pg, addr) = start(
                "gradr5-pg",
                5432,
                &[
                    "--tmpfs",
                    "/var/lib/postgresql/data:rw,size=512m",
                    "-e",
                    &format!("POSTGRES_PASSWORD={password}"),
                ],
                "pg_isready -h 127.0.0.1 -U postgres",
                POSTGRES,
                &options,
            )
            .await?;
            containers.push(pg);
            format!("postgres://postgres:{password}@{addr}/postgres")
        };
        let (vk, addr) = start(
            "grad-valkey",
            6379,
            &["--tmpfs", "/data:rw,mode=1777,size=256m"],
            "valkey-cli ping | grep -q PONG",
            VALKEY,
            &[
                "valkey-server",
                "--save",
                "",
                "--appendonly",
                "yes",
                "--appendfsync",
                "everysec",
            ],
        )
        .await?;
        containers.push(vk);
        let redis = format!("redis://{addr}");
        let (seaweed, s3) = bucket_container(root).await?;
        containers.push(seaweed);
        Ok(Self {
            database,
            redis,
            s3,
            _containers: containers,
        })
    }
}

async fn bucket_container(root: &Path) -> Result<(Container, Bucket)> {
    let access_key_id = format!("gradtest{}", Uuid::new_v4().simple());
    let secret_access_key = Uuid::new_v4().simple().to_string();
    let path = root.join("s3.json");
    fs::write(
        &path,
        serde_json::to_vec(&json!({"identities":[{
            "name":"grad","credentials":[{"accessKey":access_key_id,"secretKey":secret_access_key}],
            "actions":["Admin","Read","Write","List","Tagging"]
        }]}))?,
    )?;
    // The non-root service reads only this bind-mounted file from the private scratch directory.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644))?;
    }
    // Unique per bucket, so one process can start several.
    let name = format!("gradr8-s3-{}", &Uuid::new_v4().simple().to_string()[..8]);
    let (seaweed, addr) = start(
        &name,
        8333,
        &[
            "--tmpfs",
            "/data:rw,mode=1777,size=12g",
            "-v",
            &format!("{}:/etc/seaweedfs/s3.json:ro", path.display()),
        ],
        concat!(
            "wget -q -O /dev/null http://127.0.0.1:8333/healthz && ",
            "wget -q -O /dev/null http://127.0.0.1:8888/buckets/grad-test/"
        ),
        S3,
        &[
            "mini",
            "-dir=/data",
            "-s3.config=/etc/seaweedfs/s3.json",
            "-bucket=grad-test",
            "-webdav=false",
            "-admin.ui=false",
            "-s3.port.iceberg=0",
            "-s3.port.lance=0",
            "-master.telemetry=false",
        ],
    )
    .await?;
    let s3 = Bucket {
        endpoint: format!("http://{addr}"),
        bucket: "grad-test",
        region: "us-east-1",
        access_key_id,
        secret_access_key,
    };
    Ok((seaweed, s3))
}

/// A disposable bucket and nothing else, for tests that need real S3.
pub struct TestBucket {
    pub s3: Bucket,
    _container: Container,
    _config: tempfile::TempDir,
}

/// Starts the stack's SeaweedFS bucket alone. Needs Docker.
pub async fn bucket() -> Result<TestBucket> {
    let _ = reap_stale();
    let config = tempfile::tempdir()?;
    let (container, s3) = bucket_container(config.path()).await?;
    Ok(TestBucket {
        s3,
        _container: container,
        _config: config,
    })
}
