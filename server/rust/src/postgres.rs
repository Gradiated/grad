//! A user-owned PostgreSQL 17 cluster, reachable only through a private socket.
//! PostgreSQL packages are fetched as archives, without running package scripts.
use base64::{engine::general_purpose::STANDARD, Engine};
use flate2::read::GzDecoder;
use serde::Deserialize;
use sha2::{Digest, Sha512};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

const VERSION: &str = "17.12.0-beta.19";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// SHA-512 digests from the exact platform package's dist.integrity.
fn package(os: &str, arch: &str) -> Result<(&'static str, &'static str)> {
    match (os,arch) {
        ("linux","x86_64") => Ok(("linux-x64","8N6O9R9fadbb8Fnab2DUwhjVr4zKck8+Z1kTuEKiMdPvlzySv1vVNZLCttsv3ErkIkDwvHq0eWBNi9kAmfrPcw==")),
        ("linux","aarch64") => Ok(("linux-arm64","bPk8zsRrSSTxWR8Hd2UMeurcEHVmebpA870mbHBkFLN8VoxRURrj3sZ0ab/KksI6AsBa0QTedHxjensGjyBokQ==")),
        ("macos","aarch64") => Ok(("darwin-arm64","9JObUQ/ocZG31vGTi6dRppA98Y5SaYFs2xfyEtioMTs2V79aO+kb5l2U7ElnVNcmKr+/uXLzsVkAiNEwD81BMw==")),
        ("macos","x86_64") => Ok(("darwin-x64","zHseOdcPUfHkbUfvqSzsblUZYucSdPGUxDLOHUX4yGVpyD5r4UcWceQNaRd66URZYjhPGguL2FBRLLIQbT4C2g==")),
        _ => Err("Set GRAD_DATABASE_URL to use an existing PostgreSQL database on this platform".into()),
    }
}

#[derive(Deserialize)]
struct Link {
    source: PathBuf,
    target: PathBuf,
}

fn restore_links(root: &Path) -> Result<()> {
    for Link { source, target } in
        serde_json::from_reader::<_, Vec<Link>>(File::open(root.join("pg-symlinks.json"))?)?
    {
        // The native distributions only need aliases within the lib directory.
        if [source.as_path(), target.as_path()]
            .iter()
            .any(|p| p.parent() != Some(Path::new("native/lib")))
        {
            return Err("Invalid library link in the PostgreSQL package".into());
        }
        let lib = root.join("lib");
        fs::hard_link(
            lib.join(source.file_name().unwrap()),
            lib.join(target.file_name().unwrap()),
        )?;
    }
    Ok(())
}

fn installed(bin: &Path) -> bool {
    ["pg_ctl", "postgres", "initdb"]
        .iter()
        .all(|exe| bin.join(exe).is_file())
}

// Foreground launches inherit stderr, whose reader can exit during startup.
fn report(message: impl std::fmt::Display) {
    let _ = writeln!(std::io::stderr().lock(), "{message}");
}

async fn lock_package(cache: &Path, package: &str) -> std::io::Result<File> {
    let path = cache.join(format!(".{package}.lock"));
    let lock = File::options().create(true).append(true).open(path)?;
    let mut waiting = false;
    // Startup owns cancellation. Several downloads may queue behind this lock,
    // so a single download timeout cannot bound the wait for the cache.
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(fs::TryLockError::WouldBlock) => {
                if !waiting {
                    report("Waiting for another PostgreSQL 17 installer");
                    waiting = true;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            Err(fs::TryLockError::Error(err)) => return Err(err),
        }
    }
}

async fn install(dir: &Path) -> Result<PathBuf> {
    let (platform, digest) = package(std::env::consts::OS, std::env::consts::ARCH)?;
    let package = format!("pg-{VERSION}-{platform}");
    let legacy = dir.join(&package).join("bin");
    if installed(&legacy) {
        return Ok(legacy);
    }
    let cache = std::env::var_os("GRAD_LOCAL_POSTGRES_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.to_owned());
    fs::create_dir_all(&cache)?;
    let dest = cache.join(&package);
    if installed(&dest.join("bin")) {
        return Ok(dest.join("bin"));
    }

    // Different clusters can share a cache. Recheck after the previous publisher exits.
    let _guard = lock_package(&cache, &package).await?;
    if installed(&dest.join("bin")) {
        return Ok(dest.join("bin"));
    }
    report(format_args!(
        "Downloading PostgreSQL 17 for {platform} (once per version)"
    ));
    let url = format!(
        "https://registry.npmjs.org/@embedded-postgres/{platform}/-/{platform}-{VERSION}.tgz"
    );
    // Publish by same-filesystem rename. Only this package's lock holder may
    // clean up staging directories left by an interrupted download.
    let prefix = format!(".{package}.partial-");
    // A read-only partial from a previous install need not block a new one.
    if let Ok(entries) = fs::read_dir(&cache) {
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with(&prefix)
                && entry.file_type().is_ok_and(|kind| kind.is_dir())
            {
                let _ = fs::remove_dir_all(entry.path());
            }
        }
    }
    let temp = tempfile::Builder::new()
        .prefix(&prefix)
        .tempdir_in(&cache)?;
    let archive = temp.path().join("postgres.tgz");
    let mut file = File::create_new(&archive)?;
    let mut hash = Sha512::new();
    let mut size = 0;
    let mut response = reqwest::Client::builder()
        .https_only(true)
        .timeout(Duration::from_secs(300))
        .build()?
        .get(url)
        .send()
        .await?
        .error_for_status()?;
    let mib = 1024 * 1024;
    let total = response
        .content_length()
        .map(|n| format!(" of {} MiB", n.div_ceil(mib)))
        .unwrap_or_default();
    let mut progress = std::time::Instant::now();
    while let Some(bytes) = response.chunk().await? {
        size += bytes.len();
        if size > 256 * 1024 * 1024 {
            return Err("PostgreSQL download exceeded size limit".into());
        }
        hash.update(&bytes);
        file.write_all(&bytes)?;
        if progress.elapsed() >= Duration::from_secs(5) {
            report(format_args!(
                "Downloading PostgreSQL 17: {} MiB{total}",
                size as u64 / mib
            ));
            progress = std::time::Instant::now();
        }
    }
    drop(file);
    if STANDARD.encode(hash.finalize()) != digest {
        return Err("PostgreSQL archive checksum mismatch".into());
    }
    report("PostgreSQL 17 verified. Installing…");
    let mut tar = tar::Archive::new(GzDecoder::new(File::open(archive)?));
    tar.unpack(temp.path())?;
    let native = temp.path().join("package/native");
    restore_links(&native)?;
    if !installed(&native.join("bin")) {
        return Err("Incomplete PostgreSQL package".into());
    }
    if installed(&dest.join("bin")) {
        return Ok(dest.join("bin"));
    }
    if dest.try_exists()? {
        fs::rename(&dest, temp.path().join("incomplete"))?;
    }
    fs::rename(native, &dest)?;
    Ok(dest.join("bin"))
}

fn stop(ctl: &Path, data: &Path, log: &Path) -> Result<()> {
    let status = Command::new(ctl)
        .arg("-D")
        .arg(data)
        .args(["-m", "fast", "-w", "stop"])
        .stdout(Stdio::null())
        .status()?;
    if !status.success() {
        return Err(format!("Could not stop PostgreSQL. See {}", log.display()).into());
    }
    Ok(())
}

// The Grad lock is held, but pg_ctl detaches the postmaster. After a crash it
// can still be listening on the previous process's private socket.
#[cfg(unix)]
fn recover(ctl: &Path, data: &Path, log: &Path) -> Result<()> {
    let pidfile = data.join("postmaster.pid");
    if !pidfile.try_exists()? {
        return Ok(());
    }
    let status = Command::new(ctl)
        .arg("-D")
        .arg(data)
        .arg("status")
        .stdout(Stdio::null())
        .status()?;
    match status.code() {
        // Leave stale PID files to PostgreSQL's own startup checks.
        Some(3) => return Ok(()),
        Some(0) => (),
        _ => return Err(format!("Cannot check PostgreSQL status. See {}", log.display()).into()),
    }

    let record = fs::read_to_string(pidfile)?;
    let socket = managed_socket(data, &record)?;
    stop(ctl, data, log)?;
    let _ = fs::remove_dir(socket);
    Ok(())
}

#[cfg(unix)]
fn managed_socket<'a>(data: &Path, record: &'a str) -> Result<&'a Path> {
    use std::os::unix::net::UnixStream;

    // pg_ctl status alone checks only that a PID exists. Avoid signalling a
    // reused PID or a cluster started independently on a different socket.
    let fields = record.lines().take(5).collect::<Vec<_>>();
    let [pid, directory, _, "5432", socket] = fields[..] else {
        return Err("Unexpected PostgreSQL PID file".into());
    };
    if Path::new(directory) != data
        || !socket.starts_with("/tmp/grad-pg-")
        || Path::new(socket).parent() != Some(Path::new("/tmp"))
    {
        return Err("PostgreSQL is running outside the managed Grad socket".into());
    }
    let socket = Path::new(socket);
    let lock = fs::read_to_string(socket.join(".s.PGSQL.5432.lock"))?;
    if lock.lines().next() != Some(pid)
        || UnixStream::connect(socket.join(".s.PGSQL.5432")).is_err()
    {
        return Err("Cannot verify ownership of the running PostgreSQL server".into());
    }
    Ok(socket)
}

pub struct Cluster {
    ctl: PathBuf,
    data: PathBuf,
    socket: tempfile::TempDir,
    log: PathBuf,
    _lock: File,
}

impl Cluster {
    pub async fn start(root: &Path) -> Result<Self> {
        #[cfg(unix)]
        if rustix::process::geteuid().is_root() {
            return Err("PostgreSQL needs a non-root user. Run Grad as your normal user or set GRAD_DATABASE_URL.".into());
        }
        fs::create_dir_all(root)?;
        let root = root.canonicalize()?;
        let lock = File::create(root.join("postgres.lock"))?;
        #[cfg(unix)]
        rustix::fs::flock(&lock, rustix::fs::FlockOperation::NonBlockingLockExclusive)
            .map_err(|_| "Another Grad process owns this local database")?;
        let bin = install(&root).await?;
        let data = root.join("pgdata-17");
        if !data.exists() {
            report("Initializing PostgreSQL 17");
            let tmp = tempfile::tempdir_in(&root)?;
            let ok = Command::new(bin.join("initdb"))
                .arg("-D")
                .arg(tmp.path())
                .args([
                    "-U",
                    "postgres",
                    "--locale=C",
                    "-E",
                    "UTF8",
                    "--auth-local=trust",
                    "--auth-host=reject",
                ])
                .stdout(Stdio::null())
                .status()?;
            if !ok.success() {
                return Err("PostgreSQL initialization failed".into());
            }
            fs::rename(tmp.path(), &data)?;
        }
        // Short, private, shell-safe socket path even if the user's home contains spaces.
        let socket = tempfile::Builder::new()
            .prefix("grad-pg-")
            .tempdir_in("/tmp")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(socket.path(), fs::Permissions::from_mode(0o700))?;
        }
        let log = root.join("postgres.log");
        let ctl = bin.join("pg_ctl");
        #[cfg(unix)]
        recover(&ctl, &data, &log)?;
        report("Starting PostgreSQL 17");
        let options = format!("-h '' -k {} -p 5432", socket.path().display());
        let status = Command::new(&ctl)
            .arg("-D")
            .arg(&data)
            .arg("-l")
            .arg(&log)
            .args(["-o", &options, "-w", "start"])
            .stdout(Stdio::null())
            .status()?;
        if !status.success() {
            return Err(format!("PostgreSQL startup failed. See {}", log.display()).into());
        }
        Ok(Self {
            ctl,
            data,
            socket,
            log,
            _lock: lock,
        })
    }
    pub fn url(&self) -> String {
        format!(
            "postgresql:///postgres?host={}&user=postgres&port=5432&sslmode=disable",
            self.socket.path().display().to_string().replace('/', "%2F")
        )
    }
}
impl Drop for Cluster {
    fn drop(&mut self) {
        if let Err(error) = stop(&self.ctl, &self.data, &self.log) {
            report(error);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn concurrent_installers_serialize_per_package() {
        let cache = tempfile::tempdir().unwrap();
        let owner = lock_package(cache.path(), "pg-test").await.unwrap();
        let mut waiting = std::pin::pin!(lock_package(cache.path(), "pg-test"));
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut waiting)
                .await
                .is_err()
        );
        let _other = lock_package(cache.path(), "pg-other").await.unwrap();
        drop(owner);
        let _next = tokio::time::timeout(Duration::from_secs(1), waiting)
            .await
            .unwrap()
            .unwrap();
    }

    /// Downloads the pinned native package once. CI runs as an ordinary user.
    #[cfg(unix)]
    #[tokio::test]
    async fn private_cluster_restarts_with_existing_data_and_excludes_other_owners() {
        if std::env::var("GRAD_TEST_MANAGED_POSTGRES").as_deref() != Ok("1") {
            return;
        }
        let root = tempfile::Builder::new()
            .prefix("grad database ")
            .tempdir()
            .unwrap();
        for first in [true, false] {
            let cluster = Cluster::start(root.path()).await.unwrap();
            assert!(Cluster::start(root.path()).await.is_err());
            let (client, conn) = tokio_postgres::connect(&cluster.url(), tokio_postgres::NoTls)
                .await
                .unwrap();
            let task = tokio::spawn(conn);
            if first {
                client
                    .batch_execute("CREATE TABLE persisted AS SELECT 42 AS value")
                    .await
                    .unwrap();
            }
            let row = client
                .query_one(
                    "SELECT value, current_setting('listen_addresses') FROM persisted",
                    &[],
                )
                .await
                .unwrap();
            assert_eq!(row.get::<_, i32>(0), 42);
            assert_eq!(row.get::<_, String>(1), "");
            drop(client);
            task.await.unwrap().unwrap();
            let pid = root.path().join("pgdata-17/postmaster.pid");
            if first {
                // Simulate SIGKILL: the kernel releases the lock, but neither
                // the postmaster nor its socket directory is cleaned up.
                let socket = cluster.socket.path().to_owned();
                rustix::fs::flock(&cluster._lock, rustix::fs::FlockOperation::Unlock).unwrap();
                std::mem::forget(cluster);
                assert!(pid.exists());
                let recovered = Cluster::start(root.path()).await.unwrap();
                assert!(!socket.exists());
                drop(recovered);
            } else {
                drop(cluster);
            }
            assert!(!pid.exists());
        }
    }

    #[cfg(unix)]
    #[test]
    fn reject_unrelated_or_stale_postmasters() {
        let data = Path::new("/grad/pgdata-17");
        let socket = tempfile::Builder::new()
            .prefix("grad-pg-")
            .tempdir_in("/tmp")
            .unwrap();
        let record = format!(
            "42\n{}\n0\n5432\n{}\n",
            data.display(),
            socket.path().display()
        );
        let lock = socket.path().join(".s.PGSQL.5432.lock");
        fs::write(&lock, "42\n").unwrap();
        assert!(managed_socket(data, &record).is_err()); // stale lock, no listener
        let _listener =
            std::os::unix::net::UnixListener::bind(socket.path().join(".s.PGSQL.5432")).unwrap();
        assert!(managed_socket(Path::new("/other"), &record).is_err());
        fs::write(&lock, "43\n").unwrap();
        assert!(managed_socket(data, &record).is_err());
    }

    #[test]
    fn pinned_packages_and_library_links() {
        for os in ["linux", "macos"] {
            for arch in ["x86_64", "aarch64"] {
                let (_, hash) = package(os, arch).unwrap();
                assert_eq!(STANDARD.decode(hash).unwrap().len(), 64);
            }
        }
        assert!(package("other", "arm").is_err());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join("lib")).unwrap();
        fs::write(root.join("lib/a"), "data").unwrap();
        let path = root.join("pg-symlinks.json");
        fs::write(
            &path,
            r#"[{"source":"native/lib/a","target":"native/lib/b"}]"#,
        )
        .unwrap();
        restore_links(root).unwrap();
        assert_eq!(fs::read(root.join("lib/b")).unwrap(), b"data");
        fs::write(
            path,
            r#"[{"source":"native/lib/a","target":"native/../outside"}]"#,
        )
        .unwrap();
        assert!(restore_links(root).is_err());
    }
}
