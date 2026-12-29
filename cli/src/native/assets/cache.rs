//! Lock, verify and atomically publish pinned files.
use super::*;
use sha2::{Digest, Sha256};
use std::{io::Write, time::Instant};

pub(super) fn lock(path: &Path) -> CliResult<fs::File> {
    let f = fs::File::options()
        .create(true)
        .append(true)
        .open(path.with_extension("lock"))?;
    f.try_lock().map_err(|error| match error {
        std::fs::TryLockError::Error(io) => io.into(),
        std::fs::TryLockError::WouldBlock => CliError::general(
            "model_busy",
            "Another operation is preparing these files. Retry shortly.",
        ),
    })?;
    Ok(f)
}
pub(in crate::native) async fn acquire(path: &Path, mode: Mode, id: &str) -> CliResult<fs::File> {
    wait_for(mode, id, || lock(path)).await
}

pub(super) async fn wait_for<T>(
    mode: Mode,
    id: &str,
    attempt: impl Fn() -> CliResult<T>,
) -> CliResult<T> {
    let started = Instant::now();
    let mut waiting = false;
    let timeout = std::env::var("GRAD_MODEL_LOCK_TIMEOUT_SECONDS")
        .ok()
        .map(|s| {
            s.parse::<f64>()
                .ok()
                .and_then(|v| Duration::try_from_secs_f64(v).ok())
                .ok_or_else(|| {
                    CliError::usage(
                        "GRAD_MODEL_LOCK_TIMEOUT_SECONDS must be finite and nonnegative",
                    )
                })
        })
        .transpose()?;
    loop {
        match attempt() {
            Err(e) if e.code == "model_busy" && timeout.is_none_or(|t| started.elapsed() < t) => {
                if !waiting {
                    event(mode, "waiting", id, "lock", 0, 0);
                    waiting = true;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            result => return result,
        }
    }
}
fn verified(path: &Path, asset: &Asset) -> CliResult<bool> {
    if !path.is_file() || path.metadata()?.len() != asset.bytes {
        return Ok(false);
    }
    let mut digest = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut digest)?;
    Ok(hex::encode(digest.finalize()) == asset.sha256)
}
pub(in crate::native) fn event(
    mode: Mode,
    kind: &str,
    id: &str,
    component: &str,
    done: u64,
    total: u64,
) {
    if mode == Mode::Json {
        eprintln!(
            "{}",
            json!({"event":format!("download.{kind}"),"component":component,"model":id,"bytes":done,"total_bytes":total})
        );
        return;
    }
    if kind != "progress" {
        if mode == Mode::Tty {
            eprint!("\r\x1b[2K")
        }
        eprintln!(
            "{id} · {component} {kind} · {:.2} / {:.2} GB",
            done as f64 / 1e9,
            total as f64 / 1e9
        );
    }
}
#[cfg(unix)]
pub(in crate::native) fn signature(p: &Path) -> CliResult<String> {
    use std::os::unix::fs::MetadataExt;
    let m = p.metadata()?;
    Ok(format!(
        "{}:{}:{}:{}:{}",
        m.dev(),
        m.ino(),
        m.len(),
        m.ctime(),
        m.ctime_nsec()
    ))
}
pub(super) async fn cached_verified(asset: &Asset, path: &Path) -> CliResult<bool> {
    if !path
        .metadata()
        .is_ok_and(|m| m.is_file() && m.len() == asset.bytes)
    {
        return Ok(false);
    }
    let stamp = path.with_extension("verified");
    let sig = signature(path)?;
    if fs::read_to_string(&stamp).ok().as_ref() == Some(&sig) {
        return Ok(signature(path)? == sig);
    }
    let asset = asset.clone();
    let file = path.to_owned();
    let valid = tokio::task::spawn_blocking(move || verified(&file, &asset))
        .await
        .map_err(err)??;
    if valid && signature(path)? == sig {
        let _ = fs::write(stamp, sig);
        return Ok(true);
    }
    Ok(false)
}

#[cfg(unix)]
#[tokio::test]
async fn cached_archive_requires_matching_content_after_replacement() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("runtime.tgz");
    let asset = Asset {
        url: String::new(),
        bytes: 4,
        sha256: hex::encode(Sha256::digest(b"good")),
    };
    fs::write(&path, b"good").unwrap();
    assert!(cached_verified(&asset, &path).await.unwrap());
    assert!(path.with_extension("verified").is_file());
    let replacement = dir.path().join("other");
    fs::write(&replacement, b"oops").unwrap();
    fs::rename(replacement, &path).unwrap();
    assert!(!cached_verified(&asset, &path).await.unwrap());
}

pub(super) async fn fetch(
    asset: &Asset,
    path: &Path,
    mode: Mode,
    id: &str,
    component: &str,
    options: &DownloadArgs,
) -> CliResult {
    let part = path.with_extension("partial");
    let total = asset.bytes;
    let mut done = part.metadata().map_or(0, |m| m.len());
    if done > total {
        fs::remove_file(&part)?;
        done = 0
    }
    let report = |k: &str, n| event(mode, k, id, component, n, total);
    if cached_verified(asset, path).await? {
        report("cached", total);
        return Ok(());
    }
    if options.offline {
        return Err(CliError::general(
            "offline_cache_miss",
            format!("Missing or invalid {component}. Run grad models pull {id} online."),
        ));
    }
    if component == "weights"
        && options
            .max_download_gb
            .is_some_and(|v| (total - done) as f64 > v * 1e9)
    {
        return Err(CliError::general(
            "download_limit",
            format!("Need {} bytes, above --max-download-gb.", total - done),
        ));
    }
    #[cfg(unix)]
    if let Ok(stat) = rustix::fs::statvfs(path.parent().unwrap()) {
        if stat.f_bavail.saturating_mul(stat.f_frsize) < total - done {
            return Err(err("Insufficient disk space for download"));
        }
    }
    report("started", done);
    if mode == Mode::Tty && done < total {
        eprintln!("Ctrl+C to pause. Repeat the command to resume.");
    }
    if done < total {
        let client = reqwest::Client::builder()
            .https_only(true)
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(90))
            .build()
            .map_err(err)?;
        let mut req = client.get(&asset.url);
        if done > 0 {
            req = req.header("range", format!("bytes={done}-"))
        }
        let response = req.send().await.map_err(|e| err(e.without_url()))?;
        if done > 0 && response.status() == 416 {
            fs::remove_file(&part)?;
            return Err(err(
                "Registry rejected the resume offset. Retry to restart the download.",
            ));
        }
        let mut response = response
            .error_for_status()
            .map_err(|e| err(e.without_url()))?;
        if done > 0
            && (response.status() != 206
                || !response
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|s| s.starts_with(&format!("bytes {done}-"))))
        {
            fs::remove_file(&part)?;
            return Err(err(
                "Model registry did not honor the resume offset. Retry to restart the download.",
            ));
        }
        let mut out = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part)?;
        let initial = done;
        let start = Instant::now();
        let mut last = start;
        while let Some(bytes) = response.chunk().await.map_err(|e| err(e.without_url()))? {
            done += bytes.len() as u64;
            if done > total {
                return Err(err("Unexpected download size"));
            }
            out.write_all(&bytes)?;
            if last.elapsed() >= Duration::from_millis(if mode == Mode::Tty { 150 } else { 1000 }) {
                if mode == Mode::Tty {
                    let rate = ((done - initial) as f64 / start.elapsed().as_secs_f64()) as u64;
                    crate::download::progress(
                        mode,
                        done as f64 / 1e9,
                        total as f64 / 1e9,
                        rate,
                        Some((total - done).div_ceil(rate.max(1))),
                    );
                } else {
                    report("progress", done);
                }
                last = Instant::now()
            }
        }
        out.sync_all()?;
    }
    report("verifying", done);
    if done != total {
        return Err(err("Interrupted download. Repeat to resume."));
    }
    if !verified(&part, asset)? {
        fs::remove_file(part)?;
        return Err(err("SHA-256 mismatch. Download discarded."));
    }
    fs::rename(part, path)?;
    if let Ok(sig) = signature(path) {
        let _ = fs::write(path.with_extension("verified"), sig);
    }
    report("completed", total);
    Ok(())
}

#[cfg(not(unix))]
pub(in crate::native) fn signature(_: &Path) -> CliResult<String> {
    Err(unsupported())
}
