//! Install only the pinned native executable when the host has no uv.
//! No shell installer, package manager or preinstalled Python is required.
use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};
use std::{
    io::{self, Read},
    path::{Path, PathBuf},
    time::Duration,
};

const VERSION: &str = "0.11.28";

fn release(os: &str, arch: &str) -> io::Result<(&'static str, &'static str)> {
    match (os, arch) {
        ("linux", "x86_64") => Ok((
            "x86_64-unknown-linux-musl",
            "f02146b371c35c287d860f003ece7345c86e358a3fd70a9b63700cd141ee7fb4",
        )),
        ("linux", "aarch64") => Ok((
            "aarch64-unknown-linux-musl",
            "da10cdfa7d92212b7acb62021a0fd61bcf8580c58c3632ec915d10c3a1a7906b",
        )),
        ("macos", "x86_64") => Ok((
            "x86_64-apple-darwin",
            "2ad79983127ffca7d77b77ce6a24278d7e4f7b817a1acf72fea5f8124b4aac5e",
        )),
        ("macos", "aarch64") => Ok((
            "aarch64-apple-darwin",
            "33540eb7c883ab857eff79bd5ac2aa31fe27b595abecb4a9c003a2c998447232",
        )),
        _ => Err(io::Error::other(
            "Install uv or set GRAD_TRAINER_PYTHON on this platform.",
        )),
    }
}

pub(super) fn resolve(cache: &Path, offline: bool, setup: &super::Setup) -> io::Result<PathBuf> {
    let exe = format!("uv{}", std::env::consts::EXE_SUFFIX);
    if let Some(path) = std::env::var_os("PATH").and_then(|path| {
        std::env::split_paths(&path)
            .filter(|dir| dir.is_absolute())
            .map(|dir| dir.join(&exe))
            .find(|bin| bin.is_file())
    }) {
        return Ok(path);
    }
    let (platform, digest) = release(std::env::consts::OS, std::env::consts::ARCH)?;
    let dest = install_path(cache, platform)?;
    if !dest.is_file() {
        if offline || std::env::var("UV_OFFLINE").as_deref() == Ok("1") {
            return Err(io::Error::other(
                "Offline mode requires uv or GRAD_TRAINER_PYTHON.",
            ));
        }
        eprintln!("Downloading uv {VERSION} to manage the Python training environment");
        // Blocking reqwest clients own a runtime and must be created outside Tokio.
        let download = std::thread::spawn(move || download(platform));
        while !download.is_finished() {
            setup.pause()?;
        }
        let archive = download
            .join()
            .map_err(|_| io::Error::other("uv download interrupted"))??;
        extract(&archive, digest, platform, &dest)?;
    }
    dest.canonicalize()
}

fn install_path(cache: &Path, platform: &str) -> io::Result<PathBuf> {
    // The evaluation-only Python path does not install trainer sources first.
    std::fs::create_dir_all(cache)?;
    Ok(cache.join(format!("uv-{VERSION}-{platform}")))
}

fn download(platform: &str) -> io::Result<Vec<u8>> {
    let url =
        format!("https://github.com/astral-sh/uv/releases/download/{VERSION}/uv-{platform}.tar.gz");
    let mut bytes = Vec::new();
    reqwest::blocking::Client::builder()
        .https_only(true)
        .timeout(Duration::from_secs(180))
        .build()
        .and_then(|c| c.get(url).send())
        .and_then(|r| r.error_for_status())
        .map_err(|e| {
            io::Error::other(format!(
                "Cannot download uv. Install uv or set GRAD_TRAINER_PYTHON ({})",
                e.without_url()
            ))
        })?
        .take(64 * 1024 * 1024)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}
fn extract(bytes: &[u8], digest: &str, platform: &str, dest: &Path) -> io::Result<()> {
    if hex::encode(Sha256::digest(bytes)) != digest {
        return Err(io::Error::other("uv archive checksum mismatch"));
    }
    let mut archive = tar::Archive::new(GzDecoder::new(bytes));
    let expected = PathBuf::from(format!("uv-{platform}/uv"));
    for entry in archive.entries()? {
        let mut entry = entry?;
        if entry.path()?.as_ref() != expected || !entry.header().entry_type().is_file() {
            continue;
        }
        let mut file = tempfile::NamedTempFile::new_in(dest.parent().unwrap())?;
        io::copy(&mut entry, &mut file)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.as_file()
                .set_permissions(std::fs::Permissions::from_mode(0o755))?;
        }
        file.persist(dest).map_err(|e| e.error)?;
        return Ok(());
    }
    Err(io::Error::other(
        "uv executable missing from release archive",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_verified_executable_is_published() {
        let mut archive = tar::Builder::new(flate2::write::GzEncoder::new(
            Vec::new(),
            flate2::Compression::fast(),
        ));
        for name in ["uv-test/uvx", "uv-test/uv"] {
            let mut header = tar::Header::new_gnu();
            header.set_size(name.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            archive
                .append_data(&mut header, name, name.as_bytes())
                .unwrap();
        }
        let bytes = archive.into_inner().unwrap().finish().unwrap();
        let digest = hex::encode(Sha256::digest(&bytes));
        let tmp = tempfile::tempdir().unwrap();
        let dest = install_path(&tmp.path().join("storage/runtime"), "test").unwrap();
        assert!(extract(&bytes, "invalid", "test", &dest).is_err());
        assert!(extract(&bytes, &digest, "other", &dest).is_err());
        assert!(!dest.exists());
        extract(&bytes, &digest, "test", &dest).unwrap();
        assert_eq!(std::fs::read(dest).unwrap(), b"uv-test/uv");
        for os in ["linux", "macos"] {
            for arch in ["x86_64", "aarch64"] {
                assert_eq!(hex::decode(release(os, arch).unwrap().1).unwrap().len(), 32);
            }
        }
        assert!(release("unsupported", "arm").is_err());
    }
}
