//! Bundle only tracked source formats and dependency locks, never local Python environments.
use flate2::{write::GzEncoder, Compression};
use std::fs::{self, File};
use std::io;
use std::path::Path;

fn append(archive: &mut tar::Builder<GzEncoder<File>>, path: &Path) -> io::Result<()> {
    let meta = path.symlink_metadata()?;
    if meta.is_dir() {
        let mut children = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
        children.sort_by_key(|entry| entry.file_name());
        for entry in children {
            if entry.file_name() != "__pycache__" {
                append(archive, &entry.path())?;
            }
        }
    } else if meta.is_file()
        && (matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("py" | "json" | "lock" | "jinja")
        ) || path.ends_with("LOCAL_WORKER_PROTOCOL"))
    {
        archive.append_path(path)?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let out = std::env::var_os("OUT_DIR").unwrap();
    let file = File::create(Path::new(&out).join("trainer.tar.gz"))?;
    let mut archive = tar::Builder::new(GzEncoder::new(file, Compression::default()));
    archive.mode(tar::HeaderMode::Deterministic);
    println!("cargo:rerun-if-changed=grad_trainer");
    append(&mut archive, Path::new("grad_trainer"))?;
    for lock in ["cpu", "gpu", "mps", "rocm", "nf4", "mlx"] {
        let file = format!("requirements-{lock}.lock");
        println!("cargo:rerun-if-changed={file}");
        append(&mut archive, Path::new(&file))?;
    }
    archive.into_inner()?.finish()?;
    Ok(())
}
