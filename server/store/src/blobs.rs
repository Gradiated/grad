//! Immutable local objects. Paths are derived from digests, never dataset names,
//! run ids, URL parameters, or database-supplied filesystem paths.
use flate2::read::GzDecoder;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, BufRead, BufReader, Read, Write},
    path::PathBuf,
};
use tempfile::NamedTempFile;

use crate::{Store, StoreError};

pub(crate) struct Blob {
    pub key: String,
    pub sha256: String,
    pub bytes: i64,
}

/// Drop the temporary file on cancellation or any failed database write. Rename
/// only after all constraints have passed, immediately before committing.
pub(crate) struct StagedBlob {
    pub meta: Blob,
    file: NamedTempFile,
    destination: PathBuf,
}

impl StagedBlob {
    pub async fn stage_artifact(
        &self,
        store: &Store,
        ws: &str,
    ) -> Result<crate::workspace_objects::PendingObject, StoreError> {
        use crate::workspace_objects::{model_size, ObjectKind};
        let size = model_size(self.meta.bytes)?;
        let path = self.file.path().to_owned();
        let sha = self.meta.sha256.clone();
        store
            .stage_model(ws, ObjectKind::Artifact, |slot| async move {
                tokio::task::spawn_blocking(move || {
                    let _slot = slot;
                    let mut file = File::open(path)?;
                    let mut data = vec![0; size];
                    file.read_exact(&mut data)?;
                    if file.read(&mut [0])? != 0 || hash(&data) != sha {
                        return Err(StoreError::Storage);
                    }
                    Ok(data)
                })
                .await
                .map_err(|_| StoreError::Storage)?
            })
            .await
    }

    pub fn publish(self) -> Result<(), StoreError> {
        self.file
            .persist(self.destination)
            .map_err(|_| StoreError::Storage)?;
        Ok(())
    }
}

pub(crate) fn hash(data: impl AsRef<[u8]>) -> String {
    hex::encode(Sha256::digest(data))
}

impl From<io::Error> for StoreError {
    fn from(_: io::Error) -> Self {
        Self::Storage
    }
}

impl Store {
    fn directory(&self, workspace: &str) -> Result<PathBuf, StoreError> {
        Ok(self
            .blob_dir
            .as_ref()
            .ok_or(StoreError::Storage)?
            .join(hash(workspace)))
    }

    pub(crate) fn object_path(
        &self,
        workspace: &str,
        digest: &str,
        key: &str,
        suffix: &str,
    ) -> Result<PathBuf, StoreError> {
        if digest.len() != 64
            || !digest.bytes().all(|b| b.is_ascii_hexdigit())
            || key != format!("{digest}.{suffix}")
        {
            return Err(StoreError::Unsupported);
        }
        Ok(self.directory(workspace)?.join(key))
    }

    pub(crate) async fn read_parts(
        &self,
        workspace: &str,
        parts: Vec<(String, String)>,
    ) -> Result<Vec<Value>, StoreError> {
        let paths = parts
            .into_iter()
            .map(|(key, digest)| {
                self.object_path(workspace, &digest, &key, "jsonl.gz")
                    .map(|path| (path, digest))
            })
            .collect::<Result<Vec<_>, _>>()?;
        tokio::task::spawn_blocking(move || {
            let mut records = Vec::new();
            for (path, digest) in paths {
                let mut sha = Sha256::new();
                let reader = BufReader::new(GzDecoder::new(File::open(path)?));
                for line in reader.split(b'\n') {
                    let line = line?;
                    sha.update(&line);
                    sha.update(b"\n");
                    records.push(serde_json::from_slice(&line).map_err(|_| StoreError::Storage)?);
                }
                if hex::encode(sha.finalize()) != digest {
                    return Err(StoreError::Storage);
                }
            }
            Ok(records)
        })
        .await
        .map_err(|_| StoreError::Storage)?
    }

    pub(crate) async fn stage_bundle(
        &self,
        workspace: &str,
        source: PathBuf,
    ) -> Result<(StagedBlob, Value, Option<Value>), StoreError> {
        let directory = self.directory(workspace)?;
        tokio::task::spawn_blocking(move || {
            fs::create_dir_all(&directory)?;
            let mut file = NamedTempFile::new_in(&directory)?;
            let mut reader = BufReader::new(File::open(source)?);
            let mut sha = Sha256::new();
            loop {
                let block = reader.fill_buf()?;
                if block.is_empty() {
                    break;
                }
                file.write_all(block)?;
                sha.update(block);
                let len = block.len();
                reader.consume(len);
            }
            // Read only bounded metadata, never unpack the tar contents.
            let mut archive = tar::Archive::new(GzDecoder::new(file.reopen()?));
            let (mut manifest, mut report) = (None, None);
            for item in archive.entries()? {
                let entry = item?;
                let dest = match entry.path_bytes().as_ref() {
                    b"manifest.json" => &mut manifest,
                    b"eval_report.json" => &mut report,
                    _ => continue,
                };
                if !entry.header().entry_type().is_file()
                    || dest.is_some()
                    || entry.size() > 16 * 1024 * 1024
                {
                    return Err(StoreError::InvalidRecord);
                }
                *dest = Some(
                    serde_json::from_reader(entry.take(16 * 1024 * 1024))
                        .map_err(|_| StoreError::InvalidRecord)?,
                );
            }
            let manifest = manifest.ok_or(StoreError::InvalidRecord)?;
            let blob = stage(directory, file, hex::encode(sha.finalize()), "grad.tar.gz")?;
            Ok((blob, manifest, report))
        })
        .await
        .map_err(|_| StoreError::Storage)?
    }
}

fn stage(
    directory: PathBuf,
    file: NamedTempFile,
    sha256: String,
    suffix: &str,
) -> Result<StagedBlob, StoreError> {
    let key = format!("{sha256}.{suffix}");
    let bytes = file.as_file().metadata()?.len() as i64;
    file.as_file().sync_all()?;
    Ok(StagedBlob {
        destination: directory.join(&key),
        file,
        meta: Blob { key, sha256, bytes },
    })
}
