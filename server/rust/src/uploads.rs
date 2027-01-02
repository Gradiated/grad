//! Local equivalent of a short-lived, checksum-bound PUT URL. A ticket grants
//! write access only to the exact bytes requested by the authenticated caller.
mod transfer;
use axum::{
    body::Body,
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    Extension, Json,
};
use flate2::read::MultiGzDecoder;
use http_body_util::BodyExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{io::Read, path::PathBuf};
use tempfile::NamedTempFile;
use tokio::io::AsyncWriteExt;

use crate::{
    error::{Problem, Result},
    AppState, Principal,
};

pub(crate) const MAX_BYTES: u64 = 128 * 1024 * 1024;
const MAX_INFLATED: u64 = 256 * 1024 * 1024;

#[derive(Clone)]
pub(super) struct Uploads {
    directory: PathBuf,
    signers: transfer::Signers,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Ticket {
    key: String,
    sha: String,
    size: u64,
}

fn validate_hash(sha: &str) -> Result<()> {
    if sha.len() != 64
        || !sha
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(Problem::invalid("Expected a lowercase SHA-256 digest."));
    }
    Ok(())
}

impl Uploads {
    pub fn new(root: PathBuf) -> Self {
        Self {
            directory: root.join("uploads"),
            signers: Default::default(),
        }
    }

    fn location(&self, workspace: &str, sha: &str) -> Result<PathBuf> {
        validate_hash(sha)?;
        Ok(self
            .directory
            .join(grad_store::workspace_key(workspace))
            .join(sha))
    }

    pub(crate) async fn expire(
        &self,
        workspace: &str,
        age: std::time::Duration,
    ) -> std::io::Result<()> {
        let dir = self.directory.join(grad_store::workspace_key(workspace));
        Self::expire_files(&dir, age, |name| validate_hash(name).is_ok()).await?;
        // A killed PUT can leave a NamedTempFile in the staging root.
        Self::expire_files(&self.directory, age, |name| {
            name.strip_prefix(".tmp").is_some_and(|suffix| {
                suffix.len() == 6 && suffix.bytes().all(|c| c.is_ascii_alphanumeric())
            })
        })
        .await
    }

    pub(crate) async fn expire_files(
        dir: &std::path::Path,
        age: std::time::Duration,
        matches: fn(&str) -> bool,
    ) -> std::io::Result<()> {
        let mut files = match tokio::fs::read_dir(dir).await {
            Ok(files) => files,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e),
        };
        while let Some(file) = files.next_entry().await? {
            if !matches(&file.file_name().to_string_lossy()) {
                continue;
            }
            let meta = match file.metadata().await {
                Ok(meta) => meta,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            if meta.is_file()
                && meta
                    .modified()?
                    .elapsed()
                    .is_ok_and(|elapsed| elapsed >= age)
            {
                tokio::fs::remove_file(file.path()).await?;
            }
        }
        Ok(())
    }

    pub async fn read(
        &self,
        workspace: &str,
        sha: &str,
        format: Option<&str>,
    ) -> Result<Vec<Value>> {
        let path = self.location(workspace, sha)?;
        let format = format.unwrap_or("auto").to_owned();
        let sha = sha.to_owned();
        tokio::task::spawn_blocking(move || {
            let io_error = |error| upload_io_error(error, &sha);
            let file = std::fs::File::open(path).map_err(io_error)?;
            let metadata = file.metadata().map_err(io_error)?;
            if !metadata.is_file() {
                return Err(Problem::missing("upload", "upload_not_found", &sha));
            }
            let bytes = read_inline(file, metadata.len(), &sha)?;
            if hex::encode(Sha256::digest(&bytes)) != sha {
                return Err(Problem::invalid(
                    "Staged content does not match the ticket.",
                ));
            }
            decode(bytes, &format)
        })
        .await
        .map_err(|_| Problem::internal())?
    }
}

fn upload_io_error(error: std::io::Error, sha: &str) -> Problem {
    if error.kind() == std::io::ErrorKind::NotFound {
        Problem::missing("upload", "upload_not_found", sha)
    } else {
        Problem::internal()
    }
}

fn read_inline(reader: impl Read, size: u64, sha: &str) -> Result<Vec<u8>> {
    if size > MAX_BYTES {
        return Err(Problem::invalid(
            "Local inline processing supports staged uploads up to 128 MiB.",
        ));
    }
    // Read one extra byte to detect growth without buffering the rest.
    let mut bytes = Vec::with_capacity(size as usize + 1);
    reader
        .take(size + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| upload_io_error(error, sha))?;
    if bytes.len() as u64 != size {
        return Err(Problem::invalid(
            "Staged content does not match the ticket.",
        ));
    }
    Ok(bytes)
}

pub(crate) fn decode(mut bytes: Vec<u8>, format: &str) -> Result<Vec<Value>> {
    if format == "parquet" || (format == "auto" && bytes.starts_with(b"PAR1")) {
        return grad_store::parquet_rows(bytes)
            .map_err(|_| Problem::invalid("Invalid Parquet input."));
    }
    if !matches!(format, "auto" | "json" | "jsonl" | "jsonl.gz") {
        return Err(Problem::unsupported(
            "Use a JSON array, JSONL or gzipped JSONL file.",
        ));
    }
    if format == "jsonl.gz" || (format == "auto" && bytes.starts_with(&[0x1f, 0x8b])) {
        let mut plain = Vec::new();
        MultiGzDecoder::new(bytes.as_slice())
            .take(MAX_INFLATED + 1)
            .read_to_end(&mut plain)
            .map_err(|_| Problem::invalid("Invalid gzip file."))?;
        if plain.len() as u64 > MAX_INFLATED {
            return Err(Problem::invalid("Uncompressed input exceeds 256 MiB."));
        }
        bytes = plain;
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| Problem::invalid("Expected UTF-8 input."))?
        .trim_start_matches('\u{feff}');
    if format == "json" || (format == "auto" && text.trim_start().starts_with('[')) {
        return serde_json::from_str(text)
            .map_err(|_| Problem::invalid("Expected a JSON array of records."));
    }
    let mut records = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        records.push(
            serde_json::from_str(line)
                .map_err(|_| Problem::invalid(format!("Line {}: invalid JSON", i + 1)))?,
        );
        if records.len() > 200_000 {
            return Err(Problem::invalid("Use at most 200,000 records per upload."));
        }
    }
    Ok(records)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Upload {
    execution_identity: Option<String>,
    purpose: String,
    filename: String,
    size_bytes: u64,
    sha256: String,
}

pub(super) async fn ticket(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(body): Json<Upload>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = validate_ticket(&user, &headers, &body, |bytes| {
        state.store.check_model_upload_size(bytes)
    })?;
    let key = staging(ws, &body.sha256)?;
    let ticket = issue(&state, &key, &body.sha256, body.size_bytes, true).await?;
    Ok((StatusCode::CREATED, Json(ticket)))
}

fn validate_ticket<'a>(
    user: &'a Principal,
    headers: &HeaderMap,
    body: &Upload,
    check_checkpoint_size: impl FnOnce(u64) -> std::result::Result<(), grad_store::StoreError>,
) -> Result<&'a str> {
    if body
        .execution_identity
        .as_deref()
        .is_some_and(|id| id != user.execution_identity())
    {
        return Err(Problem::invalid(
            "The workspace or account changed before upload.",
        ));
    }
    let ws = user.require(match body.purpose.as_str() {
        "dataset_import" => "datasets:write",
        "artifact_import" => "artifacts:write",
        "environment_bundle" if body.size_bytes <= 64 * 1024 * 1024 => "runs:write",
        _ => return Err(Problem::invalid("Invalid upload purpose or size.")),
    })?;
    if !(1..=255).contains(&body.filename.chars().count())
        || !(1..=5_368_709_120).contains(&body.size_bytes)
    {
        return Err(Problem::invalid(
            "Expected a filename and a non-empty upload of at most 5 GiB.",
        ));
    }
    // A hint only. Older clients omit it, so publication still checks the staged bytes.
    if let Some(marker) = headers.get("x-grad-device-checkpoint") {
        if marker != "1" || body.purpose != "artifact_import" || body.execution_identity.is_none() {
            return Err(Problem::invalid(
                "Expected an owner-bound device checkpoint.",
            ));
        }
        user.require("runs:write")?;
        check_checkpoint_size(body.size_bytes)?;
    }
    Ok(ws)
}

pub(crate) fn staging(ws: &str, sha: &str) -> Result<String> {
    validate_hash(sha)?;
    Ok(format!("uploads/{}/{sha}", grad_store::workspace_key(ws)))
}

async fn issue(
    state: &AppState,
    key: &str,
    sha256: &str,
    size: u64,
    for_client: bool,
) -> Result<Value> {
    validate_hash(sha256)?;
    if let Some(upload) = state
        .store
        .objects()?
        .signed_put(key, sha256, size, for_client)
        .await?
    {
        return Ok(
            json!({"method":"PUT","upload_id":sha256,"url":upload.url,"headers":upload.headers,
                         "expires_at":crate::tickets::timestamp(upload.expires_at)?}),
        );
    }
    let origin = if for_client {
        ""
    } else {
        state.public_url.as_deref().unwrap_or_default()
    };
    let grant = Ticket {
        key: key.to_owned(),
        sha: sha256.to_owned(),
        size,
    };
    let (token, until) = state
        .uploads
        .signers
        .sign(&state.store, "PUT", &grant, 900)
        .await?;
    let expires_at = crate::tickets::timestamp(until)?;
    Ok(
        json!({"method":"PUT","upload_id":sha256,"url":format!("{origin}/uploads/{token}"),"headers":{},"expires_at":expires_at}),
    )
}

pub(crate) async fn put_url(state: &AppState, key: &str, sha256: &str, size: u64) -> Result<Value> {
    issue(state, key, sha256, size, false).await
}

pub(crate) async fn staged(state: &AppState, ws: &str, sha: &str, limit: u64) -> Result<Vec<u8>> {
    let objects = state.store.objects()?;
    let key = staging(ws, sha)?;
    if objects.head(&key).await? > limit {
        return Err(Problem::invalid("Staged upload too large."));
    }
    let bytes = objects.get(&key).await?;
    if bytes.len() as u64 > limit || hex::encode(Sha256::digest(&bytes)) != sha {
        return Err(Problem::invalid("Staged digest did not match."));
    }
    Ok(bytes)
}

pub(crate) async fn read_records(
    state: &AppState,
    ws: &str,
    sha: &str,
    format: Option<&str>,
) -> Result<Vec<Value>> {
    if !matches!(state.store.objects()?, grad_store::Objects::S3(_)) {
        return state.uploads.read(ws, sha, format).await;
    }
    let bytes = staged(state, ws, sha, MAX_BYTES).await?;
    let format = format.unwrap_or("auto").to_owned();
    tokio::task::spawn_blocking(move || decode(bytes, &format))
        .await
        .map_err(|_| Problem::internal())?
}

pub(super) async fn receive(
    State(state): State<AppState>,
    Path(token): Path<String>,
    body: Body,
) -> Result<StatusCode> {
    if !matches!(state.store.objects()?, grad_store::Objects::Local(_)) {
        return Err(invalid());
    }
    let ticket: Ticket = state
        .uploads
        .signers
        .open(&state.store, "PUT", &token)
        .await?;
    let temp_path = state.uploads.stream(&ticket, body).await?;
    if ticket.key.starts_with("uploads/") {
        state.uploads.publish(ticket, temp_path).await?;
    } else {
        state
            .store
            .objects()?
            .put_file_verified(&ticket.key, &temp_path, ticket.size, &ticket.sha)
            .await?;
    }
    Ok(StatusCode::OK)
}

impl Uploads {
    pub(crate) async fn stream(
        &self,
        ticket: &Ticket,
        mut body: Body,
    ) -> Result<tempfile::TempPath> {
        let directory = &self.directory;
        tokio::fs::create_dir_all(directory)
            .await
            .map_err(|_| Problem::internal())?;
        let (temp, temp_path) = NamedTempFile::new_in(directory)
            .map_err(|_| Problem::internal())?
            .into_parts();
        let mut file = tokio::fs::File::from_std(temp);
        let mut remaining = ticket.size;
        let mut hash = Sha256::new();
        while let Some(frame) = body.frame().await {
            let Ok(chunk) = frame
                .map_err(|_| Problem::invalid("Incomplete upload."))?
                .into_data()
            else {
                continue;
            };
            remaining = remaining
                .checked_sub(chunk.len() as u64)
                .ok_or_else(|| Problem::invalid("Upload exceeds the ticket's size."))?;
            hash.update(&chunk);
            file.write_all(&chunk)
                .await
                .map_err(|_| Problem::internal())?;
        }
        if remaining != 0 || hex::encode(hash.finalize()) != ticket.sha {
            return Err(Problem::invalid(
                "Upload does not match the ticket's size and digest.",
            ));
        }
        file.flush().await.map_err(|_| Problem::internal())?;
        drop(file);
        Ok(temp_path)
    }
    pub(crate) async fn publish(
        &self,
        ticket: Ticket,
        temp_path: tempfile::TempPath,
    ) -> Result<()> {
        let path = self.directory.join(
            ticket
                .key
                .strip_prefix("uploads/")
                .ok_or_else(Problem::internal)?,
        );
        tokio::fs::create_dir_all(path.parent().ok_or_else(Problem::internal)?)
            .await
            .map_err(|_| Problem::internal())?;
        temp_path.persist(path).map_err(|_| Problem::internal())?;
        Ok(())
    }
}

impl Upload {
    pub(crate) fn dataset_ticket(self, ws: &str) -> Result<(Ticket, String)> {
        if self.purpose != "dataset_import"
            || !(1..=255).contains(&self.filename.chars().count())
            || !(1..=MAX_BYTES).contains(&self.size_bytes)
        {
            return Err(Problem::invalid(
                "Expected a dataset upload within the local size limit.",
            ));
        }
        let key = staging(ws, &self.sha256)?;
        Ok((
            Ticket {
                key,
                sha: self.sha256.clone(),
                size: self.size_bytes,
            },
            self.sha256,
        ))
    }
}

pub(crate) async fn receive_get(
    State(state): State<AppState>,
    Path(token): Path<String>,
) -> Result<Body> {
    let objects = state.store.objects()?;
    if !matches!(objects, grad_store::Objects::Local(_)) {
        return Err(invalid());
    }
    let key: String = state
        .uploads
        .signers
        .open(&state.store, "GET", &token)
        .await?;
    Ok(Body::from_stream(objects.stream(&key).await?))
}
pub(crate) async fn get_url(state: &AppState, key: &str) -> Result<String> {
    if let Some(url) = state.store.objects()?.signed_get(key).await? {
        return Ok(url);
    }
    local_read_url(state, key, 900).await
}

pub(crate) struct FoldLinks(Option<transfer::FoldSigner>);

pub(crate) async fn prepare_fold_links(state: &AppState) -> Result<FoldLinks> {
    let signer = if matches!(state.store.objects()?, grad_store::Objects::Local(_)) {
        Some(state.uploads.signers.prepare_fold(&state.store).await?)
    } else {
        None
    };
    Ok(FoldLinks(signer))
}

impl FoldLinks {
    pub(crate) async fn url(&self, state: &AppState, key: &str, seconds: u64) -> Result<String> {
        if let Some(signer) = &self.0 {
            let token = signer.token(key, seconds)?;
            let origin = state.public_url.as_deref().unwrap_or_default();
            return Ok(format!("{origin}/objects/{token}"));
        }
        state
            .store
            .objects()?
            .signed_get_for(key, seconds)
            .await?
            .ok_or_else(Problem::internal)
    }
}

async fn local_read_url(state: &AppState, key: &str, seconds: u64) -> Result<String> {
    let (token, _) = state
        .uploads
        .signers
        .sign(&state.store, "GET", &key, seconds)
        .await?;
    let origin = state.public_url.as_deref().unwrap_or_default();
    Ok(format!("{origin}/objects/{token}"))
}

#[cfg(test)]
pub(super) async fn test_read_link(store: &grad_store::Store, key: &str) -> String {
    let signers = transfer::Signers::default();
    signers.check_short_registration(store).await;
    use base64::Engine;
    let ttl = crate::datasets::FOLD_INPUT_SECONDS;
    let (token, _) = signers.sign(store, "GET", &key, ttl).await.unwrap();
    let raw = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(&token)
        .unwrap();
    assert!(!raw.windows(key.len()).any(|part| part == key.as_bytes()));
    assert!(signers.sign(store, "GET", &key, ttl + 1).await.is_err());
    assert!(signers
        .sign(store, "GET", &"x".repeat(8192), ttl)
        .await
        .is_err());
    for i in 1..8192 {
        signers
            .sign(store, "GET", &format!("parts/{i}"), ttl)
            .await
            .unwrap();
    }
    let mut client = store.client().await.unwrap();
    let count: i64 = client
        .query_one("SELECT count(*) FROM grad_local_transfer_signers", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(count, 1);
    assert!(signers.open::<String>(store, "PUT", &token).await.is_err());
    assert!(signers
        .open::<String>(store, "GET", &token[1..])
        .await
        .is_err());
    client
        .execute("DELETE FROM grad_local_transfer_signers", &[])
        .await
        .unwrap();
    // An ordinary request joining a rotation must use the replacement key.
    // Allow the lookup but hold registration beyond the 100ms warm wait.
    let lock = client.transaction().await.unwrap();
    lock.batch_execute("LOCK TABLE grad_local_transfer_signers IN SHARE MODE")
        .await
        .unwrap();
    let ordinary = async {
        let issued = signers.sign(store, "GET", &key, ttl);
        tokio::pin!(issued);
        assert!(futures_util::poll!(&mut issued).is_pending());
        signers.wait_for_revocation().await;
        let release = async {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            lock.rollback().await.unwrap();
        };
        let (result, ()) = tokio::join!(issued, release);
        result
    };
    let (fold, issued) = tokio::join!(biased; signers.prepare_fold(store), ordinary);
    fold.unwrap();
    let (new_token, _) = issued.unwrap();
    assert!(signers.open::<String>(store, "GET", &token).await.is_err());
    assert_eq!(
        signers
            .open::<String>(store, "GET", &new_token)
            .await
            .unwrap(),
        key
    );
    signers.check_grace_deadline(store).await;
    signers.prepare_fold(store).await.unwrap();
    // Fill all eight slots for over two seconds. Exercise both a cold
    // check and a warm fold whose registration disappeared on failover.
    for failover in [false, true] {
        let lock = client.transaction().await.unwrap();
        lock.batch_execute("LOCK TABLE grad_local_transfer_signers IN ACCESS EXCLUSIVE MODE")
            .await
            .unwrap();
        if failover {
            lock.execute("DELETE FROM grad_local_transfer_signers", &[])
                .await
                .unwrap();
        }
        // In the cold case the permit queue alone outlasts the store's
        // three-second transaction watchdog.
        let (requests, hold_ms) = if failover { (16, 2350) } else { (32, 3800) };
        let queued =
            futures_util::future::join_all((0..requests).map(|_| store.transfer_signer(&[1; 32])));
        let release = async {
            tokio::time::sleep(std::time::Duration::from_millis(hold_ms)).await;
            lock.commit().await.unwrap();
        };
        let checks = async {
            signers.check_queued_deadline(store).await;
            if failover {
                signers.prepare_fold(store).await.unwrap();
            } else {
                signers.check_ordinary_timeout(store).await;
            }
        };
        let (_, (), ()) = tokio::join!(biased; queued, checks, release);
    }
    let (rotated, _) = signers.sign(store, "GET", &key, ttl).await.unwrap();
    assert_eq!(
        signers
            .open::<String>(store, "GET", &rotated)
            .await
            .unwrap(),
        key
    );

    // A stalled lookup must not make every queued fold wait for its own
    // timeout or stop unrelated uploads from using the verified signer.
    let lock = client.transaction().await.unwrap();
    lock.batch_execute("LOCK TABLE grad_local_transfer_signers IN ACCESS EXCLUSIVE MODE")
        .await
        .unwrap();
    lock.execute("DELETE FROM grad_local_transfer_signers", &[])
        .await
        .unwrap();
    let burst = async {
        let folds = futures_util::future::join_all((0..8).map(|_| signers.prepare_fold(store)));
        let upload = signers.sign(store, "PUT", &key, 900);
        let (results, issued) = tokio::join!(biased; folds, upload);
        assert!(results.iter().all(Result::is_err));
        issued.unwrap();
        signers.sign(store, "GET", &key, ttl).await.unwrap().0
    };
    let result = tokio::time::timeout(std::time::Duration::from_secs(4), burst).await;
    let during = result.expect("overlapping folds must share the failed lookup");
    lock.commit().await.unwrap();
    // A separate fold must detect the deletion inside the ordinary retry window.
    let prepared = signers.prepare_fold(store).await.unwrap();
    let after = prepared.token(key, ttl).unwrap();
    assert_eq!(
        signers.open::<String>(store, "GET", &after).await.unwrap(),
        key
    );
    assert!(signers.open::<String>(store, "GET", &during).await.is_err());
    let lock = client.transaction().await.unwrap();
    lock.batch_execute("LOCK TABLE grad_local_transfer_signers IN ACCESS EXCLUSIVE MODE")
        .await
        .unwrap();
    // A cold signer cannot use the grace period. A failed lookup must
    // leave the very next caller free to recheck after recovery.
    signers.simulate_idle().await;
    let cold = futures_util::future::join_all((0..20).map(|_| signers.prepare_fold(store)));
    let cold_result = tokio::time::timeout(std::time::Duration::from_secs(4), cold).await;
    lock.rollback().await.unwrap();
    let errors = cold_result.expect("cold requests must share one failed check");
    assert!(errors.iter().all(Result::is_err));
    signers.prepare_fold(store).await.unwrap();
    assert_eq!(
        signers.open::<String>(store, "GET", &after).await.unwrap(),
        key
    );
    client
        .execute("DELETE FROM grad_local_transfer_signers", &[])
        .await
        .unwrap();
    assert!(signers.open::<String>(store, "GET", &after).await.is_err());
    // Observing a local revocation invalidates the cache immediately.
    signers.sign(store, "GET", &key, 900).await.unwrap().0
}

pub(crate) async fn public_get_url(state: &AppState, key: &str) -> Result<String> {
    if let Some(url) = state.store.objects()?.public_get(key, 3600).await? {
        return Ok(url);
    }
    get_url(state, key).await
}

fn invalid() -> Problem {
    Problem::new(
        StatusCode::FORBIDDEN,
        "invalid_ticket",
        "Invalid transfer ticket",
        "Request a new transfer ticket.",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_owner_bound_device_checkpoints_use_the_final_size_limit_before_signing() {
        let mut user = Principal {
            actor: "owner".into(),
            workspace_name: None,
            workspace: "workspace".into(),
            scopes: vec!["artifacts:write".into(), "runs:write".into()],
        };
        let mut upload = Upload {
            purpose: "artifact_import".into(),
            execution_identity: Some(user.execution_identity()),
            filename: "archive.tar".into(),
            size_bytes: 64 * 1024 * 1024 + 1,
            sha256: "a".repeat(64),
        };
        let mut headers = HeaderMap::new();
        // The encrypted writer is only available in store tests.
        let reject_large = |bytes| {
            assert_eq!(bytes, 64 * 1024 * 1024 + 1);
            Err(grad_store::StoreError::EncryptedModelTooLarge)
        };
        assert_eq!(
            validate_ticket(&user, &headers, &upload, reject_large).unwrap(),
            "workspace"
        );
        headers.insert("x-grad-device-checkpoint", "1".parse().unwrap());
        let err = validate_ticket(&user, &headers, &upload, reject_large).unwrap_err();
        assert_eq!(err.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(err.code(), "encrypted_model_too_large");
        assert!(validate_ticket(&user, &headers, &upload, |_| Ok(())).is_ok());
        user.scopes.pop();
        assert_eq!(
            validate_ticket(&user, &headers, &upload, |_| unreachable!())
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );
        upload.execution_identity = None;
        assert_eq!(
            validate_ticket(&user, &headers, &upload, |_| unreachable!())
                .unwrap_err()
                .status,
            StatusCode::UNPROCESSABLE_ENTITY
        );
    }

    #[tokio::test]
    async fn missing_or_non_file_staging_paths_report_upload_not_found() {
        let root = tempfile::tempdir().unwrap();
        let uploads = Uploads::new(root.path().to_owned());
        let sha = "a".repeat(64);
        for directory in [false, true] {
            if directory {
                std::fs::create_dir_all(uploads.location("w", &sha).unwrap()).unwrap();
            }
            let error = uploads.read("w", &sha, None).await.unwrap_err();
            assert_eq!(error.status, StatusCode::NOT_FOUND);
            assert_eq!(error.code(), "upload_not_found");
        }
    }

    #[test]
    fn inline_storage_failures_do_not_report_a_missing_upload() {
        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("simulated disk failure"))
            }
        }
        let error = read_inline(Broken, 1, "fixture").unwrap_err();
        assert_eq!(error.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error.code(), "internal_error");
        assert!(!error.detail().contains("simulated disk failure"));
    }

    #[test]
    fn inline_read_checks_size_before_reading_and_bounds_growth() {
        let mut input = &b"abcdef"[..];
        let error = read_inline(&mut input, MAX_BYTES + 1, "fixture").unwrap_err();
        assert_eq!(error.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(input, b"abcdef");
        assert!(read_inline(&mut input, 2, "fixture").is_err());
        assert_eq!(input, b"def");
        assert_eq!(read_inline(input, 3, "fixture").unwrap(), b"def");
        assert!(read_inline(input, 4, "fixture").is_err());
    }
}
