//! Local equivalent of a short-lived, checksum-bound PUT URL. A ticket grants
//! write access only to the exact bytes requested by the authenticated caller.
use axum::{
    body::Body,
    extract::{Path, State},
    http::StatusCode,
    Extension, Json,
};
use flate2::read::MultiGzDecoder;
use http_body_util::BodyExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    io::Read,
    path::PathBuf,
    sync::{Arc, OnceLock},
};
use tempfile::NamedTempFile;
use tokio::io::AsyncWriteExt;

use crate::{
    error::{Problem, Result},
    tickets::Tickets,
    AppState, Principal,
};

const MAX_BYTES: u64 = 128 * 1024 * 1024;
const MAX_INFLATED: u64 = 256 * 1024 * 1024;

#[derive(Clone)]
pub(super) struct Uploads {
    directory: PathBuf,
    tickets: Tickets<Ticket>,
    // Stateless local download grants use a dedicated key, separate from PUT grants.
    read_keys: Arc<OnceLock<transfer::ReadKeys>>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Ticket {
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
    pub fn new(directory: PathBuf) -> Self {
        Self {
            directory,
            tickets: Tickets::new(),
            read_keys: Default::default(),
        }
    }

    // Only local reads need this key. An invalid optional key must not
    // prevent startup or disable S3-backed installations.
    fn read_keys(&self) -> &transfer::ReadKeys {
        self.read_keys.get_or_init(transfer::read_keys)
    }

    fn location(&self, workspace: &str, sha: &str) -> Result<PathBuf> {
        validate_hash(sha)?;
        Ok(self
            .directory
            .join(grad_store::workspace_key(workspace))
            .join(sha))
    }

    pub async fn read(
        &self,
        workspace: &str,
        sha: &str,
        format: Option<&str>,
    ) -> Result<Vec<Value>> {
        let path = self.location(workspace, sha)?;
        let bytes = tokio::fs::read(path)
            .await
            .map_err(|_| Problem::missing("upload", "upload_not_found", sha))?;
        let format = format.unwrap_or("auto").to_owned();
        let sha = sha.to_owned();
        tokio::task::spawn_blocking(move || {
            if bytes.len() as u64 > MAX_BYTES || hex::encode(Sha256::digest(&bytes)) != sha {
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

fn decode(mut bytes: Vec<u8>, format: &str) -> Result<Vec<Value>> {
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
    purpose: String,
    filename: String,
    size_bytes: u64,
    sha256: String,
}

pub(super) async fn ticket(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(body): Json<Upload>,
) -> Result<(StatusCode, Json<Value>)> {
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
    let key = staging(ws, &body.sha256)?;
    let ticket = issue(&state, &key, &body.sha256, body.size_bytes, true).await?;
    Ok((StatusCode::CREATED, Json(ticket)))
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
    let (token, expires_at) = match transfer::shared_key()? {
        Some(cipher) => transfer::issue(&cipher, &grant)?,
        None => state.uploads.tickets.issue(grant)?,
    };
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
    mut body: Body,
) -> Result<StatusCode> {
    let ticket = match transfer::shared_key()? {
        Some(cipher) => transfer::open(&cipher, &token)?,
        None => state.uploads.tickets.resolve(&token)?,
    };
    let directory = &state.uploads.directory;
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
    if let Some(key) = ticket
        .key
        .strip_prefix("uploads/")
        .filter(|_| !matches!(state.store.objects(), Ok(grad_store::Objects::S3(_))))
    {
        let path = directory.join(key);
        tokio::fs::create_dir_all(path.parent().ok_or_else(Problem::internal)?)
            .await
            .map_err(|_| Problem::internal())?;
        temp_path.persist(path).map_err(|_| Problem::internal())?;
    } else {
        state
            .store
            .objects()?
            .put_file(&ticket.key, &temp_path)
            .await?;
    }
    Ok(StatusCode::OK)
}

pub(crate) async fn receive_get(
    State(state): State<AppState>,
    Path(token): Path<String>,
) -> Result<Body> {
    let key: String = state.uploads.read_keys().open(&token)?;
    Ok(Body::from_stream(
        state.store.objects()?.stream(&key).await?,
    ))
}
pub(crate) async fn get_url(state: &AppState, key: &str) -> Result<String> {
    if let Some(url) = state.store.objects()?.signed_get(key).await? {
        return Ok(url);
    }
    local_read_url(state, key, 900)
}

/// Local grants last as long as S3 links without retaining per-file state.
pub(crate) async fn fold_url(state: &AppState, key: &str, seconds: u64) -> Result<String> {
    if let Some(url) = state.store.objects()?.signed_get_for(key, seconds).await? {
        return Ok(url);
    }
    local_read_url(state, key, seconds)
}

fn local_read_url(state: &AppState, key: &str, seconds: u64) -> Result<String> {
    let (token, _) = transfer::seal(
        &state.uploads.read_keys().current,
        &key,
        time::OffsetDateTime::now_utc() + std::time::Duration::from_secs(seconds),
    )?;
    Ok(format!(
        "{}/objects/{token}",
        state.public_url.as_deref().unwrap_or_default()
    ))
}

pub(crate) async fn public_get_url(state: &AppState, key: &str) -> Result<String> {
    if let Some(url) = state.store.objects()?.public_get(key, 3600).await? {
        return Ok(url);
    }
    get_url(state, key).await
}

// A transfer is valid on every replica sharing the configured encryption
// key. Derive a separate AEAD key so tickets and integration ciphertexts
// are never interchangeable, and keep storage paths opaque to the client.
mod transfer {
    use super::*;
    use aes_gcm::{aead::Aead, Aes256Gcm, KeyInit, Nonce};
    use base64::{
        engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
        Engine,
    };
    use time::OffsetDateTime;

    fn invalid() -> Problem {
        Problem::new(
            StatusCode::FORBIDDEN,
            "invalid_ticket",
            "Invalid transfer ticket",
            "Request a new transfer ticket.",
        )
    }
    fn cipher(key: &[u8; 32]) -> Aes256Gcm {
        derive(key, b"grad-upload-ticket-v1:")
    }
    fn derive(key: &[u8; 32], domain: &[u8]) -> Aes256Gcm {
        let digest = Sha256::new()
            .chain_update(domain)
            .chain_update(key)
            .finalize();
        Aes256Gcm::new(&digest)
    }
    pub(super) fn shared_key() -> Result<Option<Aes256Gcm>> {
        Ok(configured_key()?.as_ref().map(cipher))
    }
    fn configured_key() -> Result<Option<[u8; 32]>> {
        let Some(key) = std::env::var("GRAD_SECRETS_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty())
        else {
            return Ok(None);
        };
        decode_key(&key).map(Some)
    }
    fn decode_key(key: &str) -> Result<[u8; 32]> {
        STANDARD
            .decode(key.trim())
            .ok()
            .and_then(|b| b.try_into().ok())
            .ok_or_else(Problem::unavailable)
    }
    pub(super) fn issue(cipher: &Aes256Gcm, ticket: &Ticket) -> Result<(String, String)> {
        let until = OffsetDateTime::now_utc() + time::Duration::minutes(15);
        seal(cipher, ticket, until)
    }
    pub(super) struct ReadKeys {
        pub(super) current: Aes256Gcm,
        previous: Vec<Aes256Gcm>,
    }
    impl ReadKeys {
        fn new(current: Option<[u8; 32]>, old: &str) -> Self {
            let previous = old
                .split(',')
                .filter(|v| !v.trim().is_empty())
                .filter_map(|v| decode_key(v).ok().map(|key| download_key(Some(key))))
                .collect();
            Self {
                current: download_key(current),
                previous,
            }
        }
        pub(super) fn open(&self, token: &str) -> Result<String> {
            std::iter::once(&self.current)
                .chain(&self.previous)
                .find_map(|cipher| decrypt(cipher, token).ok())
                .ok_or_else(invalid)
        }
    }
    // Startup already warns about malformed integration keys. Local GETs
    // can still use a process-local cipher without opening credential access.
    pub(super) fn read_keys() -> ReadKeys {
        ReadKeys::new(
            configured_key().unwrap_or_default(),
            &std::env::var("GRAD_SECRETS_KEYS_OLD").unwrap_or_default(),
        )
    }
    fn download_key(key: Option<[u8; 32]>) -> Aes256Gcm {
        if let Some(key) = key {
            return derive(&key, b"grad-download-ticket-v1:");
        }
        use aes_gcm::aead::OsRng;
        Aes256Gcm::new(&Aes256Gcm::generate_key(&mut OsRng))
    }
    pub(super) fn seal(
        cipher: &Aes256Gcm,
        ticket: &impl Serialize,
        until: OffsetDateTime,
    ) -> Result<(String, String)> {
        let payload = serde_json::to_vec(&(until.unix_timestamp(), ticket))
            .map_err(|_| Problem::internal())?;
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut nonce).map_err(|_| Problem::internal())?;
        let sealed = cipher
            .encrypt(Nonce::from_slice(&nonce), payload.as_slice())
            .map_err(|_| Problem::internal())?;
        let token = URL_SAFE_NO_PAD.encode([nonce.as_slice(), &sealed].concat());
        Ok((token, crate::tickets::timestamp(until)?))
    }
    pub(super) fn open(cipher: &Aes256Gcm, token: &str) -> Result<Ticket> {
        decrypt(cipher, token)
    }
    pub(super) fn decrypt<T: serde::de::DeserializeOwned>(
        cipher: &Aes256Gcm,
        token: &str,
    ) -> Result<T> {
        if token.len() > 4096 {
            return Err(invalid());
        }
        let sealed = URL_SAFE_NO_PAD.decode(token).map_err(|_| invalid())?;
        let (nonce, payload) = sealed.split_at_checked(12).ok_or_else(invalid)?;
        let bytes = cipher
            .decrypt(Nonce::from_slice(nonce), payload)
            .map_err(|_| invalid())?;
        let (expiry, ticket): (i64, T) = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
        if expiry <= OffsetDateTime::now_utc().unix_timestamp() {
            return Err(invalid());
        }
        Ok(ticket)
    }
    #[test]
    fn local_fold_grants_are_stateless_and_expire() {
        let key = download_key(Some([7; 32]));
        let now = OffsetDateTime::now_utc();
        let until = now + std::time::Duration::from_secs(crate::datasets::FOLD_INPUT_SECONDS);
        let (first, _) = seal(&key, &"first", until).unwrap();
        for i in 0..8192 {
            seal(&key, &i.to_string(), until).unwrap();
        }
        assert_eq!(
            decrypt::<String>(&download_key(Some([7; 32])), &first).unwrap(),
            "first"
        );
        assert!(decrypt::<String>(&cipher(&[7; 32]), &first).is_err());
        assert!(decrypt::<String>(&download_key(None), &first).is_err());
        let (expired, _) = seal(&key, &"old", now).unwrap();
        assert!(decrypt::<String>(&key, &expired).is_err());
    }
    #[test]
    fn local_downloads_work_without_usable_shared_keys() {
        let local = ReadKeys::new(None, "invalid-placeholder");
        let until = OffsetDateTime::now_utc() + time::Duration::minutes(15);
        let (token, _) = seal(&local.current, &"part", until).unwrap();
        assert_eq!(local.open(&token).unwrap(), "part");
        assert!(ReadKeys::new(None, "").open(&token).is_err());
    }
    #[test]
    fn rotating_download_keys_preserves_unexpired_links_only() {
        let before = ReadKeys::new(Some([7; 32]), "");
        let after = ReadKeys::new(Some([8; 32]), &STANDARD.encode([7; 32]));
        let now = OffsetDateTime::now_utc();
        let until = now + time::Duration::days(7);
        let (old, _) = seal(&before.current, &"part", until).unwrap();
        assert_eq!(after.open(&old).unwrap(), "part");
        assert!(ReadKeys::new(Some([8; 32]), "").open(&old).is_err());
        assert!(after
            .open(&seal(&before.current, &"part", now).unwrap().0)
            .is_err());
        assert!(before
            .open(&seal(&after.current, &"part", until).unwrap().0)
            .is_err());
    }
    #[test]
    fn cross_replica_upload_tickets() {
        let grant = Ticket {
            key: "ws/test/part".into(),
            size: 55,
            sha: "a".repeat(64),
        };
        let (token, _) = issue(&cipher(&[7; 32]), &grant).unwrap();
        assert_eq!(open(&cipher(&[7; 32]), &token).unwrap().key, grant.key);
        assert!(open(&cipher(&[8; 32]), &token).is_err());
        assert!(open(&cipher(&[7; 32]), &token[1..]).is_err());
    }
}
