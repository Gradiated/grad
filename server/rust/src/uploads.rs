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
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{io::Read, path::PathBuf};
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
}

#[derive(Clone)]
struct Ticket {
    path: PathBuf,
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
        }
    }

    fn location(&self, workspace: &str, sha: &str) -> Result<PathBuf> {
        validate_hash(sha)?;
        Ok(self
            .directory
            .join(hex::encode(Sha256::digest(workspace)))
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
    let ws = user.require("datasets:write")?;
    if body.purpose != "dataset_import" {
        return Err(Problem::unsupported(
            "Only dataset imports accept uploads on this server.",
        ));
    }
    if !(1..=255).contains(&body.filename.chars().count())
        || !(1..=MAX_BYTES).contains(&body.size_bytes)
    {
        return Err(Problem::invalid(
            "Expected a filename and a non-empty upload of at most 128 MiB.",
        ));
    }
    let upload = Ticket {
        path: state.uploads.location(ws, &body.sha256)?,
        size: body.size_bytes,
        sha: body.sha256.clone(),
    };
    let (token, expires_at) = state.uploads.tickets.issue(upload)?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "method":"PUT","upload_id":body.sha256,"url":format!("/uploads/{token}"),
            "headers":{},"expires_at":expires_at
        })),
    ))
}

pub(super) async fn receive(
    State(state): State<AppState>,
    Path(token): Path<String>,
    mut body: Body,
) -> Result<StatusCode> {
    let ticket = state.uploads.tickets.resolve(&token)?;
    let directory = ticket.path.parent().ok_or_else(Problem::internal)?;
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
    temp_path
        .persist(ticket.path)
        .map_err(|_| Problem::internal())?;
    Ok(StatusCode::OK)
}
