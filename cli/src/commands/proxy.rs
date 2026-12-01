//! `grad proxy`: fast pure-Rust loopback OpenAI + Anthropic proxy for local BYO evals
//! and `grad.trajectory/1` JSONL capture.

use std::io::Write;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqwest::header::{HeaderName, HeaderValue};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

use super::Ctx;
use crate::cli::ProxyArgs;
use crate::output::{CliError, CliResult, EXIT_ERROR};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const TRAJECTORY_SCHEMA: &str = "grad.trajectory/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApiKind {
    OpenAiChat,
    OpenAiResponses,
    AnthropicMessages,
}

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub host: String,
    pub port: u16,
    pub openai_upstream: String,
    pub anthropic_upstream: String,
    pub gradiated_base_url: Option<String>,
    pub gradiated_api_key: Option<String>,
    pub gradiated_models: Vec<String>,
    pub system_prompt: Option<String>,
    pub out_path: Option<PathBuf>,
    pub session_header: String,
}

struct SharedState {
    cfg: ProxyConfig,
    loopback: bool,
    http: reqwest::Client,
    out_lock: Mutex<()>,
}

pub struct RunningProxy {
    pub addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl RunningProxy {
    pub fn base_url(&self) -> String {
        let host = match self.addr.ip() {
            IpAddr::V4(ip) if ip.is_unspecified() => "127.0.0.1".to_string(),
            IpAddr::V4(ip) => ip.to_string(),
            IpAddr::V6(ip) if ip.is_unspecified() => "[::1]".to_string(),
            IpAddr::V6(ip) => format!("[{}]", ip),
        };
        format!("http://{}:{}", host, self.addr.port())
    }

    pub async fn stop(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.handle.take() {
            let _ = h.await;
        }
    }
}

pub async fn proxy(ctx: &Ctx, a: ProxyArgs) -> CliResult {
    let system_prompt = match &a.system_prompt_file {
        Some(path) => Some(std::fs::read_to_string(path).map_err(|e| {
            CliError::usage(format!(
                "could not read --system-prompt-file '{}': {}",
                path.display(),
                e
            ))
        })?),
        None => None,
    };

    let (gradiated_base_url, gradiated_api_key) = resolve_gradiated_config(ctx, &a);

    let cfg = ProxyConfig {
        host: a.host.clone(),
        port: a.port,
        openai_upstream: a.openai_upstream.trim_end_matches('/').to_string(),
        anthropic_upstream: a.anthropic_upstream.trim_end_matches('/').to_string(),
        gradiated_base_url,
        gradiated_api_key,
        gradiated_models: a.gradiated_models.clone(),
        system_prompt,
        out_path: a.out.clone(),
        session_header: a.session_header.to_ascii_lowercase(),
    };

    let running = start_proxy_server(cfg).await?;
    let base = running.base_url();
    let openai_url = format!("{}/v1", base);
    let anthropic_url = base.clone();

    if ctx.out.json {
        ctx.out.done(&json!({
            "url": base,
            "openai_url": openai_url,
            "anthropic_url": anthropic_url,
            "host": running.addr.ip().to_string(),
            "port": running.addr.port(),
            "openai_upstream": a.openai_upstream,
            "anthropic_upstream": a.anthropic_upstream,
            "out": a.out,
            "system_prompt_file": a.system_prompt_file,
        }))?;
    } else {
        ctx.out.line(format!("grad proxy listening on {}", base));
        ctx.out
            .line(format!("export OPENAI_BASE_URL={}", openai_url));
        ctx.out
            .line(format!("export ANTHROPIC_BASE_URL={}", anthropic_url));
        if let Some(out) = &a.out {
            ctx.out.note(format!(
                "writing grad.trajectory/1 JSONL to {}",
                out.display()
            ));
        }
        if let Some(sp) = &a.system_prompt_file {
            ctx.out
                .note(format!("injecting system prompt from {}", sp.display()));
        }
        ctx.out.note("Press Ctrl-C to stop.");
    }

    let _ = tokio::signal::ctrl_c().await;
    running.stop().await;
    Ok(())
}

fn resolve_gradiated_config(ctx: &Ctx, a: &ProxyArgs) -> (Option<String>, Option<String>) {
    let explicit_base = ctx
        .global
        .base_url
        .clone()
        .or_else(|| std::env::var("GRADIATED_INFERENCE_BASE_URL").ok())
        .or_else(|| std::env::var("GRADIATED_BASE_URL").ok());
    let explicit_key = ctx
        .global
        .api_key
        .clone()
        .or_else(|| std::env::var("GRADIATED_API_KEY").ok());

    if explicit_base.is_some() || !a.gradiated_models.is_empty() {
        let base = explicit_base
            .unwrap_or_else(|| grad_sdk::config::DEFAULT_BASE_URL.to_string())
            .trim_end_matches('/')
            .to_string();
        (Some(base), explicit_key)
    } else {
        (None, explicit_key)
    }
}

pub async fn start_proxy_server(cfg: ProxyConfig) -> CliResult<RunningProxy> {
    let bind_target = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_target).await.map_err(|e| {
        CliError::new(
            EXIT_ERROR,
            "bind_failed",
            format!("failed to bind proxy on {}: {}", bind_target, e),
        )
    })?;
    let addr = listener.local_addr().map_err(|e| {
        CliError::new(
            EXIT_ERROR,
            "bind_failed",
            format!("failed to read bound address: {}", e),
        )
    })?;

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(|e| CliError::general("http_client_error", e.to_string()))?;

    let state = Arc::new(SharedState {
        loopback: is_loopback_host(&cfg.host),
        cfg,
        http,
        out_lock: Mutex::new(()),
    });

    let (tx, mut rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    match accepted {
                        Ok((stream, _peer)) => {
                            let st = Arc::clone(&state);
                            tokio::spawn(async move {
                                let _ = handle_connection(stream, st).await;
                            });
                        }
                        Err(_) => break,
                    }
                }
            }
        }
    });

    Ok(RunningProxy {
        addr,
        shutdown: Some(tx),
        handle: Some(handle),
    })
}

async fn handle_connection(
    stream: TcpStream,
    state: Arc<SharedState>,
) -> Result<(), std::io::Error> {
    let (reader_half, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader_half);

    let req = match read_http_request(&mut reader).await {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err((status, msg)) => {
            write_json_error(&mut writer, status, &msg, false).await?;
            return Ok(());
        }
    };

    if state.loopback {
        let host_hdr = find_header(&req.headers, "host");
        if !is_valid_loopback_host_header(host_hdr) {
            write_json_error(
                &mut writer,
                403,
                "Rejected non-loopback Host header.",
                false,
            )
            .await?;
            return Ok(());
        }
    }

    let (path_session, api_path) = match parse_route_path(&req.path) {
        Ok(parsed) => parsed,
        Err(msg) => {
            write_json_error(&mut writer, 400, &msg, false).await?;
            return Ok(());
        }
    };

    if req.method == "GET" {
        if api_path == "/health" {
            write_json_response(&mut writer, 200, &json!({ "ok": true })).await?;
            return Ok(());
        }
        if api_path == "/v1/models" {
            let now = unix_now_secs();
            let data: Vec<Value> = state
                .cfg
                .gradiated_models
                .iter()
                .map(|m| json!({ "id": m, "object": "model", "created": now, "owned_by": "gradiated" }))
                .collect();
            write_json_response(&mut writer, 200, &json!({ "object": "list", "data": data }))
                .await?;
            return Ok(());
        }
        write_json_error(
            &mut writer,
            404,
            &format!("Unsupported GET path: {}", api_path),
            false,
        )
        .await?;
        return Ok(());
    }

    if req.method != "POST" {
        write_json_error(
            &mut writer,
            405,
            &format!("Unsupported HTTP method: {}", req.method),
            false,
        )
        .await?;
        return Ok(());
    }

    let api_kind = match api_path.as_str() {
        "/v1/chat/completions" => ApiKind::OpenAiChat,
        "/v1/responses" => ApiKind::OpenAiResponses,
        "/v1/messages" => ApiKind::AnthropicMessages,
        _ => {
            write_json_error(
                &mut writer,
                404,
                &format!("Unsupported POST path: {}", api_path),
                false,
            )
            .await?;
            return Ok(());
        }
    };
    let is_anthropic = api_kind == ApiKind::AnthropicMessages;

    let mut body_val: Value = match serde_json::from_slice::<Value>(&req.body) {
        Ok(v) if v.is_object() => v,
        Ok(_) => {
            write_json_error(
                &mut writer,
                400,
                "Request body must be a JSON object.",
                is_anthropic,
            )
            .await?;
            return Ok(());
        }
        Err(_) => {
            write_json_error(
                &mut writer,
                400,
                "Request body must be valid JSON.",
                is_anthropic,
            )
            .await?;
            return Ok(());
        }
    };

    let session_id = path_session
        .or_else(|| {
            find_header(&req.headers, &state.cfg.session_header)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            find_header(&req.headers, "x-session-id")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "default".to_string());

    let prompt_override_hash = state
        .cfg
        .system_prompt
        .as_deref()
        .map(|sys| apply_prompt_override(api_kind, &mut body_val, sys));

    let model_name = body_val
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let (route_kind, upstream_base) = resolve_upstream(&state.cfg, api_kind, &model_name);
    let target_url = join_upstream_url(upstream_base, &api_path);

    let req_messages = normalize_request_messages(api_kind, &body_val);
    let body_bytes = serde_json::to_vec(&body_val).unwrap_or_default();

    let mut upstream_req = state.http.post(&target_url).body(body_bytes);
    upstream_req = upstream_req.header("content-type", "application/json");
    let mut has_real_auth = false;
    for (k, v) in &req.headers {
        let lower = k.to_ascii_lowercase();
        if is_hop_by_hop(&lower) || lower == "content-type" {
            continue;
        }
        if lower == "authorization" {
            let trimmed = v.trim();
            let is_placeholder = trimmed.is_empty()
                || trimmed == "Bearer grad-local"
                || trimmed == "Bearer dummy"
                || trimmed == "Bearer test";
            if is_placeholder && route_kind == "gradiated" && state.cfg.gradiated_api_key.is_some()
            {
                continue;
            }
            if !is_placeholder {
                has_real_auth = true;
            }
        }
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            upstream_req = upstream_req.header(hn, hv);
        }
    }
    if route_kind == "gradiated" && !has_real_auth {
        if let Some(key) = &state.cfg.gradiated_api_key {
            if let Ok(hv) = HeaderValue::from_str(&format!("Bearer {}", key)) {
                upstream_req = upstream_req.header("authorization", hv);
            }
        }
    }

    let started = Instant::now();
    let mut upstream_res = match upstream_req.send().await {
        Ok(r) => r,
        Err(e) => {
            write_json_error(
                &mut writer,
                502,
                &format!(
                    "Upstream request failed: {}",
                    redact_secrets(&e.to_string())
                ),
                is_anthropic,
            )
            .await?;
            return Ok(());
        }
    };

    let status = upstream_res.status().as_u16();
    let content_type = upstream_res
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    let is_sse = content_type
        .to_ascii_lowercase()
        .contains("text/event-stream");

    if is_sse && status < 400 {
        let head = format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
            status,
            status_reason(status),
            content_type
        );
        writer.write_all(head.as_bytes()).await?;
        let mut acc = SseAccumulator::new(api_kind);
        while let Ok(Some(chunk)) = upstream_res.chunk().await {
            if !chunk.is_empty() {
                acc.feed(&chunk);
                writer.write_all(&chunk).await?;
                writer.flush().await?;
            }
        }
        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        if let Some(out_path) = &state.cfg.out_path {
            let parsed = acc.finalize();
            append_trajectory_jsonl(
                out_path,
                &state.out_lock,
                &session_id,
                &req_messages,
                &parsed,
                &model_name,
                latency_ms,
                prompt_override_hash.as_deref(),
            );
        }
        return Ok(());
    }

    let resp_bytes = upstream_res.bytes().await.unwrap_or_default();
    let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        status_reason(status),
        content_type,
        resp_bytes.len()
    );
    writer.write_all(head.as_bytes()).await?;
    writer.write_all(&resp_bytes).await?;
    writer.flush().await?;

    if status < 400 {
        if let Some(out_path) = &state.cfg.out_path {
            if let Ok(parsed_json) = serde_json::from_slice::<Value>(&resp_bytes) {
                let parsed = extract_non_streaming(api_kind, &parsed_json);
                append_trajectory_jsonl(
                    out_path,
                    &state.out_lock,
                    &session_id,
                    &req_messages,
                    &parsed,
                    &model_name,
                    latency_ms,
                    prompt_override_hash.as_deref(),
                );
            }
        }
    }

    Ok(())
}

struct ParsedRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

async fn read_http_request<R: AsyncBufReadExt + AsyncReadExt + Unpin>(
    reader: &mut R,
) -> Result<Option<ParsedRequest>, (u16, String)> {
    let mut first_line = String::new();
    let n = reader
        .read_line(&mut first_line)
        .await
        .map_err(|e| (400, format!("Failed reading request line: {}", e)))?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = first_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err((400, "Malformed HTTP request line.".into()));
    }
    let method = parts[0].to_string();
    let path = parts[1].to_string();

    let mut headers = Vec::new();
    let mut header_bytes = first_line.len();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;

    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .await
            .map_err(|e| (400, format!("Failed reading headers: {}", e)))?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_bytes += read;
        if header_bytes > MAX_HEADER_BYTES {
            return Err((431, "Request headers too large.".into()));
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_string();
            let val = v.trim().to_string();
            let lower = key.to_ascii_lowercase();
            if lower == "content-length" {
                let len = val
                    .parse::<usize>()
                    .map_err(|_| (400, "Invalid Content-Length header.".to_string()))?;
                if len > MAX_BODY_BYTES {
                    return Err((
                        413,
                        format!("Request body exceeds {} bytes.", MAX_BODY_BYTES),
                    ));
                }
                content_length = Some(len);
            } else if lower == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
            headers.push((key, val));
        }
    }

    let body = if is_chunked {
        let mut out = Vec::new();
        loop {
            let mut size_line = String::new();
            let r = reader
                .read_line(&mut size_line)
                .await
                .map_err(|e| (400, format!("Failed reading chunk size: {}", e)))?;
            if r == 0 {
                break;
            }
            let hex_part = size_line.trim().split(';').next().unwrap_or("");
            let chunk_len = usize::from_str_radix(hex_part, 16)
                .map_err(|_| (400, "Invalid chunked transfer size.".to_string()))?;
            if chunk_len == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer).await;
                break;
            }
            if out.len() + chunk_len > MAX_BODY_BYTES {
                return Err((
                    413,
                    format!("Request body exceeds {} bytes.", MAX_BODY_BYTES),
                ));
            }
            let start = out.len();
            out.resize(start + chunk_len, 0);
            reader
                .read_exact(&mut out[start..])
                .await
                .map_err(|e| (400, format!("Truncated chunked body: {}", e)))?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf).await;
        }
        out
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        if len > 0 {
            reader
                .read_exact(&mut buf)
                .await
                .map_err(|e| (400, format!("Truncated request body: {}", e)))?;
        }
        buf
    } else {
        Vec::new()
    };

    Ok(Some(ParsedRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn find_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn is_hop_by_hop(lower: &str) -> bool {
    matches!(
        lower,
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "host"
            | "content-length"
            | "accept-encoding"
    )
}

fn is_loopback_host(host: &str) -> bool {
    let cleaned = host
        .trim()
        .trim_matches(|c| c == '[' || c == ']')
        .to_ascii_lowercase();
    if cleaned == "localhost" || cleaned.ends_with(".localhost") {
        return true;
    }
    cleaned
        .parse::<IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

fn is_valid_loopback_host_header(raw: Option<&str>) -> bool {
    let Some(raw) = raw else { return false };
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '/' | '\\' | '@' | '?' | '#'))
    {
        return false;
    }
    let Ok(parsed) = url::Url::parse(&format!("http://{}", trimmed)) else {
        return false;
    };
    parsed.host_str().is_some_and(is_loopback_host)
}

fn parse_route_path(raw: &str) -> Result<(Option<String>, String), String> {
    let path_only = raw.split('?').next().unwrap_or(raw);
    if let Some(rest) = path_only.strip_prefix("/s/") {
        let Some((seg, tail)) = rest.split_once('/') else {
            return Err(
                "Invalid session-scoped proxy path; expected /s/<session_id>/v1/...".into(),
            );
        };
        let session = seg.trim();
        if session.is_empty() {
            return Err("Empty session_id in proxy path.".into());
        }
        return Ok((Some(session.to_string()), format!("/{}", tail)));
    }
    Ok((None, path_only.to_string()))
}

fn resolve_upstream<'a>(
    cfg: &'a ProxyConfig,
    api_kind: ApiKind,
    model: &str,
) -> (&'static str, &'a str) {
    if let Some(base) = cfg.gradiated_base_url.as_deref() {
        let matched = !model.is_empty()
            && (cfg
                .gradiated_models
                .iter()
                .any(|m| model == m || model.starts_with(m))
                || model.starts_with("gradiated/")
                || model.contains('@'));
        if matched {
            return ("gradiated", base);
        }
    }
    match api_kind {
        ApiKind::AnthropicMessages => ("anthropic", cfg.anthropic_upstream.as_str()),
        ApiKind::OpenAiChat | ApiKind::OpenAiResponses => ("openai", cfg.openai_upstream.as_str()),
    }
}

fn join_upstream_url(base: &str, api_path: &str) -> String {
    let clean = base.trim_end_matches('/');
    if clean.ends_with("/v1") && api_path.starts_with("/v1/") {
        format!("{}{}", clean, &api_path[3..])
    } else {
        format!("{}{}", clean, api_path)
    }
}

fn apply_prompt_override(api_kind: ApiKind, body: &mut Value, override_prompt: &str) -> String {
    let hash = hex::encode(Sha256::digest(override_prompt.as_bytes()))[..16].to_string();
    if let Some(obj) = body.as_object_mut() {
        match api_kind {
            ApiKind::OpenAiChat => {
                let existing = obj
                    .get("messages")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let mut next = Vec::with_capacity(existing.len() + 1);
                let mut replaced = false;
                for msg in existing {
                    let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
                    if role == "system" || role == "developer" {
                        if !replaced {
                            next.push(json!({ "role": "system", "content": override_prompt }));
                            replaced = true;
                        }
                        continue;
                    }
                    next.push(msg);
                }
                if !replaced {
                    next.insert(0, json!({ "role": "system", "content": override_prompt }));
                }
                obj.insert("messages".into(), Value::Array(next));
            }
            ApiKind::OpenAiResponses => {
                obj.insert(
                    "instructions".into(),
                    Value::String(override_prompt.to_string()),
                );
            }
            ApiKind::AnthropicMessages => {
                obj.insert("system".into(), Value::String(override_prompt.to_string()));
            }
        }
    }
    hash
}

fn extract_text(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(s) => Some(s.as_str()),
                Value::Object(o) => o.get("text").and_then(|t| t.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn normalize_request_messages(api_kind: ApiKind, body: &Value) -> Vec<Value> {
    match api_kind {
        ApiKind::OpenAiChat => body
            .get("messages")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default(),
        ApiKind::OpenAiResponses => {
            let mut out = Vec::new();
            if let Some(inst) = body.get("instructions").and_then(|v| v.as_str()) {
                if !inst.is_empty() {
                    out.push(json!({ "role": "system", "content": inst }));
                }
            }
            match body.get("input") {
                Some(Value::String(s)) => out.push(json!({ "role": "user", "content": s })),
                Some(Value::Array(items)) => {
                    for item in items {
                        if let Some(s) = item.as_str() {
                            out.push(json!({ "role": "user", "content": s }));
                        } else if let Some(role) = item.get("role").and_then(|r| r.as_str()) {
                            out.push(json!({ "role": role, "content": extract_text(item.get("content")) }));
                        }
                    }
                }
                _ => {}
            }
            out
        }
        ApiKind::AnthropicMessages => {
            let mut out = Vec::new();
            let sys = extract_text(body.get("system"));
            if !sys.is_empty() {
                out.push(json!({ "role": "system", "content": sys }));
            }
            if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
                for m in msgs {
                    let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                    let text = extract_text(m.get("content"));
                    out.push(json!({ "role": role, "content": text }));
                }
            }
            out
        }
    }
}

struct ParsedTurn {
    assistant_msg: Value,
    model: Option<String>,
    input_tokens: u64,
    output_tokens: u64,
    finish_reason: Option<String>,
}

fn extract_non_streaming(api_kind: ApiKind, data: &Value) -> ParsedTurn {
    let model = data
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let usage = data.get("usage");

    match api_kind {
        ApiKind::OpenAiChat => {
            let in_t = usage
                .and_then(|u| u.get("prompt_tokens").or_else(|| u.get("input_tokens")))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let out_t = usage
                .and_then(|u| {
                    u.get("completion_tokens")
                        .or_else(|| u.get("output_tokens"))
                })
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let c0 = data
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first());
            let finish_reason = c0
                .and_then(|c| c.get("finish_reason"))
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let raw_msg = c0.and_then(|c| c.get("message"));
            let mut msg = Map::new();
            msg.insert("role".into(), Value::String("assistant".into()));
            msg.insert(
                "content".into(),
                Value::String(extract_text(raw_msg.and_then(|m| m.get("content")))),
            );
            if let Some(tcs) = raw_msg
                .and_then(|m| m.get("tool_calls"))
                .filter(|v| v.is_array())
            {
                msg.insert("tool_calls".into(), tcs.clone());
            }
            ParsedTurn {
                assistant_msg: Value::Object(msg),
                model,
                input_tokens: in_t,
                output_tokens: out_t,
                finish_reason,
            }
        }
        ApiKind::OpenAiResponses => {
            let in_t = usage
                .and_then(|u| u.get("input_tokens").or_else(|| u.get("prompt_tokens")))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let out_t = usage
                .and_then(|u| {
                    u.get("output_tokens")
                        .or_else(|| u.get("completion_tokens"))
                })
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let text = data
                .get("output_text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let finish_reason = data
                .get("status")
                .and_then(|v| v.as_str())
                .map(|s| if s == "completed" { "done" } else { s }.to_string());
            ParsedTurn {
                assistant_msg: json!({ "role": "assistant", "content": text }),
                model,
                input_tokens: in_t,
                output_tokens: out_t,
                finish_reason,
            }
        }
        ApiKind::AnthropicMessages => {
            let in_t = usage
                .and_then(|u| u.get("input_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let out_t = usage
                .and_then(|u| u.get("output_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let finish_reason = data
                .get("stop_reason")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let text = extract_text(data.get("content"));
            ParsedTurn {
                assistant_msg: json!({ "role": "assistant", "content": text }),
                model,
                input_tokens: in_t,
                output_tokens: out_t,
                finish_reason,
            }
        }
    }
}

struct SseAccumulator {
    kind: ApiKind,
    buf: String,
    model: Option<String>,
    input_tokens: u64,
    output_tokens: u64,
    finish_reason: Option<String>,
    content: String,
}

impl SseAccumulator {
    fn new(kind: ApiKind) -> Self {
        Self {
            kind,
            buf: String::new(),
            model: None,
            input_tokens: 0,
            output_tokens: 0,
            finish_reason: None,
            content: String::new(),
        }
    }

    fn feed(&mut self, chunk: &[u8]) {
        self.buf.push_str(&String::from_utf8_lossy(chunk));
        while let Some(pos) = self.buf.find('\n') {
            let line = self.buf[..pos].trim_end_matches('\r').to_string();
            self.buf.drain(..=pos);
            self.process_line(&line);
        }
    }

    fn process_line(&mut self, line: &str) {
        let Some(rest) = line.strip_prefix("data:") else {
            return;
        };
        let payload = rest.trim();
        if payload.is_empty() || payload == "[DONE]" {
            return;
        }
        let Ok(obj) = serde_json::from_str::<Value>(payload) else {
            return;
        };
        match self.kind {
            ApiKind::OpenAiChat => {
                if let Some(m) = obj.get("model").and_then(|v| v.as_str()) {
                    self.model = Some(m.to_string());
                }
                if let Some(u) = obj.get("usage") {
                    self.input_tokens = self
                        .input_tokens
                        .max(u.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0));
                    self.output_tokens = self.output_tokens.max(
                        u.get("completion_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0),
                    );
                }
                if let Some(c0) = obj
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                {
                    if let Some(fr) = c0.get("finish_reason").and_then(|v| v.as_str()) {
                        self.finish_reason = Some(fr.to_string());
                    }
                    if let Some(txt) = c0
                        .get("delta")
                        .and_then(|d| d.get("content"))
                        .and_then(|v| v.as_str())
                    {
                        self.content.push_str(txt);
                    }
                }
            }
            ApiKind::OpenAiResponses => {
                let et = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if et == "response.output_text.delta" {
                    if let Some(d) = obj.get("delta").and_then(|v| v.as_str()) {
                        self.content.push_str(d);
                    }
                } else if et == "response.completed" {
                    if let Some(resp) = obj.get("response") {
                        let parsed = extract_non_streaming(ApiKind::OpenAiResponses, resp);
                        if parsed.model.is_some() {
                            self.model = parsed.model;
                        }
                        self.input_tokens = self.input_tokens.max(parsed.input_tokens);
                        self.output_tokens = self.output_tokens.max(parsed.output_tokens);
                        self.finish_reason = parsed.finish_reason;
                    }
                }
            }
            ApiKind::AnthropicMessages => {
                let et = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if et == "message_start" {
                    if let Some(m) = obj.get("message") {
                        if let Some(model) = m.get("model").and_then(|v| v.as_str()) {
                            self.model = Some(model.to_string());
                        }
                        self.input_tokens = self.input_tokens.max(
                            m.get("usage")
                                .and_then(|u| u.get("input_tokens"))
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0),
                        );
                    }
                } else if et == "content_block_delta" {
                    if let Some(txt) = obj
                        .get("delta")
                        .and_then(|d| d.get("text"))
                        .and_then(|v| v.as_str())
                    {
                        self.content.push_str(txt);
                    }
                } else if et == "message_delta" {
                    if let Some(sr) = obj
                        .get("delta")
                        .and_then(|d| d.get("stop_reason"))
                        .and_then(|v| v.as_str())
                    {
                        self.finish_reason = Some(sr.to_string());
                    }
                    if let Some(out_t) = obj
                        .get("usage")
                        .and_then(|u| u.get("output_tokens"))
                        .and_then(|v| v.as_u64())
                    {
                        self.output_tokens = self.output_tokens.max(out_t);
                    }
                }
            }
        }
    }

    fn finalize(mut self) -> ParsedTurn {
        if !self.buf.trim().is_empty() {
            let tail = std::mem::take(&mut self.buf);
            self.process_line(tail.trim());
        }
        ParsedTurn {
            assistant_msg: json!({ "role": "assistant", "content": self.content }),
            model: self.model,
            input_tokens: self.input_tokens,
            output_tokens: self.output_tokens,
            finish_reason: self.finish_reason,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_trajectory_jsonl(
    out_path: &Path,
    lock: &Mutex<()>,
    session_id: &str,
    req_messages: &[Value],
    turn: &ParsedTurn,
    fallback_model: &str,
    latency_ms: f64,
    prompt_override_hash: Option<&str>,
) {
    let mut messages = req_messages.to_vec();
    messages.push(turn.assistant_msg.clone());
    let mut meta = Map::new();
    let model = turn
        .model
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback_model);
    if !model.is_empty() {
        meta.insert("model".into(), Value::String(model.to_string()));
    }
    if let Some(fr) = &turn.finish_reason {
        let norm = if fr == "stop" || fr == "end_turn" {
            "done"
        } else {
            fr.as_str()
        };
        meta.insert("finish_reason".into(), Value::String(norm.to_string()));
    }
    if let Some(h) = prompt_override_hash {
        meta.insert("prompt_override_hash".into(), Value::String(h.to_string()));
    }
    let record = json!({
        "schema": TRAJECTORY_SCHEMA,
        "session_id": session_id,
        "timestamp": format!("{}", unix_now_secs()),
        "messages": messages,
        "metrics": {
            "latency_ms": (latency_ms * 1000.0).round() / 1000.0,
            "input_tokens": turn.input_tokens,
            "output_tokens": turn.output_tokens,
            "turns": 1,
        },
        "metadata": Value::Object(meta),
    });

    if let Ok(_guard) = lock.lock() {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        if let Ok(mut fh) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out_path)
        {
            let _ = writeln!(fh, "{}", record);
        }
    }
}

/// Redact Bearer tokens, API keys, and `x-api-key` headers from error/log strings.
pub fn redact_secrets(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        let rest = &input[idx..];
        let lower_rest = rest.to_ascii_lowercase();
        let prefix_len = if lower_rest.starts_with("bearer ") {
            Some(7)
        } else if lower_rest.starts_with("x-api-key:") {
            Some(10)
        } else {
            None
        };
        if let Some(plen) = prefix_len {
            out.push_str(&rest[..plen]);
            let after_prefix = &rest[plen..];
            let ws_len = after_prefix.len() - after_prefix.trim_start().len();
            out.push_str(&after_prefix[..ws_len]);
            let tok_slice = &after_prefix[ws_len..];
            let tok_len = tok_slice
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';'))
                .unwrap_or(tok_slice.len());
            out.push_str("[REDACTED]");
            let skip_until = idx + plen + ws_len + tok_len;
            while let Some(&(next_i, _)) = chars.peek() {
                if next_i < skip_until {
                    chars.next();
                } else {
                    break;
                }
            }
            continue;
        }
        if rest.starts_with("sk-ant-") || rest.starts_with("sk-") || rest.starts_with("grad_") {
            let tok_len = rest
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ',' | ';'))
                .unwrap_or(rest.len());
            if tok_len >= 10 {
                out.push_str("[REDACTED]");
                let skip_until = idx + tok_len;
                while let Some(&(next_i, _)) = chars.peek() {
                    if next_i < skip_until {
                        chars.next();
                    } else {
                        break;
                    }
                }
                continue;
            }
        }
        out.push(ch);
    }
    out
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        502 => "Bad Gateway",
        _ => "Response",
    }
}

async fn write_json_response<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    status: u16,
    body: &Value,
) -> Result<(), std::io::Error> {
    let raw = serde_json::to_vec(body).unwrap_or_default();
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        status_reason(status),
        raw.len()
    );
    writer.write_all(head.as_bytes()).await?;
    writer.write_all(&raw).await?;
    writer.flush().await
}

async fn write_json_error<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    status: u16,
    message: &str,
    anthropic: bool,
) -> Result<(), std::io::Error> {
    let safe = redact_secrets(message);
    let body = if anthropic {
        json!({ "type": "error", "error": { "type": "api_error", "message": safe } })
    } else {
        json!({ "error": { "message": safe, "type": "proxy_error", "code": status } })
    };
    write_json_response(writer, status, &body).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::envs_verify::TempEnvDir;

    async fn start_mock_upstream() -> (SocketAddr, Arc<Mutex<Vec<(String, String, Value)>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::<(String, String, Value)>::new()));
        let seen_clone = Arc::clone(&seen);

        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let seen_inner = Arc::clone(&seen_clone);
                tokio::spawn(async move {
                    let (r, mut w) = stream.into_split();
                    let mut br = BufReader::new(r);
                    let Ok(Some(req)) = read_http_request(&mut br).await else {
                        return;
                    };
                    let body: Value = serde_json::from_slice(&req.body).unwrap_or_default();
                    let auth = find_header(&req.headers, "authorization")
                        .or_else(|| find_header(&req.headers, "x-api-key"))
                        .unwrap_or("")
                        .to_string();
                    seen_inner
                        .lock()
                        .unwrap()
                        .push((req.path.clone(), auth, body.clone()));

                    let stream_flag = body
                        .get("stream")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let model = body
                        .get("model")
                        .and_then(|v| v.as_str())
                        .unwrap_or("mock-model");

                    if req.path.ends_with("/messages") {
                        let sys = body.get("system").and_then(|v| v.as_str()).unwrap_or("");
                        let text = format!("anth:{}|ok", sys);
                        if stream_flag {
                            let sse = format!(
                                "event: message_start\ndata: {}\n\nevent: content_block_delta\ndata: {}\n\nevent: message_delta\ndata: {}\n\nevent: message_stop\ndata: {}\n\n",
                                json!({"type":"message_start","message":{"model":model,"usage":{"input_tokens":11}}}),
                                json!({"type":"content_block_delta","delta":{"type":"text_delta","text":text}}),
                                json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}),
                                json!({"type":"message_stop"}),
                            );
                            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let _ = w.write_all(head.as_bytes()).await;
                            let _ = w.write_all(sse.as_bytes()).await;
                            return;
                        }
                        let payload = json!({
                            "id": "msg_1",
                            "model": model,
                            "content": [{"type": "text", "text": text}],
                            "stop_reason": "end_turn",
                            "usage": {"input_tokens": 12, "output_tokens": 8}
                        });
                        let _ = write_json_response(&mut w, 200, &payload).await;
                        return;
                    }

                    if req.path.ends_with("/responses") {
                        let inst = body
                            .get("instructions")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let text = format!("resp:{}|done", inst);
                        if stream_flag {
                            let sse = format!(
                                "data: {}\n\ndata: {}\n\n",
                                json!({"type":"response.output_text.delta","delta":text}),
                                json!({"type":"response.completed","response":{"model":model,"status":"completed","output_text":text,"usage":{"input_tokens":9,"output_tokens":4}}})
                            );
                            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                            let _ = w.write_all(head.as_bytes()).await;
                            let _ = w.write_all(sse.as_bytes()).await;
                            return;
                        }
                        let payload = json!({
                            "id": "resp_1",
                            "model": model,
                            "status": "completed",
                            "output_text": text,
                            "usage": {"input_tokens": 10, "output_tokens": 5}
                        });
                        let _ = write_json_response(&mut w, 200, &payload).await;
                        return;
                    }

                    // OpenAI chat
                    let sys = body
                        .get("messages")
                        .and_then(|m| m.as_array())
                        .and_then(|arr| {
                            arr.iter()
                                .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
                        })
                        .and_then(|m| m.get("content"))
                        .and_then(|c| c.as_str())
                        .unwrap_or("");
                    let reply = format!("sys={}|model={}", sys, model);
                    if stream_flag {
                        let sse = format!(
                            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                            json!({"id":"c1","model":model,"choices":[{"index":0,"delta":{"content":reply},"finish_reason":null}]}),
                            json!({"id":"c1","model":model,"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":15,"completion_tokens":6}})
                        );
                        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                        let _ = w.write_all(head.as_bytes()).await;
                        let _ = w.write_all(sse.as_bytes()).await;
                        return;
                    }
                    let payload = json!({
                        "id": "c1",
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5}
                    });
                    let _ = write_json_response(&mut w, 200, &payload).await;
                });
            }
        });

        (addr, seen)
    }

    #[tokio::test]
    async fn proxy_routes_openai_anthropic_responses_gradiated_streams_and_writes_jsonl() {
        let (openai_addr, openai_seen) = start_mock_upstream().await;
        let (anth_addr, anth_seen) = start_mock_upstream().await;
        let (grad_addr, grad_seen) = start_mock_upstream().await;
        let tmp = TempEnvDir::new("grad-proxy-test").unwrap();
        let out_jsonl = tmp.path.join("captured.jsonl");

        let running = start_proxy_server(ProxyConfig {
            host: "127.0.0.1".into(),
            port: 0,
            openai_upstream: format!("http://{}", openai_addr),
            anthropic_upstream: format!("http://{}", anth_addr),
            gradiated_base_url: Some(format!("http://{}", grad_addr)),
            gradiated_api_key: Some("grad_server_secret_999999".into()),
            gradiated_models: vec!["qwen/qwen3-8b".into()],
            system_prompt: Some("INJECTED_SYS".into()),
            out_path: Some(out_jsonl.clone()),
            session_header: "x-grad-session".into(),
        })
        .await
        .unwrap();

        let base = running.base_url();
        let client = reqwest::Client::new();

        // Health & models
        let h = client.get(format!("{}/health", base)).send().await.unwrap();
        assert_eq!(h.status(), 200);
        let m: Value = client
            .get(format!("{}/v1/models", base))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(m["data"][0]["id"], "qwen/qwen3-8b");

        // 1. OpenAI chat BYOK non-streaming + session path + prompt override
        let r1: Value = client
            .post(format!("{}/s/sess-1/v1/chat/completions", base))
            .header("authorization", "Bearer sk-user-byok-12345678")
            .json(&json!({
                "model": "gpt-4o-mini",
                "messages": [{"role": "system", "content": "OLD"}, {"role": "user", "content": "hi"}]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            r1["choices"][0]["message"]["content"],
            "sys=INJECTED_SYS|model=gpt-4o-mini"
        );
        assert_eq!(
            openai_seen.lock().unwrap()[0].1,
            "Bearer sk-user-byok-12345678"
        );

        // 2. OpenAI chat streaming SSE
        let r2 = client
            .post(format!("{}/v1/chat/completions", base))
            .header("x-grad-session", "sess-stream")
            .json(&json!({
                "model": "gpt-4o",
                "stream": true,
                "messages": [{"role": "user", "content": "stream me"}]
            }))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(r2.contains("[DONE]"));

        // 3. OpenAI /v1/responses non-streaming & streaming
        let r3: Value = client
            .post(format!("{}/s/sess-resp/v1/responses", base))
            .json(&json!({"model": "gpt-4.1", "input": "hello"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r3["output_text"], "resp:INJECTED_SYS|done");

        let r3s = client
            .post(format!("{}/s/sess-resp/v1/responses", base))
            .json(&json!({"model": "gpt-4.1", "stream": true, "input": ["a", {"role": "user", "content": "b"}]}))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(r3s.contains("response.completed"));

        // 4. Anthropic /v1/messages non-streaming & streaming
        let r4: Value = client
            .post(format!("{}/s/sess-anth/v1/messages", base))
            .header("x-api-key", "sk-ant-secret-abcdef12")
            .header("anthropic-version", "2023-06-01")
            .json(&json!({"model": "claude-sonnet-4-5", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(r4["content"][0]["text"], "anth:INJECTED_SYS|ok");
        assert_eq!(anth_seen.lock().unwrap()[0].1, "sk-ant-secret-abcdef12");

        let r4s = client
            .post(format!("{}/v1/messages", base))
            .header("x-session-id", "sess-anth-stream")
            .header("x-api-key", "sk-ant-secret-abcdef12")
            .json(&json!({"model": "claude-sonnet-4-5", "stream": true, "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(r4s.contains("message_stop"));

        // 5. Gradiated model routing injects server key when placeholder passed
        let r5: Value = client
            .post(format!("{}/v1/chat/completions", base))
            .header("authorization", "Bearer grad-local")
            .json(&json!({"model": "qwen/qwen3-8b", "messages": [{"role": "user", "content": "grad"}]}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            r5["choices"][0]["message"]["content"],
            "sys=INJECTED_SYS|model=qwen/qwen3-8b"
        );
        assert_eq!(
            grad_seen.lock().unwrap()[0].1,
            "Bearer grad_server_secret_999999"
        );

        // 6. Error handling & secret redaction
        assert_eq!(
            client
                .get(format!("{}/nope", base))
                .send()
                .await
                .unwrap()
                .status(),
            404
        );
        assert_eq!(
            client
                .delete(format!("{}/v1/models", base))
                .send()
                .await
                .unwrap()
                .status(),
            405
        );
        assert_eq!(
            client
                .post(format!("{}/v1/nope", base))
                .body("{}")
                .send()
                .await
                .unwrap()
                .status(),
            404
        );
        assert_eq!(
            client
                .post(format!("{}/v1/chat/completions", base))
                .body("not-json")
                .send()
                .await
                .unwrap()
                .status(),
            400
        );
        assert_eq!(
            client
                .post(format!("{}/v1/chat/completions", base))
                .body("[1,2]")
                .send()
                .await
                .unwrap()
                .status(),
            400
        );
        assert_eq!(
            client
                .get(format!("{}/s/", base))
                .send()
                .await
                .unwrap()
                .status(),
            400
        );

        running.stop().await;

        // Verify JSONL output: 7 successful turns, valid grad.trajectory/1, zero secrets leaked
        let raw_jsonl = std::fs::read_to_string(&out_jsonl).unwrap();
        assert!(!raw_jsonl.contains("sk-user-byok-12345678"));
        assert!(!raw_jsonl.contains("sk-ant-secret-abcdef12"));
        assert!(!raw_jsonl.contains("grad_server_secret_999999"));
        let records: Vec<Value> = raw_jsonl
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(records.len(), 7);
        for rec in &records {
            assert_eq!(rec["schema"], "grad.trajectory/1");
            assert!(rec["metadata"]["prompt_override_hash"].is_string());
        }
    }

    #[test]
    fn secret_redaction_and_helpers() {
        let msg = redact_secrets(
            "failed with Bearer sk-1234567890 and x-api-key: sk-ant-abcdef1234 and grad_secretkey1234",
        );
        assert!(!msg.contains("sk-1234567890"), "{}", msg);
        assert!(!msg.contains("sk-ant-abcdef1234"), "{}", msg);
        assert!(!msg.contains("grad_secretkey1234"), "{}", msg);

        assert!(is_valid_loopback_host_header(Some("127.0.0.1:8787")));
        assert!(is_valid_loopback_host_header(Some("localhost:8787")));
        assert!(!is_valid_loopback_host_header(Some("evil.example.com")));
        assert!(!is_valid_loopback_host_header(None));

        assert_eq!(
            join_upstream_url("https://api.openai.com/v1", "/v1/chat/completions"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            join_upstream_url("https://api.openai.com", "/v1/chat/completions"),
            "https://api.openai.com/v1/chat/completions"
        );
    }
}
