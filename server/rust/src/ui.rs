//! Serve a Vite build at the same origin as the API, with browser-only
//! navigation fallback. No runtimes, subprocesses or per-request disk reads.
use std::{collections::HashMap, path::Path};

use axum::{
    body::{Body, Bytes},
    extract::{Request, State},
    http::{header, HeaderValue, Method, StatusCode},
    response::Response,
};
use sha2::{Digest, Sha256};

use crate::{
    error::{Problem, Result},
    AppState, ServerError,
};

#[path = "../ui_files.rs"]
mod files;

const BUNDLED: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/ui.rs"));

const CSP:&str = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; manifest-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'";

pub(crate) struct Ui(HashMap<String, File>);

struct File {
    body: Bytes,
    etag: HeaderValue,
    content_type: &'static str,
}

impl Ui {
    pub fn load(enabled: bool, directory: Option<&Path>) -> std::result::Result<Self, ServerError> {
        let mut ui = Self(HashMap::new());
        if !enabled {
            return Ok(ui);
        }
        if let Some(dir) = directory {
            for (url, path) in files::ui_files(dir)? {
                ui.insert(url, std::fs::read(path)?.into());
            }
            if !ui.0.contains_key("/index.html") {
                return Err(ServerError::Configuration("UI_DIR must contain index.html"));
            }
        } else {
            for (url, body) in BUNDLED {
                ui.insert((*url).into(), Bytes::from_static(body));
            }
        }
        Ok(ui)
    }

    fn insert(&mut self, url: String, body: Bytes) {
        let content_type = match url.rsplit('.').next().unwrap_or_default() {
            "html" => "text/html; charset=utf-8",
            "mjs" | "js" => "text/javascript; charset=utf-8",
            "css" => "text/css; charset=utf-8",
            "json" => "application/json",
            "svg" => "image/svg+xml",
            "png" => "image/png",
            "ico" => "image/x-icon",
            "woff2" => "font/woff2",
            "webmanifest" => "application/manifest+json",
            _ => "application/octet-stream",
        };
        let etag = HeaderValue::try_from(format!("\"{:x}\"", Sha256::digest(&body))).unwrap();
        self.0.insert(
            url,
            File {
                body,
                etag,
                content_type,
            },
        );
    }
}

fn navigation(path: &str) -> bool {
    !matches!(
        path,
        "/healthz"
            | "/readyz"
            | "/livez"
            | "/metrics"
            | "/openapi.json"
            | "/v1"
            | "/internal"
            | "/assets"
            | "/downloads"
            | "/uploads"
    ) && ![
        "/metrics/",
        "/internal/",
        "/assets/",
        "/health/",
        "/v1/",
        "/downloads/",
        "/uploads/",
    ]
    .iter()
    .any(|prefix| path.starts_with(prefix))
}

pub(crate) async fn serve(State(state): State<AppState>, request: Request) -> Result<Response> {
    state.ui.response(request)
}

impl Ui {
    pub(crate) fn response(&self, request: Request) -> Result<Response> {
        let missing = || {
            Problem::new(
                StatusCode::NOT_FOUND,
                "route_not_found",
                "Route not found",
                "No route matches this request.",
            )
        };
        if !matches!(*request.method(), Method::GET | Method::HEAD) {
            return Err(missing());
        }
        let path = request.uri().path();
        let files = &self.0;
        let html = request
            .headers()
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .map_or(path == "/", |accept| {
                accept.split(',').any(|entry| {
                    let mime = entry.split(';').next().unwrap_or_default().trim();
                    mime.eq_ignore_ascii_case("text/html") || (path == "/" && mime == "*/*")
                })
            });
        let file = files
            .get(path)
            .or_else(|| {
                if html && navigation(path) {
                    files.get("/index.html")
                } else {
                    None
                }
            })
            .ok_or_else(missing)?;
        let cached = request.headers().get(header::IF_NONE_MATCH) == Some(&file.etag);
        let response = Response::builder()
            .header(header::CONTENT_TYPE, file.content_type)
            .header(header::CONTENT_SECURITY_POLICY, CSP)
            .header("cross-origin-opener-policy", "same-origin")
            .header("cross-origin-resource-policy", "same-origin")
            .header(header::ETAG, &file.etag)
            .header(
                header::CACHE_CONTROL,
                if path.starts_with("/assets/") {
                    "public, max-age=31536000, immutable"
                } else {
                    "no-cache"
                },
            );
        if cached {
            response
                .status(StatusCode::NOT_MODIFIED)
                .body(Body::empty())
        } else {
            response
                .header(header::CONTENT_LENGTH, file.body.len())
                .body(if request.method() == Method::HEAD {
                    Body::empty()
                } else {
                    Body::from(file.body.clone())
                })
        }
        .map_err(|_| Problem::internal())
    }
}
