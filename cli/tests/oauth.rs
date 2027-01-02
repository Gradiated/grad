//! Integration tests for OAuth 2.1 login (PKCE loopback + RFC 8628 Device Code),
//! automatic token refresh/rotation, RFC 7009 logout revocation, and self-hosted fallback.

#[path = "../../sdks/rust/tests/support/mock.rs"]
mod mock;

use assert_cmd::Command;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use mock::{MockServer, Recorded, Reply};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Command as StdCommand, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

struct Sandbox {
    dir: PathBuf,
}

impl Sandbox {
    fn new(tag: &str) -> Sandbox {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!(
            "grad-oauth-{}-{}-{}",
            tag,
            std::process::id(),
            &mock::sha256_hex(format!("{:?}", Instant::now()).as_bytes())[..8]
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Sandbox { dir }
    }

    fn config_path(&self) -> PathBuf {
        self.dir.join("xdg").join("gradiated").join("config.json")
    }

    fn grad(&self) -> Command {
        let mut c = Command::cargo_bin("grad").unwrap();
        c.current_dir(&self.dir)
            .env("HOME", &self.dir)
            .env("XDG_CONFIG_HOME", self.dir.join("xdg"))
            .env("XDG_DATA_HOME", self.dir.join("data"))
            .env("GRAD_RETRY_BASE_MS", "1")
            .env("GRAD_OAUTH_SLOW_DOWN_MS", "150")
            .env("GRAD_TELEMETRY_DISABLED", "1")
            .env_remove("GRADIATED_PROFILE")
            .env_remove("GRADIATED_API_KEY")
            .env_remove("GRAD_API_KEY")
            .env_remove("GRADIATED_BASE_URL")
            .env_remove("GRAD_OAUTH_CLIENT_ID")
            .env_remove("SSH_CONNECTION")
            .env_remove("SSH_TTY")
            .env_remove("SSH_CLIENT")
            .env_remove("BROWSER")
            .timeout(Duration::from_secs(30));
        c
    }

    fn std_grad(&self) -> StdCommand {
        let bin = assert_cmd::cargo::cargo_bin("grad");
        let mut c = StdCommand::new(bin);
        c.current_dir(&self.dir)
            .env("HOME", &self.dir)
            .env("XDG_CONFIG_HOME", self.dir.join("xdg"))
            .env("XDG_DATA_HOME", self.dir.join("data"))
            .env("GRAD_RETRY_BASE_MS", "1")
            .env("GRAD_OAUTH_SLOW_DOWN_MS", "150")
            .env("GRAD_TELEMETRY_DISABLED", "1")
            .env_remove("GRADIATED_PROFILE")
            .env_remove("GRADIATED_API_KEY")
            .env_remove("GRAD_API_KEY")
            .env_remove("GRADIATED_BASE_URL")
            .env_remove("GRAD_OAUTH_CLIENT_ID")
            .env_remove("SSH_CONNECTION")
            .env_remove("SSH_TTY")
            .env_remove("SSH_CLIENT")
            .env_remove("BROWSER");
        c
    }

    fn read_config(&self) -> Value {
        serde_json::from_str(&std::fs::read_to_string(self.config_path()).unwrap()).unwrap()
    }

    fn write_config(&self, v: &Value) {
        let path = self.config_path();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string_pretty(v).unwrap()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(
                path.parent().unwrap(),
                std::fs::Permissions::from_mode(0o700),
            );
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
        }
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn form_map(r: &Recorded) -> BTreeMap<String, String> {
    url::form_urlencoded::parse(&r.body)
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect()
}

fn http_get_raw(url_str: &str) -> (u16, String, String) {
    let parsed = url::Url::parse(url_str).unwrap();
    let host = parsed.host_str().unwrap();
    let port = parsed.port_or_known_default().unwrap();
    let mut path = parsed.path().to_string();
    if let Some(q) = parsed.query() {
        path.push('?');
        path.push_str(q);
    }
    let mut stream = TcpStream::connect((host, port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    write!(
        stream,
        "GET {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
        path, host, port
    )
    .unwrap();
    stream.flush().unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, head.to_string(), body.to_string())
}

#[test]
fn pkce_loopback_full_flow_and_state_mismatch_rejection() {
    let reg_body: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
    let reg_body_srv = reg_body.clone();
    let token_form: Arc<Mutex<Option<BTreeMap<String, String>>>> = Arc::new(Mutex::new(None));
    let token_form_srv = token_form.clone();
    let expected_challenge: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let expected_challenge_srv = expected_challenge.clone();
    let base_url_slot: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let base_url_srv = base_url_slot.clone();

    let srv = MockServer::start(move |r: &Recorded| {
        let base = base_url_srv.lock().unwrap().clone();
        match (r.method.as_str(), r.path()) {
            ("GET", "/.well-known/oauth-authorization-server") => Reply::json(
                200,
                json!({
                    "issuer": base,
                    "authorization_endpoint": format!("{}/oauth/authorize", base),
                    "token_endpoint": format!("{}/oauth/token", base),
                    "registration_endpoint": format!("{}/oauth/register", base),
                    "revocation_endpoint": format!("{}/oauth/revoke", base),
                    "scopes_supported": ["training", "offline_access"],
                    "grant_types_supported": ["authorization_code", "refresh_token"]
                }),
            ),
            ("POST", "/oauth/register") => {
                *reg_body_srv.lock().unwrap() = Some(r.json());
                Reply::json(201, json!({ "client_id": "dyn_client_12345" }))
            }
            ("POST", "/oauth/token") => {
                let form = form_map(r);
                *token_form_srv.lock().unwrap() = Some(form.clone());
                let verifier = form.get("code_verifier").cloned().unwrap_or_default();
                let derived = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
                let want = expected_challenge_srv.lock().unwrap().clone();
                if want.as_deref() != Some(derived.as_str()) {
                    return Reply::json(
                        400,
                        json!({"error": "invalid_grant", "error_description": "PKCE mismatch"}),
                    );
                }
                Reply::json(
                    200,
                    json!({
                        "access_token": "eyJ_pkce_access_token_secret_9876",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                        "refresh_token": "rt_pkce_refresh_token_secret_5432",
                        "scope": "training offline_access"
                    }),
                )
            }
            ("GET", "/v1/base-models") => {
                if r.header("authorization") != Some("Bearer eyJ_pkce_access_token_secret_9876") {
                    return Reply::problem(401, "unauthorized", "invalid oauth token");
                }
                Reply::json(200, json!({"data": []}))
            }
            ("GET", "/health/ready") => Reply::json(200, json!({"status": "ready"})),
            _ => Reply::problem(404, "not_found", "not found"),
        }
    });
    *base_url_slot.lock().unwrap() = srv.url.clone();

    // --- 1. Full PKCE flow: discovery -> dynamic register -> callback -> token exchange -> verify ---
    let sb = Sandbox::new("pkce-ok");
    let mut cmd = sb.std_grad();
    cmd.args(["login", "--base-url", &srv.url, "--no-browser", "--json"])
        .env("DISPLAY", ":0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    let stderr = child.stderr.take().unwrap();
    let mut reader = BufReader::new(stderr);
    let mut auth_url_str = String::new();
    let mut stderr_buf = String::new();
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 {
        stderr_buf.push_str(&line);
        let trimmed = line.trim();
        if trimmed.starts_with(&format!("{}/oauth/authorize?", srv.url)) {
            auth_url_str = trimmed.to_string();
        }
        if trimmed.starts_with("Waiting for sign-in callback") {
            break;
        }
        line.clear();
    }
    assert!(
        !auth_url_str.is_empty(),
        "expected authorize URL on stderr, got:\n{}",
        stderr_buf
    );

    let auth_url = url::Url::parse(&auth_url_str).unwrap();
    let params: BTreeMap<String, String> = auth_url
        .query_pairs()
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    assert_eq!(
        params.get("response_type").map(String::as_str),
        Some("code")
    );
    assert_eq!(
        params.get("client_id").map(String::as_str),
        Some("dyn_client_12345")
    );
    assert_eq!(
        params.get("code_challenge_method").map(String::as_str),
        Some("S256")
    );
    assert_eq!(
        params.get("scope").map(String::as_str),
        Some("training offline_access")
    );
    assert_eq!(
        params.get("resource").map(String::as_str),
        Some(srv.url.as_str())
    );
    let redirect_uri = params.get("redirect_uri").unwrap();
    assert!(
        redirect_uri.starts_with("http://127.0.0.1:") && redirect_uri.ends_with("/callback"),
        "{redirect_uri}"
    );
    let state = params.get("state").unwrap();
    let challenge = params.get("code_challenge").unwrap();
    *expected_challenge.lock().unwrap() = Some(challenge.clone());

    // Simulate the browser hitting the loopback callback.
    let cb_url = format!("{}?code=auth_code_xyz&state={}", redirect_uri, state);
    let (cb_status, cb_head, cb_body) = http_get_raw(&cb_url);
    assert_eq!(cb_status, 200, "head:\n{cb_head}\nbody:\n{cb_body}");
    assert!(
        cb_head
            .to_ascii_lowercase()
            .contains("cache-control: no-store"),
        "{cb_head}"
    );
    assert!(cb_body.contains("Signed in to grad"), "{cb_body}");

    let status = child.wait().unwrap();
    let mut stdout_str = String::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut stdout_str)
        .unwrap();
    let _ = reader.read_to_string(&mut stderr_buf);
    assert_eq!(
        status.code(),
        Some(0),
        "stdout:\n{stdout_str}\nstderr:\n{stderr_buf}"
    );

    // Raw secrets must NEVER appear in stdout or stderr.
    assert!(!stdout_str.contains("eyJ_pkce_access_token_secret_9876"));
    assert!(!stdout_str.contains("rt_pkce_refresh_token_secret_5432"));
    assert!(!stderr_buf.contains("eyJ_pkce_access_token_secret_9876"));
    assert!(!stderr_buf.contains("rt_pkce_refresh_token_secret_5432"));

    let out_json: Value = serde_json::from_str(&stdout_str).unwrap();
    assert_eq!(out_json["ok"], true);
    assert_eq!(out_json["data"]["auth_method"], "oauth");
    assert_eq!(out_json["data"]["verified"], true);
    assert_eq!(out_json["data"]["has_refresh_token"], true);

    // Verify dynamic client registration payload.
    let reg = reg_body.lock().unwrap().clone().unwrap();
    assert_eq!(reg["client_name"], "grad CLI");
    assert_eq!(reg["token_endpoint_auth_method"], "none");
    assert_eq!(reg["redirect_uris"][0], redirect_uri.as_str());
    assert_eq!(
        reg["grant_types"],
        json!(["authorization_code", "refresh_token"])
    );
    assert_eq!(reg["response_types"], json!(["code"]));

    // Verify token exchange form fields.
    let tf = token_form.lock().unwrap().clone().unwrap();
    assert_eq!(tf["grant_type"], "authorization_code");
    assert_eq!(tf["code"], "auth_code_xyz");
    assert_eq!(tf["redirect_uri"], *redirect_uri);
    assert_eq!(tf["client_id"], "dyn_client_12345");
    assert_eq!(tf["resource"], srv.url);

    // Verify persisted config.json + 0600 permissions.
    let cfg = sb.read_config();
    let prof = &cfg["profiles"]["default"];
    assert!(prof.get("api_key").is_none());
    assert_eq!(prof["access_token"], "eyJ_pkce_access_token_secret_9876");
    assert_eq!(prof["refresh_token"], "rt_pkce_refresh_token_secret_5432");
    assert_eq!(prof["oauth_client_id"], "dyn_client_12345");
    assert_eq!(prof["oauth_resource"], srv.url);
    assert!(prof["expires_at"].as_str().unwrap().ends_with('Z'));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(sb.config_path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    // `grad config show` and `grad doctor` display OAuth status cleanly without leaking tokens.
    let show = sb
        .grad()
        .args(["config", "show", "--json"])
        .output()
        .unwrap();
    assert_eq!(show.status.code(), Some(0));
    let show_stdout = String::from_utf8_lossy(&show.stdout);
    assert!(!show_stdout.contains("eyJ_pkce_access_token_secret_9876"));
    assert!(!show_stdout.contains("rt_pkce_refresh_token_secret_5432"));
    let show_json: Value = serde_json::from_str(&show_stdout).unwrap();
    assert_eq!(show_json["data"]["auth_method"], "oauth");
    assert_eq!(show_json["data"]["oauth"]["has_refresh_token"], true);
    assert_eq!(show_json["data"]["oauth"]["expired"], false);

    // --- 2. State mismatch rejection ---
    let sb_bad = Sandbox::new("pkce-bad-state");
    let mut cmd = sb_bad.std_grad();
    cmd.args(["login", "--base-url", &srv.url, "--no-browser"])
        .env("DISPLAY", ":0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    let mut reader = BufReader::new(child.stderr.take().unwrap());
    let mut auth_url_str = String::new();
    let mut line = String::new();
    while reader.read_line(&mut line).unwrap() > 0 {
        let trimmed = line.trim();
        if trimmed.starts_with(&format!("{}/oauth/authorize?", srv.url)) {
            auth_url_str = trimmed.to_string();
        }
        if trimmed.starts_with("Waiting for sign-in callback") {
            break;
        }
        line.clear();
    }
    let auth_url = url::Url::parse(&auth_url_str).unwrap();
    let redirect_uri = auth_url
        .query_pairs()
        .find(|(k, _)| k == "redirect_uri")
        .unwrap()
        .1
        .into_owned();
    let (cb_status, _, _) =
        http_get_raw(&format!("{}?code=abc&state=tampered_state", redirect_uri));
    assert_eq!(cb_status, 400);
    let status = child.wait().unwrap();
    assert_eq!(
        status.code(),
        Some(3),
        "state mismatch must return EXIT_AUTH"
    );
    assert!(!sb_bad.config_path().exists(), "nothing should be saved");
}

#[test]
fn device_code_flow_polling_slow_down_and_error_paths() {
    let polls = Arc::new(AtomicUsize::new(0));
    let polls_srv = polls.clone();
    let poll_times: Arc<Mutex<Vec<Instant>>> = Arc::new(Mutex::new(Vec::new()));
    let poll_times_srv = poll_times.clone();
    let mode: Arc<Mutex<&'static str>> = Arc::new(Mutex::new("happy"));
    let mode_srv = mode.clone();
    let base_url_slot: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let base_url_srv = base_url_slot.clone();

    let srv = MockServer::start(move |r: &Recorded| {
        let base = base_url_srv.lock().unwrap().clone();
        match (r.method.as_str(), r.path()) {
            ("GET", "/.well-known/oauth-authorization-server") => Reply::json(
                200,
                json!({
                    "issuer": base,
                    "authorization_endpoint": format!("{}/oauth/authorize", base),
                    "token_endpoint": format!("{}/oauth/token", base),
                    "device_authorization_endpoint": format!("{}/oauth/device", base),
                    "revocation_endpoint": format!("{}/oauth/revoke", base),
                    "scopes_supported": ["training", "offline_access"]
                }),
            ),
            ("POST", "/oauth/device") => {
                let form = form_map(r);
                assert_eq!(form.get("client_id").map(String::as_str), Some("grad-cli"));
                assert_eq!(
                    form.get("scope").map(String::as_str),
                    Some("training offline_access")
                );
                assert_eq!(
                    form.get("resource").map(String::as_str),
                    Some(base.as_str())
                );
                Reply::json(
                    200,
                    json!({
                        "device_code": "dev_code_777",
                        "user_code": "ABCD-EFGH",
                        "verification_uri": format!("{}/device", base),
                        "verification_uri_complete": format!("{}/device?user_code=ABCD-EFGH", base),
                        "expires_in": 60,
                        "interval": 0
                    }),
                )
            }
            ("POST", "/oauth/token") => {
                let form = form_map(r);
                assert_eq!(
                    form.get("grant_type").map(String::as_str),
                    Some("urn:ietf:params:oauth:grant-type:device_code")
                );
                assert_eq!(
                    form.get("device_code").map(String::as_str),
                    Some("dev_code_777")
                );
                assert_eq!(form.get("client_id").map(String::as_str), Some("grad-cli"));
                assert_eq!(
                    form.get("resource").map(String::as_str),
                    Some(base.as_str())
                );

                let cur_mode = *mode_srv.lock().unwrap();
                match cur_mode {
                    "happy" => {
                        poll_times_srv.lock().unwrap().push(Instant::now());
                        let n = polls_srv.fetch_add(1, Ordering::SeqCst);
                        match n {
                            0 => Reply::json(400, json!({"error": "authorization_pending"})),
                            1 => Reply::json(400, json!({"error": "slow_down"})),
                            _ => Reply::json(
                                200,
                                json!({
                                    "access_token": "eyJ_device_access_token_1111",
                                    "token_type": "Bearer",
                                    "expires_in": 1800,
                                    "refresh_token": "rt_device_refresh_token_2222",
                                    "scope": "training offline_access"
                                }),
                            ),
                        }
                    }
                    "denied" => Reply::json(400, json!({"error": "access_denied"})),
                    "expired" => Reply::json(400, json!({"error": "expired_token"})),
                    _ => Reply::json(500, json!({"error": "server_error"})),
                }
            }
            ("GET", "/v1/base-models") => {
                if r.header("authorization") != Some("Bearer eyJ_device_access_token_1111") {
                    return Reply::problem(401, "unauthorized", "bad token");
                }
                Reply::json(200, json!({"data": []}))
            }
            _ => Reply::problem(404, "not_found", "not found"),
        }
    });
    *base_url_slot.lock().unwrap() = srv.url.clone();

    // 1. Happy path via headless auto-selection (SSH_CONNECTION set, no --device flag needed!).
    let sb = Sandbox::new("device-ok");
    let out = sb
        .grad()
        .env("SSH_CONNECTION", "10.0.0.1 5555 10.0.0.2 22")
        .args(["login", "--base-url", &srv.url, "--json"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stderr.contains("ABCD-EFGH"), "{stderr}");
    assert!(stderr.contains("device?user_code=ABCD-EFGH"), "{stderr}");
    assert!(!stdout.contains("eyJ_device_access_token_1111"));
    assert!(!stdout.contains("rt_device_refresh_token_2222"));

    // Verify authorization_pending -> slow_down (interval bump) -> 200.
    let times = poll_times.lock().unwrap().clone();
    assert_eq!(times.len(), 3, "expected 3 polls");
    let after_slow_down = times[2].duration_since(times[1]);
    assert!(
        after_slow_down >= Duration::from_millis(120),
        "expected slow_down delay >= 120ms, got {:?}",
        after_slow_down
    );

    let cfg = sb.read_config();
    assert_eq!(
        cfg["profiles"]["default"]["access_token"],
        "eyJ_device_access_token_1111"
    );
    assert_eq!(
        cfg["profiles"]["default"]["refresh_token"],
        "rt_device_refresh_token_2222"
    );

    // 2. access_denied -> EXIT_AUTH (3)
    *mode.lock().unwrap() = "denied";
    let sb_denied = Sandbox::new("device-denied");
    let out = sb_denied
        .grad()
        .args(["login", "--base-url", &srv.url, "--device"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("Authorization denied"), "{stderr}");
    assert!(!sb_denied.config_path().exists());

    // 3. expired_token -> EXIT_AUTH (3)
    *mode.lock().unwrap() = "expired";
    let sb_exp = Sandbox::new("device-expired");
    let out = sb_exp
        .grad()
        .args(["login", "--base-url", &srv.url, "--device"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("Device code expired"), "{stderr}");
    assert!(!sb_exp.config_path().exists());
}

#[test]
fn auto_refresh_rotates_tokens_and_handles_invalid_grant_and_logout_revocation() {
    let refresh_mode: Arc<Mutex<&'static str>> = Arc::new(Mutex::new("rotate"));
    let refresh_mode_srv = refresh_mode.clone();
    let revoke_status: Arc<Mutex<u16>> = Arc::new(Mutex::new(200));
    let revoke_status_srv = revoke_status.clone();
    let revoked_forms: Arc<Mutex<Vec<BTreeMap<String, String>>>> = Arc::new(Mutex::new(Vec::new()));
    let revoked_forms_srv = revoked_forms.clone();
    let refresh_forms: Arc<Mutex<Vec<BTreeMap<String, String>>>> = Arc::new(Mutex::new(Vec::new()));
    let refresh_forms_srv = refresh_forms.clone();

    let srv = MockServer::start(move |r: &Recorded| match (r.method.as_str(), r.path()) {
        ("POST", "/oauth/token") => {
            let form = form_map(r);
            refresh_forms_srv.lock().unwrap().push(form.clone());
            match *refresh_mode_srv.lock().unwrap() {
                "rotate" => Reply::json(
                    200,
                    json!({
                        "access_token": "eyJ_refreshed_access_token_new",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                        "refresh_token": "rt_rotated_refresh_token_v2",
                        "scope": "training offline_access"
                    }),
                ),
                "keep_old_rt" => Reply::json(
                    200,
                    json!({
                        "access_token": "eyJ_refreshed_access_token_v3",
                        "token_type": "Bearer",
                        "expires_in": 3600
                    }),
                ),
                code @ ("invalid_target" | "invalid_scope") => {
                    Reply::json(400, json!({"error": code}))
                }
                "invalid_grant" => Reply::json(
                    400,
                    json!({
                        "error": "invalid_grant",
                        "error_description": "refresh token revoked"
                    }),
                ),
                _ => Reply::json(500, json!({"error": "server_error"})),
            }
        }
        ("POST", "/oauth/revoke") => {
            revoked_forms_srv.lock().unwrap().push(form_map(r));
            Reply::json(*revoke_status_srv.lock().unwrap(), json!({}))
        }
        ("GET", "/health/ready") => Reply::json(200, json!({"status": "ready"})),
        ("GET", "/v1/base-models") => {
            let auth = r.header("authorization").unwrap_or("");
            if matches!(
                auth,
                "Bearer eyJ_refreshed_access_token_new"
                    | "Bearer eyJ_refreshed_access_token_v3"
                    | "Bearer grad_env_override_key"
            ) {
                Reply::json(200, json!({"data": []}))
            } else {
                Reply::problem(401, "unauthorized", "expired or invalid token")
            }
        }
        _ => Reply::problem(404, "not_found", "not found"),
    });

    let sb = Sandbox::new("refresh-and-logout");
    let seed_profile = |rt: &str, expires_at: &str| {
        json!({
            "profiles": {
                "default": {
                    "base_url": srv.url,
                    "access_token": "eyJ_stale_access_token",
                    "refresh_token": rt,
                    "expires_at": expires_at,
                    "token_endpoint": format!("{}/oauth/token", srv.url),
                    "revocation_endpoint": format!("{}/oauth/revoke", srv.url),
                    "oauth_client_id": "grad-cli",
                    "oauth_resource": srv.url,
                    "oauth_scope": "training offline_access"
                }
            }
        })
    };

    // 1. Expired access_token auto-refreshes before `grad models list` and persists rotated refresh_token.
    sb.write_config(&seed_profile("rt_initial_v1", "2020-01-01T00:00:00Z"));
    let out = sb
        .grad()
        .args(["models", "list", "--json"])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        srv.last("GET", "/v1/base-models")
            .unwrap()
            .header("authorization"),
        Some("Bearer eyJ_refreshed_access_token_new")
    );
    let rf = refresh_forms.lock().unwrap().last().unwrap().clone();
    assert_eq!(rf["grant_type"], "refresh_token");
    assert_eq!(rf["refresh_token"], "rt_initial_v1");
    assert_eq!(rf["client_id"], "grad-cli");
    assert_eq!(rf["resource"], srv.url);

    let cfg = sb.read_config();
    assert_eq!(
        cfg["profiles"]["default"]["access_token"],
        "eyJ_refreshed_access_token_new"
    );
    assert_eq!(
        cfg["profiles"]["default"]["refresh_token"],
        "rt_rotated_refresh_token_v2"
    );
    assert_ne!(
        cfg["profiles"]["default"]["expires_at"],
        "2020-01-01T00:00:00Z"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(sb.config_path())
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    // 2. When server omits refresh_token on refresh (RFC 6749 §6), keep the existing refresh_token.
    *refresh_mode.lock().unwrap() = "keep_old_rt";
    sb.write_config(&seed_profile("rt_keep_me", "2020-01-01T00:00:00Z"));
    let out = sb
        .grad()
        .env("GRAD_DOCKER", "/nonexistent-docker")
        .env("GRAD_NVIDIA_SMI", "/nonexistent-nvidia-smi")
        .env("GRAD_PYTHON", "/nonexistent-python")
        .args(["doctor", "--json"])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "doctor should refresh and pass; stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let cfg = sb.read_config();
    assert_eq!(
        cfg["profiles"]["default"]["access_token"],
        "eyJ_refreshed_access_token_v3"
    );
    assert_eq!(cfg["profiles"]["default"]["refresh_token"], "rt_keep_me");

    // 3. GRAD_API_KEY env var wins over OAuth profile and skips refresh completely.
    let count_before = refresh_forms.lock().unwrap().len();
    sb.write_config(&seed_profile(
        "rt_should_not_refresh",
        "2020-01-01T00:00:00Z",
    ));
    let out = sb
        .grad()
        .env("GRAD_API_KEY", "grad_env_override_key")
        .args(["models", "list", "--json"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        refresh_forms.lock().unwrap().len(),
        count_before,
        "env API key override must not trigger OAuth refresh"
    );
    assert_eq!(
        srv.last("GET", "/v1/base-models")
            .unwrap()
            .header("authorization"),
        Some("Bearer grad_env_override_key")
    );

    for code in ["invalid_target", "invalid_scope"] {
        *refresh_mode.lock().unwrap() = code;
        sb.write_config(&seed_profile("rt_denied", "2020-01-01T00:00:00Z"));
        let out = sb
            .grad()
            .args(["models", "list", "--json"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(3));
        let result: Value = serde_json::from_slice(&out.stderr).unwrap();
        assert_eq!(result["error"]["code"], code);
    }

    // 4. `400 invalid_grant` returns EXIT_AUTH (3) with actionable re-login hint.
    *refresh_mode.lock().unwrap() = "invalid_grant";
    sb.write_config(&seed_profile("rt_revoked", "2020-01-01T00:00:00Z"));
    let out = sb.grad().args(["models", "list"]).output().unwrap();
    assert_eq!(out.status.code(), Some(3));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Session expired or revoked. Run `grad login` to sign in again."),
        "{stderr}"
    );

    // `grad doctor` also reports failed OAuth refresh cleanly without leaking tokens.
    let out = sb
        .grad()
        .env("GRAD_DOCKER", "/nonexistent-docker")
        .env("GRAD_NVIDIA_SMI", "/nonexistent-nvidia-smi")
        .env("GRAD_PYTHON", "/nonexistent-python")
        .args(["doctor", "--json"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let doctor_err = String::from_utf8_lossy(&out.stderr);
    assert!(!doctor_err.contains("rt_revoked"));
    assert!(!doctor_err.contains("eyJ_stale_access_token"));
    let dj: Value = serde_json::from_str(&doctor_err).unwrap();
    let cfg_check = dj["error"]["details"]["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "config")
        .unwrap();
    assert_eq!(cfg_check["status"], "fail");
    assert!(cfg_check["detail"]
        .as_str()
        .unwrap()
        .contains("OAuth refresh failed"));
    assert!(cfg_check["hint"]
        .as_str()
        .unwrap()
        .contains("Session expired or revoked"));

    // 5. `grad logout` calls RFC 7009 revocation and deletes the profile.
    sb.write_config(&seed_profile("rt_to_revoke_999", "2099-01-01T00:00:00Z"));
    let out = sb.grad().args(["logout", "--json"]).output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    let j: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["data"]["removed"], true);
    assert_eq!(j["data"]["revoked"], true);
    let rev = revoked_forms.lock().unwrap().last().unwrap().clone();
    assert_eq!(rev["token"], "rt_to_revoke_999");
    assert_eq!(rev["token_type_hint"], "refresh_token");
    assert_eq!(rev["client_id"], "grad-cli");
    assert!(sb.read_config()["profiles"].get("default").is_none());

    // 6. Best-effort logout: even if revocation endpoint fails (500), local credentials are removed.
    *revoke_status.lock().unwrap() = 500;
    sb.write_config(&seed_profile("rt_offline_logout", "2099-01-01T00:00:00Z"));
    let out = sb.grad().args(["logout", "--json"]).output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    let j: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["data"]["removed"], true);
    assert_eq!(j["data"]["revoked"], false);
    assert!(sb.read_config()["profiles"].get("default").is_none());
}

#[test]
fn self_hosted_404_falls_back_to_api_key_and_rejects_explicit_oauth_flags() {
    let srv = MockServer::start(|r: &Recorded| match (r.method.as_str(), r.path()) {
        ("GET", "/.well-known/oauth-authorization-server") => {
            Reply::problem(404, "not_found", "no oauth on self-hosted grad-server")
        }
        ("GET", "/v1/base-models") => {
            if r.header("authorization") == Some("Bearer grad_self_hosted_key_12345") {
                Reply::json(200, json!({"data": []}))
            } else {
                Reply::problem(401, "unauthorized", "bad api key")
            }
        }
        _ => Reply::problem(404, "not_found", "not found"),
    });

    let sb = Sandbox::new("self-hosted-fallback");

    // Seed stale OAuth fields first to verify API-key login clears them.
    sb.write_config(&json!({
        "profiles": {
            "default": {
                "base_url": srv.url,
                "access_token": "stale_oauth_token",
                "refresh_token": "stale_refresh_token",
                "expires_at": "2099-01-01T00:00:00Z",
                "token_endpoint": format!("{}/oauth/token", srv.url)
            }
        }
    }));

    // 1. Explicit `--device` or `--oauth` against a self-hosted 404 server returns a clear error.
    let out = sb
        .grad()
        .args(["login", "--base-url", &srv.url, "--device"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("does not advertise OAuth"), "{stderr}");

    let out = sb
        .grad()
        .args(["login", "--base-url", &srv.url, "--oauth"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("does not advertise OAuth"), "{stderr}");

    // 2. Plain `grad login` without `--api-key` probes discovery (404) and falls back cleanly to API key!
    let out = sb
        .grad()
        .args(["login", "--base-url", &srv.url])
        .write_stdin("grad_self_hosted_key_12345\n")
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        srv.count("GET", "/.well-known/oauth-authorization-server"),
        3,
        "expected discovery probes for --device, --oauth, and plain login"
    );

    // Profile now holds only the API key; stale OAuth fields were cleared.
    let cfg = sb.read_config();
    assert_eq!(
        cfg["profiles"]["default"],
        json!({
            "base_url": srv.url,
            "api_key": "grad_self_hosted_key_12345"
        })
    );

    // 3. Combining --api-key with --device or --oauth is rejected with usage error (exit 2).
    let out = sb
        .grad()
        .args([
            "login",
            "--base-url",
            &srv.url,
            "--api-key",
            "grad_self_hosted_key_12345",
            "--device",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn cross_process_concurrent_refresh_uses_flock_and_avoids_reuse_detection() {
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[derive(Default)]
    struct State {
        used_rts: HashSet<String>,
        refreshes: usize,
        revoked: bool,
        api_calls: usize,
    }

    let state = Arc::new(Mutex::new(State::default()));
    let state_srv = state.clone();

    let srv = MockServer::start(move |r: &Recorded| match (r.method.as_str(), r.path()) {
        ("POST", "/oauth/token") => {
            let form = form_map(r);
            let rt = form.get("refresh_token").cloned().unwrap_or_default();
            let n = {
                let mut st = state_srv.lock().unwrap();
                if st.used_rts.contains(&rt) || st.revoked {
                    st.revoked = true;
                    return Reply::json(
                        400,
                        json!({
                            "error": "invalid_grant",
                            "error_description": "refresh token reuse detected"
                        }),
                    );
                }
                st.used_rts.insert(rt);
                st.refreshes += 1;
                st.refreshes
            };
            // Hold refresh briefly so concurrent CLI processes contend on config.json.lock.
            std::thread::sleep(Duration::from_millis(150));
            Reply::json(
                200,
                json!({
                    "access_token": format!("at_v{}", n + 1),
                    "refresh_token": format!("rt_v{}", n + 1),
                    "token_type": "Bearer",
                    "expires_in": 3600
                }),
            )
        }
        ("GET", "/v1/base-models") => {
            let revoked = {
                let mut st = state_srv.lock().unwrap();
                st.api_calls += 1;
                st.revoked
            };
            if revoked || r.header("authorization") != Some("Bearer at_v2") {
                Reply::problem(401, "unauthorized", "expected refreshed token at_v2")
            } else {
                Reply::json(200, json!({"data": []}))
            }
        }
        _ => Reply::problem(404, "not_found", "not found"),
    });

    let sb = Sandbox::new("concurrent-refresh-flock");
    sb.write_config(&json!({
        "profiles": {
            "default": {
                "base_url": srv.url,
                "access_token": "at_v1_expired",
                "refresh_token": "rt_v1",
                "expires_at": "2020-01-01T00:00:00Z",
                "token_endpoint": format!("{}/oauth/token", srv.url),
                "oauth_client_id": "grad-cli",
                "oauth_resource": srv.url
            }
        }
    }));

    let mut children = Vec::new();
    for _ in 0..3 {
        let child = sb
            .std_grad()
            .args(["models", "list", "--json"])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        children.push(child);
    }

    for child in children {
        let out = child.wait_with_output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(0),
            "concurrent grad process failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let st = state.lock().unwrap();
    assert!(!st.revoked, "refresh token reuse detection was triggered");
    assert_eq!(
        st.refreshes, 1,
        "expected exactly 1 refresh across 3 processes"
    );
    assert_eq!(st.api_calls, 3);
    drop(st);

    let cfg = sb.read_config();
    assert_eq!(cfg["profiles"]["default"]["access_token"], "at_v2");
    assert_eq!(cfg["profiles"]["default"]["refresh_token"], "rt_v2");
    assert!(
        grad_sdk::ConfigFile::lock_path(&sb.config_path()).exists(),
        "expected sibling lockfile config.json.lock"
    );
}

/// What the product (gradiated #208) allows the CLI: the first-party client `grad-cli`, the
/// device and refresh grants only, the training resource (the base URL) with `training
/// offline_access`, and rotating `gradr_` refresh tokens whose reuse is refused. grad-server's
/// routes take the `grada_` access token; deploy with a login goes through
/// `/v1/deployments/*`, with an API key through the Cloud API's routes.
#[test]
fn cloud_login_follows_the_products_rules_refreshes_and_deploys_through_grad_server() {
    const WS: &str = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";
    let base_url_slot: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let base_srv = base_url_slot.clone();
    // The live access token and refresh token, the refresh tokens spent, and a counter.
    type Issued = (String, String, Vec<String>, usize);
    let state: Arc<Mutex<Issued>> =
        Arc::new(Mutex::new((String::new(), String::new(), Vec::new(), 0)));
    let state_srv = state.clone();
    let refused: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let refused_srv = refused.clone();

    let srv = MockServer::start(move |r: &Recorded| {
        let base = base_srv.lock().unwrap().clone();
        let oauth_error = |code: &str| {
            refused_srv.lock().unwrap().push(code.to_string());
            Reply::json(400, json!({ "error": code }))
        };
        let issue = |st: &mut Issued| {
            st.3 += 1;
            st.0 = format!("grada_eyJhbGciOiJFUzI1NiJ9.access{}.sig", st.3);
            st.1 = format!("gradr_refresh_token_{}_{}", st.3, "x".repeat(24));
            json!({ "access_token": st.0, "token_type": "Bearer", "expires_in": 600,
                    "refresh_token": st.1, "scope": "offline_access training inference" })
        };
        let bearer_ok = |r: &Recorded| {
            let st = state_srv.lock().unwrap();
            r.header("authorization") == Some(format!("Bearer {}", st.0).as_str())
        };
        match (r.method.as_str(), r.path()) {
            ("GET", "/.well-known/oauth-authorization-server") => Reply::json(
                200,
                json!({
                    "issuer": format!("{}/api/auth", base),
                    "authorization_endpoint": format!("{}/api/auth/oauth2/authorize", base),
                    "token_endpoint": format!("{}/api/auth/oauth2/token", base),
                    "registration_endpoint": format!("{}/api/auth/oauth2/register", base),
                    "device_authorization_endpoint": format!("{}/api/auth/oauth2/device/code", base),
                    "scopes_supported": ["training", "offline_access", "mcp", "inference"],
                    "grant_types_supported": ["authorization_code", "refresh_token",
                                              "urn:ietf:params:oauth:grant-type:device_code"]
                }),
            ),
            // A dynamically registered client would get tokens grad-server refuses.
            ("POST", "/api/auth/oauth2/register") => oauth_error("registration_not_for_grad"),
            ("POST", "/api/auth/oauth2/device/code") => {
                let form = form_map(r);
                if form.get("client_id").map(String::as_str) != Some("grad-cli") {
                    return oauth_error("invalid_client");
                }
                let resources: Vec<_> = url::form_urlencoded::parse(&r.body)
                    .filter(|(k, _)| k == "resource")
                    .map(|(_, v)| v.into_owned())
                    .collect();
                if resources != [base.clone(), format!("{base}/inference")] {
                    return oauth_error("invalid_target");
                }
                if form.get("scope").map(String::as_str)
                    != Some("training offline_access inference")
                {
                    return oauth_error("invalid_scope");
                }
                Reply::json(
                    200,
                    json!({
                    "device_code": "dc_1", "user_code": "WXYZ-1234",
                    "verification_uri": format!("{}/device", base),
                    "verification_uri_complete": format!("{}/device?user_code=WXYZ-1234", base),
                    "expires_in": 60, "interval": 0 }),
                )
            }
            ("POST", "/api/auth/oauth2/token") => {
                let form = form_map(r);
                if form.get("client_id").map(String::as_str) != Some("grad-cli") {
                    return oauth_error("invalid_client");
                }
                if form.get("resource").map(String::as_str) != Some(base.as_str()) {
                    return oauth_error("invalid_target");
                }
                let mut st = state_srv.lock().unwrap();
                match form.get("grant_type").map(String::as_str) {
                    Some("urn:ietf:params:oauth:grant-type:device_code") => {
                        Reply::json(200, issue(&mut st))
                    }
                    Some("refresh_token") => {
                        let presented = form.get("refresh_token").cloned().unwrap_or_default();
                        if presented != st.1 || st.2.contains(&presented) {
                            drop(st);
                            return oauth_error("invalid_grant");
                        }
                        st.2.push(presented);
                        Reply::json(200, issue(&mut st))
                    }
                    _ => {
                        drop(st);
                        oauth_error("unauthorized_client")
                    }
                }
            }
            ("GET", "/v1/whoami") | ("GET", "/v1/base-models") => {
                let api_key = r
                    .header("authorization")
                    .is_some_and(|h| h.starts_with("Bearer grad_"));
                if !bearer_ok(r) && !api_key {
                    return Reply::problem(401, "invalid_token", "bad token");
                }
                if r.path() == "/v1/base-models" {
                    return Reply::json(200, json!({ "data": [] }));
                }
                Reply::json(
                    200,
                    json!({ "workspace_id": WS, "workspace_name": "Acme",
                    "auth_kind": "session", "deployment_mode": "cloud" }),
                )
            }
            ("GET", "/v1/artifacts/ticket-triage%40latest") => Reply::json(
                200,
                json!({
                "id": "ticket-triage@2026-12-03-1", "name": "ticket-triage", "version": "2026-12-03-1",
                "format": "decision_bundle", "base_model": "gradiated/linden-1", "recipe_kind": "decision",
                "sha256": "ab".repeat(32), "size_bytes": 2048, "run_id": "run_1",
                "manifest": { "format_version": 3, "questions": { "category": { "type": "choice",
                    "options": ["billing", "other"], "instructions": "Route it.", "criteria": null } } },
                "created_at": "2026-12-03T10:00:42.000Z" }),
            ),
            // grad-server's deploy routes (a login): the workspace is the token's.
            ("GET", "/v1/deployments/identity") => {
                if !bearer_ok(r) {
                    return Reply::problem(401, "invalid_token", "bad token");
                }
                Reply::json(
                    200,
                    json!({ "user_id": "0198ae5a-0000-7000-8000-000000000001",
                    "role": "admin", "workspace_id": WS, "workspace_name": null,
                    "organization_id": WS, "organization_name": null, "organization_slug": "acme" }),
                )
            }
            ("POST", "/v1/deployments/models/ticket-triage/versions") => Reply::json(
                201,
                json!({
                "id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774", "name": "2026-12-03-1",
                "task": "ticket-triage", "base_model_id": "gradiated/linden-1", "status": "available",
                "is_production": false, "created_at": "2026-12-03T10:01:00.000Z",
                "adapter": { "format": "decision_bundle" }, "qualification": { "outcome": "passed" } }),
            ),
            ("PUT", "/v1/deployments/models/ticket-triage/production") => Reply::json(
                200,
                json!({
                "id": WS, "name": "ticket-triage", "base_model_id": "gradiated/linden-1",
                "production_version_id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774" }),
            ),
            // The Cloud API's routes, for an API key.
            ("GET", "/api/v1/credentials/current") => Reply::json(
                200,
                json!({
                "workspace_id": WS, "workspace_name": "Acme", "organization_name": "Acme Inc",
                "organization_slug": "acme" }),
            ),
            ("POST", p)
                if p == format!("/api/v1/workspaces/{}/models/ticket-triage/versions", WS) =>
            {
                Reply::json(
                    200,
                    json!({ "id": "v1", "name": "2026-12-03-1", "model": "ticket-triage",
                    "base_model_id": "gradiated/linden-1", "status": "available", "is_production": false,
                    "created_at": "2026-12-03T10:01:00.000Z", "adapter": {},
                    "qualification": { "outcome": "passed" } }),
                )
            }
            _ => Reply::problem(404, "not_found", "no route"),
        }
    });
    *base_url_slot.lock().unwrap() = srv.url.clone();

    // 1. `grad login`: the device flow with grad-cli even on a desktop, never registration.
    let sb = Sandbox::new("cloud-login");
    let out = sb
        .grad()
        .env("DISPLAY", ":0") // a desktop: the device flow still wins (no PKCE client on Cloud)
        .env("BROWSER", "true") // "opens" the verification page without a browser
        .args(["login", "--base-url", &srv.url, "--json"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert!(stderr.contains("WXYZ-1234"), "{stderr}");
    assert_eq!(srv.count("POST", "/api/auth/oauth2/register"), 0);
    assert!(
        refused.lock().unwrap().is_empty(),
        "{:?}",
        refused.lock().unwrap()
    );
    let cfg = sb.read_config();
    let profile = &cfg["profiles"]["default"];
    assert!(profile["access_token"]
        .as_str()
        .unwrap()
        .starts_with("grada_"));
    assert!(profile["refresh_token"]
        .as_str()
        .unwrap()
        .starts_with("gradr_"));
    assert_eq!(profile["oauth_client_id"], "grad-cli");
    assert_eq!(profile["oauth_resource"], srv.url.as_str());
    assert!(profile["oauth_session_id"].is_string());
    assert_eq!(
        profile["oauth_inference_session_id"],
        profile["oauth_session_id"]
    );

    // 2. `grad deploy` with the login: grad-server's /v1/deployments/*, never the Cloud API's.
    let out = sb
        .grad()
        .env("GRAD_DEPLOY_POLL_MS", "1")
        .args(["deploy", "ticket-triage@latest", "--json"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["data"]["model"], "acme/ticket-triage");
    assert_eq!(v["data"]["status"], "production");
    assert_eq!(srv.count("GET", "/v1/deployments/identity"), 1);
    assert_eq!(
        srv.count("POST", "/v1/deployments/models/ticket-triage/versions"),
        1
    );
    assert_eq!(
        srv.count("PUT", "/v1/deployments/models/ticket-triage/production"),
        1
    );
    assert!(srv
        .requests()
        .iter()
        .all(|q| !q.path().starts_with("/api/v1/")));
    let publish = srv
        .last("POST", "/v1/deployments/models/ticket-triage/versions")
        .unwrap();
    assert!(publish
        .header("authorization")
        .unwrap()
        .starts_with("Bearer grada_"));

    let before = srv.count("POST", "/v1/deployments/models/ticket-triage/versions");
    let out = sb
        .grad()
        .args([
            "deploy",
            "ticket-triage@latest",
            "--version",
            "2026-12-03-1",
            "--smoke-state",
            "state.json",
            "--promote",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("smoke_api_key_required"));
    assert_eq!(
        srv.count("POST", "/v1/deployments/models/ticket-triage/versions"),
        before
    );
    assert_eq!(
        srv.count("PUT", "/v1/deployments/models/ticket-triage/production"),
        1
    );

    // 3. An expired access token: refreshed with rotation, under the CLI's lock, for the
    //    training resource; the rotated refresh token is saved and the old one never reused.
    let mut cfg = sb.read_config();
    let first_refresh = cfg["profiles"]["default"]["refresh_token"].clone();
    cfg["profiles"]["default"]["expires_at"] = json!("2020-01-01T00:00:00Z");
    sb.write_config(&cfg);
    for _ in 0..2 {
        let out = sb
            .grad()
            .args(["models", "list", "--json"])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(0),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let cfg = sb.read_config();
    assert_ne!(cfg["profiles"]["default"]["refresh_token"], first_refresh);
    assert!(
        refused.lock().unwrap().is_empty(),
        "{:?}",
        refused.lock().unwrap()
    );
    assert_eq!(
        state.lock().unwrap().2.len(),
        1,
        "one refresh, then the new token is reused"
    );

    // 4. An API key deploys through the Cloud API's routes, as the SDKs do.
    let before = srv.count("GET", "/v1/deployments/identity");
    let out = sb
        .grad()
        .env(
            "GRADIATED_API_KEY",
            "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw",
        )
        .env("GRAD_DEPLOY_POLL_MS", "1")
        .args(["deploy", "ticket-triage@latest", "--no-promote", "--json"])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(srv.count("GET", "/v1/deployments/identity"), before);
    assert_eq!(srv.count("GET", "/api/v1/credentials/current"), 1);
    let direct = srv
        .last(
            "POST",
            &format!("/api/v1/workspaces/{}/models/ticket-triage/versions", WS),
        )
        .unwrap();
    assert!(direct
        .header("authorization")
        .unwrap()
        .starts_with("Bearer grad_"));
}

#[test]
fn deploy_poll_refreshes_expired_access_token_mid_loop() {
    const WS: &str = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";
    let publish_calls: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));
    let publish_calls_srv = publish_calls.clone();

    let srv = MockServer::start(move |r: &Recorded| match (r.method.as_str(), r.path()) {
        ("POST", "/api/auth/oauth2/token") => {
            let form = form_map(r);
            assert_eq!(
                form.get("grant_type").map(String::as_str),
                Some("refresh_token")
            );
            assert_eq!(
                form.get("refresh_token").map(String::as_str),
                Some("gradr_mid_deploy_rt_1")
            );
            Reply::json(
                200,
                json!({
                    "access_token": "grada_refreshed_mid_deploy_2",
                    "token_type": "Bearer",
                    "expires_in": 600,
                    "refresh_token": "gradr_mid_deploy_rt_2",
                    "scope": "offline_access training"
                }),
            )
        }
        ("GET", "/v1/whoami") => Reply::json(
            200,
            json!({
                "workspace_id": WS,
                "workspace_name": "Acme",
                "auth_kind": "session",
                "deployment_mode": "cloud",
            }),
        ),
        ("GET", "/v1/artifacts/yoda%402026-12-10-1") => Reply::json(
            200,
            json!({
                "id": "yoda@2026-12-10-1",
                "name": "yoda",
                "version": "2026-12-10-1",
                "format": "peft_lora",
                "base_model": "z-ai/glm-5.3-flash",
                "recipe_kind": "sft",
                "sha256": "ab".repeat(32),
                "size_bytes": 2048,
                "run_id": "run_1",
                "manifest": { "format_version": 2 },
                "created_at": "2026-12-10T14:30:00.000Z"
            }),
        ),
        ("GET", "/v1/deployments/identity") => Reply::json(
            200,
            json!({
                "user_id": "0198ae5a-0000-7000-8000-000000000001",
                "role": "admin",
                "workspace_id": WS,
                "workspace_name": "Acme",
                "organization_id": WS,
                "organization_name": "Acme",
                "organization_slug": "acme"
            }),
        ),
        ("POST", "/v1/deployments/models/wahle/versions") => {
            let mut n = publish_calls_srv.lock().unwrap();
            *n += 1;
            let auth = r.header("authorization").unwrap_or_default();
            if *n == 1 {
                assert_eq!(auth, "Bearer grada_initial_mid_deploy_1");
                Reply::json(
                    201,
                    json!({
                        "id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774",
                        "name": "2026-12-10-1",
                        "task": "wahle",
                        "base_model_id": "z-ai/glm-5.3-flash",
                        "status": "unavailable",
                        "is_production": false,
                        "created_at": "2026-12-10T14:38:44.000Z",
                        "adapter": { "format": "peft_lora" },
                        "qualification": { "outcome": "pending" }
                    }),
                )
            } else if auth == "Bearer grada_initial_mid_deploy_1" {
                // Token expired mid-poll: server refuses it on poll #2.
                Reply::problem(
                    401,
                    "invalid_token",
                    "Gradiated Cloud refused your access token (expired, revoked or not a member): run `grad login` again.",
                )
            } else {
                assert_eq!(auth, "Bearer grada_refreshed_mid_deploy_2");
                Reply::json(
                    200,
                    json!({
                        "id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774",
                        "name": "2026-12-10-1",
                        "task": "wahle",
                        "base_model_id": "z-ai/glm-5.3-flash",
                        "status": "available",
                        "is_production": false,
                        "created_at": "2026-12-10T14:38:44.000Z",
                        "adapter": { "format": "peft_lora" },
                        "qualification": { "outcome": "passed" }
                    }),
                )
            }
        }
        ("PUT", "/v1/deployments/models/wahle/production") => {
            assert_eq!(
                r.header("authorization"),
                Some("Bearer grada_refreshed_mid_deploy_2")
            );
            Reply::json(
                200,
                json!({
                    "id": WS,
                    "name": "wahle",
                    "base_model_id": "z-ai/glm-5.3-flash",
                    "production_version_id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774"
                }),
            )
        }
        _ => Reply::problem(404, "not_found", "no route"),
    });

    let sb = Sandbox::new("deploy-mid-poll-refresh");
    sb.write_config(&json!({
        "profiles": {
            "default": {
                "base_url": srv.url,
                "access_token": "grada_initial_mid_deploy_1",
                "refresh_token": "gradr_mid_deploy_rt_1",
                "expires_at": "2099-01-01T00:00:00Z",
                "token_endpoint": format!("{}/api/auth/oauth2/token", srv.url),
                "oauth_client_id": "grad-cli",
                "oauth_resource": srv.url
            }
        }
    }));

    let out = sb
        .grad()
        .env("GRAD_DEPLOY_POLL_MS", "1")
        .args(["deploy", "yoda@2026-12-10-1", "--model", "wahle", "--json"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert_eq!(srv.count("POST", "/api/auth/oauth2/token"), 1);
    assert_eq!(*publish_calls.lock().unwrap(), 3);
    let cfg = sb.read_config();
    assert_eq!(
        cfg["profiles"]["default"]["access_token"],
        "grada_refreshed_mid_deploy_2"
    );
    assert_eq!(
        cfg["profiles"]["default"]["refresh_token"],
        "gradr_mid_deploy_rt_2"
    );
}

#[test]
fn deploy_refresher_does_not_leak_tokens_when_profile_rebinds_to_another_server() {
    const WS: &str = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";
    let sb = Sandbox::new("deploy-rebind-guard");
    let config_path = sb.config_path();
    let config_path_srv = config_path.clone();
    let seen_tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_tokens_srv = seen_tokens.clone();
    let publish_calls: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));
    let publish_calls_srv = publish_calls.clone();

    let srv = MockServer::start(move |r: &Recorded| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/whoami") => Reply::json(
            200,
            json!({
                "workspace_id": WS,
                "workspace_name": "Acme",
                "auth_kind": "session",
                "deployment_mode": "cloud",
            }),
        ),
        ("GET", "/v1/artifacts/yoda%402026-12-10-1") => Reply::json(
            200,
            json!({
                "id": "yoda@2026-12-10-1",
                "name": "yoda",
                "version": "2026-12-10-1",
                "format": "peft_lora",
                "base_model": "z-ai/glm-5.3-flash",
                "recipe_kind": "sft",
                "sha256": "ab".repeat(32),
                "size_bytes": 2048,
                "run_id": "run_1",
                "manifest": { "format_version": 2 },
                "created_at": "2026-12-10T14:30:00.000Z"
            }),
        ),
        ("GET", "/v1/deployments/identity") => Reply::json(
            200,
            json!({
                "user_id": "0198ae5a-0000-7000-8000-000000000001",
                "role": "admin",
                "workspace_id": WS,
                "workspace_name": "Acme",
                "organization_id": WS,
                "organization_name": "Acme",
                "organization_slug": "acme"
            }),
        ),
        ("POST", "/v1/deployments/models/wahle/versions") => {
            let auth = r.header("authorization").unwrap_or_default().to_string();
            seen_tokens_srv.lock().unwrap().push(auth);
            let mut n = publish_calls_srv.lock().unwrap();
            *n += 1;
            if *n == 1 {
                // Rebind the profile in the real XDG config.json to a DIFFERENT server while deploy is polling!
                let rebound = json!({
                    "profiles": {
                        "default": {
                            "base_url": "https://other-server.example.com",
                            "access_token": "grada_OTHER_SERVER_SECRET_TOKEN",
                            "refresh_token": "gradr_other_server_rt",
                            "expires_at": "2099-01-01T00:00:00Z",
                            "token_endpoint": "https://other-server.example.com/api/auth/oauth2/token",
                            "oauth_client_id": "grad-cli",
                            "oauth_resource": "https://other-server.example.com"
                        }
                    }
                });
                std::fs::write(&config_path_srv, serde_json::to_string(&rebound).unwrap()).unwrap();
                Reply::json(
                    201,
                    json!({
                        "id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774",
                        "name": "2026-12-10-1",
                        "task": "wahle",
                        "base_model_id": "z-ai/glm-5.3-flash",
                        "status": "unavailable",
                        "is_production": false,
                        "created_at": "2026-12-10T14:38:44.000Z",
                        "adapter": { "format": "peft_lora" },
                        "qualification": { "outcome": "pending" }
                    }),
                )
            } else {
                Reply::problem(401, "invalid_token", "expired")
            }
        }
        _ => Reply::problem(404, "not_found", "no route"),
    });

    sb.write_config(&json!({
        "profiles": {
            "default": {
                "base_url": srv.url,
                "access_token": "grada_original_server_token",
                "refresh_token": "gradr_original_rt",
                "expires_at": "2099-01-01T00:00:00Z",
                "token_endpoint": format!("{}/api/auth/oauth2/token", srv.url),
                "oauth_client_id": "grad-cli",
                "oauth_resource": srv.url
            }
        }
    }));

    let out = sb
        .grad()
        .env("GRAD_DEPLOY_POLL_MS", "1")
        .args(["deploy", "yoda@2026-12-10-1", "--model", "wahle", "--json"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
    assert_eq!(
        *publish_calls.lock().unwrap(),
        2,
        "command must have reached the post-rebind poll and stopped on 401"
    );
    let seen = seen_tokens.lock().unwrap();
    assert!(
        seen.iter()
            .all(|h| !h.contains("OTHER_SERVER_SECRET_TOKEN")),
        "must never send another server's bearer token to the original server: {seen:?}"
    );
}

#[test]
fn deploy_refresher_does_not_adopt_relogged_in_workspace_token_on_same_server() {
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use base64::Engine as _;

    const WS_A: &str = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";
    const WS_B: &str = "0198ae5a-2529-7c1a-801b-000000000002";
    let make_jwt = |sub: &str, ws: &str, org: &str| {
        let hdr = URL_SAFE_NO_PAD.encode(br#"{"alg":"ES256"}"#);
        let payload = URL_SAFE_NO_PAD.encode(
            json!({ "sub": sub, "ws": ws, "org": org })
                .to_string()
                .as_bytes(),
        );
        format!("grada_{hdr}.{payload}.sig")
    };
    let tok_ws_a = make_jwt("user_1", WS_A, "org_1");
    let tok_ws_b = make_jwt("user_1", WS_B, "org_1");

    let sb = Sandbox::new("deploy-same-server-ws-rebind-guard");
    let config_path = sb.config_path();
    let config_path_srv = config_path.clone();
    let tok_ws_b_srv = tok_ws_b.clone();
    let seen_tokens: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_tokens_srv = seen_tokens.clone();
    let publish_calls: Arc<Mutex<usize>> = Arc::new(Mutex::new(0));
    let publish_calls_srv = publish_calls.clone();
    let srv_url_slot: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let srv_url_inner = srv_url_slot.clone();

    let srv = MockServer::start(move |r: &Recorded| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/whoami") => Reply::json(
            200,
            json!({
                "workspace_id": WS_A,
                "workspace_name": "Acme A",
                "auth_kind": "session",
                "deployment_mode": "cloud",
            }),
        ),
        ("GET", "/v1/artifacts/yoda%402026-12-10-1") => Reply::json(
            200,
            json!({
                "id": "yoda@2026-12-10-1",
                "name": "yoda",
                "version": "2026-12-10-1",
                "format": "peft_lora",
                "base_model": "z-ai/glm-5.3-flash",
                "recipe_kind": "sft",
                "sha256": "ab".repeat(32),
                "size_bytes": 2048,
                "run_id": "run_1",
                "manifest": { "format_version": 2 },
                "created_at": "2026-12-10T14:30:00.000Z"
            }),
        ),
        ("GET", "/v1/deployments/identity") => Reply::json(
            200,
            json!({
                "user_id": "user_1",
                "role": "admin",
                "workspace_id": WS_A,
                "workspace_name": "Acme A",
                "organization_id": "org_1",
                "organization_name": "Acme",
                "organization_slug": "acme"
            }),
        ),
        ("POST", "/v1/deployments/models/wahle/versions") => {
            let auth = r.header("authorization").unwrap_or_default().to_string();
            seen_tokens_srv.lock().unwrap().push(auth);
            let mut n = publish_calls_srv.lock().unwrap();
            *n += 1;
            if *n == 1 {
                // Simulate `grad login` into workspace B on the SAME server & SAME profile mid-poll.
                let base = srv_url_inner.lock().unwrap().clone();
                let relogged = json!({
                    "profiles": {
                        "default": {
                            "base_url": base,
                            "access_token": tok_ws_b_srv,
                            "refresh_token": "gradr_ws_b_rt",
                            "expires_at": "2099-01-01T00:00:00Z",
                            "token_endpoint": format!("{base}/api/auth/oauth2/token"),
                            "oauth_client_id": "grad-cli",
                            "oauth_resource": base,
                            "oauth_session_id": "sess_ws_b"
                        }
                    }
                });
                std::fs::write(&config_path_srv, serde_json::to_string(&relogged).unwrap())
                    .unwrap();
                Reply::json(
                    201,
                    json!({
                        "id": "0198ae50-0000-7d4d-a8be-9f9b44b8c774",
                        "name": "2026-12-10-1",
                        "task": "wahle",
                        "base_model_id": "z-ai/glm-5.3-flash",
                        "status": "unavailable",
                        "is_production": false,
                        "created_at": "2026-12-10T14:38:44.000Z",
                        "adapter": { "format": "peft_lora" },
                        "qualification": { "outcome": "pending" }
                    }),
                )
            } else {
                Reply::problem(401, "invalid_token", "expired")
            }
        }
        _ => Reply::problem(404, "not_found", "no route"),
    });
    *srv_url_slot.lock().unwrap() = srv.url.clone();

    sb.write_config(&json!({
        "profiles": {
            "default": {
                "base_url": srv.url,
                "access_token": tok_ws_a,
                "refresh_token": "gradr_ws_a_rt",
                "expires_at": "2099-01-01T00:00:00Z",
                "token_endpoint": format!("{}/api/auth/oauth2/token", srv.url),
                "oauth_client_id": "grad-cli",
                "oauth_resource": srv.url,
                "oauth_session_id": "sess_ws_a"
            }
        }
    }));

    let out = sb
        .grad()
        .env("GRAD_DEPLOY_POLL_MS", "1")
        .args(["deploy", "yoda@2026-12-10-1", "--model", "wahle", "--json"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
    assert_eq!(
        *publish_calls.lock().unwrap(),
        2,
        "command must have reached the post-relogin poll and refused switching workspaces"
    );
    assert_eq!(
        srv.count("POST", "/api/auth/oauth2/token"),
        0,
        "must not exchange workspace B's refresh token for workspace A's deploy"
    );
    let seen = seen_tokens.lock().unwrap();
    assert!(
        seen.iter().all(|h| !h.contains(&tok_ws_b)),
        "must never send workspace B's bearer token during workspace A's deploy: {seen:?}"
    );
}

fn raw_grant_token(payload: &str) -> String {
    let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"ES256","typ":"at+jwt","kid":"fixture"}"#);
    let claims = URL_SAFE_NO_PAD.encode(payload);
    let signature = URL_SAFE_NO_PAD.encode([0; 64]);
    format!("grada_{header}.{claims}.{signature}")
}

static GRANT_IAT: std::sync::LazyLock<u64> =
    std::sync::LazyLock::new(|| std::time::UNIX_EPOCH.elapsed().unwrap().as_secs());

fn grant_token(payload: &str) -> String {
    // Preserve duplicate fields in malformed fixtures.
    let fields = payload.strip_prefix('{').unwrap();
    let iat = *GRANT_IAT;
    raw_grant_token(&format!(r#"{{"iat":{iat},"exp":{},{fields}"#, iat + 300))
}

fn sdk_token() -> String {
    grant_token(
        r#"{"sub":"fixture","client_id":"grad-sdk","azp":"grad-sdk","scope":"training:sdk","ws":"a"}"#,
    )
}

#[test]
fn sdk_credential_waits_for_confirmation_before_refresh() {
    let srv = MockServer::start(move |r: &Recorded| match r.path() {
        "/oauth/token" => Reply::json(
            200,
            json!({"access_token":"grada_rotated","refresh_token":"rt_next","expires_in":3600,"token_type":"Bearer"}),
        ),
        "/api/auth/grad/sdk-token" => {
            Reply::json(200, json!({"access_token":sdk_token(),"expires_in":40}))
        }
        _ => Reply::json(404, json!({})),
    });
    let sb = Sandbox::new("sdk-launch");
    sb.write_config(&json!({"profiles":{"work":{
        "base_url":srv.url, "access_token":"grada_old","refresh_token":"rt_initial","expires_at":"2000-01-01T00:00:00Z",
        "token_endpoint":format!("{}/oauth/token",srv.url), "oauth_client_id":"grad-cli","oauth_scope":"training offline_access",
        "oauth_resource":srv.url,"oauth_session_id":"session-a"
    }}}));
    let issue = |confirm: bool, start: &str| {
        let mut command = sb.grad();
        command
            .env_remove("GRAD_SDK_SESSION")
            .env_remove("GRAD_SDK_PENDING_SESSION")
            .args([
                "__sdk-credential",
                "--profile=work",
                &format!("--base-url={}", srv.url),
            ]);
        if confirm {
            command
                .arg("--confirm")
                .env("GRAD_SDK_PENDING_SESSION", "session-a");
        } else {
            command.env("GRAD_SDK_SESSION", "session-a");
        }
        command.write_stdin(start).output().unwrap()
    };
    // A pending session alone cannot authorize an exchange. In particular
    // neither a single byte nor any timestamp can stand in for the reply.
    for start in [
        "",
        "0",
        "1",
        "100000000000000000000",
        "200000000000000000000",
    ] {
        for confirm in [false, true] {
            let out = issue(confirm, start);
            assert!(!out.status.success());
            assert!(out.stdout.is_empty());
        }
    }
    assert!(!issue(false, "?!").status.success());
    for start in ["?", "?x"] {
        let abandoned = issue(true, start);
        assert!(!abandoned.status.success());
        assert_eq!(abandoned.stdout, b"+");
    }
    assert_eq!(srv.count("POST", "/oauth/token"), 0);
    assert_eq!(srv.count("POST", "/api/auth/grad/sdk-token"), 0);
    let confirmed = issue(true, "?!");
    assert!(confirmed.status.success());
    assert!(confirmed.stdout.starts_with(b"+{"));
    assert_eq!(srv.count("POST", "/oauth/token"), 1);
    assert_eq!(srv.count("POST", "/api/auth/grad/sdk-token"), 1);
}

fn sdk_grant(sb: &Sandbox, session: &str, url: &str) -> std::process::Output {
    let mut out = sb
        .grad()
        .env_remove("GRAD_SDK_SESSION")
        .env("GRAD_SDK_PENDING_SESSION", session)
        .args([
            "__sdk-credential",
            "--profile=work",
            &format!("--base-url={url}"),
            "--confirm",
        ])
        .write_stdin("?!")
        .output()
        .unwrap();
    assert_eq!(out.stdout.first(), Some(&b'+'));
    out.stdout.remove(0);
    out
}

#[test]
fn sdk_credential_only_releases_downscoped_grants() {
    let sb = Sandbox::new("sdk-claims");
    let issue = |token: String| {
        let srv = MockServer::start(move |_: &Recorded| {
            Reply::json(200, json!({"access_token":token,"expires_in":300}))
        });
        sb.write_config(&json!({"profiles":{"work":{
            "base_url":srv.url, "access_token":"grada_old", "oauth_session_id":"session-a"
        }}}));
        let out = sdk_grant(&sb, "session-a", &srv.url);
        assert!(out.stderr.is_empty());
        assert_eq!(srv.count("POST", "/api/auth/grad/sdk-token"), 1);
        out
    };

    let out = issue(sdk_token());
    assert!(out.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap(),
        json!({"access_token":sdk_token(),"expires_in":300})
    );

    let with_header = |header: &str| {
        let token = sdk_token();
        let (_, rest) = token.split_once('.').unwrap();
        format!("grada_{}.{rest}", URL_SAFE_NO_PAD.encode(header))
    };
    let dated = |iat: f64, exp: f64| {
        raw_grant_token(
            &json!({
                "client_id":"grad-sdk", "scope":"training:sdk", "iat":iat, "exp":exp
            })
            .to_string(),
        )
    };
    let iat = *GRANT_IAT as f64;
    assert!(issue(dated(iat, iat + 300.0)).status.success());
    let invalid = [
        grant_token(r#"{"client_id":"grad-cli","scope":"training"}"#),
        grant_token(r#"{"client_id":"grad-cli","scope":"training:sdk"}"#),
        grant_token(r#"{"scope":"training:sdk"}"#),
        grant_token(r#"{"client_id":"grad-sdk"}"#),
        grant_token(r#"{"client_id":"grad-sdk","scope":"training:sdk training"}"#),
        grant_token(r#"{"client_id":"grad-sdk","scope":"training:sdk training:sdk"}"#),
        grant_token(r#"{"client_id":"grad-sdk","scope":["training:sdk"]}"#),
        grant_token(
            r#"{"client_id":"grad-sdk","scope":"training:sdk","act":{"sub":"service:api"}}"#,
        ),
        grant_token(r#"{"client_id":"grad-sdk","scope":"training:sdk","act":null}"#),
        grant_token(r#"{"client_id":"grad-cli","client_id":"grad-sdk","scope":"training:sdk"}"#),
        grant_token(r#"{"client_id":"grad-sdk","scope":"training","scope":"training:sdk"}"#),
        raw_grant_token(r#"["grad-sdk","training:sdk"]"#),
        raw_grant_token("{"),
        raw_grant_token(r#"{"client_id":"grad-sdk","scope":"training:sdk"}"#),
        dated(iat, iat + 299.0), // shorter than the advertised 300
        dated(iat, iat + 301.0),
        dated(iat, iat + 600.0),
        dated(iat, iat),
        dated(iat, iat - 1.0),
        dated(iat + 0.5, iat + 300.5),
        dated(-1.0, 299.0),
        dated(9_007_199_254_740_692.0, 9_007_199_254_740_992.0),
        with_header(r#"{"alg":"none","typ":"at+jwt","kid":"fixture"}"#),
        with_header(r#"{"alg":"ES256","typ":"JWT","kid":"fixture"}"#),
        with_header(r#"{"alg":"ES256","typ":"at+jwt"}"#),
        with_header(r#"{"alg":"ES256","typ":"at+jwt","kid":"fixture","crit":["other"]}"#),
        "grada_opaque".into(),
        sdk_token().trim_start_matches("grada_").into(),
        format!("{}.extra", sdk_token()),
        format!("{}.", sdk_token().rsplit_once('.').unwrap().0),
        format!("{}.AA", sdk_token().rsplit_once('.').unwrap().0),
    ];
    for (index, token) in invalid.into_iter().enumerate() {
        let out = issue(token);
        assert_eq!(out.status.code(), Some(1), "invalid grant case {index}");
        assert!(out.stdout.is_empty(), "invalid grant case {index}");
    }
}

#[test]
fn sdk_credential_uses_the_default_owner_even_with_an_environment_override() {
    // Reject the refresh locally so no grant request reaches the default server.
    let srv = MockServer::start(|_: &Recorded| Reply::json(400, json!({"error":"invalid_grant"})));
    let sb = Sandbox::new("sdk-default-owner");
    sb.write_config(&json!({"profiles":{"work":{
        "access_token":"grada_old", "refresh_token":"rt_initial",
        "expires_at":"2000-01-01T00:00:00Z", "oauth_session_id":"session-a",
        "token_endpoint":format!("{}/oauth/token", srv.url)
    }}}));
    let issue = |url: &str| {
        let out = sb
            .grad()
            .env_remove("GRAD_SDK_SESSION")
            .env("GRAD_SDK_PENDING_SESSION", "session-a")
            .env("GRADIATED_BASE_URL", &srv.url)
            .env("HTTPS_PROXY", &srv.url)
            .env("NO_PROXY", "127.0.0.1,localhost")
            .args([
                "__sdk-credential",
                "--profile=work",
                &format!("--base-url={url}"),
                "--confirm",
            ])
            .write_stdin("?!")
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert_eq!(out.stdout, b"+");
    };
    issue(&srv.url);
    assert_eq!(srv.count("POST", "/oauth/token"), 0);
    issue(grad_sdk::config::DEFAULT_BASE_URL);
    assert_eq!(srv.count("POST", "/oauth/token"), 1);
}

#[test]
fn sdk_credential_matches_the_once_normalized_profile_path() {
    let srv = MockServer::start(|r: &Recorded| match r.path() {
        "/TeamA//api/auth/grad/sdk-token" | "/TeamA/v1/api/auth/grad/sdk-token" => {
            Reply::json(200, json!({"access_token":sdk_token(),"expires_in":40}))
        }
        _ => Reply::json(404, json!({})),
    });
    let sb = Sandbox::new("sdk-profile-path");
    let prefix = format!("{}/TeamA", srv.url);
    for suffix in ["/", "/v1"] {
        let owner = format!("{prefix}{suffix}");
        sb.write_config(&json!({"profiles":{"work":{
            "base_url":format!("{owner}/v1"), "access_token":"grada_old",
            "oauth_session_id":"session-a"
        }}}));
        assert!(!sdk_grant(&sb, "session-a", &prefix).status.success());
        assert!(sdk_grant(&sb, "session-a", &owner).status.success());
        assert_eq!(
            srv.count("POST", &format!("/TeamA{suffix}/api/auth/grad/sdk-token")),
            1
        );
    }
    assert_eq!(srv.count("POST", "/TeamA/api/auth/grad/sdk-token"), 0);
}

#[test]
fn sdk_credential_distinguishes_config_io_from_missing_or_invalid_profiles() {
    let sb = Sandbox::new("sdk-profile-io");
    let path = sb.config_path();
    let issue = || {
        let out = sdk_grant(&sb, "session-a", "https://training.example");
        assert!(out.stdout.is_empty());
        out.status.code()
    };
    assert_eq!(issue(), Some(1));
    std::fs::create_dir_all(&path).unwrap();
    assert_eq!(issue(), Some(6));
    std::fs::remove_dir(&path).unwrap();
    for corrupt in [b"{", b"\xff"] {
        std::fs::write(&path, corrupt).unwrap();
        assert_eq!(issue(), Some(1));
    }
}

#[test]
fn sdk_credential_distinguishes_outages_from_refusals() {
    #[track_caller]
    fn check(reply: impl Fn() -> Reply + Send + Sync + 'static, replace: bool, exit: i32) {
        let sb = Sandbox::new("sdk-endpoint");
        let path = sb.config_path();
        let srv = MockServer::start(move |_: &Recorded| {
            if replace {
                let mut config: Value =
                    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                config["profiles"]["work"]["oauth_session_id"] = json!("session-b");
                std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
            }
            reply()
        });
        sb.write_config(&json!({"profiles":{"work":{
            "base_url":srv.url, "access_token":"grada_old", "oauth_session_id":"session-a"
        }}}));
        let out = sdk_grant(&sb, "session-a", &srv.url);
        assert_eq!(out.status.code(), Some(exit));
        assert!(out.stdout.is_empty());
        assert_eq!(srv.count("POST", "/api/auth/grad/sdk-token"), 1);
    }

    check(|| Reply::json(503, json!({})), false, 6);
    check(|| Reply::json(429, json!({})), false, 6);
    check(|| Reply::json(403, json!({})), false, 1);
    check(|| Reply::json(503, json!({})), true, 1);
    check(|| Reply::Drop, false, 6);
    check(|| Reply::Drop, true, 1);
    check(
        || Reply::Truncated {
            status: 200,
            headers: vec![],
            body: b"{".to_vec(),
            declared: 10,
        },
        false,
        6,
    );
    // A malformed status line or invalid chunk size is a protocol failure.
    check(|| Reply::json(1000, json!({})), false, 1);
    check(
        || Reply::Stream {
            status: 200,
            headers: vec![("transfer-encoding".into(), "chunked".into())],
            chunks: vec![(Duration::ZERO, b"X\r\n".to_vec())],
        },
        false,
        1,
    );
    check(|| Reply::bytes(200, vec![], b"{".to_vec()), false, 1);
}

#[test]
fn sdk_credential_distinguishes_forced_refresh_outages_from_refusals() {
    for (status, replace, exit) in [
        (503, false, 6),
        (429, false, 6),
        (400, false, 1),
        (200, false, 1),
        (503, true, 1),
    ] {
        let sb = Sandbox::new("sdk-forced-refresh");
        let path = sb.config_path();
        let srv = MockServer::start(move |r: &Recorded| match r.path() {
            "/api/auth/grad/sdk-token" => Reply::json(401, json!({"error":"invalid_token"})),
            "/oauth/token" => {
                if replace {
                    std::fs::write(&path, b"{}").unwrap();
                }
                if status == 503 && !replace {
                    // The headers are sufficient. Waiting on a stalled body can
                    // consume the entire remaining lifetime of a cached grant.
                    return Reply::Stream {
                        status,
                        headers: vec![],
                        chunks: vec![(Duration::from_secs(5), b"busy".to_vec())],
                    };
                }
                let body = match status {
                    400 => json!({"error":"invalid_grant"}),
                    200 => json!({}),
                    _ => json!({"error":"temporarily_unavailable"}),
                };
                Reply::json(status, body)
            }
            _ => Reply::json(404, json!({})),
        });
        sb.write_config(&json!({"profiles":{"work":{
            "base_url":srv.url, "access_token":"grada_old","refresh_token":"rt_initial","expires_at":"2099-01-01T00:00:00Z",
            "token_endpoint":format!("{}/oauth/token",srv.url), "oauth_session_id":"session-a"
        }}}));
        let start = Instant::now();
        let out = sdk_grant(&sb, "session-a", &srv.url);
        if status == 503 && !replace {
            assert!(
                start.elapsed() < Duration::from_secs(4),
                "waited for the outage body"
            );
        }
        assert_eq!(
            out.status.code(),
            Some(exit),
            "status {status}, replaced {replace}"
        );
        assert!(out.stdout.is_empty());
        assert_eq!(srv.count("POST", "/oauth/token"), 1);
    }
}

#[test]
fn sdk_credential_can_exchange_existing_access_during_refresh_outage() {
    let srv = MockServer::start(move |r: &Recorded| match r.path() {
        "/oauth/token" => Reply::json(503, json!({"error":"temporarily_unavailable"})),
        "/api/auth/grad/sdk-token" if r.header("authorization") == Some("Bearer grada_old") => {
            Reply::json(200, json!({"access_token":sdk_token(),"expires_in":40}))
        }
        _ => Reply::json(401, json!({})),
    });
    let sb = Sandbox::new("sdk-outage");
    // The local expiry forces a proactive attempt. The server still accepts the bearer.
    sb.write_config(&json!({"profiles":{"work":{
        "base_url":srv.url, "access_token":"grada_old","refresh_token":"rt_initial","expires_at":"2000-01-01T00:00:00Z",
        "token_endpoint":format!("{}/oauth/token",srv.url), "oauth_client_id":"grad-cli","oauth_scope":"training offline_access",
        "oauth_resource":srv.url,"oauth_session_id":"session-a"
    }}}));
    let out = sdk_grant(&sb, "session-a", &srv.url);
    assert!(out.status.success());
    assert_eq!(srv.count("POST", "/oauth/token"), 1);
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap()["access_token"],
        sdk_token()
    );
    assert_eq!(
        sb.read_config()["profiles"]["work"]["refresh_token"],
        "rt_initial"
    );
}

#[test]
fn sdk_credential_rechecks_session_after_refresh_and_exchange() {
    for replace_at in ["/oauth/token", "/api/auth/grad/sdk-token"] {
        check_sdk_session(replace_at, "session-b", "a", false);
        check_sdk_session(replace_at, "session-a", "b", false);
        check_sdk_session(replace_at, "session-a", "a", true);
    }
}

fn check_sdk_session(
    replace_at: &'static str,
    session: &'static str,
    workspace: &str,
    allowed: bool,
) {
    let access = |ws: &str, generation: u32| {
        let claims = json!({"sub":"fixture", "ws":ws, "iat":generation});
        format!(
            "grada_header.{}.sig",
            URL_SAFE_NO_PAD.encode(claims.to_string())
        )
    };
    let rotated = access(workspace, 2);
    let sb = Sandbox::new("sdk-replaced");
    let path = sb.config_path();
    let during_exchange = replace_at == "/api/auth/grad/sdk-token";
    let expected = if during_exchange {
        access("a", 1)
    } else {
        rotated.clone()
    };
    let srv = MockServer::start(move |r: &Recorded| {
        if r.path() == replace_at {
            let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            config["profiles"]["work"]["oauth_session_id"] = json!(session);
            config["profiles"]["work"]["access_token"] = json!(rotated);
            std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
        }
        match r.path() {
            "/oauth/token" => Reply::json(503, json!({"error":"temporarily_unavailable"})),
            "/api/auth/grad/sdk-token"
                if r.header("authorization") == Some(format!("Bearer {expected}").as_str()) =>
            {
                Reply::json(200, json!({"access_token":sdk_token(),"expires_in":40}))
            }
            _ => Reply::json(403, json!({})),
        }
    });
    sb.write_config(&json!({"profiles":{"work":{
        "base_url":srv.url, "access_token":access("a", 1),"refresh_token":"rt_initial","expires_at":"2000-01-01T00:00:00Z",
        "token_endpoint":format!("{}/oauth/token",srv.url), "oauth_session_id":"session-a"
    }}}));
    let out = sdk_grant(&sb, "session-a", &srv.url);
    assert_eq!(out.status.success(), allowed);
    assert_eq!(out.stdout.is_empty(), !allowed);
    assert_eq!(srv.count("POST", "/oauth/token"), 1);
    assert_eq!(
        srv.count("POST", "/api/auth/grad/sdk-token"),
        usize::from(during_exchange || allowed)
    );
}

#[cfg(unix)]
#[test]
fn sdk_credential_saves_rotated_login_after_interrupt() {
    use rustix::process::{kill_process, Pid, Signal};

    // Interrupt only this helper, after the issuer has accepted the old
    // refresh token but before the replacement can be saved.
    let (send, receive) = std::sync::mpsc::channel();
    let receive = Mutex::new(receive);
    let srv = MockServer::start(move |r: &Recorded| match r.path() {
        "/oauth/token" => {
            let pid = receive
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
            kill_process(pid, Signal::INT).unwrap();
            kill_process(pid, Signal::TERM).unwrap();
            Reply::json(
                200,
                json!({"access_token":"grada_rotated","refresh_token":"rt_next","expires_in":3600,"token_type":"Bearer"}),
            )
        }
        "/api/auth/grad/sdk-token" => {
            Reply::json(200, json!({"access_token":sdk_token(),"expires_in":40}))
        }
        _ => Reply::json(404, json!({})),
    });
    let sb = Sandbox::new("sdk-interrupt");
    sb.write_config(&json!({"profiles":{"work":{
        "base_url":srv.url, "access_token":"grada_old","refresh_token":"rt_initial","expires_at":"2000-01-01T00:00:00Z",
        "token_endpoint":format!("{}/oauth/token",srv.url), "oauth_client_id":"grad-cli","oauth_scope":"training offline_access",
        "oauth_resource":srv.url,"oauth_session_id":"session-a"
    }}}));
    let mut child = sb
        .std_grad()
        .env_remove("GRAD_SDK_SESSION")
        .env("GRAD_SDK_PENDING_SESSION", "session-a")
        .args([
            "__sdk-credential",
            "--profile=work",
            &format!("--base-url={}", srv.url),
            "--confirm",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"?!").unwrap();
    send.send(Pid::from_child(&child)).unwrap();
    assert!(child.wait_with_output().unwrap().status.success());
    assert_eq!(
        sb.read_config()["profiles"]["work"]["refresh_token"],
        "rt_next"
    );
}

#[test]
fn sdk_credential_rotates_login_but_only_returns_the_training_grant() {
    check_sdk_rotation(|| Reply::json(401, json!({"error":"invalid_token"})));
    check_sdk_rotation(|| Reply::problem(401, "invalid_token", "expired"));
    check_sdk_rotation(|| {
        Reply::bytes(401, vec![], vec![]).with_header(
            "WWW-Authenticate",
            r#"Basic realm="edge, proxy", Bearer error="invalid_token""#,
        )
    });
    check_sdk_rotation(|| {
        Reply::bytes(401, vec![], vec![]).with_header(
            "WWW-Authenticate",
            r#"Bearer realm="grad, cloud", error="invalid_token""#,
        )
    });
}

#[test]
fn sdk_credential_refreshes_on_explicit_expiry_without_saved_expires_at() {
    // The exchange signals expiry even when the issuer omitted expires_in.
    check_sdk_rotation_with_expiry(None, "HTTPS://training.example/TeamA", || {
        Reply::json(401, json!({"error":"invalid_token"}))
            .with_header("WWW-Authenticate", r#"Bearer error="invalid_token""#)
    });
}

fn check_sdk_rotation(rejection: fn() -> Reply) {
    check_sdk_rotation_with_expiry(
        Some("2099-01-01T00:00:00Z"),
        "HTTPS://training.example/TeamA/v1/",
        rejection,
    );
}

fn check_sdk_rotation_with_expiry(
    expires_at: Option<&str>,
    resource: &'static str,
    rejection: fn() -> Reply,
) {
    let srv = MockServer::start(move |r: &Recorded| match (r.method.as_str(), r.path()) {
        ("POST", "/oauth/token") => {
            let form = form_map(r);
            assert_eq!(form["refresh_token"], "rt_initial");
            assert_eq!(form["resource"], resource);
            Reply::json(
                200,
                json!({"access_token":"grada_rotated","refresh_token":"rt_next","expires_in":3600,"token_type":"Bearer"}),
            )
        }
        ("POST", "/api/auth/grad/sdk-token") => match r.header("authorization") {
            Some("Bearer grada_old") => rejection(),
            Some("Bearer grada_rotated") => Reply::json(
                200,
                json!({"access_token":sdk_token(),"expires_in":290,"extra":"private"}),
            ),
            _ => Reply::json(403, json!({})),
        },
        _ => Reply::json(404, json!({})),
    });
    let sb = Sandbox::new("sdk");
    let mut profile = json!({
        "base_url":srv.url.replace("http:", "HtTp:"), "access_token":"grada_old","refresh_token":"rt_initial",
        "token_endpoint":format!("{}/oauth/token",srv.url), "oauth_client_id":"grad-cli","oauth_scope":"training offline_access",
        "oauth_resource":resource,"oauth_session_id":"session-a"
    });
    if let Some(expiry) = expires_at {
        profile["expires_at"] = json!(expiry);
    }
    sb.write_config(&json!({"profiles":{"work":profile}}));
    let issue = |session: &str, url: &str| sdk_grant(&sb, session, url);
    for out in [
        issue("session-b", &srv.url),
        issue("session-a", "https://other.invalid"),
        issue("session-a", &format!("{}/other", srv.url)),
        issue("session-a", &format!("{}/v1", srv.url)),
    ] {
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
    }
    assert_eq!(srv.count("POST", "/api/auth/grad/sdk-token"), 0);
    let out = issue("session-a", &srv.url);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.stderr.is_empty());
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap(),
        json!({"access_token":sdk_token(),"expires_in":290})
    );
    let requests = srv.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[0].path(), "/api/auth/grad/sdk-token");
    assert_eq!(
        requests[0].header("authorization"),
        Some("Bearer grada_old")
    );
    assert_eq!(requests[1].path(), "/oauth/token");
    assert_eq!(requests[2].path(), "/api/auth/grad/sdk-token");
    assert_eq!(
        requests[2].header("authorization"),
        Some("Bearer grada_rotated")
    );
    let saved = sb.read_config();
    assert_eq!(saved["profiles"]["work"]["refresh_token"], "rt_next");
    assert_eq!(saved["profiles"]["work"]["access_token"], "grada_rotated");
    assert!(issue("session-a", &srv.url.replace("http:", "HTTP:"))
        .status
        .success());
    assert_eq!(srv.count("POST", "/oauth/token"), 1);
    assert_eq!(srv.count("POST", "/api/auth/grad/sdk-token"), 3);
}

#[test]
fn unrelated_unauthorized_does_not_rotate_login() {
    check_no_sdk_rotation(|| Reply::json(401, json!({})));
    check_no_sdk_rotation(|| Reply::bytes(401, vec![], b"proxy auth required".to_vec()));
    check_no_sdk_rotation(|| {
        Reply::bytes(401, vec![], vec![]).with_header(
            "WWW-Authenticate",
            r#"Basic realm="edge, Bearer error=invalid_token, proxy", Bearer"#,
        )
    });
    check_no_sdk_rotation(|| {
        Reply::json(401, json!({"error":"invalid_request"})).with_header(
            "WWW-Authenticate",
            r#"Bearer error_description="invalid_token""#,
        )
    });
}

fn check_no_sdk_rotation(rejection: fn() -> Reply) {
    let srv = MockServer::start(move |_: &Recorded| rejection());
    let sb = Sandbox::new("sdk-rejected");
    sb.write_config(&json!({"profiles":{"work":{
        "base_url":srv.url, "access_token":"grada_old","refresh_token":"rt_initial","expires_at":"2099-01-01T00:00:00Z",
        "token_endpoint":format!("{}/oauth/token",srv.url), "oauth_client_id":"grad-cli","oauth_scope":"training offline_access",
        "oauth_resource":srv.url,"oauth_session_id":"session-a"
    }}}));
    let out = sdk_grant(&sb, "session-a", &srv.url);
    assert!(!out.status.success());
    assert_eq!(srv.count("POST", "/oauth/token"), 0);
    assert_eq!(srv.count("POST", "/api/auth/grad/sdk-token"), 1);
}
