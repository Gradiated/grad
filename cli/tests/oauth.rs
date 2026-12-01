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
