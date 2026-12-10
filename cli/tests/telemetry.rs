//! Integration tests for anonymous CLI telemetry (`cli/src/telemetry.rs`).

#[path = "../../sdks/rust/tests/support/mock.rs"]
mod mock;

use assert_cmd::Command;
use mock::{MockServer, Recorded, Reply};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Duration, Instant};

struct TelemetrySandbox {
    dir: PathBuf,
}

impl TelemetrySandbox {
    fn new(tag: &str) -> Self {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!(
            "grad-telemetry-{}-{}-{}",
            tag,
            std::process::id(),
            &mock::sha256_hex(format!("{:?}", Instant::now()).as_bytes())[..8]
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn state_path(&self) -> PathBuf {
        self.dir
            .join("xdg")
            .join("gradiated")
            .join("telemetry.json")
    }

    fn grad(&self, telemetry_url: &str) -> Command {
        let mut c = Command::cargo_bin("grad").unwrap();
        c.current_dir(&self.dir)
            .env("HOME", &self.dir)
            .env("XDG_CONFIG_HOME", self.dir.join("xdg"))
            .env("XDG_DATA_HOME", self.dir.join("data"))
            .env("GRAD_TELEMETRY_URL", telemetry_url)
            .env_remove("DO_NOT_TRACK")
            .env_remove("GRAD_TELEMETRY_DISABLED")
            .env_remove("GRAD_TELEMETRY_DEBUG")
            .env_remove("GRADIATED_PROFILE")
            .env_remove("GRADIATED_API_KEY")
            .env_remove("GRADIATED_BASE_URL")
            .env_remove("HTTP_PROXY")
            .env_remove("HTTPS_PROXY")
            .env_remove("ALL_PROXY")
            .env_remove("http_proxy")
            .env_remove("https_proxy")
            .env_remove("all_proxy")
            .timeout(Duration::from_secs(30));
        c
    }
}

impl Drop for TelemetrySandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn wait_for_requests(server: &MockServer, expected: usize) -> Vec<Recorded> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let reqs = server.requests();
        if reqs.len() >= expected || Instant::now() >= deadline {
            return reqs;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[test]
fn non_tty_fresh_install_stays_silent_until_enabled_then_emits_cli_command() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));

    let sb = TelemetrySandbox::new("basic");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    // Non-TTY / --json on a fresh install: zero stderr notice, pure JSON stdout, zero events.
    let out0 = sb
        .grad(&url)
        .args(["config", "path", "--json"])
        .output()
        .unwrap();
    assert!(out0.status.success());
    assert!(
        out0.stderr.is_empty(),
        "expected empty stderr in --json non-TTY mode, got: {}",
        String::from_utf8_lossy(&out0.stderr)
    );
    let _: Value = serde_json::from_slice(&out0.stdout).expect("valid json stdout");
    assert!(server.requests().is_empty());

    // Explicitly enable telemetry (marks notice_shown: true).
    let en = sb
        .grad(&url)
        .args(["telemetry", "enable", "--json"])
        .output()
        .unwrap();
    assert!(en.status.success());

    // First eligible event (`is_first_run: true`).
    let out1 = sb
        .grad(&url)
        .args(["config", "path", "--json"])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let reqs1 = wait_for_requests(&server, 1);
    assert_eq!(reqs1.len(), 1);
    // Wait briefly for the detached sender to persist `first_event_sent: true`.
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if let Ok(raw) = std::fs::read_to_string(sb.state_path()) {
            if raw.contains("\"first_event_sent\": true") {
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    // Subsequent event (`is_first_run: false`, same install_id).
    let out2 = sb.grad(&url).args(["config", "show"]).output().unwrap();
    assert!(
        out2.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out2.stderr)
    );

    // Offline shell-startup command (`completion`) is skipped.
    let out3 = sb.grad(&url).args(["completion", "bash"]).output().unwrap();
    assert!(out3.status.success());

    let reqs = wait_for_requests(&server, 2);
    assert_eq!(reqs.len(), 2);

    let body1: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    let body2: Value = serde_json::from_slice(&reqs[1].body).unwrap();

    assert_eq!(body1["event"], "cli_command");
    assert_eq!(body1["properties"]["command"], "config path");
    assert_eq!(body1["properties"]["command_group"], "auth");
    assert_eq!(body1["properties"]["target_mode"], "none");
    assert_eq!(body1["properties"]["output_format"], "json");
    assert_eq!(body1["properties"]["is_first_run"], true);
    assert_eq!(body1["properties"]["exit_code"], 0);
    assert_eq!(body1["properties"]["outcome"], "ok");
    assert!(body1["properties"]["error_kind"].is_null());
    assert!(body1["properties"].get("ip").is_none());
    assert!(body1["properties"].get("$ip").is_none());

    assert_eq!(body2["event"], "cli_command");
    assert_eq!(body2["properties"]["command"], "config show");
    assert_eq!(body2["properties"]["command_group"], "auth");
    assert_eq!(body2["properties"]["output_format"], "human");
    assert_eq!(body2["properties"]["is_first_run"], false);

    assert_eq!(body1["install_id"], body2["install_id"]);
    assert_ne!(body1["event_id"], body2["event_id"]);
}

#[test]
fn respects_do_not_track_env_disable_and_corrupt_state() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));
    let sb = TelemetrySandbox::new("optout");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    // Status on fresh install under DO_NOT_TRACK does not fabricate changing IDs.
    let st1 = sb
        .grad(&url)
        .env("DO_NOT_TRACK", "1")
        .args(["telemetry", "status", "--json"])
        .output()
        .unwrap();
    assert!(st1.status.success());
    let st1_json: Value = serde_json::from_slice(&st1.stdout).unwrap();
    assert_eq!(st1_json["data"]["enabled"], false);
    assert!(st1_json["data"]["install_id"].is_null());

    let out2 = sb
        .grad(&url)
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .args(["config", "path"])
        .output()
        .unwrap();
    assert!(out2.status.success());

    // Corrupt state file must never be overwritten or treated as enabled.
    std::fs::create_dir_all(sb.state_path().parent().unwrap()).unwrap();
    std::fs::write(sb.state_path(), "{corrupt").unwrap();
    let out3 = sb.grad(&url).args(["config", "path"]).output().unwrap();
    assert!(out3.status.success());
    assert_eq!(
        std::fs::read_to_string(sb.state_path()).unwrap(),
        "{corrupt"
    );

    assert!(server.requests().is_empty());
}

#[test]
fn telemetry_subcommands_toggle_and_report_status() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));

    let sb = TelemetrySandbox::new("subcmd");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    // Disable: must not send any telemetry event or fabricate an install_id.
    let dis = sb
        .grad(&url)
        .args(["telemetry", "disable", "--json"])
        .output()
        .unwrap();
    assert!(dis.status.success());
    let dis_json: Value = serde_json::from_slice(&dis.stdout).unwrap();
    assert_eq!(dis_json["data"]["enabled"], false);
    assert_eq!(dis_json["data"]["disabled_by"], "config");
    assert!(dis_json["data"]["install_id"].is_null());

    // Subsequent command while disabled sends nothing.
    let quiet = sb.grad(&url).args(["config", "path"]).output().unwrap();
    assert!(quiet.status.success());
    assert!(server.requests().is_empty());

    // Re-enable (starts while disabled, so sends 0) and then check status (sends 1).
    let en = sb
        .grad(&url)
        .args(["telemetry", "enable", "--json"])
        .output()
        .unwrap();
    assert!(en.status.success());
    let en_json: Value = serde_json::from_slice(&en.stdout).unwrap();
    assert_eq!(en_json["data"]["enabled"], true);
    assert!(en_json["data"]["install_id"].is_string());

    let st = sb
        .grad(&url)
        .args(["telemetry", "status", "--json"])
        .output()
        .unwrap();
    assert!(st.status.success());
    let st_json: Value = serde_json::from_slice(&st.stdout).unwrap();
    assert_eq!(st_json["data"]["enabled"], true);
    assert_eq!(st_json["data"]["install_id"], en_json["data"]["install_id"]);
    let reqs = wait_for_requests(&server, 1);
    assert_eq!(reqs.len(), 1);
}

#[test]
fn debug_mode_prints_payload_and_unreachable_endpoint_fails_silently() {
    let sb = TelemetrySandbox::new("debug-offline");
    let url = "http://127.0.0.1:1/api/v1/cli/telemetry";

    assert!(sb
        .grad(url)
        .args(["telemetry", "enable"])
        .output()
        .unwrap()
        .status
        .success());

    let out = sb
        .grad(url)
        .env("GRAD_TELEMETRY_DEBUG", "1")
        .args(["config", "path"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("grad telemetry debug:") && stderr.contains("\"command\":\"config path\""),
        "expected debug payload on stderr, got: {stderr}"
    );
}
