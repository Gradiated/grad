//! Integration tests for anonymous CLI telemetry (`cli/src/telemetry.rs`).

#[path = "../../sdks/rust/tests/support/mock.rs"]
mod mock;

use assert_cmd::Command;
use mock::{MockServer, Reply};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Duration;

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
            &mock::sha256_hex(format!("{:?}", std::time::Instant::now()).as_bytes())[..8]
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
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
            .timeout(Duration::from_secs(30));
        c
    }
}

impl Drop for TelemetrySandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn emits_anonymous_cli_command_and_persists_install_id() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));

    let sb = TelemetrySandbox::new("basic");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    // First run: `grad completion bash`
    let out1 = sb.grad(&url).args(["completion", "bash"]).output().unwrap();
    assert!(
        out1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out1.stderr)
    );

    // Second run: `grad config path --json`
    let out2 = sb
        .grad(&url)
        .args(["config", "path", "--json"])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out2.stderr)
    );

    let reqs = server.requests();
    assert_eq!(reqs.len(), 2);

    let body1: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    let body2: Value = serde_json::from_slice(&reqs[1].body).unwrap();

    assert_eq!(body1["event"], "cli_command");
    assert_eq!(body1["properties"]["command"], "completion");
    assert_eq!(body1["properties"]["command_group"], "other");
    assert_eq!(body1["properties"]["shell"], "bash");
    assert_eq!(body1["properties"]["target_mode"], "none");
    assert_eq!(body1["properties"]["output_format"], "human");
    assert_eq!(body1["properties"]["is_first_run"], true);
    assert_eq!(body1["properties"]["exit_code"], 0);
    assert_eq!(body1["properties"]["outcome"], "ok");
    assert!(body1["properties"]["error_kind"].is_null());
    assert!(body1["properties"].get("ip").is_none());
    assert!(body1["properties"].get("$ip").is_none());

    assert_eq!(body2["event"], "cli_command");
    assert_eq!(body2["properties"]["command"], "config path");
    assert_eq!(body2["properties"]["command_group"], "auth");
    assert_eq!(body2["properties"]["output_format"], "json");
    assert_eq!(body2["properties"]["is_first_run"], false);

    // Same anonymous install_id across runs, distinct event_id per run.
    assert_eq!(body1["install_id"], body2["install_id"]);
    assert_ne!(body1["event_id"], body2["event_id"]);
}

#[test]
fn respects_do_not_track_and_env_disable() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));
    let sb = TelemetrySandbox::new("optout");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    let out1 = sb
        .grad(&url)
        .env("DO_NOT_TRACK", "1")
        .args(["config", "path"])
        .output()
        .unwrap();
    assert!(out1.status.success());

    let out2 = sb
        .grad(&url)
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .args(["config", "path"])
        .output()
        .unwrap();
    assert!(out2.status.success());

    assert!(server.requests().is_empty());
}

#[test]
fn telemetry_subcommands_toggle_and_report_status() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));

    let sb = TelemetrySandbox::new("subcmd");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    // Disable: must not send any telemetry event.
    let dis = sb
        .grad(&url)
        .args(["telemetry", "disable", "--json"])
        .output()
        .unwrap();
    assert!(dis.status.success());
    let dis_json: Value = serde_json::from_slice(&dis.stdout).unwrap();
    assert_eq!(dis_json["data"]["enabled"], false);
    assert_eq!(dis_json["data"]["disabled_by"], "config");

    // Subsequent command while disabled sends nothing.
    let quiet = sb.grad(&url).args(["config", "path"]).output().unwrap();
    assert!(quiet.status.success());
    assert!(server.requests().is_empty());

    // Re-enable (itself starts while disabled, so sends 0) and then check status (sends 1).
    let en = sb
        .grad(&url)
        .args(["telemetry", "enable", "--json"])
        .output()
        .unwrap();
    assert!(en.status.success());
    let en_json: Value = serde_json::from_slice(&en.stdout).unwrap();
    assert_eq!(en_json["data"]["enabled"], true);

    let st = sb
        .grad(&url)
        .args(["telemetry", "status", "--json"])
        .output()
        .unwrap();
    assert!(st.status.success());
    let st_json: Value = serde_json::from_slice(&st.stdout).unwrap();
    assert_eq!(st_json["data"]["enabled"], true);
    assert_eq!(
        st_json["data"]["install_id"],
        dis_json["data"]["install_id"]
    );
    assert_eq!(server.requests().len(), 1);
}

#[test]
fn debug_mode_prints_payload_and_unreachable_endpoint_fails_silently() {
    let sb = TelemetrySandbox::new("debug-offline");
    // Port 1 is unreachable immediately on loopback.
    let out = sb
        .grad("http://127.0.0.1:1/api/v1/cli/telemetry")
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
