//! Integration tests for `grad feedback` and the local `grad_feedback` tool.

#[path = "../../sdks/rust/tests/support/mock.rs"]
mod mock;

use assert_cmd::Command;
use mock::{MockServer, Reply};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Duration, Instant};

struct FeedbackSandbox {
    dir: PathBuf,
}

impl FeedbackSandbox {
    fn new(tag: &str) -> Self {
        let base = std::env::var_os("TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let dir = base.join(format!(
            "grad-feedback-{}-{}-{}",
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
        let mut c = assert_cmd::cargo::cargo_bin_cmd!("grad");
        c.current_dir(&self.dir)
            .env("HOME", &self.dir)
            .env("XDG_CONFIG_HOME", self.dir.join("xdg"))
            .env("XDG_DATA_HOME", self.dir.join("data"))
            .env("GRAD_TELEMETRY_URL", telemetry_url)
            .env_remove("DO_NOT_TRACK")
            .env_remove("GRAD_TELEMETRY_DISABLED")
            .env_remove("GRAD_TELEMETRY_DEBUG")
            .env_remove("GRAD_NO_FEEDBACK_PROMPT")
            .env_remove("GRAD_AGENT")
            .env_remove("GRAD_GH_BIN")
            .env_remove("CLAUDECODE")
            .env_remove("CLAUDE_CODE")
            .env_remove("CLAUDE_CODE_ENTRYPOINT")
            .env_remove("CODEX_SANDBOX")
            .env_remove("CODEX_CI")
            .env_remove("CODEX_THREAD_ID")
            .env_remove("CURSOR_AGENT")
            .env_remove("CURSOR_TRACE_ID")
            .env_remove("ANTIGRAVITY_AGENT")
            .env_remove("ANTIGRAVITY_CSRF_TOKEN")
            .env_remove("OPENCODE")
            .env_remove("WINDSURF_AGENT")
            .env_remove("AIDER_MODEL")
            .env_remove("CLINE_TASK_ID")
            .env_remove("GITHUB_COPILOT")
            .env_remove("GRADIATED_PROFILE")
            .env_remove("GRADIATED_API_KEY")
            .env_remove("GRADIATED_BASE_URL")
            .env_remove("HTTP_PROXY")
            .env_remove("HTTPS_PROXY")
            .env_remove("ALL_PROXY")
            .env_remove("http_proxy")
            .env_remove("https_proxy")
            .env_remove("all_proxy")
            .timeout(Duration::from_secs(15));
        c
    }

    #[cfg(unix)]
    fn write_fake_gh(
        &self,
        log_path: &std::path::Path,
        probe_log_path: &std::path::Path,
        created_url: &str,
    ) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let script = self.dir.join("fake-gh");
        let content = format!(
            "#!/bin/sh\n\
printf '%s\\n' \"$*\" >> \"{}\"\n\
if [ \"$1\" = \"--version\" ]; then\n\
  echo \"gh version 2.60.0\"\n\
  exit 0\n\
fi\n\
if [ \"$1\" = \"auth\" ] && [ \"$2\" = \"status\" ] && [ \"$3\" = \"--hostname\" ] && [ \"$4\" = \"github.com\" ]; then\n\
  echo \"Logged in to github.com\"\n\
  exit 0\n\
fi\n\
if [ \"$1\" = \"issue\" ] && [ \"$2\" = \"create\" ]; then\n\
  printf '%s\\n' \"$*\" > \"{}\"\n\
  cat >> \"{}\"\n\
  echo \"{}\"\n\
  exit 0\n\
fi\n\
exit 1\n",
            probe_log_path.display(),
            log_path.display(),
            log_path.display(),
            created_url
        );
        std::fs::write(&script, content).unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        script
    }
}

impl Drop for FeedbackSandbox {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn sends_cli_feedback_event_without_mutating_fresh_telemetry_state() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));
    let sb = FeedbackSandbox::new("basic");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    let out = sb
        .grad(&url)
        .env("CLAUDECODE", "1")
        .args([
            "feedback",
            "--category",
            "friction",
            "--title",
            "Clarify auto lr fallback",
            "--expected",
            "Print the fallback LR and why it was selected.",
            "--repro",
            "grad train --dataset demo --lr auto --dry-run",
            "--rating",
            "4",
            "--command",
            "grad train",
            "--message",
            "Would love clearer guidance when auto lr falls back.",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !sb.state_path().exists(),
        "explicit feedback should not silently create telemetry.json"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let cfg_dir = sb.dir.join("xdg").join("gradiated");
        let prompted = cfg_dir.join("feedback.prompted");
        assert!(prompted.exists());
        assert_eq!(
            std::fs::metadata(&cfg_dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(&prompted).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    let json_out: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(json_out["ok"], true);
    assert_eq!(json_out["data"]["sent"], true);
    assert_eq!(json_out["data"]["event"], "cli_feedback");
    assert_eq!(json_out["data"]["actor"], "agent");
    assert_eq!(json_out["data"]["agent_name"], "claude-code");
    assert_eq!(json_out["data"]["related_command"], "train");
    assert!(json_out["data"]["issue_url"]
        .as_str()
        .unwrap()
        .starts_with("https://github.com/Gradiated/grad/issues/new?"));

    let reqs = server.requests();
    assert_eq!(reqs.len(), 1);
    let body: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(body["event"], "cli_feedback");
    assert!(body["install_id"].is_string());
    assert!(body["event_id"].is_string());
    assert_eq!(body["properties"]["category"], "friction");
    assert_eq!(
        body["properties"]["message"],
        "Would love clearer guidance when auto lr falls back."
    );
    assert_eq!(body["properties"]["title"], "Clarify auto lr fallback");
    assert_eq!(
        body["properties"]["expected"],
        "Print the fallback LR and why it was selected."
    );
    assert_eq!(
        body["properties"]["repro"],
        "grad train --dataset demo --lr auto --dry-run"
    );
    assert_eq!(body["properties"]["rating"], 4);
    assert_eq!(body["properties"]["actor"], "agent");
    assert_eq!(body["properties"]["agent_name"], "claude-code");
    assert_eq!(body["properties"]["related_command"], "train");
    assert_eq!(body["properties"]["issue_requested"], false);
    assert_eq!(body["properties"]["output_format"], "json");
}

#[test]
fn disables_feedback_when_telemetry_is_off() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));
    let sb = FeedbackSandbox::new("disabled");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    // DO_NOT_TRACK=1
    let out1 = sb
        .grad(&url)
        .env("DO_NOT_TRACK", "1")
        .args(["feedback", "-m", "hello", "--json"])
        .output()
        .unwrap();
    assert_eq!(out1.status.code(), Some(6));
    let err1: Value = serde_json::from_slice(&out1.stderr).unwrap();
    assert_eq!(err1["error"]["code"], "telemetry_disabled");
    assert_eq!(err1["error"]["details"]["disabled_by"], "DO_NOT_TRACK");

    // GRAD_TELEMETRY_DISABLED=1
    let out2 = sb
        .grad(&url)
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .args(["feedback", "-m", "hello", "--json"])
        .output()
        .unwrap();
    assert_eq!(out2.status.code(), Some(6));
    let err2: Value = serde_json::from_slice(&out2.stderr).unwrap();
    assert_eq!(
        err2["error"]["details"]["disabled_by"],
        "GRAD_TELEMETRY_DISABLED"
    );

    // Explicit `grad telemetry disable`
    assert!(sb
        .grad(&url)
        .args(["telemetry", "disable"])
        .output()
        .unwrap()
        .status
        .success());
    let out3 = sb
        .grad(&url)
        .args(["feedback", "-m", "hello", "--json"])
        .output()
        .unwrap();
    assert_eq!(out3.status.code(), Some(6));
    let err3: Value = serde_json::from_slice(&out3.stderr).unwrap();
    assert_eq!(err3["error"]["code"], "telemetry_disabled");
    assert_eq!(err3["error"]["details"]["disabled_by"], "config");

    // `--issue` is also disabled when telemetry is off.
    let out4 = sb
        .grad(&url)
        .args([
            "feedback",
            "--category",
            "bug",
            "--message",
            "crash on export",
            "--issue",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out4.status.code(), Some(6));
    let err4: Value = serde_json::from_slice(&out4.stderr).unwrap();
    assert_eq!(err4["error"]["code"], "telemetry_disabled");
    assert_eq!(err4["error"]["details"]["disabled_by"], "config");

    assert!(
        server.requests().is_empty(),
        "expected zero telemetry HTTP requests when telemetry is off"
    );
}

#[cfg(unix)]
#[test]
fn issue_flag_files_github_issue_directly() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));
    let sb = FeedbackSandbox::new("issue");
    let url = format!("{}/api/v1/cli/telemetry", server.url);
    let gh_log = sb.dir.join("gh.log");
    let probe_log = sb.dir.join("gh-probe.log");
    let fake_gh = sb.write_fake_gh(
        &gh_log,
        &probe_log,
        "https://github.com/Gradiated/grad/issues/999",
    );

    // `--dry-run --issue` previews without invoking `gh` (not even probing auth) or sending telemetry.
    let dry = sb
        .grad(&url)
        .env("GRAD_GH_BIN", &fake_gh)
        .args([
            "feedback",
            "--category",
            "bug",
            "--command",
            "datasets get secret-customer-dataset",
            "--message",
            "Resume hangs when checkpoint is missing.",
            "--issue",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(dry.status.success());
    let dry_json: Value = serde_json::from_slice(&dry.stdout).unwrap();
    assert_eq!(dry_json["data"]["issue"]["status"], "draft");
    assert!(dry_json["data"]["issue"]["gh_available"].is_null());
    assert!(dry_json["data"]["issue"]["gh_authenticated"].is_null());
    assert!(
        !dry_json["data"]["issue"]["body"]
            .as_str()
            .unwrap()
            .contains("secret-customer-dataset"),
        "raw --command must never leak into public GitHub issue body"
    );
    assert!(
        !dry_json["data"]["issue_url"]
            .as_str()
            .unwrap()
            .contains("secret-customer-dataset"),
        "raw --command must never leak into issue_url"
    );
    assert!(!gh_log.exists(), "should not file issue during --dry-run");
    assert!(
        !probe_log.exists(),
        "should not probe gh during --dry-run --issue"
    );
    assert!(server.requests().is_empty());

    // `--issue` creates the issue directly via `gh` and records issue_created: true.
    let filed = sb
        .grad(&url)
        .env("GRAD_GH_BIN", &fake_gh)
        .args([
            "feedback",
            "--category",
            "bug",
            "--title",
            "Resume hangs on missing checkpoint",
            "--command",
            "runs resume",
            "--message",
            "Resume hangs when checkpoint is missing.",
            "--expected",
            "Return a clear not-found error immediately.",
            "--repro",
            "grad runs resume run_missing",
            "--issue",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        filed.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&filed.stderr)
    );
    let filed_json: Value = serde_json::from_slice(&filed.stdout).unwrap();
    assert_eq!(filed_json["data"]["sent"], true);
    assert_eq!(filed_json["data"]["issue"]["status"], "created");
    assert_eq!(filed_json["data"]["issue"]["gh_available"], true);
    assert_eq!(filed_json["data"]["issue"]["gh_authenticated"], true);
    assert_eq!(
        filed_json["data"]["issue"]["created_url"],
        "https://github.com/Gradiated/grad/issues/999"
    );

    let probe_logged = std::fs::read_to_string(&probe_log).unwrap();
    assert!(
        probe_logged.contains("auth status --hostname github.com"),
        "expected --hostname github.com in gh probe log: {probe_logged}"
    );

    let logged = std::fs::read_to_string(&gh_log).unwrap();
    assert!(logged.contains("--repo Gradiated/grad"));
    assert!(logged.contains("Resume hangs on missing checkpoint"));
    assert!(logged.contains("Resume hangs when checkpoint is missing."));
    assert!(logged.contains("## Expected"));
    assert!(logged.contains("Return a clear not-found error immediately."));
    assert!(logged.contains("## Steps to reproduce"));
    assert!(logged.contains("grad runs resume run_missing"));
    assert!(logged.contains("- **Command:** `grad runs resume`"));

    let reqs = server.requests();
    assert_eq!(reqs.len(), 1);
    let body: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(body["properties"]["issue_requested"], true);
    assert_eq!(body["properties"]["issue_created"], true);
}

#[test]
fn issue_and_telemetry_both_failing_returns_nonzero_with_details_and_hint() {
    let server = MockServer::start(|_| Reply::json(503, json!({ "error": "unavailable" })));
    let sb = FeedbackSandbox::new("both-fail");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    let out = sb
        .grad(&url)
        .env("GRAD_GH_BIN", sb.dir.join("does-not-exist-gh"))
        .args([
            "feedback",
            "--category",
            "bug",
            "--message",
            "Everything failed to deliver.",
            "--issue",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    let err_json: Value = serde_json::from_slice(&out.stderr).unwrap();
    assert_eq!(err_json["ok"], false);
    assert_eq!(err_json["error"]["code"], "feedback_delivery_failed");
    assert!(err_json["error"]["hint"]
        .as_str()
        .unwrap()
        .contains("https://github.com/Gradiated/grad/issues/new?"));
    assert_eq!(err_json["error"]["details"]["sent"], false);
    assert_eq!(err_json["error"]["details"]["issue"]["status"], "manual");
}

#[test]
fn dry_run_stdin_secret_guard_and_agent_tools() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));
    let sb = FeedbackSandbox::new("tools");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    // Dry run + stdin sends nothing.
    let dry = sb
        .grad(&url)
        .args([
            "feedback",
            "--category",
            "feature",
            "--message",
            "-",
            "--dry-run",
            "--json",
        ])
        .write_stdin("Add JSONL streaming export\n")
        .output()
        .unwrap();
    assert!(dry.status.success());
    let dry_json: Value = serde_json::from_slice(&dry.stdout).unwrap();
    assert_eq!(dry_json["data"]["sent"], false);
    assert_eq!(dry_json["data"]["dry_run"], true);
    assert_eq!(
        dry_json["data"]["payload"]["properties"]["message"],
        "Add JSONL streaming export"
    );
    assert!(server.requests().is_empty());

    // Known API keys are redacted in-place so feedback still succeeds without leaking secrets.
    let redacted = sb
        .grad(&url)
        .env("CODEX_SANDBOX", "1")
        .args([
            "feedback",
            "--category",
            "bug",
            "--title",
            "Failed with sk-ant-1234567890abcdef1234",
            "--message",
            "Command failed with grad_1234567890abcdef1234 and ghp_1234567890abcdefghij123456",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        redacted.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&redacted.stderr)
    );
    let redacted_json: Value = serde_json::from_slice(&redacted.stdout).unwrap();
    assert_eq!(redacted_json["data"]["sent"], true);
    assert_eq!(redacted_json["data"]["redacted"], true);
    assert_eq!(redacted_json["data"]["actor"], "agent");
    assert_eq!(redacted_json["data"]["agent_name"], "codex");
    assert!(!redacted_json["data"]["issue_url"]
        .as_str()
        .unwrap()
        .contains("grad_1234567890abcdef1234"));
    assert!(!redacted_json["data"]["issue_url"]
        .as_str()
        .unwrap()
        .contains("sk-ant-1234567890abcdef1234"));

    let reqs_after_redact = server.requests();
    assert_eq!(reqs_after_redact.len(), 1);
    let redacted_body_str = String::from_utf8_lossy(&reqs_after_redact[0].body);
    assert!(!redacted_body_str.contains("grad_1234567890abcdef1234"));
    assert!(!redacted_body_str.contains("ghp_1234567890abcdefghij123456"));
    assert!(!redacted_body_str.contains("sk-ant-1234567890abcdef1234"));
    let redacted_body: Value = serde_json::from_slice(&reqs_after_redact[0].body).unwrap();
    assert_eq!(
        redacted_body["properties"]["message"],
        "Command failed with [REDACTED] and [REDACTED]"
    );
    assert_eq!(
        redacted_body["properties"]["title"],
        "Failed with [REDACTED]"
    );

    // `grad tools` lists, describes, and calls `grad_feedback` without auth.
    let list = sb
        .grad(&url)
        .args(["tools", "list", "--json"])
        .output()
        .unwrap();
    assert!(list.status.success());
    let list_json: Value = serde_json::from_slice(&list.stdout).unwrap();
    assert!(list_json["data"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["name"] == "grad_feedback" && t["cli"] == "grad feedback"));

    let desc = sb
        .grad(&url)
        .args(["tools", "describe", "grad_feedback", "--json"])
        .output()
        .unwrap();
    assert!(desc.status.success());
    let desc_json: Value = serde_json::from_slice(&desc.stdout).unwrap();
    assert_eq!(desc_json["data"]["name"], "grad_feedback");
    assert_eq!(
        desc_json["data"]["inputSchema"]["required"],
        json!(["category", "message"])
    );
    assert!(desc_json["data"]["inputSchema"]["properties"]
        .get("expected")
        .is_some());
    assert!(desc_json["data"]["inputSchema"]["properties"]
        .get("repro")
        .is_some());

    // Missing required `category` in `grad_feedback` tool fails cleanly with exit 2.
    let missing_cat_tool = sb
        .grad(&url)
        .args(["tools", "call", "grad_feedback", "--input", "-"])
        .write_stdin(r#"{"message":"no category"}"#)
        .output()
        .unwrap();
    assert_eq!(missing_cat_tool.status.code(), Some(2));

    // Missing required `--category` in non-interactive CLI fails cleanly with exit 2.
    let missing_cat_cli = sb
        .grad(&url)
        .args(["feedback", "--message", "no category", "--json"])
        .output()
        .unwrap();
    assert_eq!(missing_cat_cli.status.code(), Some(2));

    // `grad_feedback` tool rejects non-json `--format`.
    let bad_format = sb
        .grad(&url)
        .args([
            "tools",
            "call",
            "grad_feedback",
            "--format",
            "table",
            "--input",
            "-",
        ])
        .write_stdin(r#"{"category":"bug","message":"hi","dry_run":true}"#)
        .output()
        .unwrap();
    assert_eq!(bad_format.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad_format.stderr)
        .contains("grad_feedback tool only supports --format json"));

    // `grad_feedback` tool treats literal `"-"` message as text rather than re-reading stdin.
    let dash_msg = sb
        .grad(&url)
        .args(["tools", "call", "grad_feedback", "--input", "-"])
        .write_stdin(r#"{"category":"bug","message":"-","dry_run":true}"#)
        .output()
        .unwrap();
    assert!(
        dash_msg.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&dash_msg.stderr)
    );
    let dash_json: Value = serde_json::from_slice(&dash_msg.stdout).unwrap();
    assert_eq!(dash_json["data"]["payload"]["properties"]["message"], "-");

    let call = sb
        .grad(&url)
        .args(["tools", "call", "grad_feedback", "--input", "-"])
        .write_stdin(
            r#"{"category":"docs","command":"docs search","agent":"codex","message":"Great offline docs!"}"#,
        )
        .output()
        .unwrap();
    assert!(
        call.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&call.stderr)
    );
    let call_json: Value = serde_json::from_slice(&call.stdout).unwrap();
    assert_eq!(call_json["data"]["sent"], true);
    assert_eq!(call_json["data"]["actor"], "agent");
    assert_eq!(call_json["data"]["agent_name"], "codex");

    let reqs = server.requests();
    assert_eq!(reqs.len(), 2);
    let body: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    assert_eq!(body["event"], "cli_feedback");
    assert_eq!(body["properties"]["related_command"], "docs search");
}

#[test]
fn coding_agents_are_auto_detected_and_never_blocked() {
    let server = MockServer::start(|_| Reply::json(202, json!({ "status": "accepted" })));
    let sb = FeedbackSandbox::new("agents");
    let url = format!("{}/api/v1/cli/telemetry", server.url);

    for (env_key, expected_agent) in [
        ("CLAUDECODE", "claude-code"),
        ("CODEX_SANDBOX", "codex"),
        ("CURSOR_AGENT", "cursor"),
        ("OPENCODE", "opencode"),
        ("GRAD_AGENT", "my-custom-agent"),
    ] {
        let env_val = if env_key == "GRAD_AGENT" {
            "My Custom Agent"
        } else {
            "1"
        };
        let out = sb
            .grad(&url)
            .env(env_key, env_val)
            .args([
                "feedback",
                "--category",
                "praise",
                "Helpful CLI output",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "agent {expected_agent} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(parsed["data"]["sent"], true);
        assert_eq!(parsed["data"]["actor"], "agent");
        assert_eq!(parsed["data"]["agent_name"], expected_agent);
    }

    assert_eq!(server.requests().len(), 5);
}

#[test]
fn help_and_agent_docs_promote_feedback() {
    let sb = FeedbackSandbox::new("docs");
    let url = "http://127.0.0.1:1/api/v1/cli/telemetry";

    let help = sb.grad(url).arg("--help").output().unwrap();
    assert!(help.status.success());
    let help_str = String::from_utf8(help.stdout).unwrap();
    assert!(help_str.contains("feedback"));
    assert!(help_str.contains("aim to fix issues promptly"));
    assert!(help_str.contains("omit --issue if sensitive"));

    let fb_help = sb.grad(url).args(["feedback", "--help"]).output().unwrap();
    assert!(fb_help.status.success());
    let fb_help_str = String::from_utf8(fb_help.stdout).unwrap();
    assert!(fb_help_str.contains("aim to fix reported issues promptly"));
    assert!(fb_help_str.contains("sensitive"));
    assert!(fb_help_str.contains("--expected"));
    assert!(fb_help_str.contains("--repro"));

    let agents = sb
        .grad(url)
        .args(["docs", "show", "agents", "--json"])
        .output()
        .unwrap();
    assert!(agents.status.success());
    let agents_json: Value = serde_json::from_slice(&agents.stdout).unwrap();
    let md = agents_json["data"]["markdown"].as_str().unwrap();
    assert!(md.contains("## Give feedback"));
    assert!(md.contains("aim to fix reported issues promptly"));
    assert!(md.contains("Prefer `--issue` unless sensitive"));
    assert!(md.contains("grad_feedback"));
    assert!(md.contains("--expected"));
    assert!(md.contains("--repro"));
}
