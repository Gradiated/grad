//! A real offline checkout, with a small OpenFrontier fixture or a local clone.
use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn grad(dir: &Path) -> Command {
    let mut cmd = Command::new(assert_cmd::cargo::cargo_bin!("grad"));
    cmd.current_dir(dir)
        .env("XDG_CONFIG_HOME", dir)
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env("GRAD_PYTHON", "/missing")
        .env_remove("GRADIATED_API_KEY")
        .env_remove("GRADIATED_PROFILE");
    cmd
}

fn invoke(dir: &Path, args: &[&str]) -> Output {
    grad(dir).arg("--json").args(args).output().unwrap()
}

fn assert_error(dir: &Path, args: &[&str], expected: &str) {
    let output = invoke(dir, args);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && error.contains(expected),
        "{args:?}: {error}"
    );
}

fn run(dir: &Path, args: &[&str]) -> Value {
    let output = invoke(dir, args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice::<Value>(&output.stdout).unwrap()["data"].take()
}

fn git(repo: &Path, args: &[&str]) -> String {
    let output = Command::new("git")
        .current_dir(repo)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

fn commit(repo: &Path) {
    git(
        repo,
        &[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "Fixture",
        ],
    );
}

// Only catalog tests accept a real clone. Migration tests need the old layout.
fn catalog_repo() -> tempfile::TempDir {
    if let Ok(source) = std::env::var("OPENFRONTIER_TEST_REPO") {
        let dir = tempfile::tempdir().unwrap();
        git(
            dir.path(),
            &[
                "clone",
                "-q",
                "--local",
                "--no-hardlinks",
                "--",
                &source,
                ".",
            ],
        );
        return dir;
    }
    source_repo()
}

fn source_repo() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let write = |file: &str, body: &str| {
        let path = dir.path().join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, body).unwrap();
    };
    write(
        "papers/dr-grpo/paper.toml",
        r#"
name = "dr-grpo"
model = "qwen/qwen3.5-2b"
environment = "math-reasoning"
benchmarks = ["math500"]
variants = ["grpo", "dr-grpo"]
steps = 4
group_size = 4
max_tokens = 256
seed = 11
max_cost_usd = 2.0
[experiments.ablation]
variants = ["grpo", "fixed-length", "center-only", "dr-grpo"]
[experiments.long-answers]
variants = ["grpo", "dr-grpo"]
max_tokens = 1024
benchmarks = ["gsm8k"]
"#,
    );
    write(
        "papers/dr-grpo/README.md",
        "../../docs/assets/fork-with-grad.svg",
    );
    write("docs/assets/fork-with-grad.svg", "<svg/>");
    for name in ["train.py", "experiments.py"] {
        write(&format!("papers/dr-grpo/{name}"), "# example");
    }
    for name in ["training.py", "paper_runtime.py", "requirements.txt"] {
        write(&format!("papers/_shared/{name}"), "# shared");
    }
    write("datasets/preferences/train.jsonl", "{}");
    write("environments/math-reasoning/environment.py", "");
    write("environments/math-reasoning/tasks.jsonl", "{}");
    for name in ["math500", "gsm8k"] {
        write(
            &format!("benchmarks/{name}/benchmark.toml"),
            &format!("dataset='{name}'\nsamples=1\ntemperature=0.0\nmax_tokens=512"),
        );
    }
    git(dir.path(), &["init", "-q"]);
    git(dir.path(), &["add", "."]);
    commit(dir.path());
    dir
}

#[test]
fn every_paper_forks_and_plans_without_credentials_or_python() {
    let home = tempfile::tempdir().unwrap();
    let repo = catalog_repo();
    let source = repo.path().to_str().unwrap();
    let list = run(home.path(), &["papers", "list", "--source", source]);
    let papers = list["papers"].as_array().unwrap();
    let expected = fs::read_dir(Path::new(source).join("papers"))
        .unwrap()
        .filter_map(|dir| dir.ok())
        .filter(|dir| dir.path().join("paper.toml").is_file())
        .count();
    assert!(expected > 0);
    assert_eq!(
        papers.len(),
        expected,
        "an invalid manifest disappeared from grad papers list"
    );
    for paper in papers {
        let slug = paper["name"].as_str().unwrap();
        let args = ["papers", "fork", slug, "--source", source];
        let result = run(home.path(), &args);
        assert_eq!(result["paper"], *paper);
        let root = home.path().join(slug);
        assert_eq!(result["revision"], list["revision"]);
        assert!(!root.join("grad.lock").exists());
        let helper = if root.join("runtime/driver.py").exists() {
            "runtime/driver.py"
        } else {
            "training.py"
        };
        assert_eq!(
            fs::read(root.join(helper)).unwrap(),
            fs::read(repo.path().join("papers/_shared").join(helper)).unwrap()
        );
        assert!(root.join("requirements.txt").is_file());
        if slug == "dr-grpo" {
            let ablation = run(&root, &["train", "--experiment", "ablation", "--plan"]);
            assert_eq!(ablation["experiment"], "ablation");
            assert_eq!(
                ablation["paper"]["variants"],
                serde_json::json!(["grpo", "fixed-length", "center-only", "dr-grpo"])
            );
            let long = run(&root, &["train", "--plan", "--experiment", "long-answers"]);
            assert_eq!(long["paper"]["max_tokens"], 1024);
            assert_eq!(long["protocols"][0]["dataset"], "gsm8k");
            assert!(
                !invoke(&root, &["train", "--experiment", "missing", "--plan"])
                    .status
                    .success()
            );
            let override_plan = run(
                &root,
                &[
                    "train",
                    "--plan",
                    "--model",
                    "custom@1",
                    "--max-steps",
                    "2",
                    "--max-cost-usd",
                    "0.25",
                ],
            );
            assert_eq!(override_plan["paper"]["model"], "custom@1");
            assert_eq!(override_plan["paper"]["steps"], 2);
            assert_eq!(override_plan["paper"]["max_cost_usd"], 0.25);
            assert!(!invoke(&root, &["train", "--plan", "--max-steps", "0"])
                .status
                .success());
            assert!(override_plan["input_sha256"]["experiments.py"].is_string());
            let managed = invoke(&root, &["runs", "create"]);
            assert!(!managed.status.success());
            let err = String::from_utf8_lossy(&managed.stderr);
            assert!(err.contains("missing --dataset"), "{err}");
        }
        assert!(root.join("docs/assets/fork-with-grad.svg").is_file());
        let plan = run(&root, &["train", "--plan"]);
        assert_eq!(plan["paper"], *paper);
        assert!(plan.get("changed_files").is_none());
        assert!(plan.get("revision").is_none());
        assert!(plan["input_sha256"]["train.py"].is_string());
        assert_eq!(
            run(&root, &["train", "--local", "--plan"])["target"],
            "local"
        );
        // Old checkout metadata must not interfere with local edits.
        fs::write(root.join("grad.lock"), "obsolete").unwrap();
        fs::write(root.join("train.py"), "local edits").unwrap();
        let edited = run(&root, &["train", "--plan"]);
        assert_ne!(
            edited["input_sha256"]["train.py"],
            plan["input_sha256"]["train.py"]
        );
        assert!(!invoke(home.path(), &args).status.success());
        assert_eq!(
            fs::read_to_string(root.join("train.py")).unwrap(),
            "local edits"
        );
        fs::write(root.join("paper.toml"), "unexpected = 42").unwrap();
        assert!(!invoke(&root, &["train", "--plan"]).status.success());
    }
}

#[test]
fn paired_python_fork_contains_one_editable_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let repo = catalog_repo();
    let src = repo.path();
    if std::env::var_os("OPENFRONTIER_TEST_REPO").is_none() {
        let config = src.join("papers/dr-grpo/paper.toml");
        let text = fs::read_to_string(&config).unwrap();
        fs::write(config, format!("dataset='math-reasoning'\n{text}")).unwrap();
        let data = src.join("datasets/math-reasoning");
        fs::create_dir(&data).unwrap();
        fs::write(data.join("train.jsonl"), "{}").unwrap();
        fs::write(
            src.join("environments/math-reasoning/task.toml"),
            "[metadata.openfrontier]\nruntime='python'\nadapter='environment.py'",
        )
        .unwrap();
        git(src, &["add", "."]);
        commit(src);
    }
    run(
        dir.path(),
        &[
            "papers",
            "fork",
            "dr-grpo",
            "--source",
            src.to_str().unwrap(),
        ],
    );
    let root = dir.path().join("dr-grpo");
    let env = root.join("environments/math-reasoning");
    assert!(env.join("environment.py").is_file());
    assert_eq!(fs::read_dir(&env).unwrap().count(), 1);
    let data = "datasets/math-reasoning/train.jsonl";
    let args = ["train", "--plan"];
    let first = run(&root, &args);
    assert_eq!(first["environment_runtime"], "python");
    assert!(first["input_sha256"][data].is_string());
    fs::write(root.join(data), r#"{"prompt":"2+2","answer":"4"}"#).unwrap();
    let edited = run(&root, &args);
    assert_ne!(first["input_sha256"][data], edited["input_sha256"][data]);
    assert_eq!(first["protocols"], edited["protocols"]);

    // Older projects can read both the supplied dataset and adjacent fixtures.
    fs::write(env.join("tasks.jsonl"), "{}").unwrap();
    let rows = "environments/math-reasoning/tasks.jsonl";
    let old = run(&root, &args);
    assert!(old["input_sha256"][rows].is_string());
    fs::write(env.join("tasks.jsonl"), r#"{"prompt":"legacy fixture"}"#).unwrap();
    assert_ne!(
        old["input_sha256"][rows],
        run(&root, &args)["input_sha256"][rows]
    );
}

#[test]
fn plan_tracks_nested_runtime_inputs_and_legacy_adapter_rows() {
    let home = fork_dr_grpo();
    let root = home.path().join("dr-grpo");
    let config = root.join("paper.toml");
    let paper = fs::read_to_string(&config).unwrap();
    fs::write(config, format!("dataset='preferences'\n{paper}")).unwrap();
    fs::create_dir_all(root.join("datasets/preferences")).unwrap();
    fs::write(root.join("datasets/preferences/train.jsonl"), "{}").unwrap();
    let env = root.join("environments/math-reasoning");
    fs::create_dir_all(env.join("tests")).unwrap();
    fs::create_dir_all(env.join("environment")).unwrap();
    fs::write(env.join("instruction.md"), "Write a file.").unwrap();
    fs::write(env.join("environment/Dockerfile"), "FROM python:3.12-slim").unwrap();
    fs::write(env.join("tests/test.sh"), "exit 1").unwrap();
    let manifest = env.join("task.toml");
    fs::write(&manifest, "[metadata.openfrontier]\nruntime='python'").unwrap();
    fs::create_dir_all(root.join("runtime/losses/__pycache__")).unwrap();
    fs::write(root.join("runtime/driver.py"), "").unwrap();
    let fixture = "runtime/losses/defaults.json";
    fs::write(root.join(fixture), "{}").unwrap();
    let bytecode = "runtime/losses/__pycache__/custom.pyc";
    fs::write(root.join(bytecode), "").unwrap();
    let rows = "environments/math-reasoning/tasks.jsonl";
    let plan = || run(&root, &["train", "--plan"])["input_sha256"].clone();
    let before = plan();
    assert!(before[fixture].is_string() && before[bytecode].is_null());
    assert!(before[rows].is_string());
    fs::write(root.join(rows), r#"{"prompt":"new"}"#).unwrap();
    assert_ne!(before[rows], plan()[rows]);
    fs::write(
        manifest,
        "[metadata.openfrontier]\nruntime='python'\nadapter='environment.py'",
    )
    .unwrap();
    assert!(plan()[rows].is_null());
}

#[test]
fn harbor_plan_tracks_verifier_and_switches_to_native_sandbox() {
    let home = fork_dr_grpo();
    let root = home.path().join("dr-grpo");
    let env = root.join("environments/math-reasoning");
    let plan = || run(&root, &["train", "--plan"]);
    let manifest = env.join("task.toml");
    for name in ["tests", "environment"] {
        fs::create_dir_all(env.join(name)).unwrap();
    }
    fs::write(&manifest, "[metadata.openfrontier]\nruntime='python'").unwrap();
    fs::write(env.join("instruction.md"), "Write a file.").unwrap();
    fs::write(env.join("environment/Dockerfile"), "FROM python:3.12-slim").unwrap();
    fs::write(env.join("tests/test.sh"), "exit 1").unwrap();
    let fast = plan();
    assert_eq!(fast["environment_runtime"], "harbor-python");
    assert!(fast["input_sha256"]["environments/math-reasoning/tasks.jsonl"].is_string());
    fs::write(&manifest, "version='1.0'").unwrap();
    fs::remove_file(env.join("environment.py")).unwrap();
    fs::remove_file(env.join("tasks.jsonl")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let fixtures = env.join("tests/fixtures");
        fs::create_dir_all(env.join("tests/data")).unwrap();
        symlink("data", &fixtures).unwrap();
        for args in [vec!["train", "--plan"], vec!["train"]] {
            assert_error(&root, &args, "tests/fixtures");
        }
        fs::remove_file(fixtures).unwrap();
        let venv = env.join("tests/.venv");
        symlink("../../../missing", &venv).unwrap();
        assert_error(&root, &["train", "--plan"], "tests/.venv");
        fs::remove_file(&venv).unwrap();
        symlink("data", &venv).unwrap();
        let shared = root.join("shared");
        fs::rename(env.join("environment"), &shared).unwrap();
        std::os::unix::fs::symlink("../../shared", env.join("environment")).unwrap();
        let key = "environments/math-reasoning/environment/Dockerfile";
        assert_eq!(fast["input_sha256"][key], plan()["input_sha256"][key]);
        fs::write(shared.join("Dockerfile"), "FROM scratch").unwrap();
        assert_ne!(fast["input_sha256"][key], plan()["input_sha256"][key]);
    }
    let sandbox = plan();
    assert_eq!(sandbox["environment_runtime"], "harbor-sandbox");
    let script = "environments/math-reasoning/tests/test.sh";
    assert!(sandbox["input_sha256"][script].is_string());
    fs::write(root.join(script), "exit 0").unwrap();
    assert_ne!(
        plan()["input_sha256"][script],
        sandbox["input_sha256"][script]
    );
    fs::remove_file(root.join(script)).unwrap();
    assert!(!invoke(&root, &["train", "--plan"]).status.success());
}

#[test]
fn unsupported_git_entries_only_block_the_selected_package() {
    let source = source_repo();
    let repo = source.path();
    let home = tempfile::tempdir().unwrap();
    let dir = home.path();
    let link = "environments/math-reasoning/linked";
    let module = "benchmarks/gsm8k/external";
    let blob = git(repo, &["rev-parse", "HEAD:papers/dr-grpo/train.py"]);
    let head = git(repo, &["rev-parse", "HEAD"]);
    for (mode, id, path) in [("120000", blob, link), ("160000", head, module)] {
        git(
            repo,
            &["update-index", "--add", "--cacheinfo", mode, &id, path],
        );
    }
    commit(repo);
    let src = repo.to_str().unwrap();
    run(dir, &["benchmarks", "pull", "math500", "--source", src]);
    for (kind, action, name, entry, path) in [
        ("envs", "pull", "grad/math-reasoning", "symlink", link),
        ("benchmarks", "pull", "gsm8k", "submodule", module),
        ("papers", "fork", "dr-grpo", "submodule", module),
    ] {
        let out = invoke(dir, &[kind, action, name, "--source", src]);
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success());
        assert!(error.contains(entry) && error.contains(path), "{error}");
        assert!(!dir.join(name.trim_start_matches("grad/")).exists());
    }
}

#[test]
fn non_utf8_git_paths_only_block_their_own_package() {
    use std::{io::Write, process::Stdio};

    let repo = source_repo();
    let source = repo.path().to_str().unwrap();
    let home = tempfile::tempdir().unwrap();
    let dir = home.path();
    // Insert raw Git paths even on filesystems that require Unicode filenames.
    let blob = git(repo.path(), &["rev-parse", "HEAD:papers/dr-grpo/train.py"]);
    let mut child = Command::new("git")
        .current_dir(repo.path())
        .args(["update-index", "-z", "--index-info"])
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    for suffix in [b"\xff".as_slice(), "\u{fffd}".as_bytes()] {
        write!(input, "100644 {blob}\tbenchmarks/gsm8k/bad-").unwrap();
        input.write_all(suffix).unwrap();
        input.write_all(b"\0").unwrap();
    }
    write!(input, "100644 {blob}\tdatasets/broken/bad-").unwrap();
    input.write_all(b"\xff\0").unwrap();
    drop(input);
    assert!(child.wait().unwrap().success());

    commit(repo.path());
    let list = run(dir, &["papers", "list", "--source", source]);
    assert!(list["papers"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p["name"] == "dr-grpo"));
    run(dir, &["benchmarks", "pull", "math500", "--source", source]);
    assert_error(
        dir,
        &["benchmarks", "pull", "gsm8k", "--source", source],
        "Non-UTF-8 path in benchmarks/gsm8k/",
    );
    assert!(!dir.join("gsm8k").exists());
    assert_error(
        dir,
        &["datasets", "pull", "broken", "--source", source],
        "Non-UTF-8 path in datasets/broken/",
    );
    assert!(!dir.join("broken").exists());
    assert_error(
        dir,
        &["papers", "fork", "dr-grpo", "--source", source],
        "Non-UTF-8 path in benchmarks/gsm8k/",
    );
    assert!(!dir.join("dr-grpo").exists());
}

fn fork_dr_grpo() -> tempfile::TempDir {
    let repo = source_repo();
    let home = tempfile::tempdir().unwrap();
    run(
        home.path(),
        &[
            "papers",
            "fork",
            "dr-grpo",
            "--source",
            repo.path().to_str().unwrap(),
        ],
    );
    home
}

#[test]
fn cloud_plan_keeps_the_endpoint_in_suggested_commands() {
    let home = fork_dr_grpo();
    let output = grad(&home.path().join("dr-grpo"))
        .args(["train", "--cloud", "--experiment", "ablation", "--plan"])
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.status.success(), "{text}");
    assert!(
        text.contains("does not run Python or validate variant names"),
        "{text}"
    );
    assert!(
        text.contains("grad train --cloud --experiment ablation"),
        "{text}"
    );
    assert!(
        text.contains("grad train --cloud --experiment long-answers --plan"),
        "{text}"
    );
}

#[test]
fn paper_plan_preserves_profiles_and_never_suggests_a_different_endpoint() {
    let home = fork_dr_grpo();
    let root = home.path().join("dr-grpo");
    let plan = |args: &[&str]| {
        let output = grad(&root)
            .args(args)
            .args(["train", "--plan", "--experiment", "ablation"])
            .output()
            .unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.status.success(), "{text}");
        text
    };
    let text = plan(&["--profile", "team staging"]);
    assert!(
        text.contains("grad --profile 'team staging' train --experiment ablation"),
        "{text}"
    );
    assert!(
        text.contains("grad --profile 'team staging' train --experiment long-answers --plan"),
        "{text}"
    );
    let text = plan(&[
        "--base-url",
        "https://example.test",
        "--api-key",
        "test-placeholder",
    ]);
    assert!(text.contains("saved API-key profile"), "{text}");
    assert!(
        !text.contains("grad train") && !text.contains("test-placeholder"),
        "{text}"
    );
}

#[cfg(unix)]
fn large_plan(root: &Path) {
    let manifest = root.join("paper.toml");
    let mut paper: toml::Value = toml::from_str(&fs::read_to_string(&manifest).unwrap()).unwrap();
    paper["model"] = "m".repeat(2_000_000).into();
    fs::write(manifest, toml::to_string(&paper).unwrap()).unwrap();
}

#[cfg(unix)]
#[test]
fn cancellation_interrupts_a_blocked_plan_write() {
    use rustix::process::{kill_process, Pid, Signal};
    use std::{os::unix::fs::PermissionsExt, time::Duration};

    let home = fork_dr_grpo();
    let root = home.path().join("dr-grpo");
    large_plan(&root);
    let launcher = root.join("slow-launcher");
    // Simulate uv and a descendant holding stdout open during dependency resolution.
    fs::write(&launcher, "#!/bin/sh\nsleep 15 &\ntouch ready\nwait\n").unwrap();
    fs::set_permissions(&launcher, fs::Permissions::from_mode(0o755)).unwrap();
    for (signal, code) in [(Signal::INT, 130), (Signal::TERM, 143)] {
        let mut cli = grad(&root)
            .env("GRAD_PYTHON", &launcher)
            .arg("train")
            .spawn()
            .unwrap();
        let ready = root.join("ready");
        let started = (0..200).any(|_| {
            std::thread::sleep(Duration::from_millis(25));
            ready.exists()
        });
        kill_process(Pid::from_raw(cli.id() as i32).unwrap(), signal).unwrap();
        let now = std::time::Instant::now();
        let status = cli.wait().unwrap();
        assert!(started, "driver never started");
        assert_eq!(status.code(), Some(code));
        assert!(now.elapsed() < Duration::from_secs(5), "blocked on stdin");
        fs::remove_file(ready).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn early_driver_exit_reports_status_for_a_plan_larger_than_the_pipe() {
    let home = fork_dr_grpo();
    let root = home.path().join("dr-grpo");
    large_plan(&root);
    let output = grad(&root)
        .env("GRAD_PYTHON", "/bin/false")
        .arg("train")
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(error.contains("train.py exited with"), "{error}");
}

#[test]
fn independent_pulls_do_not_require_a_paper() {
    let home = tempfile::tempdir().unwrap();
    let repo = source_repo();
    let source = repo.path().to_str().unwrap();
    for (kind, name, file) in [
        ("envs", "grad/math-reasoning", "environment.py"),
        ("benchmarks", "grad/gsm8k", "benchmark.toml"),
    ] {
        run(
            home.path(),
            &[kind, "pull", name, "--source", source, "--out", kind],
        );
        assert!(home.path().join(kind).join(file).is_file());
        assert!(!home.path().join(kind).join("grad.lock").exists());
    }
    for slug in ["../bad", "missing", "grad/../a"] {
        assert!(
            !invoke(home.path(), &["papers", "fork", slug, "--source", source])
                .status
                .success()
        );
    }
}

#[test]
#[cfg(unix)]
fn paper_driver_unwinds_when_cli_is_killed() {
    let dir = tempfile::tempdir().unwrap();
    let repo = source_repo();
    let source = repo.path();
    run(
        dir.path(),
        &[
            "papers",
            "fork",
            "dr-grpo",
            "--source",
            source.to_str().unwrap(),
        ],
    );
    let root = dir.path().join("dr-grpo");
    fs::write(
        root.join("train.py"),
        r#"
import json, sys, time
from pathlib import Path
assert json.load(sys.stdin)["paper"]["name"] == "dr-grpo"
try:
    Path("started").touch()
    time.sleep(20)
finally:
    Path("closed").touch()
"#,
    )
    .unwrap();
    let mut cli = grad(&root)
        .env("GRAD_PYTHON", "python3")
        .stderr(std::process::Stdio::null())
        .arg("train")
        .spawn()
        .unwrap();
    let appeared = |file: &str| {
        (0..200).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(25));
            root.join(file).exists()
        })
    };
    let started = appeared("started");
    cli.kill().unwrap();
    cli.wait().unwrap();
    assert!(started, "Python never read the plan");
    assert!(
        appeared("closed"),
        "driver did not unwind after losing its parent"
    );
}

#[test]
fn benchmark_resolves_artifacts_before_opening_samplers() {
    let output = Command::new("python3")
        .arg("-I")
        .arg("-c")
        .arg(
            r#"
import runpy, sys
from types import SimpleNamespace
sys.modules["grad"] = SimpleNamespace(validators=SimpleNamespace(MathEquivalence=lambda: None, IFEval=lambda: None))
benchmark = runpy.run_path(sys.argv[1])
resolve = benchmark["resolve_model"]
choice = benchmark["choice"]
for text in ("Answer: B", "(b)", "B", "B. yes", "The answer is (B)"):
    assert choice(SimpleNamespace(text=text, expected_output="B")), text
for text in ("I think B", "B or A", "Answer: A", ""):
    assert not choice(SimpleNamespace(text=text, expected_output="B")), text
artifact = SimpleNamespace(base_model="org/model")
client = SimpleNamespace(artifacts=SimpleNamespace(get=lambda ref: artifact))
assert resolve(client, "org/model") == "org/model"
assert resolve(client, "adapter@latest") is artifact
assert resolve(client, "art_example") is artifact
for base in (None, "", " "):
    artifact.base_model = base
    try:
        resolve(client, "adapter@1")
    except ValueError as exc:
        assert "adapter@1" in str(exc) and "base model" in str(exc)
    else:
        raise AssertionError("accepted an artifact with no base model")

from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import Mock
from pathlib import Path
import re
grad = sys.modules["grad"]
grad.Environment = lambda **kw: kw
grad.Rubric = lambda items: items
grad.Scorer = lambda name, fn: fn
source = dict(repo="openai/gsm8k", config="main", split="test", revision="a"*40, validator="final_number", score="correct")
client.datasets = Mock()
client.imports = Mock()
entry = SimpleNamespace(version=1, state="ready", kind="import", job_id="imp_1")
appended = SimpleNamespace(version=2, state="ready", kind="push", job_id=None)
client.datasets.versions.return_value = [appended, entry]
job = SimpleNamespace(dataset="gsm8k", dataset_version=1, status="completed",
                      imported_count=1319, dropped_count=0,
                      source=dict(source, benchmark="gsm8k", kind="hf"))
client.imports.get.return_value = job
env = benchmark["environment"](client, "gsm8k", 1, source)
client.imports.get.assert_called_once_with("imp_1")
client.datasets.get.assert_not_called()
assert env["rubric"][0](SimpleNamespace(text="Total: 1,000", expected_output="1000"))
assert not env["rubric"][0](SimpleNamespace(text="Total: 10", expected_output="1000"))
def reject(version=1):
    with TestCase().assertRaises(ValueError):
        benchmark["environment"](client, "gsm8k", version, source)
reject(2)
entry.kind = "push"
reject()
entry.kind = "import"
job.dataset_version = 2
reject()
job.dataset_version = 1
job.source["split"] = "train"
reject()
job.source["split"] = "test"
job.source["limit"] = 10
reject()
job.source.pop("limit")
job.source.pop("config")
benchmark["environment"](client, "gsm8k", 1, dict(source, config=None))
client.datasets.get.return_value = SimpleNamespace(metadata={"rubric":[{"validator":"final_number", "name":"correct"}]})
benchmark["environment"](client, "custom", 2)
matcher = Mock()
sys.modules["grad.sandboxes.base"] = SimpleNamespace(DockerIgnore=matcher)
from dataclasses import dataclass
import hashlib, tempfile

@dataclass(frozen=True)
class HarborTask:
    name: str
    path: Path
    instruction: str
    tests_dir: Path
    spec: object

tmp = tempfile.TemporaryDirectory()
root = Path(tmp.name).resolve()
manifest = root / "task.toml"
manifest.write_text("[metadata]\nname=['x']")
selection = [{"path": str(root), "name": '["x"]', "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}]
spec = {"selection":selection, "max_turns":3, "tools":"bash", "tasks_sha256":"abc"}
task = HarborTask("['x']", root, "Fix it", root / "tests",
                  SimpleNamespace(compose_file=root / "environment/compose.yaml",dockerfile=None))
grad.load_harbor = Mock(return_value=[task])
provider = Mock()
grad.HarborEnvironment = Mock(return_value=SimpleNamespace(provider=provider))
client.datasets = Mock()
client.datasets.push.return_value = SimpleNamespace(name="uploaded", version=5)
req = {"dataset": "repair", "limit": 1, "idempotency_key": "retry"}
with ExitStack() as stack:
    benchmark["harbor_environment"](client, spec, req, stack)
assert client.datasets.push.call_args.args[1] == [
    {"id": '["x"]', "messages": [{"role": "user", "content": "Fix it"}]}
]
assert (req["name"], req["dataset"], req["dataset_version"]) == ("repair", "uploaded", 5)
provider.close.assert_called_once_with()
grad.load_harbor.assert_called_once_with(root)
assert grad.HarborEnvironment.call_args.args[0][0].name == '["x"]'
matcher.from_file.assert_called_once_with(root / "tests/.dockerignore")
client.datasets.push.reset_mock()
for directory in ("tests", "environment"):
    if directory == "environment":
        task.spec.compose_file = None
        task.spec.dockerfile = root / "environment/Dockerfile"
    matcher.from_file.side_effect = ([None] if directory == "environment" else []) + [
        re.error("invalid character class")
    ]
    with ExitStack() as stack:
        try:
            benchmark["harbor_environment"](client, spec, req, stack)
        except ValueError as exc:
            assert str(root / directory / ".dockerignore") in str(exc) and "SDK compatibility" in str(exc)
        else:
            raise AssertionError("invalid SDK archive rules passed preflight")

grad.load_harbor.side_effect = PermissionError("instruction.md")
try:
    benchmark["_load_selected_task"](selection[0])
except PermissionError as exc:
    assert "instruction.md" in str(exc)
else:
    raise AssertionError("lost task loading error")

def partial_save(path):
    manifest.write_text("[metadata")
    raise RuntimeError("TOML parse failed")

original = manifest.read_bytes()
grad.load_harbor.side_effect = partial_save
try:
    benchmark["_load_selected_task"](selection[0])
except ValueError as exc:
    assert "differs from the plan" in str(exc)
else:
    raise AssertionError("missed partial save")
manifest.write_bytes(original)

def edit_during_load(path):
    manifest.write_text("[metadata]\nname='renamed'")
    return [task]

grad.load_harbor.reset_mock()
grad.load_harbor.side_effect = edit_during_load
# A concurrent edit, a stale plan and a missing manifest all require replanning.
for attempt in range(3):
    if attempt == 2:
        manifest.unlink()
    with ExitStack() as stack:
        try:
            benchmark["harbor_environment"](client, spec, req, stack)
        except ValueError as exc:
            assert "differs from the plan" in str(exc)
        else:
            raise AssertionError("ran a task with the wrong identity")
    grad.load_harbor.assert_called_once_with(root)
client.datasets.push.assert_not_called()
"#,
        )
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/commands/benchmark.py"
        ))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn harbor_suite(path: &Path) {
    fs::write(path.join("benchmark.toml"),
        "dataset='repairs'\nsamples=1\ntemperature=0.0\nmax_tokens=512\nharbor_max_turns=8\nsampler_max_cost_usd=1.5").unwrap();
    for task in ["one", "two"] {
        let root = path.join("tasks").join(task);
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::create_dir_all(root.join("environment")).unwrap();
        fs::write(root.join("task.toml"), "schema_version='1.4'").unwrap();
        fs::write(root.join("instruction.md"), "Fix me").unwrap();
        fs::write(root.join("environment/Dockerfile"), "FROM scratch").unwrap();
        fs::write(root.join("tests/test.sh"), "exit 1").unwrap();
    }
}

#[test]
fn harbor_driver_rechecks_selected_verifiers_after_startup() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let plan = run(
        root,
        &[
            "eval",
            "--models",
            "base",
            "--benchmark",
            ".",
            "--limit",
            "1",
            "--plan",
        ],
    );
    assert!(plan["harbor"].get("planner").is_none());
    let output = Command::new("python3")
        .args([
            "-I",
            "-c",
            r#"
import json, runpy, sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
sys.modules["grad"] = SimpleNamespace(validators=SimpleNamespace())
check = runpy.run_path(sys.argv[1])["check_harbor_inputs"]
plan = json.loads(sys.argv[2])
spec = dict(plan["harbor"], planner=sys.argv[3])
root = Path(spec["root"])
limit = plan["request"]["limit"]
check(spec, limit)
(root / "two/tests/test.sh").write_text("exit 0")
check(spec, limit)
with TestCase().assertRaisesRegex(ValueError, "Harbor inputs changed"):
    check(spec, None)
(root / "one/tests/test.sh").write_text("exit 0")
with TestCase().assertRaisesRegex(ValueError, "Harbor inputs changed"):
    check(spec, limit)
(root / "one/tests/test.sh").write_text("exit 1")
check(spec, limit)
(root / "one/tests/extra").write_text("new fixture")
with TestCase().assertRaisesRegex(ValueError, "Harbor inputs changed"):
    check(spec, limit)
"#,
        ])
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/commands/benchmark.py"
        ))
        .arg(plan.to_string())
        .arg(assert_cmd::cargo::cargo_bin!("grad"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(unix)]
#[test]
fn harbor_metadata_links_and_compose_mounts_are_local_inputs() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();

    for name in ["instruction.md", "task.toml"] {
        let before = digest();
        fs::rename(task.join(name), root.join(name)).unwrap();
        symlink(format!("../../{name}"), task.join(name)).unwrap();
        assert_eq!(digest(), before);
        fs::write(
            root.join(name),
            if name == "task.toml" {
                "schema_version='1.4'\n[metadata]\nname='linked'"
            } else {
                "New instruction"
            },
        )
        .unwrap();
        assert_ne!(digest(), before);
    }

    fs::write(
        env.join("compose.yaml"),
        r#"services:
  main:
    image: alpine
    env_file: ../settings.env
    volumes:
      - ./fixtures-link:/fixtures:ro
      - ./node_modules:/deps:ro
"#,
    )
    .unwrap();
    for name in ["fixtures", "other", "node_modules"] {
        fs::create_dir(env.join(name)).unwrap();
        fs::write(env.join(name).join("input"), "identical").unwrap();
    }
    let settings = task.join("settings.env");
    fs::write(&settings, "MODE=one").unwrap();
    let link = env.join("fixtures-link");
    symlink("fixtures", &link).unwrap();
    let before = digest();
    fs::create_dir_all(env.join(".venv/bin")).unwrap();
    symlink(
        std::env::current_exe().unwrap(),
        env.join(".venv/bin/python3"),
    )
    .unwrap();
    assert_eq!(before, digest(), "an unmounted virtualenv is irrelevant");
    fs::write(&settings, "MODE=two").unwrap();
    let original = digest();
    assert_ne!(before, original);
    fs::remove_file(&link).unwrap();
    symlink("other", &link).unwrap();
    let retargeted = digest();
    assert_ne!(original, retargeted);
    fs::write(env.join("node_modules/input"), "new dependency").unwrap();
    assert_ne!(digest(), retargeted);
    fs::remove_file(&link).unwrap();
    symlink("../tests", &link).unwrap();
    assert_error(root, &args, "links outside");
    fs::remove_file(&link).unwrap();
    symlink(".", &link).unwrap();
    assert_error(root, &args, "fixtures-link");
}

#[test]
fn harbor_recipe_and_reincluded_fixtures_are_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    let tests = task.join("tests");
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    fs::write(tests.join(".dockerignore"), "*.txt\n!keep[12].txt\n").unwrap();
    fs::write(env.join(".dockerignore"), "Dockerfile\n").unwrap();
    let first = digest();
    fs::write(tests.join("keep3.txt"), "unused").unwrap();
    assert_eq!(first, digest());
    fs::write(tests.join("keep1.txt"), "verified").unwrap();
    let fixture = digest();
    assert_ne!(first, fixture);
    fs::write(env.join("Dockerfile"), "FROM alpine").unwrap();
    assert_ne!(fixture, digest());
    fs::write(env.join("compose.yaml"), "services:\n  main:\n    build: .").unwrap();
    let compose = digest();
    fs::write(env.join("Dockerfile"), "FROM scratch").unwrap();
    assert_ne!(compose, digest());
}

#[test]
fn compose_build_uses_the_selected_recipes_ignore_rules() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    let context = env.join("src");
    fs::create_dir(&context).unwrap();
    fs::write(
        env.join("compose.yaml"),
        r#"services:
  main:
    build:
      context: ./src
      dockerfile: ${GRAD_PAPERS_TEST_RECIPE:-../Dockerfile.worker}
"#,
    )
    .unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let recipe = env.join("Dockerfile.worker");
    let ignore = env.join("Dockerfile.worker.dockerignore");
    fs::write(&recipe, "FROM scratch").unwrap();
    fs::write(context.join(".dockerignore"), "fixture\n").unwrap();
    let input = context.join("fixture");
    let first = digest();
    fs::write(&input, "one").unwrap();
    assert_eq!(digest(), first);
    fs::write(&ignore, "unused\n").unwrap();
    let before = digest();
    fs::write(&input, "two").unwrap();
    let changed = digest();
    assert_ne!(before, changed);
    fs::write(&ignore, "unused\nother\n").unwrap();
    let rules = digest();
    assert_ne!(changed, rules, "the selected rules file is itself an input");
    fs::write(&recipe, "FROM alpine").unwrap();
    assert_ne!(rules, digest());
    fs::write(env.join(".env"), "GRAD_PAPERS_TEST_RECIPE=../Dockerfile\n").unwrap();
    let default = digest();
    fs::write(&input, "three").unwrap();
    assert_eq!(
        default,
        digest(),
        "the default recipe uses the context rules"
    );
}

#[cfg(unix)]
#[test]
fn compose_cleans_context_before_following_links_and_includes_bound_tools() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    fs::create_dir_all(env.join("other/nested")).unwrap();
    symlink("other/nested", env.join("work")).unwrap();
    fs::write(
        env.join("compose.yaml"),
        r#"services:
  main:
    build: work/..
    volumes:
      - ./app:/app
"#,
    )
    .unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let before = digest();
    fs::write(env.join("project-input"), "used by COPY").unwrap();
    assert_ne!(before, digest());
    let tools = env.join("app/.venv/bin");
    fs::create_dir_all(&tools).unwrap();
    fs::write(tools.join("tool"), "v1").unwrap();
    symlink("/usr/bin/python3", tools.join("python")).unwrap();
    let original = digest();
    fs::write(tools.join("tool"), "v2").unwrap();
    assert_ne!(original, digest());

    // A linked environment can mount its whole project as a directory.
    fs::write(
        env.join("compose.yaml"),
        "services:\n  main:\n    image: alpine\n    volumes: ['./:/workspace']",
    )
    .unwrap();
    let mounted = digest();
    fs::rename(&env, root.join("shared")).unwrap();
    symlink("../../shared", &env).unwrap();
    assert_eq!(mounted, digest());
}

#[cfg(unix)]
#[test]
fn compose_build_parent_is_relative_to_the_resolved_manifest() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let shared = root.join("tasks/shared");
    let project = shared.join("project");
    fs::create_dir_all(&project).unwrap();
    fs::rename(
        task.join("environment/Dockerfile"),
        shared.join("Dockerfile"),
    )
    .unwrap();
    fs::remove_dir(task.join("environment")).unwrap();
    symlink("../shared/project", task.join("environment")).unwrap();
    fs::write(
        project.join("compose.yaml"),
        "services:\n  main:\n    build: ..",
    )
    .unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let before = digest();
    fs::write(task.join("unrelated"), "not copied").unwrap();
    assert_eq!(before, digest());
    fs::write(shared.join("data"), "used by COPY").unwrap();
    assert_ne!(before, digest());
}

#[test]
fn compose_uses_include_directory_and_merged_service_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    let project = env.join("worker");
    let templates = env.join("templates");
    fs::create_dir_all(project.join("src")).unwrap();
    fs::create_dir(&templates).unwrap();
    fs::write(
        env.join("compose.yaml"),
        r#"include:
  - path: templates/extra.yaml
    project_directory: worker
services:
  main:
    extends:
      file: templates/base.yaml
      service: base
    build: ./worker/src
    volumes:
      - ./tools:/tools
"#,
    )
    .unwrap();
    fs::write(
        templates.join("extra.yaml"),
        "services:\n  extra:\n    build: ./extra",
    )
    .unwrap();
    fs::write(
        templates.join("base.yaml"),
        r#"services:
  base:
    build:
      context: ./unused-template
      dockerfile: Dockerfile.worker
    volumes:
      - type: bind
        source: ./absent
        target: ${GRAD_MOUNT_DEST:-/tools}
        bind:
          create_host_path: false
    env_file: base.env
"#,
    )
    .unwrap();
    fs::write(templates.join("base.env"), "MODE=one").unwrap();
    fs::create_dir(project.join("extra")).unwrap();
    fs::write(project.join("extra/Dockerfile"), "FROM scratch").unwrap();
    let recipe = project.join("src/Dockerfile.worker");
    fs::write(&recipe, "FROM scratch").unwrap();
    fs::write(project.join("src/.dockerignore"), "Dockerfile.worker").unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let first = digest();
    fs::write(project.join("extra/fixture"), "v2").unwrap();
    let extra = digest();
    assert_ne!(first, extra);
    fs::write(&recipe, "FROM alpine").unwrap();
    let inherited = digest();
    assert_ne!(extra, inherited);
    fs::write(templates.join("base.env"), "MODE=two").unwrap();
    assert_ne!(inherited, digest());
}

#[test]
fn compose_merged_build_defaults_to_project_directory() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    fs::create_dir(env.join("templates")).unwrap();
    fs::write(
        env.join("templates/base.yaml"),
        "services:\n  base:\n    build:\n      args: {FLAG: '1'}",
    )
    .unwrap();
    fs::write(
        env.join("compose.yaml"),
        r#"services:
  main:
    extends: {file: templates/base.yaml, service: base}
    build: {target: final}
"#,
    )
    .unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let first = digest();
    fs::write(env.join("Dockerfile"), "FROM scratch AS final").unwrap();
    assert_ne!(first, digest());
}

#[test]
fn compose_mounts_merge_by_expanded_target() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    fs::write(
        env.join("compose.yaml"),
        r#"services:
  main:
    image: alpine
    volumes:
      - ./first:${GRAD_MOUNT_DEST:-/one}:ro
      - ./second:${GRAD_MOUNT_DEST:-/two}
"#,
    )
    .unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let first = digest();
    fs::write(env.join("first"), "a").unwrap();
    let second = digest();
    assert_ne!(first, second);
    fs::write(env.join("second"), "b").unwrap();
    assert_ne!(second, digest());
}

#[test]
fn compose_sibling_projects_cannot_bind_outside_the_root_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    let worker = task.join("worker");
    fs::create_dir(&worker).unwrap();
    let manifest = r#"include:
  - path: extra.yaml
    project_directory: ../worker
services:
  main:
    image: alpine
"#;
    fs::write(env.join("compose.yaml"), manifest).unwrap();
    fs::write(
        env.join("extra.yaml"),
        "services:\n  worker:\n    image: alpine\n    volumes: ['./src:/src']",
    )
    .unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    assert_error(root, &args, "links outside the project");
    fs::write(worker.join("src"), "v2").unwrap();
    assert_error(root, &args, "links outside the project");
    let mut wait = args;
    wait[5] = "--wait";
    assert_error(root, &wait, "links outside the project");
    fs::write(
        env.join("compose.yaml"),
        manifest.replace("../worker", "../../../.."),
    )
    .unwrap();
    assert_error(root, &args, "outside the task suite");
}

#[test]
fn compose_include_scopes_defaults_and_imports_to_the_child_project() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    let worker = task.join("worker");
    for name in ["src", "src2", "explicit"] {
        fs::create_dir_all(worker.join(name)).unwrap();
    }
    let manifest = r#"include:
  - path: extra.yaml
    project_directory: ../worker
services:
  main:
    image: alpine
"#;
    fs::write(env.join("compose.yaml"), manifest).unwrap();
    fs::write(env.join("extra.yaml"), "include: [nested.yaml]\nservices:\n  extra:\n    extends: {file: base.yaml, service: base}").unwrap();
    fs::write(
        worker.join("nested.yaml"),
        "services:\n  sidecar:\n    image: alpine",
    )
    .unwrap();
    fs::write(
        worker.join("base.yaml"),
        "services:\n  base:\n    build: ${GRAD_WORKER_CTX:-src}",
    )
    .unwrap();
    fs::write(worker.join(".env"), "GRAD_WORKER_CTX=src2").unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    assert_eq!(run(root, &args)["harbor"]["requires_compose_imports"], true);
    let before = digest();
    fs::write(worker.join("src/unused"), "v1").unwrap();
    assert_eq!(before, digest());
    fs::write(worker.join("src2/input"), "v1").unwrap();
    let with_input = digest();
    assert_ne!(before, with_input);
    fs::write(worker.join(".env"), "GRAD_WORKER_CTX=src2\nOTHER=1").unwrap();
    assert_ne!(with_input, digest());
    fs::write(
        env.join("compose.yaml"),
        manifest.replace(
            "../worker",
            "../worker\n    env_file: [first.env, last.env]",
        ),
    )
    .unwrap();
    fs::write(
        env.join("first.env"),
        "GRAD_WORKER_CTX=missing\nBUILDROOT=explicit",
    )
    .unwrap();
    fs::write(env.join("last.env"), "GRAD_WORKER_CTX=$BUILDROOT").unwrap();
    let explicit = digest();
    fs::write(worker.join("explicit/input"), "v1").unwrap();
    assert_ne!(explicit, digest());
    fs::write(env.join(".env"), "GRAD_WORKER_CTX=src").unwrap();
    let inherited = digest();
    fs::write(worker.join("explicit/input"), "v2").unwrap();
    assert_eq!(inherited, digest());
    fs::write(env.join("first.env"), "OTHER=1").unwrap();
    assert_ne!(inherited, digest());
    fs::write(
        worker.join("nested.yaml"),
        "include: [../environment/extra.yaml]",
    )
    .unwrap();
    assert_error(root, &args, "inside the project");
}

#[test]
fn compose_named_contexts_track_references_and_resets() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    fs::create_dir(env.join("src")).unwrap();
    fs::write(
        env.join("base.yaml"),
        "services:\n  base:\n    build:\n      additional_contexts: {old: ./missing}",
    )
    .unwrap();
    let manifest = r#"services:
  main:
    extends: {file: base.yaml, service: base}
    build:
      context: src
      additional_contexts: !reset []
    volumes:
      - ./tools:/tools
"#;
    fs::write(env.join("compose.yaml"), manifest).unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let before = run(root, &args);
    fs::write(env.join("tools"), "do not skip the rest of the layer").unwrap();
    assert_ne!(
        before["harbor"]["tasks_sha256"],
        run(root, &args)["harbor"]["tasks_sha256"]
    );
    fs::write(
        env.join("compose.yaml"),
        manifest.replace("!reset []", "!override {lib: '${GRAD_LIB}'}"),
    )
    .unwrap();
    let plan = |reference: &str| {
        let out = grad(root)
            .env("GRAD_LIB", reference)
            .arg("--json")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!String::from_utf8_lossy(&out.stdout).contains(reference));
        serde_json::from_slice::<Value>(&out.stdout).unwrap()["data"]["harbor"]["tasks_sha256"]
            .take()
    };
    assert_ne!(plan("service:lib_a"), plan("service:lib_b"));
}

#[test]
fn compose_variables_do_not_hide_unrelated_diagnostics() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let manifest = r#"services:
  main:
    image: alpine
    volumes: ['./tools:${GRAD_DEST:-/tools}']
  worker:
    build: https://example.com/x.tar
"#;
    fs::write(env.join("compose.yaml"), manifest).unwrap();
    assert_error(root, &args, "Remote Compose build contexts");
    fs::write(
        env.join("compose.yaml"),
        manifest.replace("https://example.com/x.tar", "."),
    )
    .unwrap();
    fs::write(env.join(".dockerignore"), "ok\n!keep[z-a].txt").unwrap();
    assert_error(root, &args, "Invalid .dockerignore pattern on line 2");
}

#[test]
fn compose_context_fallback_preserves_literal_dollars() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    fs::write(
        env.join("compose.yaml"),
        r#"services:
  main:
    build: "${GRAD_TEST_CTX:-fixtures/$5}"
"#,
    )
    .unwrap();
    let context = env.join("fixtures/$5");
    fs::create_dir_all(&context).unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let plan = || run(root, &args)["harbor"].take();
    let before = plan();
    assert_eq!(
        before["compose_path_variables"],
        serde_json::json!(["GRAD_TEST_CTX"])
    );
    fs::write(context.join("Dockerfile"), "FROM scratch").unwrap();
    assert_ne!(before["tasks_sha256"], plan()["tasks_sha256"]);
}

#[test]
fn compose_escaped_apostrophe_selects_the_literal_quote_directory() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    let context = env.join("dir's");
    fs::create_dir(&context).unwrap();
    fs::write(
        env.join("compose.yaml"),
        "services:\n  main:\n    build: ${GRAD_CTX}",
    )
    .unwrap();
    fs::write(env.join(".env"), r"GRAD_CTX='dir\'s'").unwrap();
    let digest = || {
        run(
            root,
            &["eval", "--models", "base", "--benchmark", ".", "--plan"],
        )["harbor"]["tasks_sha256"]
            .take()
    };
    let before = digest();
    fs::write(context.join("Dockerfile"), "FROM scratch").unwrap();
    assert_ne!(before, digest());
}

#[test]
fn compose_unquoted_apostrophes_cannot_change_later_substitutions() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    fs::create_dir_all(env.join("src/ctx")).unwrap();
    fs::write(
        env.join("compose.yaml"),
        "services:\n  main:\n    build: ${GRAD_CTX}",
    )
    .unwrap();
    fs::write(
        env.join(".env"),
        "COLOR=#it's\nGRAD_BASE=src\nGRAD_CTX=$GRAD_BASE/ctx",
    )
    .unwrap();
    let plan = || {
        run(
            root,
            &["eval", "--models", "base", "--benchmark", ".", "--plan"],
        )["harbor"]
            .take()
    };
    let before = plan();
    assert_eq!(
        before["compose_path_variables"],
        serde_json::json!(["GRAD_BASE", "GRAD_CTX"])
    );
    fs::write(env.join("src/ctx/input"), "change").unwrap();
    assert_ne!(before["tasks_sha256"], plan()["tasks_sha256"]);
}

#[test]
fn compose_task_variables_use_harbor_values_for_the_build_digest() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    let manifest = task.join("task.toml");
    fs::write(
        env.join("compose.yaml"),
        "services:\n  main:\n    build: ${CTX}\n",
    )
    .unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    for (value, path) in [
        ("true", "True"),
        ("false", "False"),
        ("42", "42"),
        ("0.5", "0.5"),
        ("1.0", "1.0"),
        ("0.0001", "0.0001"),
        ("1e-5", "1e-05"),
        ("9.7751617431640625e-6", "9.775161743164062e-06"),
        ("5.9604644775390625e-8", "5.960464477539063e-08"),
        ("-1.25e-10", "-1.25e-10"),
        ("1e16", "1e+16"),
    ] {
        fs::write(
            &manifest,
            format!("[environment]\nenv = {{ CTX = {value}, UNUSED = ['a'] }}"),
        )
        .unwrap();
        let context = env.join(path);
        fs::create_dir(&context).unwrap();
        let before = digest();
        fs::write(context.join("Dockerfile"), "FROM scratch").unwrap();
        assert_ne!(before, digest(), "{value}");
        if !env.join(value).exists() {
            let selected = digest();
            fs::create_dir(env.join(value)).unwrap();
            fs::write(env.join(value).join("unselected"), "other").unwrap();
            assert_eq!(selected, digest(), "{value}");
        }
    }
    fs::write(
        &manifest,
        "[environment.env]\nDOCKER_IMAGE_TAG='v2'\nGIT_SHA='abc'",
    )
    .unwrap();
    fs::write(
        env.join("compose.yaml"),
        "services:\n  main:\n    build: ${DOCKER_IMAGE_TAG}/${GIT_SHA}",
    )
    .unwrap();
    fs::create_dir_all(env.join("v2/abc")).unwrap();
    assert_eq!(
        run(root, &args)["harbor"]["requires_compose_env_filter"],
        true
    );
    assert_eq!(
        run(root, &args)["harbor"]["min_compose_env_filter_version"],
        2
    );
    fs::write(
        &manifest,
        "[environment.env]\nDOCKER_REGISTRY='v2'\nGIT_REF='abc'\nGIT_SHA='abc'",
    )
    .unwrap();
    fs::write(
        env.join("compose.yaml"),
        "services:\n  main:\n    build: ${DOCKER_REGISTRY}/${GIT_REF}",
    )
    .unwrap();
    assert_eq!(
        run(root, &args)["harbor"]["min_compose_env_filter_version"],
        3
    );
    let before = digest();
    fs::write(env.join("v2/abc/Dockerfile"), "FROM scratch").unwrap();
    assert_ne!(digest(), before);

    fs::write(
        env.join("compose.yaml"),
        "services:\n  main:\n    build: ${CTX}",
    )
    .unwrap();
    fs::write(
        &manifest,
        "[environment.env]\nDOCKER_PRIVATE='private-value'",
    )
    .unwrap();
    assert_error(root, &args, "reserved or invalid Compose key");
    for value in ["nan", "['x']", "{x = 1}", "2024-01-01"] {
        fs::write(&manifest, format!("[environment.env]\nCTX = {value}")).unwrap();
        assert_error(root, &args, "Quote environment.env.CTX");
    }
}

#[test]
fn compose_runtime_settings_only_need_exact_spelling_when_used_in_paths() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    let manifest = env.join("compose.yaml");
    fs::create_dir(env.join("worker")).unwrap();
    fs::write(
        task.join("task.toml"),
        "[environment]\ngpus=false\n[environment.env]\nTHRESHOLD=[1, 2]",
    )
    .unwrap();
    fs::write(
        env.join(".env"),
        "APP_THRESHOLD=$THRESHOLD\nALIAS=$APP_THRESHOLD",
    )
    .unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let config = |context: &str| {
        fs::write(&manifest, format!("services:\n  main:\n    build: {context}\n    environment:\n      APP_THRESHOLD: $APP_THRESHOLD\n")).unwrap();
    };
    config("./worker");
    assert_eq!(
        run(root, &args)["harbor"]["compose_path_variables"],
        serde_json::json!([])
    );
    config("${ALIAS:+worker}");
    run(root, &args);
    config("${ALIAS}");
    assert_error(root, &args, "Quote environment.env.THRESHOLD");
    fs::write(
        env.join(".env"),
        "APP_THRESHOLD=$THRESHOLD\nALIAS=$APP_THRESHOLD\nALIAS=worker",
    )
    .unwrap();
    assert_eq!(
        run(root, &args)["harbor"]["compose_path_variables"],
        serde_json::json!(["ALIAS"])
    );
    fs::write(
        env.join(".env"),
        "APP_THRESHOLD=$THRESHOLD${GRAD_REQUIRED_SETTING:?missing}",
    )
    .unwrap();
    assert_error(root, &args, "Set GRAD_REQUIRED_SETTING");
}

#[test]
fn harbor_rejects_nonfinite_resources_before_launch() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let manifest = root.join("tasks/one/task.toml");
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    for key in [
        "memory_mb",
        "memory",
        "storage_mb",
        "disk_mb",
        "shm_size_mb",
        "shm_size",
        "gpu",
        "gpus",
    ] {
        for value in ["inf", "-inf", "nan"] {
            fs::write(&manifest, format!("[environment]\n{key} = {value}")).unwrap();
            assert_error(root, &args, &format!("environment.{key} must be finite"));
        }
    }
    for setting in [
        "storage_mb=0",
        "disk_mb=-1",
        "shm_size='512k'",
        "shm_size_mb=0.2",
    ] {
        fs::write(&manifest, format!("[environment]\n{setting}")).unwrap();
        let plan = run(root, &args);
        assert!(plan["harbor"]["tasks_sha256"].is_string(), "{setting}");
    }
    for key in ["memory_mb", "memory"] {
        for value in ["0", "-1", "0.2", "'0'"] {
            fs::write(&manifest, format!("[environment]\n{key} = {value}")).unwrap();
            assert_error(root, &args, &format!("environment.{key} must be at least"));
        }
    }
    fs::write(&manifest, "[environment]\nmemory=5").unwrap();
    assert_error(root, &args, "environment.memory must be at least 6 MiB");
    fs::write(&manifest, "[environment]\nmemory=6").unwrap();
    run(root, &args);
    fs::write(&manifest, "[environment]\ngpu=-1").unwrap();
    assert_error(
        root,
        &args,
        "environment.gpu must be a non-negative integer",
    );
    // A lower-priority alias is never read by the SDK.
    fs::write(&manifest, "[environment]\nmemory_mb = 512\nmemory = inf").unwrap();
    run(root, &args);
}

#[test]
fn compose_task_env_and_nested_fallbacks_select_the_context() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    fs::write(
        env.join("compose.yaml"),
        r#"services:
  main:
    build: "${GRAD_PRIMARY_CONTEXT:-${GRAD_SECONDARY_CONTEXT:-src}}"
"#,
    )
    .unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    for name in ["src", "other", "chosen"] {
        let context = env.join(name);
        fs::create_dir(&context).unwrap();
        fs::write(context.join("Dockerfile"), "FROM scratch").unwrap();
    }
    let initial = digest();
    fs::write(env.join("src/data"), "v1").unwrap();
    assert_ne!(initial, digest());
    fs::write(env.join(".env"), "GRAD_SECONDARY_CONTEXT=other").unwrap();
    let fallback = digest();
    fs::write(env.join("other/data"), "v1").unwrap();
    assert_ne!(fallback, digest());
    fs::write(env.join(".env"), "GRAD_PRIMARY_CONTEXT=other").unwrap();
    fs::write(
        task.join("task.toml"),
        "schema_version='1.4'\n[environment.env]\nGRAD_PRIMARY_CONTEXT='chosen'",
    )
    .unwrap();
    let mut command = grad(root);
    let output = command
        .arg("--json")
        .args(args)
        .env("GRAD_PRIMARY_CONTEXT", "missing")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "task.env must override the CLI environment"
    );
    let selected = digest();
    fs::write(env.join("other/data"), "v2").unwrap();
    assert_eq!(selected, digest());
    fs::write(env.join("chosen/data"), "v2").unwrap();
    assert_ne!(selected, digest());
}

#[test]
fn compose_trims_trailing_ignore_slashes_but_verifier_keeps_them() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    fs::write(env.join("compose.yaml"), "services:\n  main:\n    build: .").unwrap();
    fs::write(env.join("Dockerfile.dockerignore"), "*\n!fixture/\n").unwrap();
    fs::write(task.join("tests/.dockerignore"), "fixture\n!fixture/\n").unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let before = digest();
    fs::write(task.join("tests/fixture"), "not uploaded").unwrap();
    assert_eq!(before, digest());
    fs::write(env.join("fixture"), "used in build").unwrap();
    assert_ne!(before, digest());
}

#[test]
fn compose_imports_track_the_selected_services_local_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    let base = env.join("support");
    fs::create_dir(&base).unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let manifest = env.join("compose.yaml");
    fs::write(
        &manifest,
        r#"include:
  - metrics.yaml
services:
  main:
    extends:
      file: support/base.yaml
      service: worker
"#,
    )
    .unwrap();
    fs::write(
        env.join("metrics.yaml"),
        "services:\n  metrics:\n    image: alpine",
    )
    .unwrap();
    let inherited = base.join("base.yaml");
    let config = r#"services:
  worker:
    image: alpine
    env_file: ${GRAD_PAPERS_TEST_SETTINGS:-default.env}
  unused:
    image: alpine
    env_file: missing.env
"#;
    fs::write(&inherited, config).unwrap();
    fs::write(base.join("default.env"), "MODE=one").unwrap();
    let before = digest();
    fs::write(base.join("default.env"), "MODE=two").unwrap();
    let updated = digest();
    assert_ne!(before, updated);
    fs::write(
        &inherited,
        config.replace("image: alpine", "image: busybox"),
    )
    .unwrap();
    assert_ne!(updated, digest());
    fs::write(env.join(".env"), "GRAD_PAPERS_TEST_SETTINGS=custom.env").unwrap();
    fs::write(base.join("custom.env"), "MODE=custom").unwrap();
    let custom = digest();
    fs::write(base.join("default.env"), "MODE=unused").unwrap();
    assert_eq!(custom, digest());
    fs::write(base.join("custom.env"), "MODE=updated").unwrap();
    let revised = digest();
    assert_ne!(custom, revised);
    fs::write(
        env.join("metrics.yaml"),
        "services:\n  metrics:\n    image: busybox",
    )
    .unwrap();
    assert_ne!(revised, digest());
    fs::write(
        env.join(".env"),
        "GRAD_PAPERS_TEST_SETTINGS=../../../../../private-value",
    )
    .unwrap();
    assert_error(root, &args, "Cannot resolve Compose input");
    assert!(!String::from_utf8_lossy(&invoke(root, &args).stderr).contains("private-value"));
    fs::write(
        &manifest,
        "services:\n  main:\n    extends:\n      file: ../task.toml\n      service: x",
    )
    .unwrap();
    assert_error(root, &args, "inside the project");
}

#[test]
fn compose_bind_creation_is_deferred_to_docker() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let manifest = env.join("compose.yaml");
    fs::write(
        &manifest,
        "services:\n  main:\n    image: alpine\n    volumes: ['./build/output:/output']",
    )
    .unwrap();
    let before = digest();
    let output = env.join("build/output");
    assert!(!output.exists());
    fs::create_dir_all(&output).unwrap();
    assert_eq!(before, digest());
    fs::write(output.join("data"), "value").unwrap();
    assert_ne!(before, digest());
    let long = r#"services:
  main:
    image: alpine
    volumes:
      - type: bind
        source: ./absent
        target: /output
        bind:
          create_host_path: false
"#;
    fs::write(&manifest, long).unwrap();
    assert_error(root, &args, "absent");
    fs::write(&manifest, long.replace("false", "true")).unwrap();
    digest();
    assert!(!env.join("absent").exists());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("../tests", env.join("other")).unwrap();
        fs::write(
            &manifest,
            long.replace("false", "true")
                .replace("absent", "other/absent"),
        )
        .unwrap();
        assert_error(root, &args, "links outside");
    }
}

#[test]
fn compose_plan_rejects_host_env_file_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    fs::create_dir(env.join("default")).unwrap();
    fs::write(env.join("default/Dockerfile"), "FROM scratch").unwrap();
    fs::write(
        env.join("compose.yaml"),
        "services:\n  main:\n    build: ${CTX:-./default}\n",
    )
    .unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    for (name, value) in [
        ("COMPOSE_ENV_FILES", "custom.env"),
        ("COMPOSE_DISABLE_ENV_FILE", "true"),
    ] {
        let output = grad(root).env(name, value).args(args).output().unwrap();
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success() && error.contains(name), "{error}");
    }
}

#[test]
fn compose_named_contexts_and_shell_overrides_are_plan_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    let manifest = env.join("compose.yaml");
    fs::create_dir(task.join("shared")).unwrap();
    fs::write(env.join("Dockerfile.dev"), "FROM scratch").unwrap();
    fs::write(env.join(".dockerignore"), "Dockerfile*\n").unwrap();
    let plan = || {
        let output = grad(root)
            .env("GRAD_TEST_RECIPE", "Dockerfile.dev")
            .args([
                "--json",
                "eval",
                "--models",
                "base",
                "--benchmark",
                ".",
                "--plan",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<Value>(&output.stdout).unwrap()["data"]["harbor"].take()
    };
    for extra in [
        "{lib: ../shared, image: 'docker-image://alpine'}",
        "['lib=../shared', 'image=docker-image://alpine']",
    ] {
        let doc = r#"services:
  main:
    build:
      context: .
      dockerfile: ${GRAD_TEST_RECIPE:-Dockerfile}
      additional_contexts: EXTRA
"#;
        fs::write(&manifest, doc.replace("EXTRA", extra)).unwrap();
        fs::write(task.join("shared/lib.py"), "first").unwrap();
        let initial = plan();
        assert_eq!(
            initial["compose_path_variables"],
            serde_json::json!(["GRAD_TEST_RECIPE"])
        );
        fs::write(task.join("shared/lib.py"), "second").unwrap();
        let changed = plan();
        assert_ne!(initial["tasks_sha256"], changed["tasks_sha256"]);
        fs::write(
            env.join("Dockerfile.dev"),
            format!("FROM scratch\n# {extra}"),
        )
        .unwrap();
        assert_ne!(changed["tasks_sha256"], plan()["tasks_sha256"]);
    }
}

#[test]
fn compose_reports_unsupported_inputs_without_printing_expanded_values() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    let manifest = env.join("compose.yaml");
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    for url in [
        "https://example.com/image.tar",
        "git@example.com:org/image.git",
        "github.com/org/image",
    ] {
        fs::write(&manifest, format!("services:\n  main:\n    build: {url}")).unwrap();
        assert_error(root, &args, "Remote Compose build contexts");
    }
    for source in ["/var/data", "~/data"] {
        for entry in [
            format!("'{source}:/app'"),
            format!("{{type: bind, source: '{source}', target: /app}}"),
        ] {
            fs::write(
                &manifest,
                format!("services:\n  main:\n    image: alpine\n    volumes: [{entry}]"),
            )
            .unwrap();
            assert_error(root, &args, "Harbor sandbox requires");
        }
    }
    fs::write(&manifest, "include: [base.yaml]").unwrap();
    assert_error(root, &args, "top-level service");
    fs::write(env.join("base.yaml"), "include: [support.yaml]").unwrap();
    fs::write(
        env.join("support.yaml"),
        "services:\n  sidecar:\n    image: alpine",
    )
    .unwrap();
    fs::write(
        &manifest,
        "include: [base.yaml]\nservices:\n  main:\n    image: alpine",
    )
    .unwrap();
    run(root, &args);
    fs::write(env.join("private-value"), "plain file").unwrap();
    fs::write(env.join(".env"), "GRAD_TEST_CONTEXT=private-value").unwrap();
    fs::write(
        &manifest,
        "services:\n  main:\n    build: ${GRAD_TEST_CONTEXT}",
    )
    .unwrap();
    fs::remove_file(env.join("private-value")).unwrap();
    assert_error(root, &args, "GRAD_TEST_CONTEXT");
    assert!(!String::from_utf8_lossy(&invoke(root, &args).stderr).contains("private-value"));
}

#[test]
fn invalid_ignore_patterns_block_harbor_before_launch() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    fs::write(
        root.join("tasks/one/tests/.dockerignore"),
        "*.txt\n!keep[z-a].txt\n",
    )
    .unwrap();
    for mode in ["--plan", "--wait"] {
        assert_error(
            root,
            &["eval", "--models", "base", "--benchmark", ".", mode],
            ".dockerignore pattern on line 2",
        );
    }
}

#[cfg(unix)]
#[test]
fn executable_bit_changes_affect_benchmarks_and_forked_papers() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let helper = root.join("tasks/one/tests/helper");
    fs::write(&helper, "exit 0").unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let first = digest();
    fs::set_permissions(&helper, fs::Permissions::from_mode(0o755)).unwrap();
    assert_ne!(first, digest());

    let home = fork_dr_grpo();
    let paper = home.path().join("dr-grpo");
    let train = paper.join("train.py");
    let before = run(&paper, &["train", "--plan"]);
    let bits = fs::metadata(&train).unwrap().permissions().mode() ^ 0o100;
    fs::set_permissions(&train, fs::Permissions::from_mode(bits)).unwrap();
    let after = run(&paper, &["train", "--plan"]);
    assert_eq!(before["input_sha256"], after["input_sha256"]);
    assert_ne!(before["input_execute_bits"], after["input_execute_bits"]);
}

#[test]
fn compose_build_only_skips_caches_excluded_by_the_project() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    let manifest = env.join("compose.yaml");
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    fs::write(&manifest, "services:\n  main:\n    build: ..").unwrap();
    fs::write(task.join("Dockerfile"), "FROM scratch").unwrap();
    fs::create_dir(task.join("fixtures")).unwrap();
    let input = task.join("fixtures/input");
    fs::write(&input, "first").unwrap();
    fs::write(
        task.join(".dockerignore"),
        "ignored.txt\n**/.git\n**/.venv\n**/__pycache__",
    )
    .unwrap();
    let initial = digest();
    fs::write(task.join("ignored.txt"), "ignored").unwrap();
    for name in [".git", ".venv", "__pycache__"] {
        fs::create_dir(env.join(name)).unwrap();
        fs::write(env.join(name).join("cache"), "ignored").unwrap();
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(std::env::current_exe().unwrap(), env.join(".venv/python")).unwrap();
    assert_eq!(digest(), initial);
    fs::write(&input, "second").unwrap();
    assert_ne!(digest(), initial);
    fs::write(task.join(".dockerignore"), "ignored.txt").unwrap();
    for name in [".git", ".venv", "__pycache__"] {
        let before = digest();
        fs::write(env.join(name).join("cache"), "now exposed by COPY").unwrap();
        assert_ne!(digest(), before);
    }

    fs::write(&manifest, "services:\n  main:\n    build:\n      context: ../../shared\n      dockerfile: ../one/Dockerfile").unwrap();
    let shared = root.join("tasks/shared");
    fs::create_dir(&shared).unwrap();
    fs::write(shared.join("data"), "original").unwrap();
    let before = digest();
    fs::write(shared.join("data"), "changed").unwrap();
    let changed = digest();
    assert_ne!(before, changed);
    fs::write(task.join("Dockerfile"), "FROM alpine").unwrap();
    assert_ne!(changed, digest());
    fs::write(&manifest, "services:\n  main:\n    build: ../../..").unwrap();
    assert_error(root, &args, "outside the task suite");
    fs::write(
        &manifest,
        "services:\n  main:\n    image: alpine\n    volumes: ['../fixtures:/input']",
    )
    .unwrap();
    assert_error(root, &args, "relative Compose mount");
}

#[test]
fn harbor_eval_requires_manifest_even_with_a_valid_sandbox() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let tasks = root.join("tasks");
    for name in ["one", "two"] {
        fs::remove_dir_all(tasks.join(name)).unwrap();
    }
    fs::create_dir(tasks.join("tests")).unwrap();
    fs::write(tasks.join("instruction.md"), "Fix me").unwrap();
    fs::write(tasks.join("tests/test.sh"), "exit 1").unwrap();
    fs::write(tasks.join("Dockerfile"), "FROM scratch").unwrap();
    assert_error(
        root,
        &["eval", "--models", "base", "--benchmark", ".", "--plan"],
        "needs task.toml",
    );
}

#[cfg(unix)]
#[test]
fn verifier_links_to_generated_files_are_hashed_and_confined() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let tests = root.join("tasks/one/tests");
    let link = tests.join("out");
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let before = digest();
    symlink("results/out.txt", &link).unwrap();
    let generated = digest();
    assert_ne!(generated, before);
    fs::remove_file(&link).unwrap();
    symlink("results/other.txt", &link).unwrap();
    assert_ne!(digest(), generated);
    fs::remove_file(&link).unwrap();
    symlink("results/../../escaped", &link).unwrap();
    assert_error(root, &args, "links outside");
    fs::remove_file(&link).unwrap();
    symlink("out", &link).unwrap();
    assert_error(root, &args, "Cannot resolve");
}

#[test]
fn paper_compose_inputs_use_checkout_paths_and_track_task_settings() {
    let home = fork_dr_grpo();
    let root = home.path().join("dr-grpo");
    let task = root.join("environments/math-reasoning");
    let env = task.join("environment");
    fs::create_dir_all(&env).unwrap();
    fs::create_dir_all(task.join("tests")).unwrap();
    fs::write(task.join("task.toml"), "schema_version='1.4'").unwrap();
    fs::write(task.join("instruction.md"), "Fix me").unwrap();
    fs::write(task.join("tests/test.sh"), "exit 1").unwrap();
    fs::write(env.join("Dockerfile"), "FROM scratch").unwrap();
    fs::write(
        env.join("compose.yaml"),
        r#"services:
  main:
    build: .
    env_file:
      - path: ../settings.env
      - path: ../optional.env
        required: false
"#,
    )
    .unwrap();
    fs::write(task.join("settings.env"), "MODE=one").unwrap();
    let inputs = || run(&root, &["train", "--plan"])["input_sha256"].take();
    let first = inputs();
    assert!(first["environments/math-reasoning/environment/Dockerfile"].is_string());
    let key = "environments/math-reasoning/settings.env";
    assert!(first[key].is_string());
    fs::write(task.join("settings.env"), "MODE=two").unwrap();
    assert_ne!(first[key], inputs()[key]);
}

#[cfg(unix)]
#[test]
fn harbor_archive_exclusions_apply_before_link_validation() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let tests = root.join("tasks/one/tests");
    let ignore = tests.join(".dockerignore");
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    fs::write(&ignore, ".venv\n**/*.tmp\n").unwrap();
    let expected = digest();
    symlink("../../../missing", tests.join(".venv")).unwrap();
    symlink("../../../missing", tests.join("cache.tmp")).unwrap();
    symlink("../../../missing", tests.join("unused.pem")).unwrap();
    assert_eq!(expected, digest());
    fs::write(&ignore, ".venv\n**/*.tmp\n!cache.tmp\n").unwrap();
    assert_error(root, &args, "cache.tmp");
    fs::write(&ignore, ".venv/\n**/*.tmp\n").unwrap();
    assert_error(root, &args, ".venv");
}

#[cfg(unix)]
#[test]
fn verifier_checks_directory_links_before_dockerignore_but_after_default_skips() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let tests = root.join("tasks/one/tests");
    let link = tests.join("fixtures");
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    fs::create_dir(tests.join("data")).unwrap();
    fs::write(tests.join(".dockerignore"), "fixtures/\nignored.txt\n").unwrap();
    let initial = digest();
    symlink("../environment", tests.join(".venv")).unwrap();
    symlink("../task.toml", tests.join("ignored.txt")).unwrap();
    symlink("data", &link).unwrap();
    assert_eq!(digest(), initial);
    fs::remove_file(&link).unwrap();
    symlink("../environment", &link).unwrap();
    assert_error(root, &args, "tests/fixtures links outside");
    let mut wait = args;
    wait[5] = "--wait";
    assert_error(root, &wait, "tests/fixtures links outside");
}

#[test]
fn harbor_plan_counts_local_tasks_before_auth_or_execution() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    harbor_suite(path);
    let args = [
        "eval",
        "--models",
        "base",
        "--benchmark",
        ".",
        "--plan",
        "--limit",
        "1",
    ];
    let result = run(path, &args);
    assert_eq!(result["tasks"], 1);
    assert_eq!(result["harbor"]["max_turns"], 8);
    assert_eq!(result["sampler_max_cost_usd"], 1.5);
    assert_eq!(result["harbor"]["tools"], "bash");
    let digest = &result["harbor"]["tasks_sha256"];
    assert_eq!(digest.as_str().unwrap().len(), 64);
    let config = fs::read_to_string(path.join("benchmark.toml")).unwrap();
    fs::write(
        path.join("benchmark.toml"),
        format!("{config}\nharbor_tools='coding'"),
    )
    .unwrap();
    let coding = run(path, &args);
    assert_eq!(coding["harbor"]["tools"], "coding");
    assert_eq!(&coding["harbor"]["tasks_sha256"], digest);
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let task = path.join("tasks/one");
        let fixtures = task.join("tests/fixtures");
        fs::create_dir(task.join("tests/data")).unwrap();
        symlink("data", &fixtures).unwrap();
        assert_error(path, &args, "tests/fixtures");
        let mut wait = args;
        wait[5] = "--wait";
        assert_error(path, &wait, "tests/fixtures");
        fs::remove_file(fixtures).unwrap();
        let venv = task.join("tests/.venv");
        symlink("../../../missing", &venv).unwrap();
        assert_error(path, &args, "tests/.venv");
        assert_error(path, &wait, "tests/.venv");
        fs::remove_file(&venv).unwrap();
        symlink("data", &venv).unwrap();
        symlink("missing", task.join(".git")).unwrap();
        assert_eq!(&run(path, &args)["harbor"]["tasks_sha256"], digest);

        let env = task.join("environment");
        let file = env.join("Dockerfile");
        let shared = path.join("shared");
        fs::rename(&env, &shared).unwrap();
        fs::create_dir(&env).unwrap();
        symlink("../../../shared/Dockerfile", &file).unwrap();
        assert_error(path, &args, "build context");
        fs::remove_file(&file).unwrap();
        fs::remove_dir(&env).unwrap();
        symlink("../../shared", &env).unwrap();
        assert_eq!(&run(path, &args)["harbor"]["tasks_sha256"], digest);
        let copied = shared.join("copied.txt");
        fs::write(&copied, "one").unwrap();
        let before = run(path, &args);
        fs::write(&copied, "two").unwrap();
        assert_ne!(
            run(path, &args)["harbor"]["tasks_sha256"],
            before["harbor"]["tasks_sha256"]
        );
        fs::remove_file(copied).unwrap();
        let cycle = env.join("cycle");
        symlink("..", &cycle).unwrap();
        assert_error(path, &args, "cycle");
        fs::remove_file(cycle).unwrap();
        let linked = path.join("linked-task");
        fs::rename(&task, &linked).unwrap();
        symlink("../linked-task", &task).unwrap();
        fs::remove_file(&env).unwrap();
        symlink("../shared", &env).unwrap();
        assert_eq!(&run(path, &args)["harbor"]["tasks_sha256"], digest);
    }
    fs::write(path.join("tasks/one/tests/test.sh"), "exit 0").unwrap();
    assert_ne!(&run(path, &args)["harbor"]["tasks_sha256"], digest);
    fs::remove_file(path.join("tasks/one/tests/test.sh")).unwrap();
    assert!(!invoke(path, &args).status.success());
}

#[test]
fn datasets_pull_without_auth_and_changes_invalidate_the_plan() {
    let source = source_repo();
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path();
    let root = home.join("dr-grpo");
    let src = source.path().to_str().unwrap();
    run(home, &["papers", "fork", "dr-grpo", "--source", src]);
    fs::create_dir(root.join("datasets")).unwrap();
    run(
        &root,
        &[
            "datasets",
            "pull",
            "grad/preferences",
            "--source",
            src,
            "--out",
            "datasets/preferences",
        ],
    );
    assert!(!root.join("datasets/preferences/grad.lock").exists());
    let path = root.join("paper.toml");
    let manifest = fs::read_to_string(&path).unwrap().replace(
        "environment = \"math-reasoning\"",
        "dataset = \"preferences\"",
    );
    fs::write(&path, &manifest).unwrap();
    fs::remove_dir_all(root.join("environments")).unwrap();
    let before = run(&root, &["train", "--plan"]);
    assert_eq!(before["environment_runtime"], "dataset");
    let records = "datasets/preferences/train.jsonl";
    assert!(before["input_sha256"][records].is_string());
    fs::write(root.join(records), "{}\n{}").unwrap();
    assert_ne!(
        before["input_sha256"][records],
        run(&root, &["train", "--plan"])["input_sha256"][records]
    );
    fs::write(&path, manifest.replace("dataset = \"preferences\"", "")).unwrap();
    assert!(!invoke(&root, &["train", "--plan"]).status.success());
}

#[test]
fn optional_library_extras_must_be_regular_files_to_be_copied() {
    let source = source_repo();
    let repo = source.path();
    let src = repo.to_str().unwrap();
    let asset = "docs/assets/optional.svg";
    let packer = "papers/_shared/pack_harbor.py";
    let env = repo.join("environments/math-reasoning");
    fs::write(env.join("task.toml"), "version='1.0'").unwrap();
    fs::write(
        repo.join("papers/dr-grpo/README.md"),
        format!("![Extra](../../{asset})"),
    )
    .unwrap();
    git(repo, &["add", "-A"]);
    let blob = git(repo, &["rev-parse", "HEAD:papers/dr-grpo/train.py"]);
    git(
        repo,
        &[
            "update-index",
            "--add",
            "--cacheinfo",
            "120000",
            &blob,
            asset,
        ],
    );
    commit(repo);
    let home = tempfile::tempdir().unwrap();
    let dir = home.path();
    run(dir, &["papers", "fork", "dr-grpo", "--source", src]);
    assert!(dir.join("dr-grpo/train.py").is_file());
    assert!(!dir.join("dr-grpo").join(asset).exists());

    let head = git(repo, &["rev-parse", "HEAD"]);
    git(
        repo,
        &[
            "update-index",
            "--add",
            "--cacheinfo",
            "160000",
            &head,
            packer,
        ],
    );
    commit(repo);
    run(
        dir,
        &["envs", "pull", "grad/math-reasoning", "--source", src],
    );
    assert!(dir.join("math-reasoning/tasks.jsonl").is_file());
    assert!(!dir.join("math-reasoning/pack_harbor.py").exists());
}

#[test]
fn paper_assets_preserve_nested_directories_and_readmes_are_optional() {
    let source = source_repo();
    let repo = source.path();
    let readme = repo.join("papers/dr-grpo/README.md");
    let asset = "docs/assets/diagrams/update.svg";
    fs::create_dir_all(repo.join("docs/assets/diagrams")).unwrap();
    fs::write(repo.join(asset), "<svg/>").unwrap();
    fs::write(&readme, format!("![Update](../../{asset})")).unwrap();
    git(repo, &["add", "-A"]);
    commit(repo);
    let home = tempfile::tempdir().unwrap();
    let args = [
        "papers",
        "fork",
        "dr-grpo",
        "--source",
        repo.to_str().unwrap(),
    ];
    run(home.path(), &args);
    assert_eq!(
        fs::read_to_string(home.path().join("dr-grpo").join(asset)).unwrap(),
        "<svg/>"
    );
    fs::remove_file(readme).unwrap();
    git(repo, &["add", "-A"]);
    commit(repo);
    let other = tempfile::tempdir().unwrap();
    run(other.path(), &args);
    assert!(other.path().join("dr-grpo/train.py").is_file());
}

#[test]
fn paper_plan_tracks_resolved_build_contexts_separately_from_file_bytes() {
    let source = source_repo();
    let repo = source.path();
    let task = repo.join("environments/math-reasoning");
    let env = task.join("environment");
    fs::create_dir_all(&env).unwrap();
    fs::create_dir_all(task.join("tests")).unwrap();
    fs::write(task.join("task.toml"), "schema_version='1.4'").unwrap();
    fs::write(task.join("instruction.md"), "Fix me").unwrap();
    fs::write(task.join("tests/test.sh"), "exit 1").unwrap();
    fs::write(env.join("Dockerfile"), "FROM scratch").unwrap();
    fs::write(
        env.join("compose.yaml"),
        r#"services:
  main:
    build:
      context: .
      additional_contexts:
        lib: ${GRAD_CONTEXT_REF:-service:lib_a}
  lib_a:
    build: .
  lib_b:
    build: .
"#,
    )
    .unwrap();
    git(repo, &["add", "environments"]);
    commit(repo);
    let home = tempfile::tempdir().unwrap();
    run(
        home.path(),
        &[
            "papers",
            "fork",
            "dr-grpo",
            "--source",
            repo.to_str().unwrap(),
        ],
    );
    let root = home.path().join("dr-grpo");
    let key = "environments/math-reasoning/environment/compose.yaml";
    let args = ["train", "--plan"];
    let first = run(&root, &args);
    assert!(first["compose_context_sha256"][key].is_string());
    let out = grad(&root)
        .env("GRAD_CONTEXT_REF", "service:lib_b")
        .arg("--json")
        .args(args)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(!String::from_utf8_lossy(&out.stdout).contains("service:lib_b"));
    let changed = serde_json::from_slice::<Value>(&out.stdout).unwrap()["data"].take();
    assert_eq!(changed["input_sha256"], first["input_sha256"]);
    assert_ne!(
        changed["compose_context_sha256"][key],
        first["compose_context_sha256"][key]
    );
    fs::write(root.join(key), "services:\n  main:\n    image: alpine").unwrap();
    assert_ne!(
        run(&root, &args)["input_sha256"][key],
        first["input_sha256"][key]
    );
}

#[test]
fn compose_nested_projects_can_share_files_and_reset_inherited_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let env = root.join("tasks/one/environment");
    fs::create_dir_all(env.join("services/.env")).unwrap();
    fs::create_dir(env.join(".env")).unwrap();
    fs::write(
        env.join("compose.yaml"),
        "include: [services/db.yaml]\nservices:\n  main:\n    image: alpine",
    )
    .unwrap();
    fs::write(
        env.join("common.yaml"),
        r#"services:
  base:
    image: alpine
    env_file: missing.env
    label_file: missing.labels
    volumes:
      - type: bind
        source: ./absent
        target: /data
        bind: {create_host_path: false}
"#,
    )
    .unwrap();
    fs::write(
        env.join("services/db.yaml"),
        r#"services:
  db:
    extends: {file: ../common.yaml, service: base}
    env_file: !reset []
    label_file: !override [labels]
    volumes: !override ["../shared:/data2"]
"#,
    )
    .unwrap();
    fs::write(env.join("services/labels"), "name=example").unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    let first = digest();
    fs::write(env.join("shared"), "edited").unwrap();
    assert_ne!(first, digest());
    let with_bind = digest();
    fs::write(env.join("services/labels"), "name=edited").unwrap();
    assert_ne!(with_bind, digest());
}

#[test]
fn limited_harbor_eval_only_requires_imports_for_selected_tasks() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    fs::write(
        task.join("task.toml"),
        "[metadata]\nname='zzz'\n[environment.env]\nGIT_SHA='abc'",
    )
    .unwrap();
    let env = task.join("environment");
    fs::write(
        env.join("compose.yaml"),
        "include: [other.yaml]\nservices:\n  main:\n    image: alpine",
    )
    .unwrap();
    fs::write(
        env.join("other.yaml"),
        "services:\n  other:\n    image: alpine",
    )
    .unwrap();
    let args = [
        "eval",
        "--models",
        "base",
        "--benchmark",
        ".",
        "--plan",
        "--limit",
        "1",
    ];
    let limited = run(root, &args);
    let all = run(root, &args[..6]);
    for key in ["requires_compose_imports", "requires_compose_env_filter"] {
        assert_eq!(limited["harbor"][key], false);
        assert_eq!(all["harbor"][key], true);
    }
}

#[cfg(unix)]
#[test]
fn harbor_selection_rejects_non_utf8_symlink_targets_before_json() {
    use std::os::unix::{ffi::OsStrExt, fs::symlink};

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let target = root.join(std::ffi::OsStr::from_bytes(b"pool-\xff"));
    let alias = root.join("tasks/one");
    fs::rename(&alias, &target).unwrap();
    symlink(&target, &alias).unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let result = invoke(root, &args);
    assert_eq!(result.status.code(), Some(2));
    let message = String::from_utf8_lossy(&result.stderr);
    assert!(
        message.contains("Use UTF-8 task paths") && message.contains("tasks/one"),
        "{message}"
    );
}

#[test]
fn harbor_selection_pins_ids_and_resolved_directories() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let args = [
        "eval",
        "--models",
        "base",
        "--benchmark",
        ".",
        "--plan",
        "--limit",
        "1",
    ];
    let select = || run(root, &args)["harbor"]["selection"][0].take();
    let two = root.join("tasks/two");
    fs::write(two.join("task.toml"), "[metadata]\nname=1").unwrap();
    let selected = select();
    assert_eq!(selected["name"], "1");
    assert_eq!(
        selected["path"],
        serde_json::json!(two.canonicalize().unwrap())
    );
    assert_eq!(selected["manifest_sha256"].as_str().unwrap().len(), 64);
    for value in [
        "2024-01-01",
        "[\n'x',\n]",
        "{ x = 1 }",
        "1e16",
        "1e-5",
        "nan",
    ] {
        fs::write(two.join("task.toml"), format!("[metadata]\nname={value}")).unwrap();
        let suite = run(root, &args[..6]);
        let task = suite["harbor"]["selection"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["path"] == serde_json::json!(two.canonicalize().unwrap()))
            .unwrap();
        assert_ne!(task["name"], "two", "{value}");
        assert_ne!(task["manifest_sha256"], selected["manifest_sha256"]);
    }
    fs::write(two.join("task.toml"), "[metadata]\nname=1\nname=2").unwrap();
    assert_error(root, &args, "line 3: duplicate key");
    fs::write(two.join("task.toml"), "[metadata]\nname='   '").unwrap();
    assert_eq!(select()["name"], "   ");
    fs::write(two.join("task.toml"), "[metadata]\nname='one'").unwrap();
    assert_eq!(
        select()["path"],
        serde_json::json!(root.join("tasks/one").canonicalize().unwrap())
    );
    assert_error(root, &args[..6], "Duplicate Harbor task name");
    #[cfg(unix)]
    {
        fs::write(two.join("task.toml"), "schema_version='1.4'").unwrap();
        fs::rename(root.join("tasks/one"), root.join("zzz")).unwrap();
        std::os::unix::fs::symlink("../zzz", root.join("tasks/one")).unwrap();
        assert_eq!(select()["name"], "two");
    }
}

#[test]
fn compose_environment_files_use_task_and_parent_overrides_and_exact_hints() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    harbor_suite(root);
    let task = root.join("tasks/one");
    let env = task.join("environment");
    let worker = env.join("worker");
    for name in ["task", "parent", "first", "$GRAD_BASE_DIR"] {
        fs::create_dir_all(worker.join(name)).unwrap();
    }
    fs::write(env.join("compose.yaml"), "include:\n  - path: worker/extra.yaml\n    env_file: [first.env, last.env]\nservices:\n  main:\n    image: alpine").unwrap();
    fs::write(
        worker.join("extra.yaml"),
        r#"services:
  db:
    build: ${GRAD_WORKER_CTX}
  fixed:
    build: ${GRAD_LITERAL}
"#,
    )
    .unwrap();
    fs::write(env.join("first.env"), "GRAD_BASE_DIR=first").unwrap();
    fs::write(
        env.join("last.env"),
        "GRAD_WORKER_CTX=\"$GRAD_BASE_DIR\"\nGRAD_LITERAL='$GRAD_BASE_DIR'",
    )
    .unwrap();
    fs::write(env.join(".env"), "GRAD_BASE_DIR=parent").unwrap();
    let args = ["eval", "--models", "base", "--benchmark", ".", "--plan"];
    let digest = || run(root, &args)["harbor"]["tasks_sha256"].take();
    assert_eq!(
        run(root, &args)["harbor"]["compose_path_variables"],
        serde_json::json!(["GRAD_BASE_DIR", "GRAD_LITERAL", "GRAD_WORKER_CTX"])
    );
    let initial = digest();
    fs::write(worker.join("parent/item"), "edited").unwrap();
    assert_ne!(initial, digest());
    fs::write(
        task.join("task.toml"),
        "[environment.env]\nGRAD_BASE_DIR='task'",
    )
    .unwrap();
    let selected = digest();
    fs::write(worker.join("task/item"), "edited").unwrap();
    assert_ne!(selected, digest());
    let literal = digest();
    fs::write(worker.join("$GRAD_BASE_DIR/item"), "edited").unwrap();
    assert_ne!(literal, digest());
    fs::write(
        env.join("last.env"),
        "GRAD_WORKER_CTX=${GRAD_BASE_DIR}/missing",
    )
    .unwrap();
    assert_error(
        root,
        &args,
        "Check Compose path variables: GRAD_BASE_DIR, GRAD_WORKER_CTX",
    );
    fs::write(
        env.join("last.env"),
        "GRAD_WORKER_CTX=${GRAD_MISSING:?sensitive}",
    )
    .unwrap();
    assert_error(root, &args, "GRAD_WORKER_CTX: Set GRAD_MISSING");
    fs::write(env.join("last.env"), "GRAD_WORKER_CTX=${GRAD_MISSING").unwrap();
    assert_error(
        root,
        &args,
        "GRAD_WORKER_CTX: Unclosed Compose path variable",
    );
    fs::write(env.join("compose.yaml"), "services:\n  main:\n    image: alpine\n    volumes: ['./src:${DIR:-/dir}']\n  worker:\n    build: ${GRAD_BASE_DIR}/missing").unwrap();
    let output = invoke(root, &args);
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        error.contains("Check Compose path variables: GRAD_BASE_DIR"),
        "{error}"
    );
    assert!(!error.contains("task/missing"));
}
