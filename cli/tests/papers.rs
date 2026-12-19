//! A real offline checkout, with the current repository as the Git source.
use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn invoke(dir: &Path, args: &[&str]) -> Output {
    Command::new(assert_cmd::cargo::cargo_bin!("grad"))
        .current_dir(dir)
        .env("XDG_CONFIG_HOME", dir)
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env("GRAD_PYTHON", "/missing")
        .env_remove("GRADIATED_API_KEY")
        .env_remove("GRADIATED_PROFILE")
        .arg("--json")
        .args(args)
        .output()
        .unwrap()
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

#[test]
fn every_paper_forks_and_plans_without_credentials_or_python() {
    let home = tempfile::tempdir().unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_str()
        .unwrap();
    let list = run(home.path(), &["papers", "list", "--source", source]);
    let papers = list["papers"].as_array().unwrap();
    assert!(papers.len() >= 10);
    for paper in papers {
        let slug = paper["name"].as_str().unwrap();
        let args = ["papers", "fork", slug, "--source", source];
        let result = run(home.path(), &args);
        assert_eq!(result["paper"], *paper);
        let root = home.path().join(slug);
        let lock: Value =
            serde_json::from_slice(&fs::read(root.join("grad.lock")).unwrap()).unwrap();
        assert_eq!(lock["revision"], result["revision"]);
        assert_eq!(result["revision"], list["revision"]);
        assert!(lock["files"]["train.py"].is_string());
        assert!(root.join("check.py").is_file());
        assert!(root.join("requirements.txt").is_file());
        if slug == "dr-grpo" {
            let managed = invoke(&root, &["runs", "create"]);
            assert!(!managed.status.success());
            let err = String::from_utf8_lossy(&managed.stderr);
            assert!(err.contains("missing --dataset"), "{err}");
        }
        assert!(root.join("docs/assets/fork-with-grad.svg").is_file());
        let plan = run(&root, &["train", "--plan"]);
        assert_eq!(plan["paper"], *paper);
        assert_eq!(plan["revision"], lock["revision"]);
        assert_eq!(plan["changed_files"], serde_json::json!([]));
        assert_eq!(plan["input_sha256"]["train.py"], lock["files"]["train.py"]);
        assert_eq!(
            run(&root, &["train", "--local", "--plan"])["target"],
            "local"
        );
        fs::write(root.join("train.py"), "local edits").unwrap();
        let edited = run(&root, &["train", "--plan"]);
        assert_eq!(edited["changed_files"], serde_json::json!(["train.py"]));
        assert_ne!(
            edited["input_sha256"]["train.py"],
            lock["files"]["train.py"]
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
fn independent_pulls_do_not_require_a_paper() {
    let home = tempfile::tempdir().unwrap();
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_str()
        .unwrap();
    for (kind, name, file) in [
        ("envs", "grad/math-reasoning", "environment.py"),
        ("benchmarks", "grad/gsm8k", "benchmark.toml"),
    ] {
        run(
            home.path(),
            &[kind, "pull", name, "--source", source, "--out", kind],
        );
        assert!(home.path().join(kind).join(file).is_file());
    }
    for slug in ["../bad", "missing", "grad/../a"] {
        assert!(
            !invoke(home.path(), &["papers", "fork", slug, "--source", source])
                .status
                .success()
        );
    }
}
