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

fn fixture(link: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path();
    git(repo, &["init", "-q"]);
    for (name, contents) in [
        (
            "papers/example/train.py",
            "raise RuntimeError('do not run while forking')",
        ),
        ("papers/legacy/train.py", "pass"),
        ("papers/legacy/paper.toml", ""),
        ("papers/example/paper.toml", "# optional metadata"),
        ("papers/example/runtime/__init__.py", ""),
        ("benchmarks/math/benchmark.py", "import grad"),
        ("environments/math/task.toml", "version='1.0'"),
        ("datasets/math/train.jsonl", "original"),
        ("papers/example/data", link),
    ] {
        let path = repo.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
    }
    git(repo, &["add", "."]);
    let id = git(repo, &["hash-object", "-w", "papers/example/data"]);
    git(
        repo,
        &[
            "update-index",
            "--cacheinfo",
            &format!("120000,{id},papers/example/data"),
        ],
    );
    commit(repo);
    dir
}

#[test]
fn github_fork_resolves_a_tag_and_shared_inputs_without_checking_out_the_repo() {
    let repo = fixture("../../datasets/math");
    git(repo.path(), &["tag", "published"]);
    let revision = git(repo.path(), &["rev-parse", "HEAD"]);
    fs::write(
        repo.path().join("datasets/math/train.jsonl"),
        "later revision",
    )
    .unwrap();
    git(repo.path(), &["add", "datasets"]);
    commit(repo.path());
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let output = grad(root)
        .env("GIT_CONFIG_COUNT", "1")
        .env(
            "GIT_CONFIG_KEY_0",
            format!("url.{}.insteadOf", repo.path().display()),
        )
        .env("GIT_CONFIG_VALUE_0", "https://github.com/org/research.git")
        .env("GIT_ALLOW_PROTOCOL", "file")
        .args([
            "--json",
            "fork",
            "github.com/org/research",
            "--path",
            "papers/example",
            "--ref",
            "published",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["data"]["revision"], revision);
    assert_eq!(
        fs::read_to_string(root.join("example/data/train.jsonl")).unwrap(),
        "original"
    );
    assert!(root.join("example/.grad/source.json").is_file());
    assert!(!root.join("example/.git").exists());
    assert!(!root.join("example/papers").exists());
    assert_error(
        root,
        &["fork", "github.com/org/research", "--path", "../escape"],
        "relative Git directory",
    );
    assert_error(
        root,
        &["fork", "github.com/org/research", "--ref", "--upload-pack"],
        "unexpected argument",
    );
}

#[test]
fn public_list_uses_cached_names_without_git() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("grad")).unwrap();
    fs::write(
        root.join("grad/openfrontier-papers.json"),
        r#"{"revision":"abc","names":["example"]}"#,
    )
    .unwrap();
    let result = grad(root)
        .env("XDG_CACHE_HOME", root)
        .env("PATH", "")
        .args(["--json", "papers", "list"])
        .output()
        .unwrap();
    assert!(result.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&result.stdout).unwrap()["data"]["papers"][0]["name"],
        "example"
    );
}

#[test]
fn fork_materializes_only_selected_committed_files() {
    let repo = fixture("../../datasets/math");
    fs::write(repo.path().join("datasets/math/train.jsonl"), "uncommitted").unwrap();
    let source = repo.path().to_str().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let list = run(root, &["papers", "list", "--source", source]);
    assert_eq!(list["papers"].as_array().unwrap().len(), 1);
    assert_eq!(list["papers"][0]["name"], "example");
    assert_error(
        root,
        &["fork", "openfrontier/legacy", "--source", source],
        "old paper driver",
    );
    let args = ["fork", "openfrontier/example", "--source", source];
    let data = run(root, &args);
    assert_eq!(data["next"], "grad run train.py --check");
    assert_eq!(data["revision"], git(repo.path(), &["rev-parse", "HEAD"]));
    assert_error(root, &args, "already exists");
    let path = root.join("example/data");
    assert!(!path.is_symlink());
    assert_eq!(
        fs::read_to_string(path.join("train.jsonl")).unwrap(),
        "original"
    );
    assert!(!root.join("example/environments").exists());
    for (kind, file) in [
        ("datasets", "train.jsonl"),
        ("benchmarks", "benchmark.py"),
        ("envs", "task.toml"),
    ] {
        run(
            root,
            &[
                kind,
                "pull",
                "openfrontier/math",
                "--out",
                kind,
                "--source",
                source,
            ],
        );
        assert!(root.join(kind).join(file).is_file());
    }
}

#[test]
fn invalid_links_never_leave_partial_projects() {
    for link in [
        "../../../datasets/math",
        "/tmp/x",
        "../../datasets/missing",
        "../example",
    ] {
        let repo = fixture(link);
        let dir = tempfile::tempdir().unwrap();
        assert_error(
            dir.path(),
            &[
                "papers",
                "fork",
                "example",
                "--source",
                repo.path().to_str().unwrap(),
            ],
            "Unsupported symlink",
        );
        assert!(!dir.path().join("example").exists());
    }
}

#[test]
fn fork_every_listed_project() {
    let source = std::env::var("OPENFRONTIER_TEST_REPO").ok();
    let repo = fixture("../../datasets/math");
    let src = source
        .as_deref()
        .unwrap_or_else(|| repo.path().to_str().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let data = run(root, &["papers", "list", "--source", src]);
    let names = data["papers"].as_array().unwrap();
    assert!(!names.is_empty());
    for paper in names {
        let name = paper["name"].as_str().unwrap();
        run(root, &["papers", "fork", name, "--source", src]);
        assert!(root.join(name).join("train.py").is_file());
    }
}

#[test]
fn run_forwards_options_working_directory_and_exit_status() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("nested")).unwrap();
    fs::write(
        root.join("nested/sample.py"),
        "import sys, os\nprint(os.path.basename(os.getcwd()), *sys.argv[1:])\nsys.exit(24)",
    )
    .unwrap();
    let out = grad(root)
        .env("GRAD_PYTHON", "python3")
        .args([
            "run",
            "nested/sample.py",
            "--help",
            "--json",
            "--profile",
            "my profile",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(24), "{out:?}");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        format!(
            "{} --help --json --profile my profile",
            root.file_name().unwrap().to_string_lossy()
        )
    );
    assert_error(root, &["run", "view", "example"], "grad runs");
    assert!(!invoke(root, &["execute", "nested/sample.py"])
        .status
        .success());
}

#[cfg(unix)]
#[test]
fn run_selects_the_scripts_dependencies() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("uv"), "#!/bin/sh\necho \"$@\"\n").unwrap();
    fs::set_permissions(root.join("uv"), fs::Permissions::from_mode(0o755)).unwrap();
    fs::create_dir(root.join("nested")).unwrap();
    let script = root.join("nested/sample.py");
    fs::write(&script, "pass").unwrap();
    let invoke = || {
        let out = grad(root)
            .env_remove("GRAD_PYTHON")
            .env_remove("VIRTUAL_ENV")
            .env("PATH", root)
            .args(["run", "nested/sample.py"])
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    fs::write(root.join("nested/uv.toml"), "").unwrap();
    fs::write(root.join("nested/.python-version"), "3.12").unwrap();
    let selected = format!("--project {} python", root.join("nested").display());
    assert!(invoke().starts_with(&format!("run --no-project {selected} ")));
    let active = root.join("active");
    fs::create_dir_all(active.join("bin")).unwrap();
    let interpreter = active.join("bin/python");
    fs::write(&interpreter, "#!/bin/sh\necho active\n").unwrap();
    fs::set_permissions(&interpreter, fs::Permissions::from_mode(0o755)).unwrap();
    let out = grad(root)
        .env_remove("GRAD_PYTHON")
        .env("VIRTUAL_ENV", active)
        .env("PATH", root)
        .args(["run", "nested/sample.py"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(out.stdout, b"active\n");
    fs::write(root.join("requirements.txt"), "").unwrap();
    let parent = invoke();
    assert!(parent.starts_with("run --no-project --with-requirements "));
    assert!(parent.contains(&selected));
    fs::create_dir_all(root.join("nested/.venv/bin")).unwrap();
    let local = root.join("nested/.venv/bin/python");
    fs::write(&local, "#!/bin/sh\necho local\n").unwrap();
    fs::set_permissions(&local, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(invoke().trim(), "local");
    fs::write(root.join("nested/requirements.txt"), "").unwrap();
    let requirements = invoke();
    assert!(requirements.starts_with("run --no-project --with-requirements "));
    assert!(requirements.contains(&selected));
    fs::write(root.join("nested/pyproject.toml"), "").unwrap();
    assert!(invoke().starts_with("run --project "));
    fs::write(script, "# /// script\n# dependencies = []\n# ///").unwrap();
    assert!(invoke().starts_with("run --script "));
}

#[cfg(unix)]
#[test]
fn run_honors_nested_interpreter_pin_with_real_uv() {
    if Command::new("uv").arg("--version").output().is_err() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir(root.join("nested")).unwrap();
    fs::write(root.join("nested/sample.py"), "pass").unwrap();
    fs::write(root.join("nested/uv.toml"), "").unwrap();
    // An unavailable interpreter must fail offline, even if a system Python exists.
    fs::write(root.join("nested/.python-version"), "3.76").unwrap();
    for parent_requirements in [false, true] {
        if parent_requirements {
            fs::write(root.join("requirements.txt"), "").unwrap();
        }
        let out = grad(root)
            .env_remove("GRAD_PYTHON")
            .env_remove("VIRTUAL_ENV")
            .env_remove("UV_PYTHON")
            .env("UV_OFFLINE", "1")
            .env("UV_PYTHON_DOWNLOADS", "never")
            .args(["run", "nested/sample.py"])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{out:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("3.76"),
            "{out:?}"
        );
    }
}

#[test]
fn projects_are_inspectable_across_git_revisions_without_login_or_execution() {
    use sha2::{Digest, Sha256};
    let temp = tempfile::tempdir().unwrap();
    let repo = temp.path();
    git(repo, &["init", "-q", "-b", "main"]);
    for slug in ["reasoning", "student"] {
        let root = repo.join(slug);
        fs::create_dir(&root).unwrap();
        fs::write(
            root.join("grad.toml"),
            format!("[project]\nname = \"{slug}\"\n"),
        )
        .unwrap();
        fs::write(root.join("train.py"), "raise AssertionError()").unwrap();
    }
    let project = repo.join("reasoning");
    let run_dir = project.join("runs/baseline");
    fs::create_dir_all(&run_dir).unwrap();
    for (name, reward) in [("before", 0.3), ("after", 0.7)] {
        let line = serde_json::json!({"step":1,"metrics":{"reward":reward}}).to_string();
        let digest = hex::encode(Sha256::digest(&line));
        fs::write(run_dir.join("metrics.jsonl"), line).unwrap();
        fs::write(
            run_dir.join("run.json"),
            serde_json::json!({
                "version":1,"id":name,"name":"baseline","metrics_sha256":digest,"step":1,
                "checkpoints":[], "status":"completed"
            })
            .to_string(),
        )
        .unwrap();
        git(repo, &["add", "."]);
        commit(repo);
        if name == "before" {
            git(repo, &["branch", "prior"]);
        }
    }
    assert_eq!(
        run(repo, &["projects", "list", "--local"])["data"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        run(&project, &["runs", "list", "."])["data"][0]["id"],
        "after"
    );
    let comparison = run(
        &project,
        &["runs", "compare", "prior:baseline", "HEAD:baseline"],
    );
    assert!(comparison.to_string().contains("before"));
    assert_eq!(run(&project, &["status"])["runs"], 1);
    fs::write(run_dir.join("metrics.jsonl"), "changed").unwrap();
    // Discovery counts records without decoding their history.
    assert_eq!(
        run(&project, &["projects", "list", "--local"])["data"][0]["run_count"],
        1
    );
    assert_error(&project, &["runs", "list", "."], "digest");
    assert!(!project.join(".grad").exists());
}

#[test]
fn fork_exported_source_and_state_offline_after_the_checkout_moves() {
    use sha2::{Digest, Sha256};
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    git(root, &["init", "-q", "-b", "main"]);
    let record = root.join("runs/baseline");
    fs::create_dir_all(record.join("source/src")).unwrap();
    let original = "group_size = 4\nraise AssertionError()\n";
    let metrics = r#"{"step":32,"metrics":{"reward":0.5}}"#;
    let digest = |data: &str| hex::encode(Sha256::digest(data));
    fs::write(record.join("source/src/train.py"), original).unwrap();
    fs::write(record.join("source/private.txt"), "not recorded").unwrap();
    fs::write(record.join("metrics.jsonl"), metrics).unwrap();
    fs::write(record.join("run.json"), serde_json::json!({
        "version":1,"id":"trn_parent","model":"tiny","metrics_sha256":digest(metrics),
        "checkpoints":[{"step":32,"id":"ckpt_a","format":"trainer_state","cursor":38,
             "capability":"reference","driver":"fixture","sha256":"a".repeat(64),"size_bytes":10}],
        "launch":{"script":"src/train.py","revision":"b".repeat(40),"variant":"chosen",
                  "files":{"src/train.py":digest(original)},"settings":{"steps":100}}
    }).to_string()).unwrap();
    git(root, &["add", "runs"]);
    commit(root);
    fs::create_dir(root.join("src")).unwrap();
    fs::write(root.join("src/train.py"), "group_size = 8").unwrap();
    git(root, &["add", "src"]);
    commit(root);
    let args = ["fork", ".", "--run", "baseline", "--out", "copy"];
    run(root, &args);
    assert_eq!(
        fs::read_to_string(root.join("copy/src/train.py")).unwrap(),
        original
    );
    assert!(!root.join("copy/.grad/fork.json").exists());
    assert!(!root.join("copy/private.txt").exists());
    assert_error(
        root,
        &[
            "fork", ".", "--run", "baseline", "--step", "31", "--out", "child",
        ],
        "checkpoint",
    );
    run(
        root,
        &[
            "fork",
            ".",
            "--run",
            "trn_parent",
            "--step",
            "32",
            "--out",
            "child",
        ],
    );
    let state: Value =
        serde_json::from_slice(&fs::read(root.join("child/.grad/fork.json")).unwrap()).unwrap();
    assert_eq!(state["parent_id"], "trn_parent");
    assert_eq!(state["resource"]["id"], "ckpt_a");
    assert_eq!(state["settings"]["model"], "tiny");
    assert_eq!(state["cursor"], 38);
    assert_eq!(state["variant"], "chosen");
    assert!(!root.join("child/.grad/project.json").exists());
    fs::write(record.join("source/src/train.py"), "changed").unwrap();
    assert_error(
        root,
        &["fork", ".", "--run", "baseline", "--out", "bad"],
        "digest",
    );
    assert!(!root.join("bad").exists());
    #[cfg(unix)]
    {
        fs::remove_dir_all(record.join("source/src")).unwrap();
        std::os::unix::fs::symlink(root.join("copy/src"), record.join("source/src")).unwrap();
        assert_error(
            root,
            &["fork", ".", "--run", "baseline", "--out", "linked"],
            "Linked",
        );
        assert!(!root.join("linked").exists());
    }
}
