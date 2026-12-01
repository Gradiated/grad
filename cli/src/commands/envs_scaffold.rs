//! `grad envs init` (templates + `--from <dir>` auto-detection) and
//! `grad envs from-git` (leak-free Git commit/PR to Harbor task generator).

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

use super::envs::{slug_from_source, validate_slug, write_file};
use super::envs_verify::TempEnvDir;
use super::Ctx;
use crate::cli::{EnvFromGitArgs, EnvInitArgs};
use crate::output::{CliError, CliResult, EXIT_ERROR};

const COMPOSE_CANDIDATES: [&str; 4] = [
    "docker-compose.yaml",
    "docker-compose.yml",
    "compose.yaml",
    "compose.yml",
];

const EXCLUDED_DIRS: [&str; 12] = [
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "target",
    "dist",
    "build",
    ".next",
];

#[derive(Debug, Clone)]
struct DetectedStack {
    base_image: String,
    install_cmd: Option<String>,
    test_cmd: String,
    stack_label: String,
    has_compose: Option<PathBuf>,
    has_dockerfile: Option<PathBuf>,
    workdir: String,
}

/// Validate a relative monorepo `--subdir` path, rejecting traversal or absolute paths.
pub fn validate_subdir(raw: &str) -> CliResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CliError::usage("--subdir cannot be empty"));
    }
    if trimmed.contains('\0') || trimmed.contains('\\') {
        return Err(CliError::usage(format!(
            "invalid --subdir '{}': use forward-slash relative paths without backslashes or NUL bytes",
            raw
        )));
    }
    if trimmed.starts_with('/') || (trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':') {
        return Err(CliError::usage(format!(
            "invalid --subdir '{}': must be a relative path inside the repository",
            raw
        )));
    }
    let stripped = trimmed.trim_start_matches("./").trim_end_matches('/');
    if stripped.is_empty() {
        return Err(CliError::usage(format!(
            "invalid --subdir '{}': must point to a subdirectory",
            raw
        )));
    }
    let mut parts = Vec::new();
    for seg in stripped.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(CliError::usage(format!(
                "invalid --subdir '{}': path traversal segments ('.', '..', empty) are not allowed",
                raw
            )));
        }
        parts.push(seg);
    }
    Ok(parts.join("/"))
}

/// Validate a `--base-image` Docker image reference.
pub fn validate_base_image(raw: &str) -> CliResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err(CliError::usage(format!(
            "invalid --base-image '{}': must be a non-empty Docker image reference without whitespace",
            raw
        )));
    }
    Ok(trimmed.to_string())
}

/// Scaffold a Harbor task directory from a template or by inspecting an existing directory (`--from`).
pub fn init(ctx: &Ctx, a: EnvInitArgs) -> CliResult {
    let base_image = a
        .base_image
        .as_deref()
        .map(validate_base_image)
        .transpose()?;
    let subdir = a.subdir.as_deref().map(validate_subdir).transpose()?;
    if subdir.is_some() && a.from_dir.is_none() {
        return Err(CliError::usage(
            "--subdir can only be used together with `--from <dir>`",
        ));
    }

    let name = match (&a.name, &a.from_dir) {
        (Some(n), _) => {
            validate_slug(n)?;
            n.clone()
        }
        (None, Some(from_dir)) => {
            let target = match &subdir {
                Some(sub) => from_dir.join(sub),
                None => from_dir.clone(),
            };
            let canonical = std::fs::canonicalize(&target).unwrap_or(target);
            let raw = canonical
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "repo-task".into());
            let slug = slug_from_source(&raw);
            validate_slug(&slug)?;
            slug
        }
        (None, None) => {
            return Err(CliError::usage(
                "provide a task name (`grad envs init my-task`) or `--from <dir>`",
            ));
        }
    };

    let task_dir = a.dir.join(&name);
    if task_dir.exists() {
        return Err(CliError::usage(format!(
            "directory '{}' already exists",
            task_dir.display()
        )));
    }

    if let Some(from_dir) = a.from_dir {
        return init_from_dir(
            ctx,
            &name,
            &from_dir,
            &task_dir,
            a.compose,
            base_image.as_deref(),
            subdir.as_deref(),
        );
    }

    let template = a.template.as_deref().unwrap_or("minimal");
    init_template(
        ctx,
        &name,
        template,
        &task_dir,
        a.compose,
        base_image.as_deref(),
    )
}

fn init_template(
    ctx: &Ctx,
    name: &str,
    template: &str,
    task_dir: &Path,
    compose: bool,
    base_image: Option<&str>,
) -> CliResult {
    let task_toml = format!(
        "version = \"1.0\"\n\n[metadata]\nname = \"{}\"\n\n[agent]\ntimeout_sec = 600\n\n[verifier]\ntimeout_sec = 300\n\n[environment]\ncpus = 2\nmemory_mb = 2048\nallow_internet = false\nworkdir = \"/workspace\"\n",
        name
    );

    match template {
        "python-uv" => {
            let instruction_md = format!(
                "# {}\n\nFix `add(a, b)` in `/workspace/src/app/__init__.py` so that `pytest` passes.\n",
                name
            );
            let pyproject = "[project]\nname = \"grad-task\"\nversion = \"0.1.0\"\nrequires-python = \">=3.11\"\n\n[tool.pytest.ini_options]\npythonpath = [\"src\"]\n";
            let src_init = "def add(a: int, b: int) -> int:\n    return a - b\n";
            let test_app = "from app import add\n\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n    assert add(-1, 1) == 0\n";
            let img = base_image.unwrap_or("python:3.12-slim");
            let dockerfile = format!(
                "FROM {}\nRUN pip install --no-cache-dir uv pytest\nWORKDIR /workspace\nCOPY repo/ /workspace/\n",
                img
            );
            let solve_sh = "#!/usr/bin/env bash\nset -euo pipefail\ncat <<'EOF' > /workspace/src/app/__init__.py\ndef add(a: int, b: int) -> int:\n    return a + b\nEOF\n";
            let test_sh = "#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p /logs/verifier\ncd /workspace\nif pytest -q /tests/test_app.py; then\n  printf '{\"reward\": 1.0, \"scores\": {\"pytest\": 1.0}}\\n' > /logs/verifier/reward.json\nelse\n  printf '{\"reward\": 0.0, \"scores\": {\"pytest\": 0.0}}\\n' > /logs/verifier/reward.json\n  exit 1\nfi\n";

            write_file(&task_dir.join("task.toml"), &task_toml, false)?;
            write_file(&task_dir.join("instruction.md"), &instruction_md, false)?;
            write_file(&task_dir.join("environment/Dockerfile"), &dockerfile, false)?;
            write_file(
                &task_dir.join("environment/repo/pyproject.toml"),
                pyproject,
                false,
            )?;
            write_file(
                &task_dir.join("environment/repo/src/app/__init__.py"),
                src_init,
                false,
            )?;
            write_file(&task_dir.join("solution/solve.sh"), solve_sh, true)?;
            write_file(&task_dir.join("tests/test_app.py"), test_app, false)?;
            write_file(&task_dir.join("tests/test.sh"), test_sh, true)?;
        }
        "node-ts" => {
            let instruction_md = format!(
                "# {}\n\nFix `sum(values)` in `/workspace/src/index.mjs` so that the Node test suite passes.\n",
                name
            );
            let pkg_json = "{\n  \"name\": \"grad-task\",\n  \"version\": \"0.1.0\",\n  \"type\": \"module\",\n  \"scripts\": {\n    \"test\": \"node --test\"\n  }\n}\n";
            let tsconfig = "{\n  \"compilerOptions\": {\n    \"target\": \"ES2022\",\n    \"module\": \"NodeNext\",\n    \"strict\": true,\n    \"noEmit\": true\n  },\n  \"include\": [\"src\"]\n}\n";
            let src_index = "export const sum = (values) => {\n  return 0;\n};\n";
            let test_file = "import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport { sum } from '/workspace/src/index.mjs';\n\ntest('sum adds numbers', () => {\n  assert.equal(sum([1, 2, 3]), 6);\n  assert.equal(sum([]), 0);\n});\n";
            let img = base_image.unwrap_or("node:22-slim");
            let dockerfile = format!("FROM {}\nWORKDIR /workspace\nCOPY repo/ /workspace/\n", img);
            let solve_sh = "#!/usr/bin/env bash\nset -euo pipefail\ncat <<'EOF' > /workspace/src/index.mjs\nexport const sum = (values) => values.reduce((acc, n) => acc + n, 0);\nEOF\n";
            let test_sh = "#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p /logs/verifier\ncd /workspace\nif node --test /tests/index.test.mjs; then\n  printf '{\"reward\": 1.0, \"scores\": {\"node_test\": 1.0}}\\n' > /logs/verifier/reward.json\nelse\n  printf '{\"reward\": 0.0, \"scores\": {\"node_test\": 0.0}}\\n' > /logs/verifier/reward.json\n  exit 1\nfi\n";

            write_file(&task_dir.join("task.toml"), &task_toml, false)?;
            write_file(&task_dir.join("instruction.md"), &instruction_md, false)?;
            write_file(&task_dir.join("environment/Dockerfile"), &dockerfile, false)?;
            write_file(
                &task_dir.join("environment/repo/package.json"),
                pkg_json,
                false,
            )?;
            write_file(
                &task_dir.join("environment/repo/tsconfig.json"),
                tsconfig,
                false,
            )?;
            write_file(
                &task_dir.join("environment/repo/src/index.mjs"),
                src_index,
                false,
            )?;
            write_file(&task_dir.join("solution/solve.sh"), solve_sh, true)?;
            write_file(&task_dir.join("tests/index.test.mjs"), test_file, false)?;
            write_file(&task_dir.join("tests/test.sh"), test_sh, true)?;
        }
        _ => {
            let instruction_md = format!(
                "# {}\n\nImplement the required solution in `/workspace/app.py` so that `solve()` returns `42`.\n",
                name
            );
            let img = base_image.unwrap_or("python:3.12-slim");
            let dockerfile = format!(
                "FROM {}\nWORKDIR /workspace\nRUN printf 'def solve():\\n    return 0\\n' > /workspace/app.py\n",
                img
            );
            let solve_sh = "#!/usr/bin/env bash\nset -euo pipefail\nprintf 'def solve():\\n    return 42\\n' > /workspace/app.py\n";
            let test_sh = "#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p /logs/verifier\nif python3 -c 'import sys; sys.path.insert(0, \"/workspace\"); import app; assert app.solve() == 42'; then\n  printf '{\"reward\": 1.0}\\n' > /logs/verifier/reward.json\nelse\n  printf '{\"reward\": 0.0}\\n' > /logs/verifier/reward.json\n  exit 1\nfi\n";

            write_file(&task_dir.join("task.toml"), &task_toml, false)?;
            write_file(&task_dir.join("instruction.md"), &instruction_md, false)?;
            write_file(&task_dir.join("environment/Dockerfile"), &dockerfile, false)?;
            write_file(&task_dir.join("solution/solve.sh"), solve_sh, true)?;
            write_file(&task_dir.join("tests/test.sh"), test_sh, true)?;
        }
    }

    if compose {
        let compose_yaml = "services:\n  main:\n    build: .\n    command: [\"sleep\", \"infinity\"]\n    working_dir: /workspace\n";
        write_file(
            &task_dir.join("environment/docker-compose.yaml"),
            compose_yaml,
            false,
        )?;
    }

    let kind = if compose {
        format!("Harbor ({}, Compose)", template)
    } else {
        format!("Harbor ({})", template)
    };
    ctx.out.line(format!(
        "Created {} environment '{}' at {}",
        kind,
        name,
        task_dir.display()
    ));
    ctx.out.note(format!(
        "verify: grad envs verify {} --oracle --check-baseline",
        task_dir.display()
    ));
    ctx.out.note(format!(
        "push:   grad envs push {} --name {}",
        task_dir.display(),
        name
    ));
    ctx.out.done(&json!({
        "name": name,
        "path": task_dir,
        "template": template,
        "compose": compose,
    }))
}

fn init_from_dir(
    ctx: &Ctx,
    name: &str,
    from_dir: &Path,
    task_dir: &Path,
    compose_flag: bool,
    base_image: Option<&str>,
    subdir: Option<&str>,
) -> CliResult {
    if !from_dir.is_dir() {
        return Err(CliError::usage(format!(
            "--from directory '{}' does not exist or is not a directory",
            from_dir.display()
        )));
    }
    let repo_root = std::fs::canonicalize(from_dir).unwrap_or_else(|_| from_dir.to_path_buf());
    let src_root = if let Some(sub) = subdir {
        let joined = repo_root.join(sub);
        if !joined.is_dir() {
            return Err(CliError::usage(format!(
                "--subdir '{}' does not exist or is not a directory under '{}'",
                sub,
                repo_root.display()
            )));
        }
        let canon = std::fs::canonicalize(&joined).map_err(|e| {
            CliError::new(
                EXIT_ERROR,
                "io_error",
                format!("{}: {}", joined.display(), e),
            )
        })?;
        if !canon.starts_with(&repo_root) {
            return Err(CliError::usage(format!(
                "--subdir '{}' resolves outside repository root '{}'",
                sub,
                repo_root.display()
            )));
        }
        canon
    } else {
        repo_root.clone()
    };

    let mut stack = detect_stack(&src_root);
    if let Some(img) = base_image {
        stack.base_image = img.to_string();
    }
    let use_compose = compose_flag || stack.has_compose.is_some();

    let repo_dest = task_dir.join("environment/repo");
    std::fs::create_dir_all(&repo_dest).map_err(|e| {
        CliError::new(
            EXIT_ERROR,
            "io_error",
            format!("{}: {}", repo_dest.display(), e),
        )
    })?;

    // Guard against copying `task_dir` into itself if `task_dir` is nested inside `src_root`.
    let skip_root = std::fs::canonicalize(task_dir).ok();
    let dockerignore = load_dockerignore(&src_root);
    copy_repo_tree(
        &src_root,
        &src_root,
        &repo_dest,
        skip_root.as_deref(),
        &dockerignore,
    )?;

    let dockerfile = render_detected_dockerfile(&stack, false);
    write_file(&task_dir.join("environment/Dockerfile"), &dockerfile, false)?;

    if use_compose {
        if let Some(compose_src) = &stack.has_compose {
            let raw = std::fs::read_to_string(compose_src).unwrap_or_default();
            write_file(
                &task_dir.join("environment/docker-compose.yaml"),
                &raw,
                false,
            )?;
        } else {
            let compose_yaml = format!(
                "services:\n  main:\n    build: .\n    command: [\"sleep\", \"infinity\"]\n    working_dir: {}\n",
                stack.workdir
            );
            write_file(
                &task_dir.join("environment/docker-compose.yaml"),
                &compose_yaml,
                false,
            )?;
        }
    }

    let task_toml = format!(
        "version = \"1.0\"\n\n[metadata]\nname = \"{}\"\ndetected_stack = \"{}\"\n\n[agent]\ntimeout_sec = 600\n\n[verifier]\ntimeout_sec = 300\n\n[environment]\ncpus = 2\nmemory_mb = 2048\nallow_internet = false\nworkdir = \"{}\"\n",
        name, stack.stack_label, stack.workdir
    );
    let instruction_md = format!(
        "# {}\n\nRepository imported from `{}` (detected stack: `{}`).\n\nDescribe the task objective here so an agent can implement the fix in `{}` and pass `{}`.\n",
        name,
        src_root.display(),
        stack.stack_label,
        stack.workdir,
        stack.test_cmd
    );
    let solve_sh = format!(
        "#!/usr/bin/env bash\nset -euo pipefail\ncd {}\n# Implement the reference oracle fix here (e.g. apply a patch or edit files).\necho \"Replace this placeholder in solution/solve.sh with the oracle solution.\"\n",
        shell_quote(&stack.workdir)
    );
    let test_sh = render_verifier_script(&stack.workdir, None, &stack.test_cmd);

    write_file(&task_dir.join("task.toml"), &task_toml, false)?;
    write_file(&task_dir.join("instruction.md"), &instruction_md, false)?;
    write_file(&task_dir.join("solution/solve.sh"), &solve_sh, true)?;
    write_file(&task_dir.join("tests/test.sh"), &test_sh, true)?;

    ctx.out.line(format!(
        "Scaffolded Harbor environment '{}' from {} (stack: {}) at {}",
        name,
        src_root.display(),
        stack.stack_label,
        task_dir.display()
    ));
    ctx.out.note(format!(
        "verify: grad envs verify {} --oracle --check-baseline",
        task_dir.display()
    ));
    ctx.out.note(format!(
        "push:   grad envs push {} --name {}",
        task_dir.display(),
        name
    ));
    ctx.out.done(&json!({
        "name": name,
        "path": task_dir,
        "source": src_root,
        "subdir": subdir,
        "detected_stack": stack.stack_label,
        "base_image": stack.base_image,
        "test_cmd": stack.test_cmd,
        "has_dockerfile": stack.has_dockerfile.is_some(),
        "compose": use_compose,
    }))
}

/// Turn a Git PR / commit range into a leak-free Harbor task directory.
pub fn from_git(ctx: &Ctx, a: EnvFromGitArgs) -> CliResult {
    let base_image = a
        .base_image
        .as_deref()
        .map(validate_base_image)
        .transpose()?;
    let subdir = a.subdir.as_deref().map(validate_subdir).transpose()?;

    let (_tmp_clone, repo_path) = resolve_git_source(&a.source)?;

    let (base_sha, head_sha) = if let Some(commit) = a.commit.as_deref() {
        let head = git_rev_parse(&repo_path, &format!("{}^{{commit}}", commit))?;
        let base = git_rev_parse(&repo_path, &format!("{}~1^{{commit}}", commit))?;
        (base, head)
    } else {
        let base_ref = a
            .base
            .as_deref()
            .ok_or_else(|| CliError::usage("provide either `--commit <SHA>` or `--base <REF>`"))?;
        let head_ref = a.head.as_deref().unwrap_or("HEAD");
        let base = git_rev_parse(&repo_path, &format!("{}^{{commit}}", base_ref))?;
        let head = git_rev_parse(&repo_path, &format!("{}^{{commit}}", head_ref))?;
        (base, head)
    };

    if base_sha == head_sha {
        return Err(CliError::usage(format!(
            "--base and --head resolve to the same commit ({})",
            &base_sha[..12.min(base_sha.len())]
        )));
    }

    if let Some(sub) = subdir.as_deref() {
        let tree_spec = format!("{}:{}", base_sha, sub);
        let kind =
            git_output_string(&repo_path, &["cat-file", "-t", &tree_spec]).map_err(|_| {
                CliError::usage(format!(
                    "--subdir '{}' does not exist at base commit {}",
                    sub,
                    &base_sha[..8.min(base_sha.len())]
                ))
            })?;
        if kind.trim() != "tree" {
            return Err(CliError::usage(format!(
                "--subdir '{}' is not a directory at base commit {}",
                sub,
                &base_sha[..8.min(base_sha.len())]
            )));
        }
    }

    let short_head = &head_sha[..8.min(head_sha.len())];
    let name = match a.name {
        Some(n) => {
            validate_slug(&n)?;
            n
        }
        None => {
            let base_slug = slug_from_source(&a.source);
            let combined = match subdir.as_deref() {
                Some(sub) => format!("{}-{}-{}", base_slug, slug_from_source(sub), short_head),
                None => format!("{}-{}", base_slug, short_head),
            };
            let slug = slug_from_source(&combined);
            validate_slug(&slug)?;
            slug
        }
    };

    let task_dir = a.dir.join(&name);
    if task_dir.exists() {
        return Err(CliError::usage(format!(
            "directory '{}' already exists",
            task_dir.display()
        )));
    }

    // 1. Export the exact base commit tree (or monorepo subdir) via `git archive` — ZERO `.git/` history.
    let archive_tree = match subdir.as_deref() {
        Some(sub) => format!("{}:{}", base_sha, sub),
        None => base_sha.clone(),
    };
    let archive_bytes = git_output_bytes(
        &repo_path,
        &["archive", "--format=tar.gz", archive_tree.as_str()],
    )?;
    let repo_dest = task_dir.join("environment/repo");
    grad_sdk::unpack_environment_bundle(&archive_bytes, &repo_dest).map_err(|e| {
        CliError::new(
            EXIT_ERROR,
            "git_archive_unpack_failed",
            format!("failed to unpack git archive for {}: {}", base_sha, e),
        )
    })?;

    // 2. Partition changed files between `base_sha` and `head_sha` (scoped to `subdir` if set).
    let changed_raw = match subdir.as_deref() {
        Some(sub) => git_output_string(
            &repo_path,
            &[
                "diff",
                "--name-only",
                base_sha.as_str(),
                head_sha.as_str(),
                "--",
                sub,
            ],
        )?,
        None => git_output_string(
            &repo_path,
            &["diff", "--name-only", base_sha.as_str(), head_sha.as_str()],
        )?,
    };
    let changed_files: Vec<String> = changed_raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    if changed_files.is_empty() {
        let _ = std::fs::remove_dir_all(&task_dir);
        return Err(CliError::usage(format!(
            "no file differences between {} and {}{}",
            &base_sha[..8.min(base_sha.len())],
            short_head,
            subdir
                .as_deref()
                .map(|s| format!(" under '{}'", s))
                .unwrap_or_default()
        )));
    }

    let mut test_files = Vec::new();
    let mut solution_files = Vec::new();
    let sub_prefix = subdir.as_deref().map(|s| format!("{}/", s));
    for path in &changed_files {
        let rel_for_match = sub_prefix
            .as_deref()
            .and_then(|p| path.strip_prefix(p))
            .unwrap_or(path.as_str());
        let is_test = if a.test_globs.is_empty() {
            is_default_test_path(rel_for_match)
        } else {
            a.test_globs
                .iter()
                .any(|g| simple_glob_match(g, rel_for_match) || simple_glob_match(g, path))
        };
        if is_test {
            test_files.push(path.clone());
        } else {
            solution_files.push(path.clone());
        }
    }

    let test_patch = if test_files.is_empty() {
        String::new()
    } else {
        git_diff_files(
            &repo_path,
            &base_sha,
            &head_sha,
            &test_files,
            subdir.as_deref(),
        )?
    };
    let solution_patch = if solution_files.is_empty() {
        String::new()
    } else {
        git_diff_files(
            &repo_path,
            &base_sha,
            &head_sha,
            &solution_files,
            subdir.as_deref(),
        )?
    };

    // 3. Detect stack ONLY from the exported base tree (`repo_dest`) to avoid any leakage.
    let mut stack = detect_stack(&repo_dest);
    if let Some(img) = base_image.as_deref() {
        stack.base_image = img.to_string();
    }
    if let Some(cmd) = a.test_cmd.as_deref() {
        stack.test_cmd = cmd.to_string();
    }

    // 4. Write Dockerfile (with synthetic 1-commit git repo so `git apply` & `git diff` work with zero history leakage).
    let dockerfile = render_detected_dockerfile(&stack, true);
    write_file(&task_dir.join("environment/Dockerfile"), &dockerfile, false)?;

    // 5. Write solution/ & tests/ (strictly held back outside environment/).
    if !solution_patch.is_empty() {
        write_file(
            &task_dir.join("solution/solution.patch"),
            &solution_patch,
            false,
        )?;
    }
    let solve_sh = if solution_patch.is_empty() {
        format!(
            "#!/usr/bin/env bash\nset -euo pipefail\ncd {}\necho \"No non-test solution files in diff.\"\n",
            shell_quote(&stack.workdir)
        )
    } else {
        format!(
            "#!/usr/bin/env bash\nset -euo pipefail\ncd {}\ngit apply --whitespace=nowarn /solution/solution.patch\n",
            shell_quote(&stack.workdir)
        )
    };
    write_file(&task_dir.join("solution/solve.sh"), &solve_sh, true)?;

    let test_patch_arg = if !test_patch.is_empty() {
        write_file(&task_dir.join("tests/test.patch"), &test_patch, false)?;
        Some("/tests/test.patch")
    } else {
        None
    };
    let test_sh = render_verifier_script(&stack.workdir, test_patch_arg, &stack.test_cmd);
    write_file(&task_dir.join("tests/test.sh"), &test_sh, true)?;

    // 6. Write task.toml (recording base_commit only; never head_sha) and instruction.md.
    let task_toml = format!(
        "version = \"1.0\"\n\n[metadata]\nname = \"{}\"\nbase_commit = \"{}\"\ndetected_stack = \"{}\"\n\n[agent]\ntimeout_sec = 600\n\n[verifier]\ntimeout_sec = 300\n\n[environment]\ncpus = 2\nmemory_mb = 2048\nallow_internet = false\nworkdir = \"{}\"\n",
        name, base_sha, stack.stack_label, stack.workdir
    );
    write_file(&task_dir.join("task.toml"), &task_toml, false)?;

    let instruction_md = build_instruction(
        &repo_path,
        &name,
        &base_sha,
        &head_sha,
        a.instruction.as_deref(),
    )?;
    write_file(&task_dir.join("instruction.md"), &instruction_md, false)?;

    ctx.out.line(format!(
        "Created leak-free Harbor task '{}' at {}",
        name,
        task_dir.display()
    ));
    ctx.out.kv(&[
        ("base_commit", base_sha.clone()),
        ("detected_stack", stack.stack_label.clone()),
        ("base_image", stack.base_image.clone()),
        ("test_files", test_files.len().to_string()),
        ("solution_files", solution_files.len().to_string()),
        ("test_cmd", stack.test_cmd.clone()),
    ]);
    ctx.out.note(format!(
        "verify: grad envs verify {} --oracle --check-baseline",
        task_dir.display()
    ));
    ctx.out.note(format!(
        "push:   grad envs push {} --name {}",
        task_dir.display(),
        name
    ));
    ctx.out.done(&json!({
        "name": name,
        "path": task_dir,
        "base_commit": base_sha,
        "subdir": subdir,
        "base_image": stack.base_image,
        "detected_stack": stack.stack_label,
        "test_files": test_files,
        "solution_files": solution_files,
        "test_cmd": stack.test_cmd,
    }))
}

fn build_instruction(
    repo_path: &Path,
    name: &str,
    base_sha: &str,
    head_sha: &str,
    custom: Option<&str>,
) -> CliResult<String> {
    if let Some(raw) = custom {
        let p = Path::new(raw);
        if p.is_file() {
            return std::fs::read_to_string(p).map_err(|e| {
                CliError::new(EXIT_ERROR, "io_error", format!("{}: {}", p.display(), e))
            });
        }
        return Ok(format!("{}\n", raw.trim_end()));
    }
    let log = git_output_string(
        repo_path,
        &[
            "log",
            "--reverse",
            "--format=- %s%n%b",
            &format!("{}..{}", base_sha, head_sha),
        ],
    )
    .unwrap_or_default();
    let trimmed = log.trim();
    if trimmed.is_empty() {
        Ok(format!(
            "# {}\n\nImplement the required changes in `/workspace` so the test suite passes.\n",
            name
        ))
    } else {
        Ok(format!(
            "# {}\n\nImplement the following change(s) in `/workspace` so the test suite passes:\n\n{}\n",
            name, trimmed
        ))
    }
}

fn resolve_git_source(source: &str) -> CliResult<(Option<TempEnvDir>, PathBuf)> {
    let local = Path::new(source);
    if local.exists() {
        let check = Command::new("git")
            .args(["-C", &local.to_string_lossy(), "rev-parse", "--git-dir"])
            .output()
            .map_err(|e| {
                CliError::general("git_unavailable", format!("failed to run git: {}", e))
            })?;
        if !check.status.success() {
            return Err(CliError::usage(format!(
                "'{}' is not a Git repository",
                source
            )));
        }
        return Ok((None, local.to_path_buf()));
    }

    let remote_url = if let Some(rest) = source.strip_prefix("github:") {
        let trimmed = rest.trim_matches('/');
        format!(
            "https://github.com/{}.git",
            trimmed.trim_end_matches(".git")
        )
    } else if source.starts_with("http://")
        || source.starts_with("https://")
        || source.starts_with("git@")
        || source.starts_with("ssh://")
        || source.starts_with("file://")
    {
        source.to_string()
    } else {
        return Err(CliError::usage(format!(
            "Git source '{}' does not exist locally and is not a recognized Git URL (https://..., git@..., github:owner/repo)",
            source
        )));
    };

    let tmp = TempEnvDir::new("grad-from-git")?;
    let clone_dest = tmp.path.join("repo");
    let out = Command::new("git")
        .args([
            "clone",
            "--quiet",
            "--no-checkout",
            &remote_url,
            &clone_dest.to_string_lossy(),
        ])
        .output()
        .map_err(|e| CliError::general("git_unavailable", format!("failed to run git: {}", e)))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(CliError::general(
            "git_clone_failed",
            format!("git clone '{}' failed: {}", remote_url, stderr.trim()),
        ));
    }
    Ok((Some(tmp), clone_dest))
}

fn git_rev_parse(repo: &Path, rev: &str) -> CliResult<String> {
    let out = git_output_string(repo, &["rev-parse", "--verify", rev])?;
    let sha = out.trim().to_string();
    if sha.is_empty() {
        return Err(CliError::usage(format!(
            "could not resolve git ref '{}'",
            rev
        )));
    }
    Ok(sha)
}

fn git_diff_files(
    repo: &Path,
    base_sha: &str,
    head_sha: &str,
    files: &[String],
    subdir: Option<&str>,
) -> CliResult<String> {
    let rel_flag = subdir.map(|s| format!("--relative={}", s));
    let mut args: Vec<&str> = vec!["diff", "--binary"];
    if let Some(ref rf) = rel_flag {
        args.push(rf.as_str());
    }
    args.push(base_sha);
    args.push(head_sha);
    args.push("--");
    for f in files {
        args.push(f.as_str());
    }
    git_output_string(repo, &args)
}

fn git_output_bytes(repo: &Path, args: &[&str]) -> CliResult<Vec<u8>> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .map_err(|e| CliError::general("git_unavailable", format!("failed to run git: {}", e)))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(CliError::general(
            "git_failed",
            format!("git {} failed: {}", args.join(" "), stderr.trim()),
        ));
    }
    Ok(out.stdout)
}

fn git_output_string(repo: &Path, args: &[&str]) -> CliResult<String> {
    let bytes = git_output_bytes(repo, args)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn detect_stack(root: &Path) -> DetectedStack {
    let has_compose = COMPOSE_CANDIDATES
        .iter()
        .map(|c| root.join(c))
        .find(|p| p.is_file());
    let has_dockerfile = [root.join("Dockerfile"), root.join("environment/Dockerfile")]
        .into_iter()
        .find(|p| p.is_file());

    // 1. Check devcontainer.json first for base image & workspace folder overrides.
    let devcontainer_path = [
        root.join(".devcontainer/devcontainer.json"),
        root.join("devcontainer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file());

    let mut dc_image: Option<String> = None;
    let mut dc_post_create: Option<String> = None;
    let mut workdir = "/workspace".to_string();
    if let Some(dc_path) = devcontainer_path {
        if let Ok(raw) = std::fs::read_to_string(&dc_path) {
            if let Ok(val) = serde_json::from_str::<Value>(&strip_jsonc_comments(&raw)) {
                dc_image = val
                    .get("image")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                if let Some(wf) = val.get("workspaceFolder").and_then(|v| v.as_str()) {
                    if wf.starts_with('/') {
                        workdir = wf.to_string();
                    }
                }
                if let Some(pc) = val.get("postCreateCommand").and_then(|v| v.as_str()) {
                    dc_post_create = Some(pc.to_string());
                }
            }
        }
    }

    // 2. Language & package manager detection.
    if root.join("pyproject.toml").is_file()
        || root.join("requirements.txt").is_file()
        || root.join("setup.py").is_file()
    {
        let has_uv = root.join("uv.lock").is_file();
        let install_cmd = if has_uv {
            Some(
                "pip install --no-cache-dir uv && uv sync --frozen --all-extras || uv sync || true"
                    .into(),
            )
        } else if root.join("pyproject.toml").is_file() {
            Some("pip install --no-cache-dir pytest && (pip install --no-cache-dir -e '.[dev]' || pip install --no-cache-dir -e . || true)".into())
        } else {
            Some("pip install --no-cache-dir pytest && pip install --no-cache-dir -r requirements.txt".into())
        };
        let test_cmd = if has_uv {
            "uv run pytest -q".into()
        } else {
            "pytest -q".into()
        };
        return DetectedStack {
            base_image: dc_image.unwrap_or_else(|| "python:3.12-slim".into()),
            install_cmd: dc_post_create.or(install_cmd),
            test_cmd,
            stack_label: if has_uv { "python-uv" } else { "python" }.into(),
            has_compose,
            has_dockerfile,
            workdir,
        };
    }

    if root.join("package.json").is_file() {
        let pkg_raw = std::fs::read_to_string(root.join("package.json")).unwrap_or_default();
        let pkg_json = serde_json::from_str::<Value>(&pkg_raw).ok();
        let is_pnpm = root.join("pnpm-lock.yaml").is_file();
        let is_yarn = root.join("yarn.lock").is_file();
        let install_cmd = if is_pnpm {
            Some("corepack enable && pnpm install --frozen-lockfile || pnpm install".into())
        } else if is_yarn {
            Some("corepack enable && yarn install --frozen-lockfile || yarn install".into())
        } else if root.join("package-lock.json").is_file() {
            Some("npm ci || npm install".into())
        } else {
            Some("npm install".into())
        };
        let has_test_script = pkg_json
            .as_ref()
            .and_then(|v| v.get("scripts"))
            .and_then(|s| s.get("test"))
            .and_then(|t| t.as_str())
            .is_some_and(|s| !s.trim().is_empty());
        let test_cmd = if is_pnpm {
            if has_test_script {
                "pnpm test".into()
            } else {
                "node --test".into()
            }
        } else if is_yarn {
            if has_test_script {
                "yarn test".into()
            } else {
                "node --test".into()
            }
        } else if has_test_script {
            "npm test".into()
        } else {
            "node --test".into()
        };
        let label = if root.join("tsconfig.json").is_file() {
            "node-ts"
        } else {
            "node"
        };
        return DetectedStack {
            base_image: dc_image.unwrap_or_else(|| "node:22-slim".into()),
            install_cmd: dc_post_create.or(install_cmd),
            test_cmd,
            stack_label: label.into(),
            has_compose,
            has_dockerfile,
            workdir,
        };
    }

    if root.join("Cargo.toml").is_file() {
        return DetectedStack {
            base_image: dc_image.unwrap_or_else(|| "rust:1.88-slim".into()),
            install_cmd: dc_post_create.or_else(|| Some("cargo fetch || true".into())),
            test_cmd: "cargo test".into(),
            stack_label: "rust".into(),
            has_compose,
            has_dockerfile,
            workdir,
        };
    }

    if root.join("go.mod").is_file() {
        return DetectedStack {
            base_image: dc_image.unwrap_or_else(|| "golang:1.24-bookworm".into()),
            install_cmd: dc_post_create.or_else(|| Some("go mod download || true".into())),
            test_cmd: "go test ./...".into(),
            stack_label: "go".into(),
            has_compose,
            has_dockerfile,
            workdir,
        };
    }

    DetectedStack {
        base_image: dc_image.unwrap_or_else(|| "debian:bookworm-slim".into()),
        install_cmd: dc_post_create,
        test_cmd: "echo \"Configure tests/test.sh for this repository\" && exit 1".into(),
        stack_label: "generic".into(),
        has_compose,
        has_dockerfile,
        workdir,
    }
}

fn render_detected_dockerfile(stack: &DetectedStack, init_synthetic_git: bool) -> String {
    let mut lines = vec![format!("FROM {}", stack.base_image)];
    if init_synthetic_git {
        lines.push(
            "RUN if ! command -v git >/dev/null 2>&1; then apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*; fi".into(),
        );
    }
    lines.push(format!("WORKDIR {}", stack.workdir));
    lines.push(format!(
        "COPY repo/ {}/",
        stack.workdir.trim_end_matches('/')
    ));
    if let Some(install) = &stack.install_cmd {
        lines.push(format!("RUN {}", install));
    }
    if init_synthetic_git {
        lines.push(
            "RUN git init -b main && git config user.email \"task@grad.local\" && git config user.name \"grad\" && git add -A && git commit --quiet --allow-empty -m \"Base snapshot\"".into(),
        );
    }
    format!("{}\n", lines.join("\n"))
}

fn render_verifier_script(workdir: &str, test_patch: Option<&str>, test_cmd: &str) -> String {
    let mut s = String::from("#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p /logs/verifier\n");
    s.push_str(&format!("cd {}\n", shell_quote(workdir)));
    if let Some(patch) = test_patch {
        s.push_str(&format!(
            "if [ -f {} ]; then\n  git apply --whitespace=nowarn {} || true\nfi\n",
            shell_quote(patch),
            shell_quote(patch)
        ));
    }
    s.push_str("set +e\n");
    s.push_str(test_cmd);
    s.push_str("\nSTATUS=$?\nset -e\n");
    s.push_str("if [ \"$STATUS\" -eq 0 ]; then\n");
    s.push_str("  printf '{\"reward\": 1.0, \"scores\": {\"tests\": 1.0}}\\n' > /logs/verifier/reward.json\n");
    s.push_str("  exit 0\n");
    s.push_str("else\n");
    s.push_str("  printf '{\"reward\": 0.0, \"scores\": {\"tests\": 0.0}}\\n' > /logs/verifier/reward.json\n");
    s.push_str("  exit \"$STATUS\"\n");
    s.push_str("fi\n");
    s
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn strip_jsonc_comments(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        let mut in_str = false;
        let mut escaped = false;
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if in_str {
                out.push(c);
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    in_str = false;
                }
            } else {
                if c == '"' {
                    in_str = true;
                    out.push(c);
                } else if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
                    break;
                } else {
                    out.push(c);
                }
            }
            i += 1;
        }
        out.push('\n');
    }
    out
}

fn is_sensitive_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower == ".env"
        || (lower.starts_with(".env.")
            && !lower.ends_with(".example")
            && !lower.ends_with(".sample"))
    {
        return true;
    }
    matches!(
        Path::new(&lower).extension().and_then(|e| e.to_str()),
        Some("pem" | "key" | "p12" | "pfx")
    )
}

#[derive(Debug, Default)]
struct SimpleDockerIgnore {
    rules: Vec<(bool, String)>,
}

impl SimpleDockerIgnore {
    fn is_ignored(&self, rel: &str, is_dir: bool) -> bool {
        let norm = rel.replace('\\', "/").trim_start_matches("./").to_string();
        let mut ignored = false;
        for (negated, pat) in &self.rules {
            let trimmed = pat.trim_end_matches('/');
            let matched = simple_glob_match(trimmed, &norm)
                || norm.starts_with(&format!("{}/", trimmed))
                || (!trimmed.contains('/')
                    && norm
                        .rsplit('/')
                        .next()
                        .is_some_and(|base| simple_glob_match(trimmed, base)))
                || (is_dir && simple_glob_match(trimmed, &format!("{}/", norm)));
            if matched {
                ignored = !*negated;
            }
        }
        ignored
    }
}

fn load_dockerignore(root: &Path) -> SimpleDockerIgnore {
    let mut rules = Vec::new();
    let path = root.join(".dockerignore");
    if let Ok(raw) = std::fs::read_to_string(&path) {
        for raw_line in raw.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix('!') {
                let p = rest.trim().trim_start_matches('/');
                if !p.is_empty() {
                    rules.push((true, p.to_string()));
                }
            } else {
                let p = line.trim_start_matches('/');
                if !p.is_empty() {
                    rules.push((false, p.to_string()));
                }
            }
        }
    }
    SimpleDockerIgnore { rules }
}

fn copy_repo_tree(
    src_root: &Path,
    dir: &Path,
    dst_root: &Path,
    skip_root: Option<&Path>,
    dockerignore: &SimpleDockerIgnore,
) -> CliResult<()> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| CliError::new(EXIT_ERROR, "io_error", format!("{}: {}", dir.display(), e)))?
        .filter_map(|e| e.ok())
        .collect();
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let file_name = entry.file_name().to_string_lossy().into_owned();
        let meta = match std::fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if let Some(skip) = skip_root {
            if let Ok(canon) = std::fs::canonicalize(&path) {
                if canon == skip || canon.starts_with(skip) {
                    continue;
                }
            }
        }
        let rel = path.strip_prefix(src_root).unwrap_or(&path);
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if meta.is_dir() {
            if EXCLUDED_DIRS.contains(&file_name.as_str())
                || dockerignore.is_ignored(&rel_str, true)
            {
                continue;
            }
            copy_repo_tree(src_root, &path, dst_root, skip_root, dockerignore)?;
        } else if meta.is_file() {
            if is_sensitive_filename(&file_name) || dockerignore.is_ignored(&rel_str, false) {
                continue;
            }
            let target = dst_root.join(rel);
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    CliError::new(
                        EXIT_ERROR,
                        "io_error",
                        format!("{}: {}", parent.display(), e),
                    )
                })?;
            }
            std::fs::copy(&path, &target).map_err(|e| {
                CliError::new(
                    EXIT_ERROR,
                    "io_error",
                    format!("{}: {}", target.display(), e),
                )
            })?;
        }
    }
    Ok(())
}

pub fn is_default_test_path(rel_path: &str) -> bool {
    let norm = rel_path.replace('\\', "/");
    let lower = norm.to_ascii_lowercase();
    let segments: Vec<&str> = lower.split('/').collect();
    if segments
        .iter()
        .take(segments.len().saturating_sub(1))
        .any(|s| matches!(*s, "tests" | "test" | "__tests__" | "spec" | "specs"))
    {
        return true;
    }
    let file = segments.last().copied().unwrap_or("");
    file.starts_with("test_")
        || file == "tests.py"
        || file == "conftest.py"
        || file.ends_with("_test.py")
        || file.ends_with("_test.go")
        || file.ends_with("_test.rs")
        || file.ends_with(".test.ts")
        || file.ends_with(".test.tsx")
        || file.ends_with(".test.js")
        || file.ends_with(".test.jsx")
        || file.ends_with(".test.mjs")
        || file.ends_with(".spec.ts")
        || file.ends_with(".spec.tsx")
        || file.ends_with(".spec.js")
        || file.ends_with(".spec.mjs")
}

pub fn simple_glob_match(pattern: &str, text: &str) -> bool {
    let pat = pattern.trim().trim_start_matches("./");
    let txt = text.trim_start_matches("./");
    glob_match_chars(
        &pat.chars().collect::<Vec<_>>(),
        &txt.chars().collect::<Vec<_>>(),
    )
}

fn glob_match_chars(pat: &[char], txt: &[char]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    while pi < pat.len() {
        if pat[pi] == '*' {
            if pi + 1 < pat.len() && pat[pi + 1] == '*' {
                let mut next_pi = pi + 2;
                if next_pi < pat.len() && pat[next_pi] == '/' {
                    next_pi += 1;
                }
                for skip in ti..=txt.len() {
                    if glob_match_chars(&pat[next_pi..], &txt[skip..]) {
                        return true;
                    }
                }
                return false;
            } else {
                for skip in ti..=txt.len() {
                    if skip > ti && txt[skip - 1] == '/' {
                        break;
                    }
                    if glob_match_chars(&pat[pi + 1..], &txt[skip..]) {
                        return true;
                    }
                }
                return false;
            }
        } else if ti < txt.len() && (pat[pi] == '?' || pat[pi] == txt[ti]) {
            pi += 1;
            ti += 1;
        } else {
            return false;
        }
    }
    ti == txt.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Global;
    use crate::commands::envs_verify::validate_directory_native;
    use crate::output::Out;

    fn test_ctx() -> Ctx {
        Ctx::new(Global::default(), Out::new(true))
    }

    #[test]
    fn init_templates_are_valid_harbor_tasks() {
        let tmp = TempEnvDir::new("grad-scaffold-tpl").unwrap();
        let ctx = test_ctx();

        for tpl in ["minimal", "python-uv", "node-ts"] {
            let name = format!("task-{}", tpl);
            init(
                &ctx,
                EnvInitArgs {
                    name: Some(name.clone()),
                    from_dir: None,
                    template: Some(tpl.into()),
                    compose: tpl == "minimal",
                    base_image: None,
                    subdir: None,
                    dir: tmp.path.clone(),
                },
            )
            .unwrap();
            let dir = tmp.path.join(&name);
            let (tasks, warnings) = validate_directory_native(&dir).unwrap();
            assert_eq!(tasks.len(), 1);
            assert!(warnings.is_empty());
            assert!(tasks[0].has_tests);
            assert!(tasks[0].has_solution);
            if tpl == "minimal" {
                assert_eq!(tasks[0].mode, "compose");
            } else {
                assert_eq!(tasks[0].mode, "dockerfile");
            }
            let test_sh = std::fs::read_to_string(dir.join("tests/test.sh")).unwrap();
            assert!(test_sh.contains("/logs/verifier/reward.json"));
        }
    }

    #[test]
    fn init_from_dir_detects_stack_honors_dockerignore_and_is_read_only() {
        let tmp = TempEnvDir::new("grad-scaffold-from").unwrap();
        let src = tmp.path.join("MyRepo");
        std::fs::create_dir_all(src.join(".devcontainer")).unwrap();
        std::fs::create_dir_all(src.join("src")).unwrap();
        std::fs::create_dir_all(src.join("ignored_dir")).unwrap();
        std::fs::write(
            src.join(".devcontainer/devcontainer.json"),
            "// comment\n{\"image\": \"python:3.12-bookworm\", \"workspaceFolder\": \"/app\"}\n",
        )
        .unwrap();
        std::fs::write(src.join("pyproject.toml"), "[project]\nname = \"demo\"\n").unwrap();
        std::fs::write(src.join("uv.lock"), "version = 1\n").unwrap();
        std::fs::write(src.join("src/main.py"), "print('hi')\n").unwrap();
        std::fs::write(src.join(".env"), "SECRET=123\n").unwrap();
        std::fs::write(src.join(".dockerignore"), "ignored_dir/\n*.log\n").unwrap();
        std::fs::write(src.join("ignored_dir/skip.txt"), "nope").unwrap();
        std::fs::write(src.join("debug.log"), "nope").unwrap();

        let out_parent = tmp.path.join("out");
        std::fs::create_dir_all(&out_parent).unwrap();
        let ctx = test_ctx();
        init(
            &ctx,
            EnvInitArgs {
                name: None,
                from_dir: Some(src.clone()),
                template: None,
                compose: false,
                base_image: None,
                subdir: None,
                dir: out_parent.clone(),
            },
        )
        .unwrap();

        // Source directory must remain untouched (read-only).
        assert!(!src.join("task.toml").exists());

        let task_dir = out_parent.join("myrepo");
        assert!(task_dir.join("task.toml").is_file());
        assert!(task_dir.join("environment/repo/src/main.py").is_file());
        assert!(!task_dir.join("environment/repo/.env").exists());
        assert!(!task_dir
            .join("environment/repo/ignored_dir/skip.txt")
            .exists());
        assert!(!task_dir.join("environment/repo/debug.log").exists());

        let df = std::fs::read_to_string(task_dir.join("environment/Dockerfile")).unwrap();
        assert!(df.contains("FROM python:3.12-bookworm"));
        assert!(df.contains("WORKDIR /app"));
        let test_sh = std::fs::read_to_string(task_dir.join("tests/test.sh")).unwrap();
        assert!(test_sh.contains("uv run pytest"));

        let (tasks, _) = validate_directory_native(&task_dir).unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].workdir, "/app");
    }

    #[test]
    fn from_git_exports_leak_free_base_and_splits_test_vs_solution_patches() {
        let tmp = TempEnvDir::new("grad-from-git-test").unwrap();
        let repo = tmp.path.join("demo-repo");
        std::fs::create_dir_all(repo.join("src")).unwrap();
        std::fs::create_dir_all(repo.join("tests")).unwrap();

        let git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(args)
                .env("GIT_AUTHOR_NAME", "Tester")
                .env("GIT_AUTHOR_EMAIL", "tester@example.com")
                .env("GIT_COMMITTER_NAME", "Tester")
                .env("GIT_COMMITTER_EMAIL", "tester@example.com")
                .status()
                .unwrap();
            assert!(status.success(), "git {:?} failed", args);
        };

        git(&["init", "-b", "main"]);
        std::fs::write(repo.join("pyproject.toml"), "[project]\nname = \"demo\"\n").unwrap();
        std::fs::write(
            repo.join("src/calc.py"),
            "def add(a, b):\n    return a - b\n",
        )
        .unwrap();
        std::fs::write(
            repo.join("tests/test_calc.py"),
            "from src.calc import add\n\ndef test_placeholder():\n    assert add(2, 0) == 2\n",
        )
        .unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "initial buggy implementation"]);

        // Second commit fixes the bug and adds a regression test.
        std::fs::write(
            repo.join("src/calc.py"),
            "def add(a, b):\n    # SECRET_FIX_MARKER\n    return a + b\n",
        )
        .unwrap();
        std::fs::write(
            repo.join("tests/test_calc.py"),
            "from src.calc import add\n\ndef test_add():\n    # SECRET_TEST_MARKER\n    assert add(2, 3) == 5\n",
        )
        .unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "Fix add() to sum instead of subtract"]);
        let head_sha = git_rev_parse(&repo, "HEAD").unwrap();

        let out_parent = tmp.path.join("tasks");
        std::fs::create_dir_all(&out_parent).unwrap();
        let ctx = test_ctx();
        from_git(
            &ctx,
            EnvFromGitArgs {
                source: repo.to_string_lossy().into_owned(),
                base: None,
                head: None,
                commit: Some(head_sha.clone()),
                name: Some("fix-calc".into()),
                dir: out_parent.clone(),
                test_globs: vec![],
                test_cmd: None,
                instruction: None,
                base_image: None,
                subdir: None,
            },
        )
        .unwrap();

        let task_dir = out_parent.join("fix-calc");
        // Verify ZERO leakage into environment/:
        // 1. No `.git/` directory copied from the source repo.
        assert!(!task_dir.join("environment/repo/.git").exists());
        // 2. Base tree contains the buggy implementation, NOT the fix or new test.
        let exported_calc =
            std::fs::read_to_string(task_dir.join("environment/repo/src/calc.py")).unwrap();
        assert!(exported_calc.contains("return a - b"));
        assert!(!exported_calc.contains("SECRET_FIX_MARKER"));
        let exported_test =
            std::fs::read_to_string(task_dir.join("environment/repo/tests/test_calc.py")).unwrap();
        assert!(!exported_test.contains("SECRET_TEST_MARKER"));
        // 3. `task.toml` never leaks `head_sha`.
        let task_toml = std::fs::read_to_string(task_dir.join("task.toml")).unwrap();
        assert!(!task_toml.contains(&head_sha));

        // 4. Patches are properly split into tests/test.patch and solution/solution.patch.
        let test_patch = std::fs::read_to_string(task_dir.join("tests/test.patch")).unwrap();
        assert!(test_patch.contains("SECRET_TEST_MARKER"));
        assert!(!test_patch.contains("SECRET_FIX_MARKER"));
        let sol_patch = std::fs::read_to_string(task_dir.join("solution/solution.patch")).unwrap();
        assert!(sol_patch.contains("SECRET_FIX_MARKER"));
        assert!(!sol_patch.contains("SECRET_TEST_MARKER"));

        // 5. Passes pure-Rust structural validation cleanly with zero warnings.
        let (tasks, warnings) = validate_directory_native(&task_dir).unwrap();
        assert_eq!(tasks.len(), 1);
        assert!(warnings.is_empty());
        assert!(tasks[0].has_tests);
        assert!(tasks[0].has_solution);

        // 6. Test `--base` / `--head`, custom `--test-glob`, `--test-cmd`, `--instruction` (inline & file), and auto-name.
        let inst_file = tmp.path.join("prompt.md");
        std::fs::write(&inst_file, "# Custom Prompt\nDo X.\n").unwrap();
        from_git(
            &ctx,
            EnvFromGitArgs {
                source: repo.to_string_lossy().into_owned(),
                base: Some("HEAD~1".into()),
                head: Some("HEAD".into()),
                commit: None,
                name: None,
                dir: out_parent.clone(),
                test_globs: vec!["tests/**".into()],
                test_cmd: Some("python3 -m pytest".into()),
                instruction: Some(inst_file.to_string_lossy().into_owned()),
                base_image: None,
                subdir: None,
            },
        )
        .unwrap();
        // Also test inline instruction text + same-commit error + missing base error.
        let err_same = from_git(
            &ctx,
            EnvFromGitArgs {
                source: repo.to_string_lossy().into_owned(),
                base: Some("HEAD".into()),
                head: Some("HEAD".into()),
                commit: None,
                name: Some("same-err".into()),
                dir: out_parent.clone(),
                test_globs: vec![],
                test_cmd: None,
                instruction: Some("Inline instruction".into()),
                base_image: None,
                subdir: None,
            },
        )
        .unwrap_err();
        assert!(err_same.message.contains("same commit"));

        assert!(from_git(
            &ctx,
            EnvFromGitArgs {
                source: repo.to_string_lossy().into_owned(),
                base: None,
                head: None,
                commit: None,
                name: None,
                dir: out_parent.clone(),
                test_globs: vec![],
                test_cmd: None,
                instruction: None,
                base_image: None,
                subdir: None,
            },
        )
        .is_err());

        // Non-git directory and invalid source URL errors.
        let non_git = tmp.path.join("not-a-repo");
        std::fs::create_dir_all(&non_git).unwrap();
        assert!(resolve_git_source(&non_git.to_string_lossy()).is_err());
        assert!(resolve_git_source("not-a-valid-source").is_err());
    }

    #[test]
    fn detect_stack_and_init_from_cover_node_rust_go_compose_and_globs() {
        let tmp = TempEnvDir::new("grad-stack-detect").unwrap();
        let ctx = test_ctx();

        // Node/TS with pnpm + scripts.test + existing compose.
        let node_pnpm = tmp.path.join("node-pnpm");
        std::fs::create_dir_all(&node_pnpm).unwrap();
        std::fs::write(
            node_pnpm.join("package.json"),
            r#"{"name":"x","scripts":{"test":"vitest run"}}"#,
        )
        .unwrap();
        std::fs::write(node_pnpm.join("pnpm-lock.yaml"), "lockfileVersion: '9.0'\n").unwrap();
        std::fs::write(node_pnpm.join("tsconfig.json"), "{}\n").unwrap();
        std::fs::write(
            node_pnpm.join("docker-compose.yml"),
            "services:\n  app:\n    image: node:22-slim\n",
        )
        .unwrap();
        let st = detect_stack(&node_pnpm);
        assert_eq!(st.stack_label, "node-ts");
        assert_eq!(st.test_cmd, "pnpm test");
        assert!(st.has_compose.is_some());

        // Init --from with compose auto-detected.
        let out_dir = tmp.path.join("scaffolded");
        std::fs::create_dir_all(&out_dir).unwrap();
        init(
            &ctx,
            EnvInitArgs {
                name: Some("from-node".into()),
                from_dir: Some(node_pnpm.clone()),
                template: None,
                compose: false,
                base_image: None,
                subdir: None,
                dir: out_dir.clone(),
            },
        )
        .unwrap();
        assert!(out_dir
            .join("from-node/environment/docker-compose.yaml")
            .is_file());

        // Node with yarn and without scripts.test.
        let node_yarn = tmp.path.join("node-yarn");
        std::fs::create_dir_all(&node_yarn).unwrap();
        std::fs::write(node_yarn.join("package.json"), r#"{"name":"y"}"#).unwrap();
        std::fs::write(node_yarn.join("yarn.lock"), "").unwrap();
        let st_yarn = detect_stack(&node_yarn);
        assert_eq!(st_yarn.stack_label, "node");
        assert_eq!(st_yarn.test_cmd, "node --test");

        // Node with npm package-lock.json.
        let node_npm = tmp.path.join("node-npm");
        std::fs::create_dir_all(&node_npm).unwrap();
        std::fs::write(
            node_npm.join("package.json"),
            r#"{"name":"z","scripts":{"test":"jest"}}"#,
        )
        .unwrap();
        std::fs::write(node_npm.join("package-lock.json"), "{}").unwrap();
        assert_eq!(detect_stack(&node_npm).test_cmd, "npm test");

        // Rust Cargo.toml.
        let rust_dir = tmp.path.join("rust-proj");
        std::fs::create_dir_all(&rust_dir).unwrap();
        std::fs::write(rust_dir.join("Cargo.toml"), "[package]\nname = \"r\"\n").unwrap();
        let st_rust = detect_stack(&rust_dir);
        assert_eq!(st_rust.stack_label, "rust");
        assert_eq!(st_rust.test_cmd, "cargo test");

        // Go go.mod.
        let go_dir = tmp.path.join("go-proj");
        std::fs::create_dir_all(&go_dir).unwrap();
        std::fs::write(go_dir.join("go.mod"), "module example.com/m\n").unwrap();
        let st_go = detect_stack(&go_dir);
        assert_eq!(st_go.stack_label, "go");
        assert_eq!(st_go.test_cmd, "go test ./...");

        // Generic dir + requirements.txt.
        let req_dir = tmp.path.join("req-proj");
        std::fs::create_dir_all(&req_dir).unwrap();
        std::fs::write(req_dir.join("requirements.txt"), "pytest\n").unwrap();
        assert_eq!(detect_stack(&req_dir).stack_label, "python");

        let gen_dir = tmp.path.join("gen-proj");
        std::fs::create_dir_all(&gen_dir).unwrap();
        assert_eq!(detect_stack(&gen_dir).stack_label, "generic");

        // Init error cases: missing name & from, already exists, non-existent --from.
        assert!(init(
            &ctx,
            EnvInitArgs {
                name: None,
                from_dir: None,
                template: None,
                compose: false,
                base_image: None,
                subdir: None,
                dir: out_dir.clone(),
            },
        )
        .is_err());
        assert!(init(
            &ctx,
            EnvInitArgs {
                name: Some("from-node".into()),
                from_dir: None,
                template: None,
                compose: false,
                base_image: None,
                subdir: None,
                dir: out_dir.clone(),
            },
        )
        .is_err());
        assert!(init(
            &ctx,
            EnvInitArgs {
                name: Some("missing-src".into()),
                from_dir: Some(tmp.path.join("nope")),
                template: None,
                compose: false,
                base_image: None,
                subdir: None,
                dir: out_dir.clone(),
            },
        )
        .is_err());

        // Helper coverage: test path heuristics, globs, sensitive files, dockerignore negation.
        assert!(is_default_test_path("tests/unit/foo.py"));
        assert!(is_default_test_path("pkg/calc_test.go"));
        assert!(is_default_test_path("src/app.spec.ts"));
        assert!(!is_default_test_path("src/app.ts"));
        assert!(simple_glob_match("tests/**/*.py", "tests/a/b/c.py"));
        assert!(simple_glob_match("src/?.rs", "src/a.rs"));
        assert!(!simple_glob_match("src/*.rs", "src/a/b.rs"));
        assert!(is_sensitive_filename(".env"));
        assert!(is_sensitive_filename(".env.local"));
        assert!(!is_sensitive_filename(".env.example"));
        assert!(is_sensitive_filename("prod.pem"));

        let di = SimpleDockerIgnore {
            rules: vec![(false, "*.log".into()), (true, "keep.log".into())],
        };
        assert!(di.is_ignored("a/drop.log", false));
        assert!(!di.is_ignored("keep.log", false));
    }

    #[test]
    fn monorepo_subdir_and_base_image_work_and_reject_traversal() {
        // Validation unit checks
        assert_eq!(validate_subdir("apps/studio/").unwrap(), "apps/studio");
        assert_eq!(validate_subdir("./packages/ai").unwrap(), "packages/ai");
        for bad in [
            "",
            "   ",
            "/etc/passwd",
            "../escape",
            "apps/../etc",
            "apps/./sub",
            "apps\\sub",
            ".",
            "./",
            "C:/windows",
        ] {
            assert!(validate_subdir(bad).is_err(), "expected err for {:?}", bad);
        }
        assert_eq!(validate_base_image("node:22-slim").unwrap(), "node:22-slim");
        assert!(validate_base_image("").is_err());
        assert!(validate_base_image("node:22\nRUN evil").is_err());

        let tmp = TempEnvDir::new("grad-monorepo").unwrap();
        let ctx = test_ctx();
        let mono = tmp.path.join("big-monorepo");
        std::fs::create_dir_all(mono.join("apps/web")).unwrap();
        std::fs::create_dir_all(mono.join("packages/agent/src")).unwrap();
        std::fs::create_dir_all(mono.join("packages/agent/tests")).unwrap();
        std::fs::write(mono.join("apps/web/huge.txt"), "SHOULD_NOT_BE_COPIED").unwrap();
        std::fs::write(
            mono.join("packages/agent/package.json"),
            r#"{"name":"agent","scripts":{"test":"node --test"}}"#,
        )
        .unwrap();
        std::fs::write(
            mono.join("packages/agent/src/calc.mjs"),
            "export const add = (a, b) => a - b;\n",
        )
        .unwrap();
        std::fs::write(
            mono.join("packages/agent/tests/calc.test.mjs"),
            "import assert from 'node:assert/strict';\nassert.equal(1, 1);\n",
        )
        .unwrap();

        // 1. `grad envs init --from <mono> --subdir packages/agent --base-image node:20-bookworm`
        let out_dir = tmp.path.join("out");
        std::fs::create_dir_all(&out_dir).unwrap();
        init(
            &ctx,
            EnvInitArgs {
                name: None,
                from_dir: Some(mono.clone()),
                template: None,
                compose: false,
                base_image: Some("node:20-bookworm".into()),
                subdir: Some("packages/agent".into()),
                dir: out_dir.clone(),
            },
        )
        .unwrap();
        let init_dir = out_dir.join("agent");
        assert!(init_dir.join("environment/repo/package.json").is_file());
        assert!(!init_dir.join("environment/repo/apps").exists());
        let df = std::fs::read_to_string(init_dir.join("environment/Dockerfile")).unwrap();
        assert!(df.starts_with("FROM node:20-bookworm\n"));

        // Error cases for init: --subdir without --from, non-existent --subdir
        assert!(init(
            &ctx,
            EnvInitArgs {
                name: Some("bad-sub".into()),
                from_dir: None,
                template: None,
                compose: false,
                base_image: None,
                subdir: Some("packages/agent".into()),
                dir: out_dir.clone(),
            },
        )
        .is_err());
        assert!(init(
            &ctx,
            EnvInitArgs {
                name: Some("missing-sub".into()),
                from_dir: Some(mono.clone()),
                template: None,
                compose: false,
                base_image: None,
                subdir: Some("packages/nope".into()),
                dir: out_dir.clone(),
            },
        )
        .is_err());

        // 2. `grad envs from-git <mono> --commit HEAD --subdir packages/agent --base-image node:22-alpine`
        let git = |args: &[&str]| {
            let status = Command::new("git")
                .arg("-C")
                .arg(&mono)
                .args(args)
                .env("GIT_AUTHOR_NAME", "Tester")
                .env("GIT_AUTHOR_EMAIL", "tester@example.com")
                .env("GIT_COMMITTER_NAME", "Tester")
                .env("GIT_COMMITTER_EMAIL", "tester@example.com")
                .status()
                .unwrap();
            assert!(status.success(), "git {:?} failed", args);
        };
        git(&["init", "-b", "main"]);
        git(&["add", "-A"]);
        git(&["commit", "-m", "initial monorepo"]);

        std::fs::write(mono.join("apps/web/huge.txt"), "UNRELATED_WEB_CHANGE").unwrap();
        std::fs::write(
            mono.join("packages/agent/src/calc.mjs"),
            "export const add = (a, b) => a + b;\n",
        )
        .unwrap();
        std::fs::write(
            mono.join("packages/agent/tests/calc.test.mjs"),
            "import assert from 'node:assert/strict';\nimport { add } from '../src/calc.mjs';\nassert.equal(add(2, 3), 5);\n",
        )
        .unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-m", "fix agent add"]);

        from_git(
            &ctx,
            EnvFromGitArgs {
                source: mono.to_string_lossy().into_owned(),
                base: None,
                head: None,
                commit: Some("HEAD".into()),
                name: Some("mono-agent-fix".into()),
                dir: out_dir.clone(),
                test_globs: vec![],
                test_cmd: None,
                instruction: None,
                base_image: Some("node:22-alpine".into()),
                subdir: Some("packages/agent".into()),
            },
        )
        .unwrap();

        let git_task = out_dir.join("mono-agent-fix");
        assert!(git_task.join("environment/repo/package.json").is_file());
        assert!(!git_task.join("environment/repo/apps").exists());
        let git_df = std::fs::read_to_string(git_task.join("environment/Dockerfile")).unwrap();
        assert!(git_df.starts_with("FROM node:22-alpine\n"));
        // Patches must use relative paths inside `packages/agent` so `git apply` works in `/workspace`
        let sol_patch = std::fs::read_to_string(git_task.join("solution/solution.patch")).unwrap();
        assert!(sol_patch.contains("a/src/calc.mjs"));
        assert!(!sol_patch.contains("packages/agent/"));
        assert!(!sol_patch.contains("UNRELATED_WEB_CHANGE"));
        let test_patch = std::fs::read_to_string(git_task.join("tests/test.patch")).unwrap();
        assert!(test_patch.contains("a/tests/calc.test.mjs"));

        // Non-existent --subdir in from-git is rejected cleanly
        assert!(from_git(
            &ctx,
            EnvFromGitArgs {
                source: mono.to_string_lossy().into_owned(),
                base: None,
                head: None,
                commit: Some("HEAD".into()),
                name: Some("mono-bad".into()),
                dir: out_dir.clone(),
                test_globs: vec![],
                test_cmd: None,
                instruction: None,
                base_image: None,
                subdir: Some("packages/missing".into()),
            },
        )
        .is_err());
    }
}
