//! Pure-Rust Harbor/sandbox structural validation, strict `reward.json` parsing,
//! and direct `grad-sandboxd` v1 HTTP verification (`grad envs verify --remote`).

use base64::Engine;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::commands::Ctx;
use crate::output::{CliError, CliResult, EXIT_ERROR};

const COMPOSE_FILENAMES: [&str; 4] = [
    "docker-compose.yaml",
    "docker-compose.yml",
    "compose.yaml",
    "compose.yml",
];

#[derive(Debug, Clone)]
pub struct ParsedTask {
    pub name: String,
    pub path: PathBuf,
    pub mode: String, // "dockerfile" | "compose" | "image" | "sandbox"
    pub image: Option<String>,
    pub dockerfile: Option<PathBuf>,
    pub compose_file: Option<PathBuf>,
    pub primary_service: Option<String>,
    pub cpus: f64,
    pub memory_mb: u64,
    pub disk_mb: u64,
    pub shm_size_mb: Option<u64>,
    pub gpu: u32,
    pub network: String,
    pub egress_allowlist: Vec<String>,
    pub workdir: String,
    pub agent_timeout_s: f64,
    pub verifier_timeout_s: f64,
    pub env: BTreeMap<String, String>,
    pub has_tests: bool,
    pub has_solution: bool,
    pub tests_dir: PathBuf,
    pub solution_dir: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
pub struct StructuralTaskSummary {
    pub name: String,
    pub path: String,
    pub mode: String,
    pub has_tests: bool,
    pub has_solution: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RemoteVerifyResult {
    pub task_name: String,
    pub passed: bool,
    pub reward: f64,
    pub scores: BTreeMap<String, f64>,
    pub baseline_reward: Option<f64>,
    pub baseline_passed: Option<bool>,
    pub solve_exit_code: i32,
    pub solve_output: String,
    pub verifier_exit_code: i32,
    pub verifier_output: String,
    pub duration_s: f64,
    pub error: Option<String>,
}

/// Minimal, zero-dependency TOML subset parser covering Harbor `task.toml`.
#[derive(Debug, Default)]
struct SimpleToml {
    sections: BTreeMap<String, BTreeMap<String, TomlVal>>,
}

#[derive(Debug, Clone)]
enum TomlVal {
    Str(String),
    Float(f64),
    Bool(bool),
    Array(Vec<String>),
}

impl SimpleToml {
    fn parse(text: &str) -> std::result::Result<Self, String> {
        let mut doc = Self::default();
        let mut section = String::new();
        for (idx, raw_line) in text.lines().enumerate() {
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') {
                if !line.ends_with(']') || line.starts_with("[[") {
                    return Err(format!(
                        "line {}: unsupported TOML header '{}'",
                        idx + 1,
                        line
                    ));
                }
                section = line[1..line.len() - 1].trim().to_string();
                doc.sections.entry(section.clone()).or_default();
                continue;
            }
            let Some((raw_key, raw_val)) = line.split_once('=') else {
                return Err(format!(
                    "line {}: expected key = value, got '{}'",
                    idx + 1,
                    line
                ));
            };
            let key = raw_key
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .to_string();
            if key.is_empty() {
                return Err(format!("line {}: empty key", idx + 1));
            }
            let val = parse_toml_value(raw_val.trim(), idx + 1)?;
            doc.sections
                .entry(section.clone())
                .or_default()
                .insert(key, val);
        }
        Ok(doc)
    }

    fn get(&self, section: &str, key: &str) -> Option<&TomlVal> {
        self.sections.get(section)?.get(key)
    }

    fn get_str(&self, section: &str, key: &str) -> Option<String> {
        match self.get(section, key)? {
            TomlVal::Str(s) => Some(s.clone()),
            _ => None,
        }
    }

    fn get_f64(&self, section: &str, key: &str) -> Option<f64> {
        match self.get(section, key)? {
            TomlVal::Float(v) => Some(*v),
            _ => None,
        }
    }

    fn get_bool(&self, section: &str, key: &str) -> Option<bool> {
        match self.get(section, key)? {
            TomlVal::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn get_str_array(&self, section: &str, key: &str) -> Vec<String> {
        match self.get(section, key) {
            Some(TomlVal::Array(arr)) => arr.clone(),
            _ => Vec::new(),
        }
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '#' && !in_single && !in_double {
            return &line[..i];
        }
    }
    line
}

fn parse_toml_value(raw: &str, line_no: usize) -> std::result::Result<TomlVal, String> {
    if raw == "true" {
        return Ok(TomlVal::Bool(true));
    }
    if raw == "false" {
        return Ok(TomlVal::Bool(false));
    }
    if (raw.starts_with('"') && raw.ends_with('"') && raw.len() >= 2)
        || (raw.starts_with('\'') && raw.ends_with('\'') && raw.len() >= 2)
    {
        if raw.starts_with('"') {
            if let Ok(s) = serde_json::from_str::<String>(raw) {
                return Ok(TomlVal::Str(s));
            }
        }
        return Ok(TomlVal::Str(raw[1..raw.len() - 1].to_string()));
    }
    if raw.starts_with('[') && raw.ends_with(']') {
        let inner = raw[1..raw.len() - 1].trim();
        let mut items = Vec::new();
        if !inner.is_empty() {
            for part in split_top_level_commas(inner) {
                let p = part.trim();
                if p.is_empty() {
                    continue;
                }
                match parse_toml_value(p, line_no)? {
                    TomlVal::Str(s) => items.push(s),
                    TomlVal::Float(v) => items.push(v.to_string()),
                    TomlVal::Bool(b) => items.push(b.to_string()),
                    TomlVal::Array(_) => {}
                }
            }
        }
        return Ok(TomlVal::Array(items));
    }
    if let Ok(v) = raw.replace('_', "").parse::<f64>() {
        if v.is_finite() {
            return Ok(TomlVal::Float(v));
        }
    }
    Err(format!("line {}: invalid TOML value '{}'", line_no, raw))
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (i, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == ',' && !in_single && !in_double {
            out.push(&s[start..i]);
            start = i + 1;
        }
    }
    out.push(&s[start..]);
    out
}

fn parse_memory_mb(val: Option<&TomlVal>, default: u64) -> u64 {
    match val {
        Some(TomlVal::Float(v)) if *v > 0.0 => (*v).round() as u64,
        Some(TomlVal::Str(s)) => {
            let clean = s.trim().to_ascii_lowercase();
            let digits: String = clean
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            let unit = clean[digits.len()..].trim();
            if let Ok(num) = digits.parse::<f64>() {
                if num > 0.0 {
                    return if unit.starts_with('g') {
                        (num * 1024.0).round() as u64
                    } else if unit.starts_with('k') {
                        (num / 1024.0).round().max(1.0) as u64
                    } else {
                        num.round() as u64
                    };
                }
            }
            default
        }
        _ => default,
    }
}

fn detect_dockerfile_workdir(path: &Path) -> Option<String> {
    let content = std::fs::read_to_string(path).ok()?;
    let mut last = None;
    for line in content.lines() {
        let trimmed = line.trim();
        let mut parts = trimmed.split_whitespace();
        if let (Some(kw), Some(dir)) = (parts.next(), parts.next()) {
            if kw.eq_ignore_ascii_case("WORKDIR") {
                let cleaned = dir.trim_matches('"').trim_matches('\'');
                if cleaned.starts_with('/') {
                    last = Some(cleaned.to_string());
                }
            }
        }
    }
    last
}

fn detect_compose_primary(path: &Path) -> CliResult<Option<String>> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| CliError::new(EXIT_ERROR, "io_error", format!("{}: {}", path.display(), e)))?;
    let doc: serde_norway::Value = serde_norway::from_str(&raw).map_err(|e| {
        CliError::usage(format!("invalid Compose YAML in {}: {}", path.display(), e))
    })?;
    let Some(services) = doc.get("services").and_then(|s| s.as_mapping()) else {
        return Err(CliError::usage(format!(
            "Compose file {} must define a non-empty 'services' mapping",
            path.display()
        )));
    };
    let names: Vec<String> = services
        .keys()
        .filter_map(|k| k.as_str().map(str::to_string))
        .collect();
    if names.is_empty() {
        return Err(CliError::usage(format!(
            "Compose file {} must define at least one service",
            path.display()
        )));
    }
    for pref in ["main", "client", "app"] {
        if names.iter().any(|n| n == pref) {
            return Ok(Some(pref.to_string()));
        }
    }
    Ok(names.into_iter().next())
}

fn discover_harbor_dirs(root: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if root.join("task.toml").is_file() && root.join("instruction.md").is_file() {
        out.push(root.to_path_buf());
        return;
    }
    if depth >= 3 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(root) else {
        return;
    };
    let mut children: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| !n.starts_with('.'))
        })
        .collect();
    children.sort();
    for child in children {
        discover_harbor_dirs(&child, depth + 1, out);
    }
}

fn parse_harbor_task_dir(dir: &Path) -> CliResult<ParsedTask> {
    let toml_path = dir.join("task.toml");
    let inst_path = dir.join("instruction.md");
    let toml_text = std::fs::read_to_string(&toml_path)
        .map_err(|e| CliError::usage(format!("failed to read {}: {}", toml_path.display(), e)))?;
    let inst_text = std::fs::read_to_string(&inst_path)
        .map_err(|e| CliError::usage(format!("failed to read {}: {}", inst_path.display(), e)))?;
    if inst_text.trim().is_empty() {
        return Err(CliError::usage(format!(
            "{} must not be empty",
            inst_path.display()
        )));
    }

    let parsed = SimpleToml::parse(&toml_text)
        .map_err(|e| CliError::usage(format!("invalid TOML in {}: {}", toml_path.display(), e)))?;

    let default_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("task")
        .to_string();
    let name = parsed
        .get_str("metadata", "name")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_name);

    let agent_timeout_s = parsed
        .get_f64("agent", "timeout_sec")
        .or_else(|| parsed.get_f64("agent", "timeout_s"))
        .unwrap_or(600.0);
    let verifier_timeout_s = parsed
        .get_f64("verifier", "timeout_sec")
        .or_else(|| parsed.get_f64("verifier", "timeout_s"))
        .unwrap_or(300.0);
    if agent_timeout_s <= 0.0 || verifier_timeout_s <= 0.0 {
        return Err(CliError::usage(format!(
            "{}: timeouts must be positive numbers",
            toml_path.display()
        )));
    }

    let cpus = parsed
        .get_f64("environment", "cpus")
        .or_else(|| parsed.get_f64("environment", "cpu"))
        .unwrap_or(2.0);
    if cpus <= 0.0 {
        return Err(CliError::usage(format!(
            "{}: environment.cpus must be positive",
            toml_path.display()
        )));
    }
    let memory_mb = parse_memory_mb(
        parsed
            .get("environment", "memory_mb")
            .or_else(|| parsed.get("environment", "memory")),
        2048,
    );
    let disk_mb = parse_memory_mb(
        parsed
            .get("environment", "storage_mb")
            .or_else(|| parsed.get("environment", "disk_mb")),
        10240,
    );
    let shm_size_mb = parsed
        .get("environment", "shm_size_mb")
        .or_else(|| parsed.get("environment", "shm_size"))
        .map(|v| parse_memory_mb(Some(v), 64));
    let gpu = parsed
        .get_f64("environment", "gpus")
        .or_else(|| parsed.get_f64("environment", "gpu"))
        .map(|v| v.max(0.0) as u32)
        .unwrap_or(0);

    let allow_internet = parsed
        .get_bool("environment", "allow_internet")
        .unwrap_or(false);
    let network = if let Some(raw_net) = parsed.get_str("environment", "network") {
        match raw_net.trim().to_ascii_lowercase().as_str() {
            "none" => "none".to_string(),
            "egress_allowlist" | "allowlist" => "egress_allowlist".to_string(),
            "full" | "bridge" => "full".to_string(),
            other => {
                return Err(CliError::usage(format!(
                    "{}: invalid environment.network '{}' (expected none, egress_allowlist, or full)",
                    toml_path.display(),
                    other
                )));
            }
        }
    } else if allow_internet {
        "full".to_string()
    } else {
        "none".to_string()
    };
    let egress_allowlist = parsed.get_str_array("environment", "egress_allowlist");

    let image = parsed
        .get_str("environment", "docker_image")
        .or_else(|| parsed.get_str("environment", "image"))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let env_dir = dir.join("environment");
    let mut compose_file = None;
    let mut dockerfile = None;
    if env_dir.is_dir() {
        for cand in COMPOSE_FILENAMES {
            let p = env_dir.join(cand);
            if p.is_file() {
                compose_file = Some(p);
                break;
            }
        }
        if compose_file.is_none() && env_dir.join("Dockerfile").is_file() {
            dockerfile = Some(env_dir.join("Dockerfile"));
        }
    }

    if image.is_none() && compose_file.is_none() && dockerfile.is_none() {
        return Err(CliError::usage(format!(
            "{}: missing container source (expected environment/Dockerfile, environment/docker-compose.yaml, or environment.docker_image)",
            dir.display()
        )));
    }

    let primary_service = if let Some(explicit) = parsed
        .get_str("environment", "primary_service")
        .filter(|s| !s.trim().is_empty())
    {
        if let Some(cf) = &compose_file {
            let _ = detect_compose_primary(cf)?;
        }
        Some(explicit)
    } else if let Some(cf) = &compose_file {
        detect_compose_primary(cf)?
    } else {
        None
    };

    let workdir = parsed
        .get_str("environment", "workdir")
        .filter(|s| s.starts_with('/'))
        .or_else(|| dockerfile.as_deref().and_then(detect_dockerfile_workdir))
        .unwrap_or_else(|| "/workspace".into());

    let mut env = BTreeMap::new();
    if let Some(env_tbl) = parsed.sections.get("environment.env") {
        for (k, v) in env_tbl {
            let s = match v {
                TomlVal::Str(x) => x.clone(),
                TomlVal::Float(x) => x.to_string(),
                TomlVal::Bool(x) => x.to_string(),
                TomlVal::Array(x) => x.join(","),
            };
            env.insert(k.clone(), s);
        }
    }

    let mode = if compose_file.is_some() {
        "compose"
    } else if image.is_some() {
        "image"
    } else {
        "dockerfile"
    }
    .to_string();

    let tests_dir = dir.join("tests");
    let solution_dir = dir.join("solution");
    let has_tests = tests_dir.join("test.sh").is_file();
    let has_solution = solution_dir.join("solve.sh").is_file();

    let has_image = image.is_some();
    Ok(ParsedTask {
        name,
        path: dir.to_path_buf(),
        mode,
        image,
        dockerfile: if has_image || compose_file.is_some() {
            None
        } else {
            dockerfile
        },
        compose_file,
        primary_service,
        cpus,
        memory_mb,
        disk_mb,
        shm_size_mb,
        gpu,
        network,
        egress_allowlist,
        workdir,
        agent_timeout_s,
        verifier_timeout_s,
        env,
        has_tests,
        has_solution,
        tests_dir,
        solution_dir,
    })
}

/// Discover and structurally validate Harbor or Sandbox tasks in a directory purely in Rust.
pub fn validate_directory_native(root: &Path) -> CliResult<(Vec<ParsedTask>, Vec<String>)> {
    if !root.exists() {
        return Err(CliError::usage(format!(
            "environment path '{}' does not exist",
            root.display()
        )));
    }
    if !root.is_dir() {
        return Err(CliError::usage(format!(
            "environment path '{}' is not a directory",
            root.display()
        )));
    }

    let mut harbor_dirs = Vec::new();
    discover_harbor_dirs(root, 0, &mut harbor_dirs);

    let mut tasks = Vec::new();
    let mut warnings = Vec::new();

    if !harbor_dirs.is_empty() {
        for dir in harbor_dirs {
            let task = parse_harbor_task_dir(&dir)?;
            if !task.has_tests {
                warnings.push(format!(
                    "Task '{}' has no tests/test.sh verifier script.",
                    task.name
                ));
            }
            tasks.push(task);
        }
    } else {
        // Fallback: plain sandbox directory (Dockerfile or Compose at root or environment/)
        let env_dir = root.join("environment");
        let search_dir = if env_dir.is_dir() { &env_dir } else { root };
        let compose_file = COMPOSE_FILENAMES
            .iter()
            .map(|c| search_dir.join(c))
            .find(|p| p.is_file());
        let dockerfile = if compose_file.is_none() && search_dir.join("Dockerfile").is_file() {
            Some(search_dir.join("Dockerfile"))
        } else {
            None
        };
        if compose_file.is_none() && dockerfile.is_none() {
            return Err(CliError::usage(format!(
                "No Harbor tasks (task.toml + instruction.md) or Dockerfile/Compose stack found in {}",
                root.display()
            )));
        }
        let primary_service = match &compose_file {
            Some(cf) => detect_compose_primary(cf)?,
            None => None,
        };
        let workdir = dockerfile
            .as_deref()
            .and_then(detect_dockerfile_workdir)
            .unwrap_or_else(|| "/workspace".into());
        let name = root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("sandbox")
            .to_string();
        let tests_dir = root.join("tests");
        let solution_dir = root.join("solution");
        tasks.push(ParsedTask {
            name,
            path: root.to_path_buf(),
            mode: if compose_file.is_some() {
                "compose".into()
            } else {
                "sandbox".into()
            },
            image: None,
            dockerfile,
            compose_file,
            primary_service,
            cpus: 2.0,
            memory_mb: 2048,
            disk_mb: 10240,
            shm_size_mb: None,
            gpu: 0,
            network: "none".into(),
            egress_allowlist: Vec::new(),
            workdir,
            agent_timeout_s: 600.0,
            verifier_timeout_s: 300.0,
            env: BTreeMap::new(),
            has_tests: tests_dir.join("test.sh").is_file(),
            has_solution: solution_dir.join("solve.sh").is_file(),
            tests_dir,
            solution_dir,
        });
    }

    // Warn if .git/ exists in any build context (grad envs push strips .git/)
    let mut git_seen = std::collections::BTreeSet::new();
    for t in &tasks {
        for cand in [t.path.join(".git"), t.path.join("environment/.git")] {
            if cand.exists() && git_seen.insert(cand.clone()) {
                warnings.push(format!(
                    "Build context contains {}: `grad envs push` strips .git/, which can break setuptools_scm or git-dependent builds remotely (set SETUPTOOLS_SCM_PRETEND_VERSION or remove .git/ from the context).",
                    cand.display()
                ));
            }
        }
    }

    Ok((tasks, warnings))
}

/// Strict `reward.json` parser matching Python `parse_reward_json` and TS `parseRewardJson`.
pub fn parse_reward_json(raw: &str) -> Option<(f64, BTreeMap<String, f64>)> {
    let parsed: Value = serde_json::from_str(raw.trim()).ok()?;
    let coerce = |v: &Value| -> Option<f64> {
        match v {
            Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            Value::Number(n) => {
                let f = n.as_f64()?;
                if f.is_finite() && (0.0..=1.0).contains(&f) {
                    Some(f)
                } else {
                    None
                }
            }
            _ => None,
        }
    };

    if let Some(val) = coerce(&parsed) {
        let mut scores = BTreeMap::new();
        scores.insert("reward".into(), val);
        return Some((val, scores));
    }

    let obj = parsed.as_object()?;
    let has_reward = obj.contains_key("reward");
    let has_scores = obj.contains_key("scores");
    if !has_reward && !has_scores {
        return None;
    }

    let mut scores = BTreeMap::new();
    if let Some(score_map) = obj.get("scores").and_then(|v| v.as_object()) {
        for (k, v) in score_map {
            if let Some(f) = coerce(v) {
                scores.insert(k.clone(), f);
            }
        }
    }
    if let Some(r_val) = obj.get("reward").and_then(coerce) {
        scores.insert("reward".into(), r_val);
    }
    if scores.is_empty() {
        return None;
    }
    let reward = match scores.get("reward").copied() {
        Some(r) => r,
        None => {
            let mean = scores.values().sum::<f64>() / (scores.len() as f64);
            scores.insert("reward".into(), mean);
            mean
        }
    };
    Some((reward, scores))
}

/// Resolve `sandbox_url` and `sandbox_token` from CLI flags, env vars, or the active CLI profile.
pub fn resolve_sandboxd_config(
    ctx: &Ctx,
    flag_url: Option<&str>,
    flag_token: Option<&str>,
) -> CliResult<(String, Option<String>)> {
    let mut url = flag_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("GRAD_SANDBOX_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        });
    let mut token = flag_token
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("GRAD_SANDBOX_TOKEN")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        });

    if url.is_none() || token.is_none() {
        if let Ok(path) = crate::commands::auth::config_path() {
            if let Ok(file) = grad_sdk::ConfigFile::load(&path) {
                let env_prof = std::env::var("GRADIATED_PROFILE").ok();
                let prof_name = ctx
                    .global
                    .profile
                    .as_deref()
                    .or(env_prof.as_deref())
                    .or_else(|| file.extra.get("default_profile").and_then(|v| v.as_str()))
                    .unwrap_or("local");
                if let Some(prof) = file.profiles.get(prof_name) {
                    if url.is_none() {
                        url = prof
                            .extra
                            .get("sandbox_url")
                            .and_then(|v| v.as_str())
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                    }
                    if token.is_none() {
                        token = prof
                            .extra
                            .get("sandbox_token")
                            .and_then(|v| v.as_str())
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                    }
                }
            }
        }
    }

    let Some(base_url) = url else {
        return Err(CliError::usage(
            "remote verification/shell requires a grad-sandboxd URL",
        )
        .hint(
            "Pass --sandbox-url URL, set GRAD_SANDBOX_URL, or start the local sandbox daemon with `grad local up --sandboxes`.",
        ));
    };
    Ok((base_url.trim_end_matches('/').to_string(), token))
}

/// Download a registered environment ref (`name@v1`, `env_...`) and unpack into a temp directory.
pub async fn download_registered_env(ctx: &Ctx, reference: &str) -> CliResult<TempEnvDir> {
    let c = ctx.client().await?;
    let env = c.environments().get(reference, true).await?;
    let Some(bundle_url) = env.bundle_url.as_deref() else {
        return Err(CliError::general(
            "missing_bundle_url",
            format!("server did not return bundle_url for '{}'", reference),
        ));
    };
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|e| CliError::general("http_error", e.to_string()))?;
    let resp = http
        .get(bundle_url)
        .send()
        .await
        .map_err(|e| CliError::general("bundle_download_failed", e.to_string()))?;
    if !resp.status().is_success() {
        return Err(CliError::general(
            "bundle_download_failed",
            format!(
                "HTTP {} downloading bundle for '{}'",
                resp.status(),
                reference
            ),
        ));
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| CliError::general("bundle_download_failed", e.to_string()))?;
    if !env.bundle_sha256.is_empty() {
        let actual = grad_sdk::sha256_hex(&bytes);
        if actual != env.bundle_sha256 {
            return Err(CliError::general(
                "bundle_integrity_error",
                format!(
                    "SHA-256 mismatch for '{}': expected {}, got {}",
                    reference, env.bundle_sha256, actual
                ),
            ));
        }
    }
    let tmp = TempEnvDir::new("grad-env-remote")?;
    grad_sdk::unpack_environment_bundle(&bytes, &tmp.path)?;
    Ok(tmp)
}

pub struct TempEnvDir {
    pub path: PathBuf,
}

impl TempEnvDir {
    pub fn new(prefix: &str) -> CliResult<Self> {
        let mut rand_bytes = [0u8; 8];
        getrandom::getrandom(&mut rand_bytes)
            .map_err(|e| CliError::general("rng_error", e.to_string()))?;
        let path = std::env::temp_dir().join(format!("{}-{}", prefix, hex::encode(rand_bytes)));
        std::fs::create_dir_all(&path)
            .map_err(|e| CliError::general("io_error", format!("{}: {}", path.display(), e)))?;
        Ok(Self { path })
    }

    pub fn unwrapped_root(&self) -> PathBuf {
        let entries: Vec<PathBuf> = std::fs::read_dir(&self.path)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .collect();
        if entries.len() == 1 && entries[0].is_dir() {
            let inner = &entries[0];
            let is_env = inner.join("task.toml").is_file()
                || inner.join("Dockerfile").is_file()
                || inner.join("environment/Dockerfile").is_file()
                || COMPOSE_FILENAMES.iter().any(|c| {
                    inner.join(c).is_file() || inner.join("environment").join(c).is_file()
                });
            if is_env {
                return inner.clone();
            }
        }
        self.path.clone()
    }
}

impl Drop for TempEnvDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Minimal async HTTP client for `grad-sandboxd` v1.
pub struct SandboxdHttpClient {
    base_url: String,
    token: Option<String>,
    http: reqwest::Client,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct SandboxExecResp {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    #[allow(dead_code)]
    pub duration_s: f64,
    #[allow(dead_code)]
    pub timed_out: bool,
}

impl SandboxdHttpClient {
    pub fn new(base_url: String, token: Option<String>) -> CliResult<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(360))
            .build()
            .map_err(|e| CliError::general("http_error", e.to_string()))?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            token,
            http,
        })
    }

    fn auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.token {
            Some(tok) => req.bearer_auth(tok),
            None => req,
        }
    }

    pub async fn create_sandbox(&self, task: &ParsedTask, rollout_id: &str) -> CliResult<String> {
        let mut spec = json!({
            "cpu": task.cpus,
            "memory_mb": task.memory_mb,
            "disk_mb": task.disk_mb,
            "gpu": task.gpu,
            "network": task.network,
            "egress_allowlist": task.egress_allowlist,
            "env": task.env,
            "workdir": task.workdir,
            "timeout_s": (task.agent_timeout_s + task.verifier_timeout_s).max(60.0),
        });
        if let Some(shm) = task.shm_size_mb {
            spec["shm_size_mb"] = json!(shm);
        }
        if let Some(img) = &task.image {
            spec["image"] = json!(img);
        } else if let Some(cf) = &task.compose_file {
            let compose_yaml = std::fs::read_to_string(cf)
                .map_err(|e| CliError::general("io_error", format!("{}: {}", cf.display(), e)))?;
            spec["compose_yaml"] = json!(compose_yaml);
            if let Some(parent) = cf.parent() {
                let tar = grad_sdk::pack_environment_dir(parent)?;
                spec["compose_files_tar_b64"] =
                    json!(base64::engine::general_purpose::STANDARD.encode(tar));
            }
            if let Some(primary) = &task.primary_service {
                spec["primary_service"] = json!(primary);
            }
        } else if let Some(df) = &task.dockerfile {
            let context = df.parent().unwrap_or(&task.path);
            let tar = grad_sdk::pack_environment_dir(context)?;
            spec["dockerfile_tar_b64"] =
                json!(base64::engine::general_purpose::STANDARD.encode(tar));
            if let Some(name) = df.file_name().and_then(|n| n.to_str()) {
                if name != "Dockerfile" {
                    spec["dockerfile_path"] = json!(name);
                }
            }
        }

        let body = json!({
            "spec": spec,
            "driver": "auto",
            "ttl_s": ((task.agent_timeout_s + task.verifier_timeout_s).max(120.0) + 120.0),
            "rollout_id": rollout_id,
        });
        let resp = self
            .auth(self.http.post(format!("{}/v1/sandboxes", self.base_url)))
            .json(&body)
            .timeout(Duration::from_secs(360))
            .send()
            .await
            .map_err(|e| {
                CliError::general(
                    "sandboxd_error",
                    format!("POST {}/v1/sandboxes failed: {}", self.base_url, e),
                )
            })?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(CliError::general(
                "sandboxd_error",
                format!("grad-sandboxd create failed (HTTP {}): {}", status, text),
            ));
        }
        let parsed: Value = serde_json::from_str(&text)
            .map_err(|e| CliError::general("sandboxd_error", format!("invalid JSON: {}", e)))?;
        parsed
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .ok_or_else(|| CliError::general("sandboxd_error", "POST /v1/sandboxes returned no id"))
    }

    pub async fn exec(
        &self,
        sandbox_id: &str,
        command: &str,
        cwd: Option<&str>,
        timeout_s: f64,
    ) -> CliResult<SandboxExecResp> {
        let mut body = json!({
            "command": command,
            "timeout_s": timeout_s,
        });
        if let Some(dir) = cwd {
            body["cwd"] = json!(dir);
        }
        let resp = self
            .auth(self.http.post(format!(
                "{}/v1/sandboxes/{}/exec",
                self.base_url, sandbox_id
            )))
            .json(&body)
            .timeout(Duration::from_secs_f64((timeout_s + 30.0).max(60.0)))
            .send()
            .await
            .map_err(|e| CliError::general("sandboxd_error", format!("exec failed: {}", e)))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(CliError::general(
                "sandboxd_error",
                format!("grad-sandboxd exec failed (HTTP {}): {}", status, text),
            ));
        }
        serde_json::from_str(&text)
            .map_err(|e| CliError::general("sandboxd_error", format!("invalid exec JSON: {}", e)))
    }

    pub async fn upload_dir(
        &self,
        sandbox_id: &str,
        local_dir: &Path,
        dest: &str,
    ) -> CliResult<()> {
        let tar = grad_sdk::pack_environment_dir(local_dir)?;
        let resp = self
            .auth(self.http.post(format!(
                "{}/v1/sandboxes/{}/archive/upload",
                self.base_url, sandbox_id
            )))
            .query(&[("dest", dest)])
            .header("Content-Type", "application/gzip")
            .body(tar)
            .send()
            .await
            .map_err(|e| CliError::general("sandboxd_error", format!("upload failed: {}", e)))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(CliError::general(
                "sandboxd_error",
                format!(
                    "archive upload to {} failed (HTTP {}): {}",
                    dest, status, text
                ),
            ));
        }
        Ok(())
    }

    pub async fn write_file(&self, sandbox_id: &str, path: &str, data: &[u8]) -> CliResult<()> {
        let resp = self
            .auth(self.http.put(format!(
                "{}/v1/sandboxes/{}/files",
                self.base_url, sandbox_id
            )))
            .query(&[("path", path)])
            .header("Content-Type", "application/octet-stream")
            .body(data.to_vec())
            .send()
            .await
            .map_err(|e| {
                CliError::general("sandboxd_error", format!("write_file failed: {}", e))
            })?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(CliError::general(
                "sandboxd_error",
                format!("write_file {} failed (HTTP {}): {}", path, status, text),
            ));
        }
        Ok(())
    }

    pub async fn read_file_optional(&self, sandbox_id: &str, path: &str) -> Option<String> {
        let resp = self
            .auth(self.http.get(format!(
                "{}/v1/sandboxes/{}/files",
                self.base_url, sandbox_id
            )))
            .query(&[("path", path)])
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        resp.text().await.ok()
    }

    pub async fn delete_sandbox(&self, sandbox_id: &str) {
        let _ = self
            .auth(
                self.http
                    .delete(format!("{}/v1/sandboxes/{}", self.base_url, sandbox_id)),
            )
            .timeout(Duration::from_secs(30))
            .send()
            .await;
    }
}

async fn run_verifier_on_sandbox(
    client: &SandboxdHttpClient,
    sandbox_id: &str,
    task: &ParsedTask,
) -> CliResult<(f64, BTreeMap<String, f64>, i32, String)> {
    if task.tests_dir.is_dir() {
        client
            .upload_dir(sandbox_id, &task.tests_dir, "/tests")
            .await?;
    }
    let _ = client
        .write_file(sandbox_id, "/logs/verifier/.keep", b"")
        .await;
    let ver = client
        .exec(
            sandbox_id,
            "mkdir -p /logs/verifier && bash /tests/test.sh",
            Some(&task.workdir),
            task.verifier_timeout_s,
        )
        .await?;
    let combined = combine_output(&ver.stdout, &ver.stderr);

    if let Some(raw_json) = client
        .read_file_optional(sandbox_id, "/logs/verifier/reward.json")
        .await
    {
        if let Some((reward, scores)) = parse_reward_json(&raw_json) {
            return Ok((reward, scores, ver.exit_code, combined));
        }
    }
    if let Some(raw_txt) = client
        .read_file_optional(sandbox_id, "/logs/verifier/reward.txt")
        .await
    {
        if let Some(first) = raw_txt.trim().lines().next() {
            if let Ok(num) = first.trim().parse::<f64>() {
                if num.is_finite() && (0.0..=1.0).contains(&num) {
                    let mut scores = BTreeMap::new();
                    scores.insert("reward".into(), num);
                    return Ok((num, scores, ver.exit_code, combined));
                }
            }
        }
    }
    let reward = if ver.exit_code == 0 { 1.0 } else { 0.0 };
    let mut scores = BTreeMap::new();
    scores.insert("reward".into(), reward);
    Ok((reward, scores, ver.exit_code, combined))
}

fn combine_output(stdout: &str, stderr: &str) -> String {
    match (stdout.is_empty(), stderr.is_empty()) {
        (true, true) => String::new(),
        (false, true) => stdout.to_string(),
        (true, false) => stderr.to_string(),
        (false, false) => {
            if stdout.ends_with('\n') {
                format!("{}{}", stdout, stderr)
            } else {
                format!("{}\n{}", stdout, stderr)
            }
        }
    }
}

/// Execute baseline and/or oracle verification remotely against `grad-sandboxd` purely in Rust.
pub async fn verify_tasks_remote(
    client: &SandboxdHttpClient,
    tasks: &[ParsedTask],
    run_oracle: bool,
    check_baseline: bool,
) -> Vec<RemoteVerifyResult> {
    let mut results = Vec::new();
    for task in tasks {
        let start = Instant::now();
        if run_oracle && !task.has_solution {
            results.push(RemoteVerifyResult {
                task_name: task.name.clone(),
                passed: false,
                reward: 0.0,
                scores: BTreeMap::new(),
                baseline_reward: None,
                baseline_passed: None,
                solve_exit_code: -1,
                solve_output: String::new(),
                verifier_exit_code: -1,
                verifier_output: String::new(),
                duration_s: start.elapsed().as_secs_f64(),
                error: Some(format!(
                    "Missing oracle script: {}",
                    task.solution_dir.join("solve.sh").display()
                )),
            });
            continue;
        }

        let mut baseline_reward = None;
        let mut baseline_passed = None;

        if check_baseline {
            match client
                .create_sandbox(task, &format!("baseline_{}", task.name))
                .await
            {
                Ok(sbx_id) => {
                    let ver_res = run_verifier_on_sandbox(client, &sbx_id, task).await;
                    client.delete_sandbox(&sbx_id).await;
                    match ver_res {
                        Ok((b_rew, b_scores, v_code, v_out)) => {
                            baseline_reward = Some(b_rew);
                            let b_ok = b_rew == 0.0;
                            baseline_passed = Some(b_ok);
                            if !b_ok {
                                results.push(RemoteVerifyResult {
                                    task_name: task.name.clone(),
                                    passed: false,
                                    reward: 0.0,
                                    scores: b_scores,
                                    baseline_reward,
                                    baseline_passed,
                                    solve_exit_code: -1,
                                    solve_output: String::new(),
                                    verifier_exit_code: v_code,
                                    verifier_output: v_out,
                                    duration_s: start.elapsed().as_secs_f64(),
                                    error: Some(format!(
                                        "Baseline check failed: verifier returned reward={:.3} (expected 0.0) before running solution/solve.sh",
                                        b_rew
                                    )),
                                });
                                continue;
                            }
                            if !run_oracle {
                                results.push(RemoteVerifyResult {
                                    task_name: task.name.clone(),
                                    passed: true,
                                    reward: b_rew,
                                    scores: b_scores,
                                    baseline_reward,
                                    baseline_passed,
                                    solve_exit_code: -1,
                                    solve_output: String::new(),
                                    verifier_exit_code: v_code,
                                    verifier_output: v_out,
                                    duration_s: start.elapsed().as_secs_f64(),
                                    error: None,
                                });
                                continue;
                            }
                        }
                        Err(e) => {
                            results.push(RemoteVerifyResult {
                                task_name: task.name.clone(),
                                passed: false,
                                reward: 0.0,
                                scores: BTreeMap::new(),
                                baseline_reward: None,
                                baseline_passed: Some(false),
                                solve_exit_code: -1,
                                solve_output: String::new(),
                                verifier_exit_code: -1,
                                verifier_output: String::new(),
                                duration_s: start.elapsed().as_secs_f64(),
                                error: Some(format!("Baseline check error: {}", e.message)),
                            });
                            continue;
                        }
                    }
                }
                Err(e) => {
                    results.push(RemoteVerifyResult {
                        task_name: task.name.clone(),
                        passed: false,
                        reward: 0.0,
                        scores: BTreeMap::new(),
                        baseline_reward: None,
                        baseline_passed: Some(false),
                        solve_exit_code: -1,
                        solve_output: String::new(),
                        verifier_exit_code: -1,
                        verifier_output: String::new(),
                        duration_s: start.elapsed().as_secs_f64(),
                        error: Some(e.message),
                    });
                    continue;
                }
            }
        }

        match client
            .create_sandbox(task, &format!("oracle_{}", task.name))
            .await
        {
            Ok(sbx_id) => {
                let outcome = async {
                    client
                        .upload_dir(&sbx_id, &task.solution_dir, "/solution")
                        .await?;
                    let solve = client
                        .exec(
                            &sbx_id,
                            "bash /solution/solve.sh",
                            Some(&task.workdir),
                            task.agent_timeout_s,
                        )
                        .await?;
                    let solve_out = combine_output(&solve.stdout, &solve.stderr);
                    let (reward, scores, v_code, v_out) =
                        run_verifier_on_sandbox(client, &sbx_id, task).await?;
                    Ok::<_, CliError>((solve.exit_code, solve_out, reward, scores, v_code, v_out))
                }
                .await;
                client.delete_sandbox(&sbx_id).await;

                match outcome {
                    Ok((s_code, s_out, reward, scores, v_code, v_out)) => {
                        let passed = s_code == 0 && reward >= 1.0;
                        results.push(RemoteVerifyResult {
                            task_name: task.name.clone(),
                            passed,
                            reward,
                            scores,
                            baseline_reward,
                            baseline_passed,
                            solve_exit_code: s_code,
                            solve_output: s_out,
                            verifier_exit_code: v_code,
                            verifier_output: v_out,
                            duration_s: start.elapsed().as_secs_f64(),
                            error: None,
                        });
                    }
                    Err(e) => {
                        results.push(RemoteVerifyResult {
                            task_name: task.name.clone(),
                            passed: false,
                            reward: 0.0,
                            scores: BTreeMap::new(),
                            baseline_reward,
                            baseline_passed,
                            solve_exit_code: -1,
                            solve_output: String::new(),
                            verifier_exit_code: -1,
                            verifier_output: String::new(),
                            duration_s: start.elapsed().as_secs_f64(),
                            error: Some(e.message),
                        });
                    }
                }
            }
            Err(e) => {
                results.push(RemoteVerifyResult {
                    task_name: task.name.clone(),
                    passed: false,
                    reward: 0.0,
                    scores: BTreeMap::new(),
                    baseline_reward,
                    baseline_passed,
                    solve_exit_code: -1,
                    solve_output: String::new(),
                    verifier_exit_code: -1,
                    verifier_output: String::new(),
                    duration_s: start.elapsed().as_secs_f64(),
                    error: Some(e.message),
                });
            }
        }
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn strict_reward_json_never_flattens_metrics_or_clamps_counters() {
        let (r, scores) = parse_reward_json(
            r#"{"reward": 0.75, "scores": {"unit": 1.0, "out_of_range": 4.0}, "metrics": {"tests_failed": 1}, "tests_passed": 3}"#,
        )
        .unwrap();
        assert!((r - 0.75).abs() < 1e-9);
        assert_eq!(scores.get("reward"), Some(&0.75));
        assert_eq!(scores.get("unit"), Some(&1.0));
        assert!(!scores.contains_key("out_of_range"));
        assert!(!scores.contains_key("tests_failed"));
        assert!(!scores.contains_key("tests_passed"));

        // Invalid out-of-range top-level reward is rejected.
        assert!(parse_reward_json(r#"{"reward": 1.5}"#).is_none());
        // Bare scalar in [0, 1] works.
        assert_eq!(parse_reward_json("1.0").unwrap().0, 1.0);
    }

    #[test]
    fn validate_directory_native_detects_harbor_and_warns_on_git_dir() {
        let tmp = TempEnvDir::new("grad-verify-native").unwrap();
        std::fs::create_dir_all(tmp.path.join("environment/.git")).unwrap();
        std::fs::create_dir_all(tmp.path.join("tests")).unwrap();
        std::fs::create_dir_all(tmp.path.join("solution")).unwrap();
        std::fs::write(
            tmp.path.join("task.toml"),
            "version = \"1.0\"\n[metadata]\nname = \"demo\"\n[environment]\ncpus = 2\nmemory_mb = 1024\nshm_size_mb = 512\nallow_internet = false\n",
        )
        .unwrap();
        std::fs::write(tmp.path.join("instruction.md"), "Solve it.\n").unwrap();
        std::fs::write(tmp.path.join("environment/Dockerfile"), "FROM alpine\n").unwrap();
        std::fs::write(tmp.path.join("tests/test.sh"), "#!/bin/sh\n").unwrap();
        std::fs::write(tmp.path.join("solution/solve.sh"), "#!/bin/sh\n").unwrap();

        let (tasks, warnings) = validate_directory_native(&tmp.path).unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].name, "demo");
        assert_eq!(tasks[0].shm_size_mb, Some(512));
        assert_eq!(tasks[0].network, "none");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains(".git/"));
    }

    async fn spawn_mock_sandboxd(
        baseline_reward: &'static str,
        oracle_reward: &'static str,
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let log_clone = log.clone();

        tokio::spawn(async move {
            let mut next_id = 0u32;
            let mut solved: std::collections::HashSet<String> = std::collections::HashSet::new();
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                while let Ok(n) = sock.read(&mut tmp).await {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.eq_ignore_ascii_case("content-length") {
                                        content_len = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(end) = header_end {
                        if buf.len() >= end + content_len {
                            break;
                        }
                    }
                }
                let Some(end) = header_end else {
                    continue;
                };
                let hdr_str = String::from_utf8_lossy(&buf[..end]).into_owned();
                let body_str = String::from_utf8_lossy(&buf[end..]).into_owned();
                let first_line = hdr_str.lines().next().unwrap_or("");
                let mut parts = first_line.split_whitespace();
                let method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("");
                log_clone
                    .lock()
                    .unwrap()
                    .push(format!("{} {}", method, path));

                let (status, resp_body): (&str, String) = if method == "POST"
                    && path == "/v1/sandboxes"
                {
                    next_id += 1;
                    ("201 Created", format!("{{\"id\":\"sbx_{}\"}}", next_id))
                } else if method == "DELETE" && path.starts_with("/v1/sandboxes/") {
                    ("200 OK", "{\"deleted\":true}".to_string())
                } else if (method == "POST" && path.contains("/archive/upload"))
                    || (method == "PUT" && path.contains("/files"))
                {
                    ("200 OK", "{\"ok\":true}".to_string())
                } else if method == "POST" && path.ends_with("/exec") {
                    let sbx = path.split('/').nth(3).unwrap_or("").to_string();
                    if body_str.contains("/solution/solve.sh") {
                        solved.insert(sbx);
                    }
                    (
                        "200 OK",
                        "{\"exit_code\":0,\"stdout\":\"ok\",\"stderr\":\"\",\"duration_s\":0.01,\"timed_out\":false}".to_string(),
                    )
                } else if method == "GET" && path.contains("/files") {
                    let sbx = path.split('/').nth(3).unwrap_or("");
                    if path.contains("reward.json") {
                        let rew = if solved.contains(sbx) {
                            oracle_reward
                        } else {
                            baseline_reward
                        };
                        ("200 OK", rew.to_string())
                    } else {
                        ("404 Not Found", "{\"error\":\"not_found\"}".to_string())
                    }
                } else {
                    ("404 Not Found", "{}".to_string())
                };

                let resp = format!(
                    "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    status,
                    resp_body.len(),
                    resp_body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        (format!("http://{}", addr), log)
    }

    #[tokio::test]
    async fn verify_tasks_remote_checks_baseline_oracle_and_cleans_up() {
        let tmp = TempEnvDir::new("grad-remote-verify").unwrap();
        std::fs::create_dir_all(tmp.path.join("environment")).unwrap();
        std::fs::create_dir_all(tmp.path.join("tests")).unwrap();
        std::fs::create_dir_all(tmp.path.join("solution")).unwrap();
        std::fs::write(
            tmp.path.join("task.toml"),
            "version = \"1.0\"\n[metadata]\nname = \"remote-demo\"\n[environment]\ndocker_image = \"python:3.12-slim\"\n",
        )
        .unwrap();
        std::fs::write(tmp.path.join("instruction.md"), "Do it.\n").unwrap();
        std::fs::write(tmp.path.join("tests/test.sh"), "#!/bin/sh\n").unwrap();
        std::fs::write(tmp.path.join("solution/solve.sh"), "#!/bin/sh\n").unwrap();

        let (tasks, _) = validate_directory_native(&tmp.path).unwrap();

        // Case 1: Baseline returns 0.0, oracle returns 1.0 -> PASS, and both sandboxes deleted.
        let (url, log) = spawn_mock_sandboxd(r#"{"reward": 0.0}"#, r#"{"reward": 1.0}"#).await;
        let client = SandboxdHttpClient::new(url, Some("tok".into())).unwrap();
        let res = verify_tasks_remote(&client, &tasks, true, true).await;
        assert_eq!(res.len(), 1);
        assert!(res[0].passed, "{:?}", res[0]);
        assert_eq!(res[0].baseline_passed, Some(true));
        assert_eq!(res[0].baseline_reward, Some(0.0));
        assert_eq!(res[0].reward, 1.0);
        let calls = log.lock().unwrap().clone();
        assert_eq!(
            calls
                .iter()
                .filter(|c| c.starts_with("DELETE /v1/sandboxes/"))
                .count(),
            2
        );

        // Case 2: Baseline leaks reward=1.0 before solve.sh -> FAIL immediately and clean up.
        let (url2, log2) = spawn_mock_sandboxd(r#"{"reward": 1.0}"#, r#"{"reward": 1.0}"#).await;
        let client2 = SandboxdHttpClient::new(url2, None).unwrap();
        let res2 = verify_tasks_remote(&client2, &tasks, true, true).await;
        assert!(!res2[0].passed);
        assert_eq!(res2[0].baseline_passed, Some(false));
        assert!(res2[0]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("Baseline check failed"));
        let calls2 = log2.lock().unwrap().clone();
        assert_eq!(
            calls2
                .iter()
                .filter(|c| c.starts_with("DELETE /v1/sandboxes/"))
                .count(),
            1
        );

        // Case 3: Baseline-only mode (`run_oracle = false`, `check_baseline = true`).
        let (url3, log3) = spawn_mock_sandboxd(r#"{"reward": 0.0}"#, r#"{"reward": 1.0}"#).await;
        let client3 = SandboxdHttpClient::new(url3, None).unwrap();
        let res3 = verify_tasks_remote(&client3, &tasks, false, true).await;
        assert!(res3[0].passed);
        assert_eq!(res3[0].baseline_passed, Some(true));
        assert_eq!(
            log3.lock()
                .unwrap()
                .iter()
                .filter(|c| c.starts_with("DELETE /v1/sandboxes/"))
                .count(),
            1
        );

        // Case 4: Missing solve.sh fails cleanly without calling sandboxd.
        let mut no_sol = tasks.clone();
        no_sol[0].has_solution = false;
        let res4 = verify_tasks_remote(&client3, &no_sol, true, false).await;
        assert!(!res4[0].passed);
        assert!(res4[0]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("Missing oracle script"));
    }

    #[test]
    fn toml_parser_memory_compose_workdir_and_native_validation_branches() {
        let doc = SimpleToml::parse(
            r#"
            # top comment
            version = "1.0"
            [metadata]
            name = 'single#quoted' # trailing comment
            desc = "escaped \"quote\" # not comment"
            [environment]
            cpus = 2_0
            allow_internet = true
            egress_allowlist = ["a.com", 'b,c.com', 42, true]
            "#,
        )
        .unwrap();
        assert_eq!(
            doc.get_str("metadata", "name").as_deref(),
            Some("single#quoted")
        );
        assert_eq!(
            doc.get_str("metadata", "desc").as_deref(),
            Some("escaped \"quote\" # not comment")
        );
        assert_eq!(doc.get_f64("environment", "cpus"), Some(20.0));
        assert_eq!(doc.get_bool("environment", "allow_internet"), Some(true));
        assert_eq!(
            doc.get_str_array("environment", "egress_allowlist"),
            vec!["a.com", "b,c.com", "42", "true"]
        );

        assert!(SimpleToml::parse("[[array_table]]\n").is_err());
        assert!(SimpleToml::parse("not_a_kv\n").is_err());
        assert!(SimpleToml::parse(" = 1\n").is_err());
        assert!(SimpleToml::parse("x = invalid_bareword\n").is_err());

        assert_eq!(parse_memory_mb(Some(&TomlVal::Float(512.0)), 1024), 512);
        assert_eq!(
            parse_memory_mb(Some(&TomlVal::Str("2g".into())), 1024),
            2048
        );
        assert_eq!(
            parse_memory_mb(Some(&TomlVal::Str("2048k".into())), 1024),
            2
        );
        assert_eq!(
            parse_memory_mb(Some(&TomlVal::Str("512m".into())), 1024),
            512
        );
        assert_eq!(
            parse_memory_mb(Some(&TomlVal::Str("bogus".into())), 1024),
            1024
        );
        assert_eq!(parse_memory_mb(None, 1024), 1024);

        assert_eq!(parse_reward_json("true").unwrap().0, 1.0);
        assert_eq!(parse_reward_json("false").unwrap().0, 0.0);
        let (mean, sc) = parse_reward_json(r#"{"scores":{"a":1.0,"b":0.5}}"#).unwrap();
        assert!((mean - 0.75).abs() < 1e-9);
        assert_eq!(sc.get("reward"), Some(&0.75));
        assert!(parse_reward_json(r#"{"scores":{}}"#).is_none());
        assert!(parse_reward_json(r#"{"metrics":{"k":1}}"#).is_none());
        assert!(parse_reward_json("not json").is_none());

        let tmp = TempEnvDir::new("grad-verify-branches").unwrap();
        let suite = tmp.path.join("suite");
        let t1 = suite.join("t1");
        let t2 = suite.join("t2");
        std::fs::create_dir_all(t1.join("environment")).unwrap();
        std::fs::create_dir_all(t2.join("environment")).unwrap();
        std::fs::write(
            t1.join("task.toml"),
            "[metadata]\nname = \"t1\"\n[environment]\nnetwork = \"allowlist\"\negress_allowlist = [\"pypi.org\"]\n[environment.env]\nFOO = \"bar\"\nNUM = 3\nFLAG = true\nLIST = [\"a\", \"b\"]\n",
        )
        .unwrap();
        std::fs::write(t1.join("instruction.md"), "Task 1\n").unwrap();
        std::fs::write(
            t1.join("environment/Dockerfile"),
            "FROM python:3.12-slim\nWORKDIR \"/opt/app\"\n",
        )
        .unwrap();

        std::fs::write(
            t2.join("task.toml"),
            "[metadata]\nname = \"t2\"\n[environment]\nallow_internet = true\nprimary_service = \"client\"\n",
        )
        .unwrap();
        std::fs::write(t2.join("instruction.md"), "Task 2\n").unwrap();
        std::fs::write(
            t2.join("environment/docker-compose.yaml"),
            "services:\n  db:\n    image: postgres\n  client:\n    image: alpine\n",
        )
        .unwrap();

        let (tasks, warnings) = validate_directory_native(&suite).unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0].workdir, "/opt/app");
        assert_eq!(tasks[0].network, "egress_allowlist");
        assert_eq!(tasks[0].env.get("FOO").map(String::as_str), Some("bar"));
        assert_eq!(tasks[0].env.get("NUM").map(String::as_str), Some("3"));
        assert_eq!(tasks[0].env.get("FLAG").map(String::as_str), Some("true"));
        assert_eq!(tasks[0].env.get("LIST").map(String::as_str), Some("a,b"));
        assert_eq!(tasks[1].mode, "compose");
        assert_eq!(tasks[1].network, "full");
        assert_eq!(tasks[1].primary_service.as_deref(), Some("client"));
        assert_eq!(warnings.len(), 2);

        let sb_df = tmp.path.join("sb-df");
        std::fs::create_dir_all(&sb_df).unwrap();
        std::fs::write(sb_df.join("Dockerfile"), "FROM alpine\nWORKDIR /srv\n").unwrap();
        let (sb_tasks, _) = validate_directory_native(&sb_df).unwrap();
        assert_eq!(sb_tasks[0].mode, "sandbox");
        assert_eq!(sb_tasks[0].workdir, "/srv");

        let sb_comp = tmp.path.join("sb-comp");
        std::fs::create_dir_all(&sb_comp).unwrap();
        std::fs::write(
            sb_comp.join("compose.yml"),
            "services:\n  worker:\n    image: alpine\n",
        )
        .unwrap();
        let (comp_tasks, _) = validate_directory_native(&sb_comp).unwrap();
        assert_eq!(comp_tasks[0].mode, "compose");
        assert_eq!(comp_tasks[0].primary_service.as_deref(), Some("worker"));

        assert!(validate_directory_native(&tmp.path.join("missing")).is_err());
        let file_path = tmp.path.join("not-a-dir.txt");
        std::fs::write(&file_path, "hi").unwrap();
        assert!(validate_directory_native(&file_path).is_err());
        let empty_dir = tmp.path.join("empty");
        std::fs::create_dir_all(&empty_dir).unwrap();
        assert!(validate_directory_native(&empty_dir).is_err());

        let bad = tmp.path.join("bad-harbor");
        std::fs::create_dir_all(bad.join("environment")).unwrap();
        std::fs::write(bad.join("instruction.md"), "   \n").unwrap();
        std::fs::write(bad.join("task.toml"), "[metadata]\nname = \"bad\"\n").unwrap();
        assert!(validate_directory_native(&bad).is_err());

        std::fs::write(bad.join("instruction.md"), "ok\n").unwrap();
        assert!(validate_directory_native(&bad).is_err());

        std::fs::write(
            bad.join("task.toml"),
            "[environment]\ndocker_image = \"alpine\"\ncpus = 0\n",
        )
        .unwrap();
        assert!(validate_directory_native(&bad).is_err());

        std::fs::write(
            bad.join("task.toml"),
            "[agent]\ntimeout_sec = 0\n[environment]\ndocker_image = \"alpine\"\n",
        )
        .unwrap();
        assert!(validate_directory_native(&bad).is_err());

        std::fs::write(
            bad.join("task.toml"),
            "[environment]\ndocker_image = \"alpine\"\nnetwork = \"bogus\"\n",
        )
        .unwrap();
        assert!(validate_directory_native(&bad).is_err());

        let bad_comp = tmp.path.join("bad-compose.yaml");
        std::fs::write(&bad_comp, "services: {}\n").unwrap();
        assert!(detect_compose_primary(&bad_comp).is_err());
        std::fs::write(&bad_comp, "version: '3'\n").unwrap();
        assert!(detect_compose_primary(&bad_comp).is_err());
        std::fs::write(&bad_comp, ":::\n  - [invalid").unwrap();
        assert!(detect_compose_primary(&bad_comp).is_err());

        let wrapped = TempEnvDir::new("grad-wrap").unwrap();
        std::fs::create_dir_all(wrapped.path.join("nested")).unwrap();
        std::fs::write(wrapped.path.join("nested/Dockerfile"), "FROM alpine\n").unwrap();
        assert_eq!(wrapped.unwrapped_root(), wrapped.path.join("nested"));
    }

    #[tokio::test]
    async fn sandboxd_client_dockerfile_compose_reward_txt_and_http_errors() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let bodies: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let bodies_clone = bodies.clone();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                while let Ok(n) = sock.read(&mut tmp).await {
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.eq_ignore_ascii_case("content-length") {
                                        content_len = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(end) = header_end {
                        if buf.len() >= end + content_len {
                            break;
                        }
                    }
                }
                let Some(end) = header_end else {
                    continue;
                };
                let hdr_str = String::from_utf8_lossy(&buf[..end]).into_owned();
                let body_str = String::from_utf8_lossy(&buf[end..]).into_owned();
                let first_line = hdr_str.lines().next().unwrap_or("");
                let mut parts = first_line.split_whitespace();
                let method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("");

                let (status, resp_body): (&str, String) = if method == "POST"
                    && path == "/v1/sandboxes"
                {
                    bodies_clone.lock().unwrap().push(body_str.clone());
                    if body_str.contains("fail_create") {
                        ("500 Internal Server Error", "{\"error\":\"boom\"}".into())
                    } else {
                        ("201 Created", "{\"id\":\"sbx_dc\"}".into())
                    }
                } else if method == "POST" && path.contains("/archive/upload") {
                    ("200 OK", "{\"ok\":true}".into())
                } else if method == "PUT" && path.contains("/files") {
                    if path.contains("fail_put") {
                        ("500 Internal Server Error", "write err".into())
                    } else {
                        ("200 OK", "{\"ok\":true}".into())
                    }
                } else if method == "POST" && path.ends_with("/exec") {
                    if body_str.contains("fail_exec") {
                        ("500 Internal Server Error", "exec err".into())
                    } else {
                        (
                            "200 OK",
                            "{\"exit_code\":0,\"stdout\":\"out\",\"stderr\":\"err\",\"duration_s\":0.1,\"timed_out\":false}".into(),
                        )
                    }
                } else if method == "GET" && path.contains("reward.txt") {
                    ("200 OK", "1.0\n".into())
                } else if method == "DELETE" {
                    ("200 OK", "{\"deleted\":true}".into())
                } else {
                    ("404 Not Found", "{}".into())
                };
                let resp = format!(
                    "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    status,
                    resp_body.len(),
                    resp_body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let client =
            SandboxdHttpClient::new(format!("http://{}", addr), Some("tok".into())).unwrap();

        let tmp = TempEnvDir::new("grad-sbx-payloads").unwrap();
        let df_dir = tmp.path.join("df");
        std::fs::create_dir_all(df_dir.join("environment")).unwrap();
        std::fs::create_dir_all(df_dir.join("tests")).unwrap();
        std::fs::create_dir_all(df_dir.join("solution")).unwrap();
        std::fs::write(
            df_dir.join("task.toml"),
            "[metadata]\nname = \"df-task\"\n[environment]\nshm_size_mb = 256\nnetwork = \"allowlist\"\negress_allowlist = [\"example.com\"]\n",
        )
        .unwrap();
        std::fs::write(df_dir.join("instruction.md"), "Fix.\n").unwrap();
        std::fs::write(df_dir.join("environment/Dockerfile"), "FROM alpine\n").unwrap();
        std::fs::write(df_dir.join("tests/test.sh"), "#!/bin/sh\n").unwrap();
        std::fs::write(df_dir.join("solution/solve.sh"), "#!/bin/sh\n").unwrap();

        let (df_tasks, _) = validate_directory_native(&df_dir).unwrap();
        let res = verify_tasks_remote(&client, &df_tasks, true, false).await;
        assert!(res[0].passed, "{:?}", res[0]);
        assert_eq!(res[0].reward, 1.0);

        let comp_dir = tmp.path.join("comp");
        std::fs::create_dir_all(comp_dir.join("environment")).unwrap();
        std::fs::write(
            comp_dir.join("task.toml"),
            "[metadata]\nname = \"comp-task\"\n",
        )
        .unwrap();
        std::fs::write(comp_dir.join("instruction.md"), "Fix.\n").unwrap();
        std::fs::write(
            comp_dir.join("environment/docker-compose.yaml"),
            "services:\n  app:\n    image: alpine\n",
        )
        .unwrap();
        let (comp_tasks, _) = validate_directory_native(&comp_dir).unwrap();
        let sbx_id = client.create_sandbox(&comp_tasks[0], "r1").await.unwrap();
        assert_eq!(sbx_id, "sbx_dc");

        let sent = bodies.lock().unwrap().clone();
        assert_eq!(sent.len(), 2);
        assert!(sent[0].contains("\"dockerfile_tar_b64\""));
        assert!(sent[0].contains("\"shm_size_mb\":256"));
        assert!(sent[0].contains("\"egress_allowlist\":[\"example.com\"]"));
        assert!(sent[1].contains("\"compose_files_tar_b64\""));
        assert!(sent[1].contains("\"primary_service\":\"app\""));

        assert!(client
            .create_sandbox(&comp_tasks[0], "fail_create")
            .await
            .is_err());
        assert!(client
            .exec("sbx_dc", "fail_exec", None, 10.0)
            .await
            .is_err());
        assert!(client
            .write_file("sbx_dc", "/fail_put", b"x")
            .await
            .is_err());
    }
}
