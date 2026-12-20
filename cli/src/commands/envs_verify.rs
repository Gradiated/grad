//! Pure-Rust Harbor/sandbox structural validation and registered environment
//! bundle download/unpacking.

use grad_sdk::Environment;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::commands::Ctx;
use crate::output::{CliError, CliResult, EXIT_ERROR};

const COMPOSE_FILENAMES: [&str; 4] = [
    "docker-compose.yaml",
    "docker-compose.yml",
    "compose.yaml",
    "compose.yml",
];

#[derive(Debug, Clone)]
#[allow(dead_code)]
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
    // The local Docker provider selects a primary service and validates
    // its sandbox settings from this document before invoking Compose.
    if doc.get("include").is_some() && doc.get("services").is_none() {
        return Err(CliError::usage("The Harbor sandbox needs a top-level service. Define the primary service here and include supporting services separately."));
    }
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

    // Harbor takes the resolved directory name for absent or falsey names.
    // Read the original TOML type so integer IDs don't round through f64.
    let config: toml::Value = toml::from_str(&toml_text)
        .map_err(|_| CliError::usage(format!("Invalid TOML in {}", toml_path.display())))?;
    let name = match config.get("metadata").and_then(|v| v.get("name")) {
        Some(toml::Value::String(name)) if !name.is_empty() => name.clone(),
        Some(toml::Value::Integer(value)) if *value != 0 => value.to_string(),
        Some(toml::Value::Float(value)) if *value != 0.0 => format!("{value:?}"),
        Some(toml::Value::Boolean(true)) => "True".into(),
        _ => dir
            .canonicalize()?
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("task")
            .to_owned(),
    };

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

/// Download a registered environment ref (`name@v1`, `env_...`), verify SHA-256, and unpack into `dest`.
pub async fn download_registered_env_to(
    ctx: &Ctx,
    reference: &str,
    dest: &Path,
) -> CliResult<Environment> {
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
    std::fs::create_dir_all(dest)
        .map_err(|e| CliError::general("io_error", format!("{}: {}", dest.display(), e)))?;
    grad_sdk::unpack_environment_bundle(&bytes, dest)?;
    Ok(env)
}

/// Download a registered environment ref (`name@v1`, `env_...`) and unpack into a temp directory.
pub async fn download_registered_env(ctx: &Ctx, reference: &str) -> CliResult<TempEnvDir> {
    let tmp = TempEnvDir::new("grad-env")?;
    download_registered_env_to(ctx, reference, &tmp.path).await?;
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
