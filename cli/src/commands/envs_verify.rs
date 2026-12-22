//! Pure-Rust Harbor/sandbox structural validation and registered environment
//! bundle download/unpacking.

use grad_sdk::Environment;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Duration;
use toml::Value as TomlVal;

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
    pub manifest_sha256: Option<String>,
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
    pub env: toml::Table,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

struct TaskConfig(toml::Table);

// Harbor uses Python float() and int(), which allow underscores between digits.
fn harbor_number<T: std::str::FromStr>(text: &str) -> Option<T> {
    let text = text.trim();
    if !text.contains('_') {
        return text.parse().ok();
    }
    let bytes = text.as_bytes();
    for (i, _) in text.match_indices('_') {
        if i == 0
            || !bytes[i - 1].is_ascii_digit()
            || !bytes.get(i + 1).is_some_and(u8::is_ascii_digit)
        {
            return None;
        }
    }
    text.replace('_', "").parse().ok()
}

fn diagnostic_key(key: &str) -> String {
    if !key.is_empty()
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return key.to_owned();
    }
    // Keep printable text readable. Rust detects non-printing characters
    // (including bidi controls), but TOML uses fixed-width Unicode escapes.
    let mut quoted = String::from("\"");
    for c in key.chars() {
        match c {
            '"' | '\\' => {
                quoted.push('\\');
                quoted.push(c);
            }
            '\'' => quoted.push(c),
            _ if c.escape_debug().len() == 1 => quoted.push(c),
            _ if c as u32 <= 0xffff => quoted.push_str(&format!("\\u{:04x}", c as u32)),
            _ => quoted.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }
    quoted.push('"');
    quoted
}

fn unsupported_datetime(value: &TomlVal) -> Option<String> {
    match value {
        TomlVal::Datetime(dt)
            if dt.date.is_some_and(|date| date.year == 0)
                || dt.time.is_some_and(|time| time.second >= 60) =>
        {
            Some(String::new())
        }
        TomlVal::Array(items) => items.iter().enumerate().find_map(|(i, item)| {
            unsupported_datetime(item).map(|suffix| format!("[{i}]{suffix}"))
        }),
        TomlVal::Table(table) => table.iter().find_map(|(key, item)| {
            unsupported_datetime(item).map(|suffix| format!(".{}{suffix}", diagnostic_key(key)))
        }),
        _ => None,
    }
}

impl TaskConfig {
    fn parse(text: &str) -> Result<Self, toml::de::Error> {
        let table: toml::Table = text.parse()?;
        // Python datetime cannot represent year zero or leap seconds, even
        // inside a list or a table that the task never references.
        for (key, value) in &table {
            if let Some(suffix) = unsupported_datetime(value) {
                return Err(serde::de::Error::custom(format!(
                    "{}{suffix}: Harbor requires years 0001–9999 and seconds 00–59",
                    diagnostic_key(key)
                )));
            }
        }
        Ok(Self(table))
    }

    fn get(&self, section: &str, key: &str) -> Option<&TomlVal> {
        self.0.get(section)?.get(key)
    }

    fn get_str(&self, section: &str, key: &str) -> Option<String> {
        self.get(section, key)?.as_str().map(str::to_owned)
    }

    fn positive_number(
        &self,
        section: &str,
        keys: [&str; 2],
        default: f64,
        path: &Path,
    ) -> CliResult<f64> {
        for key in keys {
            let Some(v) = self.get(section, key) else {
                continue;
            };
            let number = match v {
                TomlVal::Float(n) => Some(*n),
                TomlVal::Integer(n) => Some(*n as f64),
                TomlVal::Boolean(b) => Some(f64::from(*b)),
                TomlVal::String(s) => harbor_number(s),
                _ => None,
            };
            return number.filter(|n| n.is_finite() && *n > 0.0).ok_or_else(|| {
                CliError::usage(format!(
                    "{}: {section}.{key} must be a positive finite number",
                    path.display()
                ))
            });
        }
        Ok(default)
    }

    fn get_bool(&self, section: &str, key: &str) -> Option<bool> {
        self.get(section, key)?.as_bool()
    }

    fn egress_allowlist(&self) -> CliResult<Vec<String>> {
        let mut hosts = Vec::new();
        if let Some(TomlVal::Array(items)) = self.get("environment", "egress_allowlist") {
            for item in items {
                let text = harbor_scalar(item).ok_or_else(|| {
                    CliError::usage("Use strings for environment.egress_allowlist entries")
                })?;
                if !text.trim().is_empty() {
                    hosts.push(text.trim().to_owned());
                }
            }
        }
        Ok(hosts)
    }

    // The CLI owns the ID for both selection and execution. Keep ordinary
    // names verbatim and use a stable TOML spelling for structured names.
    fn task_name(&self) -> Option<String> {
        match self.get("metadata", "name")? {
            TomlVal::String(s) => (!s.is_empty()).then(|| s.clone()),
            TomlVal::Integer(0) | TomlVal::Boolean(false) => None,
            TomlVal::Float(f) if *f == 0.0 => None,
            TomlVal::Boolean(true) => Some("True".into()),
            TomlVal::Array(a) if a.is_empty() => None,
            TomlVal::Table(t) if t.is_empty() => None,
            v => Some(canonical_name(v).to_string()),
        }
    }
}

// task.toml preserves insertion order for Compose values, but legacy task IDs
// serialized every table in key order. Keep --task and --limit stable.
fn canonical_name(value: &TomlVal) -> TomlVal {
    match value {
        TomlVal::Array(items) => TomlVal::Array(items.iter().map(canonical_name).collect()),
        TomlVal::Table(table) => {
            let mut keys: Vec<_> = table.keys().collect();
            keys.sort_unstable();
            TomlVal::Table(
                keys.into_iter()
                    .map(|key| (key.clone(), canonical_name(&table[key])))
                    .collect(),
            )
        }
        other => other.clone(),
    }
}

// Compose environment policy. Keep the provider, probe and supervisor
// in sync when changing which task settings reach a host process.
const COMPOSE_HOST_KEYS: &str = "
PATH PATHEXT HOME USERPROFILE HOMEDRIVE HOMEPATH SHELL IFS ENV BASH_ENV COMSPEC SYSTEMROOT WINDIR
PROGRAMDATA PROGRAMFILES PROGRAMW6432 APPDATA LOCALAPPDATA TMP TEMP TMPDIR
HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY FTP_PROXY SSL_CERT_DIR SSL_CERT_FILE CURL_CA_BUNDLE
GODEBUG GOFLAGS GOMAXPROCS GOMEMLIMIT GOTRACEBACK GOROOT GOCACHE GOENV GOPATH GOTOOLCHAIN
GCONV_PATH LOCPATH NLSPATH TZDIR BROWSER PAGER EDITOR RUBYOPT PERL5OPT PYTHONHOME PYTHONPATH NODE_OPTIONS";
const HOST_PREFIXES: &[&str] = &[
    "LD_",
    "DYLD_",
    "DOCKER_",
    "COMPOSE_",
    "BUILDKIT_",
    "BUILDX_",
    "XDG_",
    "GIT_",
    "SSH_",
];
const PROJECT_KEYS_V2: &[&str] = &[
    "DOCKER_IMAGE",
    "DOCKER_IMAGE_TAG",
    "DOCKER_IMAGE_NAME",
    "GIT_SHA",
    "GIT_COMMIT",
    "GIT_BRANCH",
    "GIT_TAG",
    "COMPOSE_VERSION",
];

const PROJECT_KEYS_V3: &[&str] = &[
    "DOCKER_REGISTRY",
    "DOCKER_TAG",
    "GIT_REPO",
    "GIT_REF",
    "SSH_PORT",
];

impl ParsedTask {
    /// Validate only selected tasks. A reserved setting must never silently
    /// fall back to a host value, even through an included file or .env alias.
    pub fn compose_env_policy(&self) -> CliResult<u8> {
        if self.compose_file.is_none() {
            return Ok(0);
        }
        let mut minimum = 0;
        for name in self.env.keys() {
            let key = name.to_ascii_uppercase();
            if PROJECT_KEYS_V3.contains(&key.as_str()) {
                minimum = 3;
            } else if PROJECT_KEYS_V2.contains(&key.as_str()) {
                minimum = minimum.max(2);
            } else if name.is_empty()
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
                || HOST_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
                || COMPOSE_HOST_KEYS
                    .split_ascii_whitespace()
                    .any(|host| key == host)
            {
                return Err(CliError::usage(format!(
                    "Task '{}': reserved or invalid Compose key {name:?} in [environment.env]. Rename it and its references or set it in the service's environment block.",
                    self.name
                )));
            } else if name.contains(['.', '-']) {
                minimum = minimum.max(2);
            }
        }
        Ok(minimum)
    }
}

// These scalar types have an unambiguous Python str() spelling.
pub(crate) fn harbor_scalar(value: &TomlVal) -> Option<String> {
    match value {
        TomlVal::String(s) => Some(s.clone()),
        TomlVal::Integer(n) => Some(n.to_string()),
        // Python switches to scientific notation outside this range.
        TomlVal::Float(n) if *n == 0.0 || (1e-4..1e16).contains(&n.abs()) => {
            serde_json::Number::from_f64(*n).map(|value| value.to_string())
        }
        TomlVal::Float(n) if n.is_finite() => {
            // Python always signs the exponent and pads it to at least two digits.
            // The shortest LowerExp spelling can round a halfway case up.
            // Re-render at that precision to use round-to-even like Python.
            let shortest = format!("{n:e}");
            let digits = shortest
                .split_once('e')?
                .0
                .split_once('.')
                .map_or(0, |(_, frac)| frac.len());
            let rounded = format!("{n:.digits$e}");
            // At powers of two the lower neighbor can be closer. Keep the
            // shortest spelling if rounding would select a different float.
            let repr = if rounded.parse::<f64>().ok() == Some(*n) {
                rounded
            } else {
                shortest
            };
            let (mantissa, exponent) = repr.split_once('e')?;
            let exponent = exponent.parse::<i32>().ok()?;
            Some(format!("{mantissa}e{exponent:+03}"))
        }
        TomlVal::Boolean(b) => Some(if *b { "True" } else { "False" }.into()),
        _ => None,
    }
}

// Harbor truncates numeric TOML limits and rounds unit strings to the
// nearest even MiB. The SDK clamps both forms to at least 1 MiB.
fn parse_memory_mb(val: Option<&TomlVal>, default: u64) -> u64 {
    match val {
        Some(TomlVal::Integer(v)) => (*v).max(1) as u64,
        Some(TomlVal::Float(v)) => v.max(1.0) as u64,
        Some(TomlVal::String(s)) => {
            let s = s.trim();
            let end = s
                .find(|c: char| !c.is_ascii_digit() && c != '.')
                .unwrap_or(s.len());
            let (digits, unit) = s.split_at(end);
            let Ok(number) = digits.parse::<f64>() else {
                return default;
            };
            if digits.starts_with('.') || digits.ends_with('.') {
                return default;
            }
            // The SDK accepts [kmgKMG]i?[bB]? with a lowercase i.
            if unit.contains('I') {
                return default;
            }
            let mb = match unit.trim_start().to_ascii_lowercase().as_str() {
                "g" | "gi" | "gb" | "gib" => number * 1024.0,
                "k" | "ki" | "kb" | "kib" => number / 1024.0,
                "" | "m" | "mi" | "mb" | "mib" => number,
                _ => return default,
            };
            mb.round_ties_even().max(1.0) as u64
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

    let parsed = TaskConfig::parse(&toml_text).map_err(|e| {
        // Report the location without printing a line containing task secrets.
        let line = e.span().map(|span| {
            toml_text
                .bytes()
                .take(span.start)
                .filter(|b| *b == b'\n')
                .count()
                + 1
        });
        let location = line.map(|n| format!(" at line {n}")).unwrap_or_default();
        CliError::usage(format!(
            "Invalid TOML in {}{location}: {}",
            toml_path.display(),
            e.message()
        ))
    })?;
    let name = match parsed.task_name() {
        Some(name) => name,
        None => dir
            .canonicalize()?
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("task")
            .to_owned(),
    };

    let timeouts = ["timeout_sec", "timeout_s"];
    let agent_timeout_s = parsed.positive_number("agent", timeouts, 600.0, &toml_path)?;
    let verifier_timeout_s = parsed.positive_number("verifier", timeouts, 300.0, &toml_path)?;
    let cpus = parsed.positive_number("environment", ["cpus", "cpu"], 2.0, &toml_path)?;
    // Resolve aliases before validation, just as the Harbor loader does.
    let resource = |key: &'static str, alias: &'static str| {
        let (name, value) = match parsed.get("environment", key) {
            Some(value) => (key, Some(value)),
            None => (alias, parsed.get("environment", alias)),
        };
        if value
            .and_then(TomlVal::as_float)
            .is_some_and(|v| !v.is_finite())
        {
            return Err(CliError::usage(format!(
                "{}: environment.{name} must be finite",
                toml_path.display()
            )));
        }
        Ok((name, value))
    };
    let (memory_key, memory) = resource("memory_mb", "memory")?;
    let memory_mb = parse_memory_mb(memory, 2048);
    // Docker's minimum RAM limit does not apply to storage or /dev/shm.
    if memory_mb < 6 {
        return Err(CliError::usage(format!(
            "{}: environment.{memory_key} must be at least 6 MiB",
            toml_path.display()
        )));
    }
    let (_, disk) = resource("storage_mb", "disk_mb")?;
    let disk_mb = parse_memory_mb(disk, 10240);
    let (_, shm) = resource("shm_size_mb", "shm_size")?;
    let shm_size_mb = shm.map(|value| parse_memory_mb(Some(value), 64));
    let (gpu_key, gpu_value) = resource("gpus", "gpu")?;
    let gpu = match gpu_value {
        None => Some(0),
        Some(TomlVal::Integer(v)) => u32::try_from(*v).ok(),
        Some(TomlVal::Boolean(v)) => Some(u32::from(*v)),
        Some(TomlVal::Float(v)) if (0.0..=u32::MAX as f64).contains(v) => Some(*v as u32),
        Some(TomlVal::String(s)) => harbor_number(s),
        _ => None,
    }
    .ok_or_else(|| {
        CliError::usage(format!(
            "{}: environment.{gpu_key} must be a non-negative integer",
            toml_path.display()
        ))
    })?;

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
    let egress_allowlist = parsed.egress_allowlist()?;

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

    let env = parsed
        .get("environment", "env")
        .and_then(TomlVal::as_table)
        .cloned()
        .unwrap_or_default();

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
        manifest_sha256: Some(hex::encode(Sha256::digest(toml_text.as_bytes()))),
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
            manifest_sha256: None,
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
            env: toml::Table::new(),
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
    fn diagnostic_keys_round_trip_through_toml() {
        for key in [
            "",
            "a.b",
            "l'été",
            "日本語",
            "a\\b",
            "\n\t",
            "\u{2066}",
            "\u{e0001}",
        ] {
            let rendered = diagnostic_key(key);
            let table: toml::Table = format!("{rendered} = true").parse().unwrap();
            assert!(table.contains_key(key), "{rendered}");
        }
        assert_eq!(diagnostic_key("l'été"), "\"l'été\"");
        assert_eq!(diagnostic_key("\u{e0001}"), r#""\U000e0001""#);
    }

    #[test]
    fn datetime_errors_distinguish_literal_keys_from_dotted_paths() {
        for (source, expected) in [
            (
                r#"[environment.env]
"options.when" = 0000-01-01
options.when = 2024-01-01"#,
                r#"environment.env."options.when""#,
            ),
            (
                r#""a.b" = [{ "time zone" = 23:59:60 }]"#,
                r#""a.b"[0]."time zone""#,
            ),
            (
                r#""\u001F\u007F\u009B\u202E" = 0000-01-01"#,
                r#""\u001f\u007f\u009b\u202e""#,
            ),
            (r#"a-b.'x"y' = 0000-01-01"#, r#"a-b."x\"y""#),
        ] {
            let error = TaskConfig::parse(source).err().expect("invalid datetime");
            assert!(
                error.message().starts_with(&format!("{expected}:")),
                "{error}"
            );
        }
    }

    #[test]
    fn harbor_numeric_strings_and_booleans_follow_sdk_precedence() {
        let dir = TempEnvDir::new("grad-numeric-config").unwrap();
        let root = &dir.path;
        std::fs::write(root.join("instruction.md"), "Fix it").unwrap();
        let manifest = root.join("task.toml");
        std::fs::write(&manifest, "[environment]\nimage='alpine'\ncpus='0.5'\ngpu=true\n[verifier]\ntimeout_sec='900'\ntimeout_s=10\n[agent]\ntimeout_s=true").unwrap();
        let task = parse_harbor_task_dir(root).unwrap();
        assert_eq!(task.cpus, 0.5);
        assert_eq!(task.gpu, 1);
        assert_eq!(task.verifier_timeout_s, 900.0);
        assert_eq!(task.agent_timeout_s, 1.0);
        std::fs::write(
            &manifest,
            "[environment]\nimage='alpine'\ngpus=false\ngpu=1",
        )
        .unwrap();
        let task = parse_harbor_task_dir(root).unwrap();
        assert_eq!(task.gpu, 0);
        assert_eq!(task.shm_size_mb, None);
        std::fs::write(
            &manifest,
            "[environment]\nimage='alpine'\nstorage_mb=0\nshm_size='512k'",
        )
        .unwrap();
        let task = parse_harbor_task_dir(root).unwrap();
        assert_eq!(task.disk_mb, 1);
        assert_eq!(task.shm_size_mb, Some(1));
        std::fs::write(
            &manifest,
            "[environment]\nimage='alpine'\ncpus='0.2_5'\ngpus='0_1'\n[agent]\ntimeout_sec='1_000'\n[verifier]\ntimeout_s='1e0_2'",
        )
        .unwrap();
        let task = parse_harbor_task_dir(root).unwrap();
        assert_eq!(task.cpus, 0.25);
        assert_eq!(task.gpu, 1);
        assert_eq!(task.agent_timeout_s, 1000.0);
        assert_eq!(task.verifier_timeout_s, 100.0);
        for value in [
            "'0'",
            "'nan'",
            "false",
            "'broken'",
            "'_1'",
            "'1_'",
            "'1__2'",
            "'1_.2'",
            "'1e_2'",
            "'1_0e999'",
        ] {
            std::fs::write(
                &manifest,
                format!("[environment]\nimage='alpine'\ncpus={value}\ncpu=2"),
            )
            .unwrap();
            assert!(parse_harbor_task_dir(root)
                .unwrap_err()
                .message
                .contains("environment.cpus"));
        }
    }

    #[test]
    fn structured_task_names_retain_sorted_keys() {
        let name = |value: &str| {
            TaskConfig::parse(&format!("[metadata]\nname={value}"))
                .unwrap()
                .task_name()
                .unwrap()
        };
        assert_eq!(name("[{z=1,a=2}]"), "[{ a = 2, z = 1 }]");
    }

    #[test]
    fn toml_parser_memory_compose_workdir_and_native_validation_branches() {
        let doc = TaskConfig::parse(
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
        assert_eq!(
            doc.positive_number("environment", ["cpus", "cpu"], 2.0, Path::new("task.toml"))
                .unwrap(),
            20.0
        );
        assert_eq!(doc.get_bool("environment", "allow_internet"), Some(true));
        assert_eq!(
            doc.egress_allowlist().unwrap(),
            vec!["a.com", "b,c.com", "42", "True"]
        );

        assert!(TaskConfig::parse("[[array_table]]\n").is_ok());
        assert!(TaskConfig::parse("not_a_kv\n").is_err());
        assert!(TaskConfig::parse(" = 1\n").is_err());
        assert!(TaskConfig::parse("x = invalid_bareword\n").is_err());

        assert_eq!(parse_memory_mb(Some(&TomlVal::Float(512.0)), 1024), 512);
        assert_eq!(
            parse_memory_mb(Some(&TomlVal::String("2g".into())), 1024),
            2048
        );
        assert_eq!(
            parse_memory_mb(Some(&TomlVal::String("2048k".into())), 1024),
            2
        );
        assert_eq!(
            parse_memory_mb(Some(&TomlVal::String("512m".into())), 1024),
            512
        );
        assert_eq!(
            parse_memory_mb(Some(&TomlVal::String("bogus".into())), 1024),
            1024
        );
        assert_eq!(parse_memory_mb(None, 1024), 1024);
        assert_eq!(parse_memory_mb(Some(&TomlVal::Float(1536.9)), 1024), 1536);
        for (text, mb) in [
            ("1536.9", 1537),
            ("1536.5", 1536),
            ("1.5GiB", 1536),
            ("512k", 1),
            ("2GIB", 1024),
            ("512MI", 1024),
            ("999abc", 1024),
        ] {
            assert_eq!(
                parse_memory_mb(Some(&TomlVal::String(text.into())), 1024),
                mb
            );
        }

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
        assert_eq!(tasks[0].env["FOO"].as_str(), Some("bar"));
        assert_eq!(tasks[0].env["NUM"].as_integer(), Some(3));
        assert_eq!(tasks[0].env["FLAG"].as_bool(), Some(true));
        assert!(harbor_scalar(&tasks[0].env["LIST"]).is_none());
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
