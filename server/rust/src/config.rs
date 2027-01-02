use std::{env, path::PathBuf};

use serde::Deserialize;

use crate::ServerError;
use ServerError::Configuration as Invalid;

// Only these fields from the probe are suitable for display in a training plan.
#[derive(Deserialize)]
struct DeviceInfo {
    id: String,
    name: String,
    memory_gib: Option<f64>,
}

fn valid_label(value: &str) -> bool {
    !value.trim().is_empty() && value.len() <= 256 && !value.contains(char::is_control)
}

/// Local deployment settings. Deliberately no Debug implementation because the
/// connection string may contain credentials.
pub struct Config {
    pub(crate) drain: std::time::Duration,
    pub(crate) draining: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub(crate) database_url: String,
    pub redis_url: Option<String>,
    pub(crate) redis_required: bool,
    pub(crate) policy: grad_store::JobPolicy,
    pub(crate) maintenance_interval: std::time::Duration,
    pub(crate) limits: grad_store::QueueLimits,
    pub(crate) local_unauthed: bool,
    pub(crate) workers: Vec<crate::auth::WorkerKey>,
    pub(crate) admin_hash: [u8; 32],
    pub(crate) cloud: Option<std::sync::Arc<crate::cloud::Cloud>>,
    pub(crate) dataset_canary: Option<std::sync::Arc<crate::dataset_transport::Canary>>,
    pub(crate) workspace: String,
    pub(crate) include_dev: bool,
    pub(crate) migrate: bool,
    pub(crate) storage_dir: PathBuf,
    pub(crate) worker: bool,
    pub(crate) device: Option<String>,
    device_info: Option<DeviceInfo>,
    pub(crate) ui_enabled: bool,
    pub(crate) ui_dir: Option<PathBuf>,
    pub(crate) public_url: Option<String>,
    pub(crate) host: String,
    pub(crate) port: u16,
}

// A present but unreadable delegation setting must fail validation just like
// an empty path. Runtime credential routing also checks for presence.
fn environment(key: &str) -> Option<String> {
    match key {
        "GRAD_CLOUD_DELEGATION_ASSERTION_FILE" | "GRAD_CLOUD_DELEGATION_CA_FILE" => {
            env::var_os(key).map(|value| value.into_string().unwrap_or_default())
        }
        _ => env::var(key).ok(),
    }
}

impl Config {
    pub fn new(database_url: String, admin_hash_hex: &str) -> Result<Self, ServerError> {
        if database_url.trim().is_empty() {
            return Err(Invalid("DATABASE_URL is required"));
        }
        let mut admin_hash = [0; 32];
        hex::decode_to_slice(admin_hash_hex.trim(), &mut admin_hash)
            .map_err(|_| Invalid("ADMIN_API_KEY_HASH must be a SHA-256 hex digest"))?;
        Ok(Self {
            drain: std::time::Duration::ZERO,
            draining: Default::default(),
            database_url,
            redis_url: None,
            redis_required: false,
            policy: grad_store::JobPolicy::default(),
            maintenance_interval: std::time::Duration::from_secs(15),
            limits: grad_store::QueueLimits::default(),
            local_unauthed: false,
            workers: Vec::new(),
            admin_hash,
            cloud: None,
            dataset_canary: None,
            workspace: "local".into(),
            include_dev: false,
            migrate: true,
            storage_dir: PathBuf::from(".grad/storage"),
            worker: false,
            device: None,
            device_info: None,
            ui_enabled: true,
            ui_dir: None,
            public_url: None,
            host: "127.0.0.1".into(),
            port: 8787,
        })
    }

    pub fn with_dev_models(mut self, enabled: bool) -> Self {
        self.include_dev = enabled;
        self
    }

    pub fn with_storage_dir(mut self, directory: PathBuf) -> Self {
        self.storage_dir = directory;
        self
    }

    pub fn with_worker(mut self, enabled: bool) -> Self {
        self.worker = enabled;
        self
    }

    pub fn with_device(mut self, device: Option<String>) -> Self {
        self.device_info = None;
        self.device = device;
        self
    }

    pub(crate) fn validate_worker(&self) -> Result<(), ServerError> {
        if self.worker && self.cloud.is_some() {
            return Err(Invalid(
                "GRAD_LOCAL_WORKER cannot run in Cloud mode. Configure separate training and import workers.",
            ));
        }
        Ok(())
    }

    pub(crate) fn local_notice(&self) -> Option<String> {
        if !self.worker {
            return None;
        }
        let hardware = match &self.device_info {
            Some(info) => {
                let capacity = info
                    .memory_gib
                    .map(|gib| format!(", {gib:.1} GiB"))
                    .unwrap_or_default();
                format!(" on {} ({}{capacity})", info.name, info.id)
            }
            None => self
                .device
                .as_deref()
                .filter(|id| valid_label(id) && *id != "auto")
                .map(|id| format!(" on {id}"))
                .unwrap_or_default(),
        };
        Some(format!("Local training{hardware}. Time and cost are cloud estimates. Grad does not bill for local compute."))
    }

    pub fn from_env() -> Result<Self, ServerError> {
        Self::read(environment)
    }

    /// Use a provisioned database without exporting its URL to child processes.
    pub fn local_from_env(database_url: String) -> Result<Self, ServerError> {
        Self::local_settings(database_url, environment)
    }

    fn local_settings(
        database_url: String,
        get: impl Fn(&str) -> Option<String>,
    ) -> Result<Self, ServerError> {
        let external = get("REDIS_URL").is_some_and(|url| !url.trim().is_empty());
        Self::read(|key| match key {
            "DATABASE_URL" => Some(database_url.clone()),
            "REDIS_REQUIRED_AT_STARTUP" if !external => None,
            _ => get(key),
        })
    }

    fn read(value: impl Fn(&str) -> Option<String>) -> Result<Self, ServerError> {
        let flag = |name, default| match value(name).as_deref() {
            Some("true" | "1") => Ok(true),
            Some("false" | "0") => Ok(false),
            None => Ok(default),
            _ => Err(Invalid("boolean options accept true, false, 1 or 0")),
        };
        let cloud = value("AUTH_MODE").as_deref() == Some("cloud");
        let none = match value("AUTH_MODE").as_deref() {
            Some("none") => true,
            None | Some("api_key" | "cloud") => false,
            _ => return Err(Invalid("Unknown AUTH_MODE")),
        };
        let admin = if none || cloud {
            "00".repeat(32)
        } else {
            value("ADMIN_API_KEY_HASH").unwrap_or_default()
        };
        let mut config = Self::new(value("DATABASE_URL").unwrap_or_default(), &admin)?;
        config.redis_url = value("REDIS_URL").filter(|url| !url.trim().is_empty());
        config.redis_required = flag("REDIS_REQUIRED_AT_STARTUP", false)?;
        if config.redis_url.is_none() && config.redis_required {
            return Err(Invalid(
                "REDIS_URL is required when REDIS_REQUIRED_AT_STARTUP is enabled",
            ));
        }
        for (name, field, max) in [
            ("MAX_ATTEMPTS", &mut config.policy.max_attempts, 50),
            ("MAX_PREEMPTIONS", &mut config.policy.max_preemptions, 1000),
            (
                "JOB_EVENT_RETENTION_DAYS",
                &mut config.policy.event_days,
                3650,
            ),
            ("ORPHAN_BLOB_DAYS", &mut config.policy.orphan_days, 3650),
        ] {
            if let Some(raw) = value(name) {
                *field = raw
                    .parse()
                    .ok()
                    .filter(|n| (1..=max).contains(n))
                    .ok_or(Invalid("Job retry or retention setting is out of range."))?;
            }
        }
        if let Some(raw) = value("MAINTENANCE_INTERVAL_MS") {
            let ms = raw
                .parse::<u32>()
                .ok()
                .filter(|&n| n >= 100)
                .ok_or(Invalid("MAINTENANCE_INTERVAL_MS must be at least 100."))?;
            config.maintenance_interval = std::time::Duration::from_millis(ms.into());
        }
        let limits = &mut config.limits;
        for (name, cap) in [
            ("GRAD_MAX_RUNNING_PER_WORKSPACE_TRAIN", &mut limits.train),
            ("GRAD_MAX_RUNNING_PER_WORKSPACE_IMPORT", &mut limits.import),
            ("GRAD_MAX_RUNNING_PER_WORKSPACE_EVAL", &mut limits.eval),
            (
                "GRAD_MAX_RUNNING_PER_WORKSPACE_TRAINER",
                &mut limits.trainer,
            ),
            ("GRAD_MAX_QUEUED_PER_WORKSPACE", &mut limits.queued),
        ] {
            if let Some(raw) = value(name) {
                *cap = raw
                    .parse::<i32>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or(Invalid("Workspace queue limits must be positive integers."))?;
            }
        }
        config.local_unauthed = none;
        if let Some(raw) = value("SHUTDOWN_DRAIN_SECONDS") {
            config.drain = std::time::Duration::from_secs(
                raw.parse()
                    .ok()
                    .filter(|n| *n <= 120)
                    .ok_or(Invalid("SHUTDOWN_DRAIN_SECONDS must be between 0 and 120"))?,
            );
        }
        if cloud {
            config.cloud = Some(std::sync::Arc::new(crate::cloud::Cloud::read(&value)?));
        } else if value("GRAD_CLOUD_DELEGATION_ASSERTION_FILE").is_some()
            || value("GRAD_CLOUD_DELEGATION_CA_FILE").is_some()
        {
            return Err(Invalid(
                "Private deployment exchange requires AUTH_MODE=cloud",
            ));
        }
        config.workers = crate::auth::worker_keys(&value)?;
        if let Some(raw) = value("GRAD_PUBLIC_URL") {
            let invalid = || Invalid("GRAD_PUBLIC_URL must be an HTTP(S) origin");
            let url = reqwest::Url::parse(&raw).map_err(|_| invalid())?;
            if !matches!(url.scheme(), "http" | "https")
                || !url.username().is_empty()
                || url.password().is_some()
                || url.query().is_some()
                || url.fragment().is_some()
                || url.path() != "/"
            {
                return Err(invalid());
            }
            config.public_url = Some(url.origin().ascii_serialization());
        }
        if let Some(host) = value("HOST") {
            if host.trim().is_empty() {
                return Err(Invalid("HOST must not be empty"));
            }
            config.host = host;
        }
        if let Some(port) = value("PORT") {
            config.port = port
                .parse()
                .ok()
                .filter(|v| *v != 0)
                .ok_or(Invalid("PORT must be between 1 and 65535"))?;
        }
        if let Some(workspace) = value("DEFAULT_WORKSPACE_ID") {
            if !(1..=64).contains(&workspace.chars().count()) {
                return Err(Invalid("DEFAULT_WORKSPACE_ID must be 1 to 64 characters"));
            }
            config.workspace = workspace;
        }
        if let Some(path) = value("GRAD_STORAGE_DIR") {
            if path.trim().is_empty() {
                return Err(Invalid("GRAD_STORAGE_DIR must not be empty"));
            }
            config.storage_dir = path.into();
        }
        config.ui_enabled = flag("UI_ENABLED", !cloud)?;
        config.ui_dir = value("UI_DIR")
            .filter(|dir| !dir.trim().is_empty())
            .map(PathBuf::from);
        if none
            && !config
                .host
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
            && !flag("AUTH_MODE_NONE_ALLOW_REMOTE", false)?
        {
            return Err(Invalid("AUTH_MODE=none requires a loopback host or explicit AUTH_MODE_NONE_ALLOW_REMOTE=true"));
        }
        config.include_dev = flag("GRAD_DEV_MODELS", false)?;
        config.migrate = flag("MIGRATE_ON_BOOT", true)?;
        config.worker = flag("GRAD_LOCAL_WORKER", false)?;
        config.validate_worker()?;
        config.device = value("GRAD_TRAINER_DEVICE");
        if config.worker {
            if let Some(raw) = value("GRAD_LOCAL_DEVICE_INFO") {
                let invalid = || Invalid("Invalid GRAD_LOCAL_DEVICE_INFO");
                let info: DeviceInfo = serde_json::from_str(&raw).map_err(|_| invalid())?;
                if !valid_label(&info.id)
                    || !valid_label(&info.name)
                    || info.memory_gib.is_some_and(|gb| gb < 0.0)
                {
                    return Err(invalid());
                }
                config.device_info = Some(info);
            }
        }
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_retry_policy_applies_only_to_an_external_valkey() {
        for url in [None, Some(" "), Some("redis://valkey")] {
            let config =
                Config::local_settings("postgres://localhost/grad".into(), |key| match key {
                    "ADMIN_API_KEY_HASH" => Some("11".repeat(32)),
                    "REDIS_URL" => url.map(str::to_owned),
                    "REDIS_REQUIRED_AT_STARTUP" => Some("true".into()),
                    _ => None,
                })
                .unwrap();
            assert_eq!(config.redis_required, url == Some("redis://valkey"));
        }
    }

    #[tokio::test]
    async fn cloud_rejects_embedded_workers() {
        let read = |worker: &str| {
            Config::read(|key| match key {
                "AUTH_MODE" => Some("cloud".into()),
                "DATABASE_URL" | "GRAD_CLOUD_AUTH_DATABASE_URL" => {
                    Some("postgres://localhost/unused".into())
                }
                "GRAD_CLOUD_JWT_ISSUER" => Some("https://issuer.test".into()),
                "GRAD_CLOUD_JWKS_URL" => Some("https://issuer.test/keys".into()),
                "GRAD_LOCAL_WORKER" => Some(worker.into()),
                _ => None,
            })
        };
        assert!(matches!(read("1"), Err(Invalid(msg)) if msg.contains("GRAD_LOCAL_WORKER")));
        let config = read("0").unwrap();
        assert!(config.with_worker(true).validate_worker().is_err());
    }

    #[test]
    fn only_a_local_worker_displays_the_probed_device() {
        let read = |worker: &str, raw: &str| {
            Config::read(|k| match k {
                "DATABASE_URL" => Some("postgres://localhost/grad".into()),
                "ADMIN_API_KEY_HASH" => Some("11".repeat(32)),
                "GRAD_LOCAL_WORKER" => Some(worker.into()),
                "GRAD_LOCAL_DEVICE_INFO" => Some(raw.into()),
                _ => None,
            })
        };
        let info = r#"{"id":"cuda:1","name":"Demo GPU","memory_gib":23.75,"hostname":"private"}"#;
        assert!(read("0", info).unwrap().local_notice().is_none());
        let notice = read("1", info).unwrap().local_notice().unwrap();
        assert!(notice.contains("Demo GPU (cuda:1, 23.8 GiB)"));
        assert!(notice.contains("cloud estimates"));
        assert!(!notice.contains("private"));
        assert!(read("1", "{}").is_err());
    }

    #[test]
    fn config_applies_job_policy() {
        let config = Config::read(|key| {
            Some(match key {
                "DATABASE_URL" => "postgres://localhost/grad".into(),
                "ADMIN_API_KEY_HASH" => "11".repeat(32),
                "MAX_ATTEMPTS" => "5".into(),
                "MAX_PREEMPTIONS" => "7".into(),
                "JOB_EVENT_RETENTION_DAYS" => "80".into(),
                "ORPHAN_BLOB_DAYS" => "12".into(),
                "MAINTENANCE_INTERVAL_MS" => "2000".into(),
                _ => return None,
            })
        })
        .unwrap();
        assert_eq!(config.policy.max_attempts, 5);
        assert_eq!(config.policy.max_preemptions, 7);
        assert_eq!(config.policy.event_days, 80);
        assert_eq!(config.policy.orphan_days, 12);
        assert_eq!(config.maintenance_interval.as_secs(), 2);
    }

    #[test]
    fn config_fails_closed() {
        let read = |key: &str, val: &str| {
            Config::read(|k| match k {
                k if k == key => Some(val.into()),
                "DATABASE_URL" => Some("postgres://localhost/grad".into()),
                "ADMIN_API_KEY_HASH" => Some("11".repeat(32)),
                _ => None,
            })
        };
        for (k, v) in [
            ("MAX_ATTEMPTS", "51"),
            ("MAX_PREEMPTIONS", "0"),
            ("JOB_EVENT_RETENTION_DAYS", "-1"),
            ("ORPHAN_BLOB_DAYS", "3651"),
            ("MAINTENANCE_INTERVAL_MS", "99"),
            ("AUTH_MODE", "invalid"),
            ("AUTH_MODE", "cloud"),
            (
                "GRAD_CLOUD_DELEGATION_ASSERTION_FILE",
                "/var/run/delegation/token",
            ),
            (
                "GRAD_CLOUD_DELEGATION_CA_FILE",
                "/var/run/delegation/ca.crt",
            ),
            ("ADMIN_API_KEY_HASH", "bad"),
            ("DATABASE_URL", " "),
            ("HOST", ""),
            ("GRAD_PUBLIC_URL", "https://example.test/invalid/path"),
            ("PORT", "0"),
            ("GRAD_LOCAL_WORKER", "yes"),
            ("REDIS_REQUIRED_AT_STARTUP", "1"),
            ("GRAD_MAX_RUNNING_PER_WORKSPACE_EVAL", "-1"),
            ("GRAD_MAX_QUEUED_PER_WORKSPACE", "0"),
            ("DEFAULT_WORKSPACE_ID", ""),
            ("GRAD_STORAGE_DIR", ""),
        ] {
            assert!(read(k, v).is_err(), "{k}");
        }
        assert_eq!(
            read("REDIS_URL", "redis://valkey")
                .unwrap()
                .redis_url
                .as_deref(),
            Some("redis://valkey")
        );
        assert!(read("AUTH_MODE", "none").unwrap().local_unauthed);
        assert!(Config::read(|k| match k {
            "DATABASE_URL" => Some("postgres://localhost/grad".into()),
            "AUTH_MODE" => Some("none".into()),
            "HOST" => Some("0.0.0.0".into()),
            _ => None,
        })
        .is_err());
        let config = read("MIGRATE_ON_BOOT", "0").unwrap();
        assert!(!config.migrate && !config.worker && !config.include_dev);
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 8787);
        assert!(read("GRAD_LOCAL_WORKER", "1").unwrap().worker);
    }
}
