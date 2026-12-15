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
    pub(crate) database_url: String,
    pub(crate) admin_hash: [u8; 32],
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

impl Config {
    pub fn new(database_url: String, admin_hash_hex: &str) -> Result<Self, ServerError> {
        if database_url.trim().is_empty() {
            return Err(Invalid("DATABASE_URL is required"));
        }
        let mut admin_hash = [0; 32];
        hex::decode_to_slice(admin_hash_hex.trim(), &mut admin_hash)
            .map_err(|_| Invalid("ADMIN_API_KEY_HASH must be a SHA-256 hex digest"))?;
        Ok(Self {
            database_url,
            admin_hash,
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
        Self::read(|key| env::var(key).ok())
    }

    /// Use a provisioned database without exporting its URL to child processes.
    pub fn local_from_env(database_url: String) -> Result<Self, ServerError> {
        Self::read(|key| match key {
            "DATABASE_URL" => Some(database_url.clone()),
            _ => env::var(key).ok(),
        })
    }

    fn read(value: impl Fn(&str) -> Option<String>) -> Result<Self, ServerError> {
        let flag = |name, default| match value(name).as_deref() {
            Some("true" | "1") => Ok(true),
            Some("false" | "0") => Ok(false),
            None => Ok(default),
            _ => Err(Invalid("boolean options accept true, false, 1 or 0")),
        };
        if value("AUTH_MODE").is_some_and(|mode| mode != "api_key") {
            return Err(Invalid("The native server requires AUTH_MODE=api_key"));
        }
        let mut config = Self::new(
            value("DATABASE_URL").unwrap_or_default(),
            &value("ADMIN_API_KEY_HASH").unwrap_or_default(),
        )?;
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
        config.ui_enabled = flag("UI_ENABLED", true)?;
        config.ui_dir = value("UI_DIR")
            .filter(|dir| !dir.trim().is_empty())
            .map(PathBuf::from);
        config.include_dev = flag("GRAD_DEV_MODELS", false)?;
        config.migrate = flag("MIGRATE_ON_BOOT", true)?;
        config.worker = flag("GRAD_LOCAL_WORKER", false)?;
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
            ("AUTH_MODE", "none"),
            ("AUTH_MODE", "cloud"),
            ("ADMIN_API_KEY_HASH", "bad"),
            ("DATABASE_URL", " "),
            ("HOST", ""),
            ("GRAD_PUBLIC_URL", "https://example.test/invalid/path"),
            ("PORT", "0"),
            ("GRAD_LOCAL_WORKER", "yes"),
            ("DEFAULT_WORKSPACE_ID", ""),
            ("GRAD_STORAGE_DIR", ""),
        ] {
            assert!(read(k, v).is_err(), "{k}");
        }
        let config = read("MIGRATE_ON_BOOT", "0").unwrap();
        assert!(!config.migrate && !config.worker && !config.include_dev);
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 8787);
        assert!(read("GRAD_LOCAL_WORKER", "1").unwrap().worker);
    }
}
