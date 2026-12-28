//! Policy consumes facts. Only the worker adapter turns the result into flags.
use super::{CliError, CliResult, Usage};
use crate::cli::{DownloadArgs, InferenceDevice, LocalEngine};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Execution {
    #[default]
    LlamaCpp,
    Cpu,
    // Offline reuse of a non-preferred build. Re-evaluate on the next load.
    CpuFallback,
    CompactCpu,
    Mlx,
}

impl Execution {
    pub fn engine(self) -> &'static str {
        match self {
            Self::Mlx => "mlx",
            _ => "llama-cpp",
        }
    }
    pub fn device(self) -> &'static str {
        match self {
            Self::Mlx => "metal",
            Self::Cpu | Self::CpuFallback | Self::CompactCpu => "cpu",
            Self::LlamaCpp => "auto",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Host {
    VirtualMac,
    AppleSilicon,
    Linux,
    Other,
}

#[derive(Debug, Serialize)]
pub struct Hardware {
    pub host: Host,
    pub cpu_model: String,
    pub logical_cpus: usize,
    pub performance_cores: Option<usize>,
    pub mlx_installed: bool,
    pub tuned_cpu: bool,
}

pub fn mlx_binary() -> CliResult<std::path::PathBuf> {
    Ok(std::env::current_exe()?.with_file_name("grad-mlx"))
}

#[cfg(target_os = "macos")]
fn sysctl(key: &str) -> Option<String> {
    let output = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", key])
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
fn tuned_cpu(threads: usize, avx512: bool, smt: Option<&str>) -> bool {
    threads == 16 && avx512 && smt.map(str::trim) == Some("0")
}

#[cfg(any(test, target_os = "macos"))]
fn apple_host(model: &str, brand: &str) -> Host {
    if model.starts_with("VirtualMac") || brand.contains("(Virtual)") {
        Host::VirtualMac
    } else if brand.starts_with("Apple ") {
        Host::AppleSilicon
    } else {
        Host::Other
    }
}

pub static HARDWARE: LazyLock<Hardware> = LazyLock::new(|| {
    let logical_cpus = std::thread::available_parallelism().map_or(1, usize::from);
    #[cfg(target_os = "macos")]
    let (host, performance_cores) = (
        apple_host(
            &sysctl("hw.model").unwrap_or_default(),
            &sysctl("machdep.cpu.brand_string").unwrap_or_default(),
        ),
        sysctl("hw.perflevel0.physicalcpu").and_then(|s| s.parse().ok()),
    );
    #[cfg(not(target_os = "macos"))]
    let (host, performance_cores) = (
        if cfg!(target_os = "linux") {
            Host::Linux
        } else {
            Host::Other
        },
        None,
    );
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let tuned = tuned_cpu(
        logical_cpus,
        std::is_x86_feature_detected!("avx512f"),
        std::fs::read_to_string("/sys/devices/system/cpu/smt/active")
            .ok()
            .as_deref(),
    );
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let tuned = false;
    #[cfg(target_os = "macos")]
    let cpu_model = sysctl("machdep.cpu.brand_string").unwrap_or_default();
    #[cfg(not(target_os = "macos"))]
    let cpu_model = std::fs::read_to_string("/proc/cpuinfo")
        .unwrap_or_default()
        .lines()
        .filter_map(|s| s.split_once(':'))
        .find(|(k, _)| k.trim() == "model name")
        .map(|(_, v)| v.trim().to_owned())
        .unwrap_or_default();
    Hardware {
        host,
        cpu_model,
        logical_cpus,
        performance_cores,
        tuned_cpu: tuned,
        mlx_installed: cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && mlx_binary()
                .is_ok_and(|p| p.is_file() && p.with_file_name("mlx.metallib").is_file()),
    }
});

impl Hardware {
    pub fn virtual_mac(&self) -> bool {
        self.host == Host::VirtualMac
    }
    pub fn select(
        &self,
        opts: &DownloadArgs,
        usage: Usage,
        custom: bool,
        catalog: bool,
        preferred: Option<Execution>,
    ) -> CliResult<Execution> {
        use LocalEngine::*;
        let requested = opts.engine.unwrap_or(Auto);
        if opts.device == Some(InferenceDevice::Cpu) {
            if custom || requested == Mlx {
                return Err(CliError::usage(
                    "CPU placement requires the managed llama.cpp engine.",
                ));
            }
            return Ok(Execution::Cpu);
        }
        if custom {
            return match requested {
                Auto | LlamaCpp => Ok(Execution::LlamaCpp),
                _ => Err(CliError::usage(
                    "Unset GRAD_LLAMA_SERVER before choosing a managed engine.",
                )),
            };
        }
        let text_model = catalog && usage != Usage::Agent;
        if requested == Mlx {
            if !text_model {
                return Err(CliError::usage(
                    "MLX supports catalog text models. Use llama-cpp for files, bundles and coding agents.",
                ));
            }
            if !self.mlx_installed {
                return Err(CliError::usage(
                    "MLX needs an Apple Silicon Mac with the Grad MLX worker installed.",
                ));
            }
            return Ok(Execution::Mlx);
        }

        // A public endpoint must support tool calls unless MLX was explicitly requested.
        // On virtual Macs the advertised GPU can be much slower than the CPU.
        if opts.device == Some(InferenceDevice::Auto) {
            return Ok(Execution::LlamaCpp);
        }
        let default = if self.virtual_mac() {
            Execution::Cpu
        } else {
            Execution::LlamaCpp
        };
        let allow_mlx = requested == Auto && self.mlx_installed && catalog && usage == Usage::Text;
        Ok(match preferred {
            Some(Execution::Mlx) if allow_mlx => Execution::Mlx,
            Some(profile @ (Execution::LlamaCpp | Execution::Cpu | Execution::CompactCpu)) => {
                profile
            }
            _ => default,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn topology_is_narrow() {
        assert!(!tuned_cpu(8, true, Some("0")));
        assert!(!tuned_cpu(96, true, Some("0")));
        assert!(!tuned_cpu(16, false, Some("0")));
        assert!(!tuned_cpu(16, true, Some("1")));
        assert!(!tuned_cpu(16, true, None));
        assert!(tuned_cpu(16, true, Some("0\n")));
        assert_eq!(apple_host("VirtualMac2,1", "Apple M1"), Host::VirtualMac);
        assert_eq!(apple_host("", "Apple M1 (Virtual)"), Host::VirtualMac);
        assert_eq!(
            apple_host("MacBookPro18,1", "Apple M1 Pro"),
            Host::AppleSilicon
        );
        assert_eq!(apple_host("iMac21,1", "Apple M1"), Host::AppleSilicon);
        assert_eq!(apple_host("iMac20,1", "Intel Core i7"), Host::Other);
        assert_eq!(apple_host("", ""), Host::Other);
    }
    #[test]
    fn overrides_and_capabilities_take_precedence() {
        let mut hw = Hardware {
            host: Host::VirtualMac,
            cpu_model: "test".into(),
            logical_cpus: 3,
            performance_cores: None,
            tuned_cpu: false,
            mlx_installed: true,
        };
        let mut opts = DownloadArgs::default();
        assert_eq!(
            hw.select(&opts, Usage::Text, false, true, None).unwrap(),
            Execution::Cpu
        );
        assert_eq!(
            hw.select(&opts, Usage::Text, true, true, None).unwrap(),
            Execution::LlamaCpp
        );
        assert_eq!(
            hw.select(&opts, Usage::Text, false, true, Some(Execution::LlamaCpp))
                .unwrap(),
            Execution::LlamaCpp
        );
        opts.engine = Some(LocalEngine::LlamaCpp);
        for profile in [Execution::LlamaCpp, Execution::Cpu, Execution::CompactCpu] {
            assert_eq!(
                hw.select(&opts, Usage::Text, false, true, Some(profile))
                    .unwrap(),
                profile
            );
        }
        assert_eq!(
            hw.select(&opts, Usage::Text, false, true, Some(Execution::Mlx))
                .unwrap(),
            Execution::Cpu
        );
        opts.engine = None;
        hw.host = Host::AppleSilicon;
        assert_eq!(
            hw.select(&opts, Usage::Pull, false, true, Some(Execution::Mlx))
                .unwrap(),
            Execution::LlamaCpp
        );
        assert_eq!(
            hw.select(&opts, Usage::Text, false, true, None).unwrap(),
            Execution::LlamaCpp
        );
        assert_eq!(
            hw.select(&opts, Usage::Text, false, true, Some(Execution::Mlx))
                .unwrap(),
            Execution::Mlx
        );
        assert_eq!(
            hw.select(&opts, Usage::Agent, false, true, Some(Execution::Mlx))
                .unwrap(),
            Execution::LlamaCpp
        );
        assert_eq!(
            hw.select(&opts, Usage::Serve, false, true, Some(Execution::Mlx))
                .unwrap(),
            Execution::LlamaCpp
        );
        opts.device = Some(InferenceDevice::Cpu);
        assert_eq!(
            hw.select(&opts, Usage::Text, false, true, Some(Execution::Mlx))
                .unwrap(),
            Execution::Cpu
        );
        opts.engine = Some(LocalEngine::Mlx);
        assert!(hw.select(&opts, Usage::Text, false, true, None).is_err());
        opts.device = None;
        assert_eq!(
            hw.select(&opts, Usage::Serve, false, true, None).unwrap(),
            Execution::Mlx
        );
        assert!(hw.select(&opts, Usage::Agent, false, true, None).is_err());
        assert!(hw.select(&opts, Usage::Text, false, false, None).is_err());
        assert!(hw.select(&opts, Usage::Text, true, true, None).is_err());
        hw.mlx_installed = false;
        assert!(hw.select(&opts, Usage::Text, false, true, None).is_err());
    }
}
