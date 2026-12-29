//! Choose settings before installing anything. Recheck capacity in the manager
//! after downloads, when another command may have changed the running set.
use super::*;
use crate::{
    cli::{DownloadArgs, Quantization},
    download,
};
use std::collections::BTreeMap;

const TEXT_CONTEXT: u32 = 8192;
const AGENT_CONTEXT: u32 = 32768;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Usage {
    Text,
    Agent,
    Serve,
    Pull,
    Calibration,
}

#[derive(Serialize, Deserialize)]
pub struct Snapshot {
    pub available: u64,
    #[serde(default)]
    pub(super) supports_sm103: bool,
    pub(super) loaded: BTreeMap<String, Settings>,
}
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Settings {
    #[serde(default)]
    pub execution: Execution,
    #[serde(
        default,
        rename = "compact_runtime",
        skip_serializing_if = "Option::is_none"
    )]
    pub managed_runtime: Option<String>,
    pub context: u32,
    pub quant: String,
    pub estimated_bytes: u64,
    #[serde(default)]
    pub in_use: bool,
}

pub async fn snapshot() -> Snapshot {
    // Initial recommendations are best effort and never start a daemon.
    let supports_sm103 = match plan_snapshot(None).await {
        Ok(Some(state)) => return state,
        Ok(None) => true, // A cold start uses this CLI's manager.
        Err(_) => false,  // An unreadable plan cannot confirm protocol support.
    };
    Snapshot {
        supports_sm103,
        available: memory::available_memory(Default::default()),
        loaded: BTreeMap::new(),
    }
}

async fn plan_snapshot(wait_for: Option<String>) -> CliResult<Option<Snapshot>> {
    // No manager is a normal cold start. A cancelled wait must reach the caller.
    serde_json::from_value(control(Control::Plan { wait_for }).await?).map_err(err)
}

pub struct Recommendation {
    pub execution: Execution,
    pub quant: &'static str,
    pub context: u32,
    pub bytes: u64,
    pub fits: Option<bool>,
}
impl Recommendation {
    pub(super) fn precision(&self) -> Quantization {
        if self.quant == "q4" {
            Quantization::Q4
        } else {
            Quantization::Q8
        }
    }
}
fn context(usage: Usage, explicit: Option<u32>, running: Option<u32>) -> u32 {
    explicit.unwrap_or_else(|| match usage {
        Usage::Agent => running.unwrap_or_default().max(AGENT_CONTEXT),
        Usage::Serve | Usage::Text | Usage::Pull | Usage::Calibration => {
            running.unwrap_or(TEXT_CONTEXT)
        }
    })
}
fn preference(explicit: Option<Quantization>, active: Option<&str>) -> Quantization {
    match (explicit, active) {
        (None | Some(Quantization::Auto), Some("q4" | "q4_k_m")) => Quantization::Q4,
        (None | Some(Quantization::Auto), Some("q8" | "q8_0")) => Quantization::Q8,
        (q, _) => q.unwrap_or(Quantization::Auto),
    }
}
fn prefer_mlx_cache(quant: Option<Quantization>, cached: impl Fn(Execution, &str) -> bool) -> bool {
    let available = |engine| match quant {
        Some(Quantization::Q4) => cached(engine, "q4"),
        Some(Quantization::Q8) => cached(engine, "q8"),
        _ => cached(engine, "q4") || cached(engine, "q8"),
    };
    !available(Execution::LlamaCpp) && available(Execution::Mlx)
}

// Do not give up a usable GPU installer on an unknown host-memory reading.
fn cpu_fallback_fits(bytes: u64, capacity: u64) -> bool {
    capacity != 0 && memory::fits(bytes, capacity)
}

impl Settings {
    // Conversion can outlast another request's entire load. The manager
    // still validates the file revision and device mask before attaching.
    fn pinned_cpu_bundle(&self, binary: &Path, quant: &str, context: u32) -> bool {
        let execution = if assets::gpu::is_gpu_binary(binary) {
            Execution::CpuFallback
        } else {
            Execution::LlamaCpp
        };
        self.in_use
            && self.execution == execution
            && self.context == context
            && self.quant == quant
            && self
                .managed_runtime
                .as_deref()
                .is_none_or(|key| Some(key) == assets::engine_key(binary))
    }

    async fn active_runtime(
        &self,
        offline: bool,
        mode: download::Mode,
        id: &str,
        cpu_fits: bool,
        visible: Option<&str>,
        supports_sm103: bool,
    ) -> CliResult<Option<&str>> {
        let Some(key) = self.managed_runtime.as_deref() else {
            return Ok(None);
        };
        // Waiting for an installer only helps if this request can use its build.
        if self.execution == Execution::LlamaCpp && !assets::gpu::compatible(key, visible) {
            return Ok(None);
        }
        let keep = self.in_use
            || assets::keep_runtime(
                self.execution,
                offline,
                key,
                mode,
                id,
                cpu_fits,
                supports_sm103,
            )
            .await?;
        Ok(keep.then_some(key))
    }

    fn compatible(&self, plan: Option<&Recommendation>, usage: Usage, opts: &DownloadArgs) -> bool {
        if let Some(plan) = plan {
            return self.context == plan.context && self.quant == plan.quant;
        }
        self.context == context(usage, opts.context, Some(self.context))
            && match opts.quantization {
                Some(Quantization::Q4) => matches!(self.quant.as_str(), "q4" | "q4_k_m"),
                Some(Quantization::Q8) => matches!(self.quant.as_str(), "q8" | "q8_0"),
                _ => true,
            }
    }
}

impl Snapshot {
    // Pulls only prepare files and calibration starts its own private worker.
    fn allows_sm103(&self, usage: Usage) -> bool {
        self.supports_sm103 || matches!(usage, Usage::Pull | Usage::Calibration)
    }

    // A replacement can reclaim its own worker, but no other model's budget.
    // The manager checks again after the old process has actually exited.
    fn capacity(&self, id: &str) -> u64 {
        if self.available == 0 {
            return 0;
        }
        self.available
            .saturating_add(self.loaded.get(id).map_or(0, |w| w.estimated_bytes))
    }

    fn settings(&self, id: &str, usage: Usage, opts: &DownloadArgs) -> (u32, Quantization) {
        let active = self.loaded.get(id);
        (
            context(usage, opts.context, active.map(|w| w.context)),
            preference(opts.quantization, active.map(|w| w.quant.as_str())),
        )
    }
    // The manager checks again when loading, after any downloads.
    #[cfg(any(unix, test))]
    fn reuse_catalog(
        &self,
        id: &str,
        plan: &Recommendation,
        execution: Execution,
    ) -> CliResult<bool> {
        let Some(active) = self.loaded.get(id) else {
            return Ok(false);
        };
        let same = active.context == plan.context
            && active.quant == plan.quant
            && active.execution == execution;
        if active.in_use && !same {
            return Err(err(format!(
                "{id} is in use with different settings. Finish the session or run grad stop {id} before reloading."
            )));
        }
        Ok(same)
    }

    // An online pull installs the preferred runtime for future loads,
    // independently of the executable used by a running worker.
    fn runtime_worker(&self, id: &str, usage: Usage, opts: &DownloadArgs) -> Option<&Settings> {
        self.loaded
            .get(id)
            .filter(|_| usage != Usage::Pull || opts.offline)
    }

    fn execution(
        &self,
        id: &str,
        opts: &DownloadArgs,
        usage: Usage,
        catalog: bool,
    ) -> CliResult<Execution> {
        let preferred = self
            .runtime_worker(id, usage, opts)
            .map(|w| w.execution)
            .or_else(|| {
                (catalog
                    && usage == Usage::Text
                    && HARDWARE.host == engine::Host::AppleSilicon
                    && HARDWARE.mlx_installed
                    && prefer_mlx_cache(opts.quantization, |engine, quant| {
                        engine.variant(id, quant).is_ok_and(|(_, cached)| cached)
                    }))
                .then_some(Execution::Mlx)
            });
        HARDWARE.select(
            opts,
            usage,
            std::env::var_os("GRAD_LLAMA_SERVER").is_some(),
            catalog,
            preferred,
        )
    }

    fn can_calibrate(&self, id: &str, usage: Usage, opts: &DownloadArgs) -> bool {
        usage == Usage::Text
            // A private SM 10.3 measurement does not describe portable CUDA.
            && (self.supports_sm103 || assets::gpu::runtime() != Some("cuda-sm103-x64"))
            && !self.loaded.contains_key(id)
            && matches!(opts.engine, None | Some(crate::cli::LocalEngine::Auto))
            && opts.device.is_none()
            && std::env::var_os("GRAD_LLAMA_SERVER").is_none()
    }

    pub fn recommend(
        &self,
        id: &str,
        usage: Usage,
        opts: &DownloadArgs,
    ) -> CliResult<Recommendation> {
        let execution = self.execution(id, opts, usage, true)?;
        let plan = self.recommend_for(id, usage, opts, execution)?;
        if !self.can_calibrate(id, usage, opts) {
            return Ok(plan);
        }
        let Some(profile) = calibration::lookup(id, plan.quant, plan.context) else {
            return Ok(plan);
        };
        // A stored preference never triggers a different download or overrides admission.
        if profile == execution
            || (profile == Execution::Mlx && !HARDWARE.mlx_installed)
            || !profile.variant(id, plan.quant)?.1
        {
            return Ok(plan);
        }
        let pinned = DownloadArgs {
            context: Some(plan.context),
            quantization: Some(plan.precision()),
            ..Default::default()
        };
        let alternative = self.recommend_for(id, usage, &pinned, profile)?;
        if alternative.fits == Some(true) {
            return Ok(alternative);
        }
        Ok(plan)
    }
    fn recommend_for(
        &self,
        id: &str,
        usage: Usage,
        opts: &DownloadArgs,
        execution: Execution,
    ) -> CliResult<Recommendation> {
        let (context, preference) = self.settings(id, usage, opts);
        let available = self.capacity(id);
        let (q4, cached4) = execution.variant(id, "q4")?;
        let (q8, cached8) = execution.variant(id, "q8")?;
        let high = memory::estimate(id, q8, context);
        let use_high = match preference {
            Quantization::Q4 => false,
            // Inherited Q8 is a preference when a larger context needs more RAM.
            Quantization::Q8 => {
                matches!(opts.quantization, Some(Quantization::Q8))
                    || self.loaded.get(id).is_some_and(|s| s.context == context)
                    || (opts.offline && cached8 && !cached4)
                    || memory::fits(high, available)
            }
            Quantization::Auto if cached4 != cached8 => {
                cached8 && (opts.offline || memory::fits(high, available))
            }
            Quantization::Auto => high <= available.saturating_mul(8) / 10,
        };
        let (quant, bytes) = if use_high {
            ("q8", high)
        } else {
            ("q4", memory::estimate(id, q4, context))
        };
        let fits =
            if self.loaded.get(id).is_some_and(|s| {
                s.context == context && s.quant == quant && s.execution == execution
            }) {
                Some(true)
            } else {
                (available != 0).then(|| memory::fits(bytes, available))
            };
        Ok(Recommendation {
            execution,
            quant,
            context,
            bytes,
            fits,
        })
    }
}
#[cfg(not(unix))]
pub async fn prepare(_: &Ctx, _: &ModelRef, _: &DownloadArgs, _: Usage) -> CliResult<Spec> {
    Err(unsupported())
}
#[cfg(unix)]
pub async fn prepare(
    ctx: &Ctx,
    model: &ModelRef,
    opts: &DownloadArgs,
    usage: Usage,
) -> CliResult<Spec> {
    if opts
        .max_download_gb
        .is_some_and(|v| !v.is_finite() || v < 0.)
    {
        return Err(CliError::usage("--max-download-gb must be nonnegative"));
    }
    let id = model.pinned();
    let mode = download::mode(ctx);
    let state = snapshot().await;
    // Resolve platform support and custom binary paths before fetching weights.
    let plan = match model {
        ModelRef::Catalog(_) => Some(state.recommend(id, usage, opts)?),
        _ => None,
    };
    let mut execution = match &plan {
        Some(p) => p.execution,
        None => state.execution(id, opts, usage, false)?,
    };
    let result = async {
        let supports_sm103 = state.allows_sm103(usage);
        let current = state.runtime_worker(id, usage, opts)
            .filter(|s| s.execution == execution && s.compatible(plan.as_ref(), usage, opts));
        let choose_binary = async |cpu_fits: bool| -> CliResult<(PathBuf, bool)> {
            if execution == Execution::Mlx {
                return Ok((engine::mlx_binary()?, true));
            }
            let active = match current {
                Some(worker) if std::env::var_os("GRAD_LLAMA_SERVER").is_none() => {
                    worker.active_runtime(
                        opts.offline, mode, id, cpu_fits, assets::gpu::runtime(), supports_sm103,
                    ).await?
                }
                _ => None,
            };
            assets::binary(execution, opts.offline, active, supports_sm103)
        };
        let (context, precision) = state.settings(id, usage, opts);
        let check_cpu = opts.offline && usage != Usage::Pull && execution == Execution::LlamaCpp
            && current.is_some_and(|worker| !worker.in_use);
        let capacity = state.capacity(id);
        let mut prepared = None;
        let mut gguf = None;
        let (binary, managed) = match model {
            ModelRef::Catalog(_) => {
                // A reusable GPU worker can make plan.fits true on a small host.
                let bytes = plan.as_ref().expect("catalog plan").bytes;
                choose_binary(!check_cpu || cpu_fallback_fits(bytes, capacity)).await?
            }
            ModelRef::Gguf(path) => {
                if matches!(opts.quantization, Some(Quantization::Q4 | Quantization::Q8)) {
                    return Err(CliError::usage(
                        "A GGUF file already specifies its quantization",
                    ));
                }
                let path = Path::new(path).canonicalize()?;
                let required = memory::estimate(id, path.metadata()?.len(), context);
                gguf = Some((path, required));
                choose_binary(!check_cpu || cpu_fallback_fits(required, capacity)).await?
            }
            ModelRef::Bundle(_) | ModelRef::Trained { .. } => {
                // The quantizer and serving runtime need not be the same.
                // A GPU installer may finish while conversion is running.
                let runtime = choose_binary(true).await?;
                let provisional = opts.offline && execution == Execution::LlamaCpp
                    && runtime.1 && !assets::gpu::preferred(&runtime.0);
                let gpu = if provisional { assets::gpu::runtime() } else { None };
                let ready = bundle::convert(ctx, model, opts, precision, &runtime.0, gpu).await?;
                let mut selected = runtime;
                if gpu.is_some() {
                    let fits = !check_cpu || cpu_fallback_fits(ready.estimated_bytes(id, context)?, capacity);
                    let candidate = choose_binary(fits).await?;
                    if candidate.0 != selected.0 {
                        let pinned = usage != Usage::Pull && plan_snapshot(Some(id.to_owned())).await?
                            .as_ref()
                            .and_then(|state| state.loaded.get(id))
                            .is_some_and(|s| s.pinned_cpu_bundle(&selected.0, ready.quant, context));
                        if !pinned {
                            selected = candidate;
                        }
                    }
                }
                prepared = Some(ready);
                selected
            }
        };
        let gpu_build = managed && assets::gpu::is_gpu_binary(&binary);
        let cpu_fallback = gpu_build && !assets::gpu::preferred(&binary);
        if cpu_fallback && execution == Execution::LlamaCpp {
            execution = Execution::CpuFallback;
        }
        // The manager probes the selected runtime after installation, under
        // its startup lock. Only then can it account for GPU offload.
        let offload = gpu_build && execution == Execution::LlamaCpp;
        let check_host = |bytes| {
            let required = if offload { memory::minimum_host(id) } else { bytes };
            memory::check(required, capacity)
        };
        let mut adapter = None;
        let mut base = None;
        let (path, quant, context) = match model {
            ModelRef::Catalog(id) => {
                let plan = plan.expect("catalog plan");
                // Pull is also useful for preparing files for another machine.
                if usage != Usage::Pull && !state.reuse_catalog(id, &plan, execution)? {
                    check_host(plan.bytes)?;
                    if offload && !opts.offline && plan.fits == Some(false)
                        && !execution.variant(id, plan.quant)?.1
                    {
                        ctx.out.note(format!("{id} needs GPU memory to fit. Grad can check VRAM for this context only after downloading the weights."));
                    }
                }
                (
                    match execution {
                        Execution::Mlx => {
                            assets::mlx::materialize(id, plan.quant, mode, opts).await?
                        }
                        _ => assets::materialize(id, plan.quant, mode, opts).await?,
                    },
                    plan.quant,
                    plan.context,
                )
            }
            ModelRef::Gguf(_) => {
                let (path, required) = gguf.expect("validated GGUF");
                // The manager validates the file revision before reusing a worker.
                // Its host reservation may be smaller than the model on disk.
                if !state
                    .loaded
                    .get(id)
                    .is_some_and(|w| w.context == context && w.execution == execution)
                {
                    check_host(required)?;
                }
                (path, "file", context)
            }
            ModelRef::Bundle(_) | ModelRef::Trained { .. } => {
                let ready = prepared.expect("prepared bundle");
                base = ready.base;
                adapter = ready.adapter;
                (ready.path, ready.quant, context)
            }
        };
        if !cpu_fallback
            && matches!(model, ModelRef::Trained { .. })
            && state.can_calibrate(id, usage, opts)
        {
            if let Some(profile) =
                calibration::lookup(model.pinned(), quant, context).filter(|p| *p != Execution::Mlx)
            {
                // All non-MLX trials share the same managed binary. Apply
                // only the execution flags that were measured with it.
                if binary == assets::preferred_binary()? {
                    execution = profile;
                }
            }
        }
        if execution != Execution::Mlx {
            assets::install(&binary, mode, id, opts, None).await.map_err(|error| {
                if error.code == "offline_cache_miss" && current.is_some_and(|s| s.in_use) {
                    error.hint("This model is in use. Restore its runtime cache or close its sessions and servers before switching builds.")
                } else {
                    error
                }
            })?;
        }
        let version = matches!(model, ModelRef::Trained { .. }).then(|| model.pinned().to_owned());
        Ok(Spec {
            base,
            adapter,
            version,
            execution,
            binary,
            managed,
            model: id.to_owned(),
            path,
            quant: quant.into(),
            context,
        })
    }
    .await;
    if result.is_err() {
        assets::event(mode, "failed", id, "setup", 0, 0)
    }
    result
}

#[test]
fn runtime_support_is_independent_of_loaded_workers() {
    let legacy: Snapshot = serde_json::from_value(json!({"available": 1, "loaded": {}})).unwrap();
    let current: Snapshot = serde_json::from_value(json!({
        "available": 1, "loaded": {}, "supports_sm103": true
    }))
    .unwrap();
    for usage in [Usage::Text, Usage::Serve, Usage::Agent] {
        assert!(!legacy.allows_sm103(usage));
        assert!(current.allows_sm103(usage));
    }
    assert!(legacy.allows_sm103(Usage::Pull));
    assert!(legacy.allows_sm103(Usage::Calibration));
}

#[test]
fn cached_engine_respects_requested_precision() {
    let cached = |engine, q: &str| {
        matches!(
            (engine, q),
            (Execution::Mlx, "q4") | (Execution::LlamaCpp, "q8")
        )
    };
    assert!(prefer_mlx_cache(Some(Quantization::Q4), cached));
    assert!(!prefer_mlx_cache(Some(Quantization::Q8), cached));
    assert!(!prefer_mlx_cache(None, cached));
    assert!(!prefer_mlx_cache(Some(Quantization::Q4), |_, _| true));
}

#[test]
fn workload_defaults_only_grow_implicit_context() {
    assert_eq!(context(Usage::Agent, None, Some(8192)), 32768);
    assert_eq!(context(Usage::Agent, None, Some(65536)), 65536);
    assert_eq!(context(Usage::Agent, Some(4096), Some(8192)), 4096);
    assert_eq!(context(Usage::Text, None, Some(32768)), 32768);
    assert_eq!(context(Usage::Text, None, Some(2048)), 2048);
}

#[test]
fn preference_respects_explicit_overrides_and_converted_bundles() {
    use Quantization::*;
    assert!(matches!(preference(None, Some("q8_0")), Q8));
    assert!(matches!(preference(Some(Auto), Some("q4_k_m")), Q4));
    assert!(matches!(preference(Some(Q4), Some("q8_0")), Q4));
}

#[tokio::test]
async fn growing_agent_context_respects_cached_and_explicit_precision() {
    // Give this test a private model cache without changing other tests' environment.
    if std::env::var_os("GRAD_TEST_Q8_CHILD").is_none() {
        let home = tempfile::tempdir().unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "native::plan::growing_agent_context_respects_cached_and_explicit_precision",
            ])
            .env("XDG_DATA_HOME", home.path())
            .env_remove("GRAD_LLAMA_SERVER")
            .env_remove("GRAD_MODEL_LOCK_TIMEOUT_SECONDS")
            .env("GRAD_TEST_Q8_CHILD", "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let id = "qwen/qwen3.5-4b";
    let q8 = assets::variant(id, "q8").unwrap().0;
    let active = Settings {
        managed_runtime: None,
        execution: Execution::default(),
        context: TEXT_CONTEXT,
        quant: "q8".into(),
        estimated_bytes: memory::estimate(id, q8, TEXT_CONTEXT),
        in_use: false,
    };
    async fn selected(worker: &Settings, offline: bool) -> Option<&str> {
        worker
            .active_runtime(
                offline,
                download::Mode::Plain,
                "test",
                true,
                Some("cuda-sm103-x64"),
                true,
            )
            .await
            .unwrap()
    }
    assert_eq!(selected(&active, false).await, None);
    assert!(active.compatible(None, Usage::Text, &DownloadArgs::default()));
    assert!(!active.compatible(None, Usage::Agent, &DownloadArgs::default()));
    let mut snapshot = Snapshot {
        supports_sm103: false,
        available: memory::estimate(id, q8, AGENT_CONTEXT) - active.estimated_bytes,
        loaded: BTreeMap::from([(id.into(), active)]),
    };
    let mut opts = DownloadArgs::default();
    assert!(snapshot.runtime_worker(id, Usage::Pull, &opts).is_none());
    assert!(snapshot.runtime_worker(id, Usage::Text, &opts).is_some());
    let plan = snapshot.recommend(id, Usage::Agent, &opts).unwrap();
    assert_eq!((plan.quant, plan.fits), ("q4", Some(true)));
    assert!(!snapshot.loaded[id].compatible(Some(&plan), Usage::Agent, &opts));
    assert!(!snapshot.allows_sm103(Usage::Agent));
    assert!(snapshot.allows_sm103(Usage::Pull));
    snapshot.reuse_catalog(id, &plan, plan.execution).unwrap();

    let release: Value = serde_json::from_str(include_str!("releases.json")).unwrap();
    let mut worker = snapshot.loaded[id].clone();
    worker.managed_runtime = Some("cuda-x64".into());
    let runtime = root()
        .unwrap()
        .join(release["engines"]["cuda-x64"]["sha256"].as_str().unwrap())
        .join("llama-server");
    std::fs::create_dir(runtime.parent().unwrap()).unwrap();
    std::fs::write(&runtime, []).unwrap();
    assert_eq!(selected(&worker, true).await, Some("cuda-x64"));
    assert_eq!(selected(&worker, false).await, Some("cuda-x64"));
    std::fs::remove_file(&runtime).unwrap();
    assert_eq!(selected(&worker, false).await, None);
    // The installer can publish the executable and remove both archives
    // while an offline load is choosing its build.
    async fn assert_waits_for_gpu(
        worker: &Settings,
        cpu_fits: bool,
        runtime: &Path,
        installer: std::fs::File,
    ) {
        let selection = worker.active_runtime(
            true,
            download::Mode::Plain,
            "test",
            cpu_fits,
            Some("cuda-sm103-x64"),
            true,
        );
        tokio::pin!(selection);
        tokio::select! {
            biased;
            _ = &mut selection => panic!("offline selection bypassed the installer"),
            _ = std::future::ready(()) => {}
        }
        std::fs::write(runtime, []).unwrap();
        drop(installer);
        assert_eq!(selection.await.unwrap(), Some("cuda-x64"));
        std::fs::remove_file(runtime).unwrap();
    }
    let cuda_archive = runtime.parent().unwrap().with_extension("tgz");
    if assets::supported() {
        let installer = assets::acquire(&cuda_archive, download::Mode::Plain, id)
            .await
            .unwrap();
        let hidden = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            worker.active_runtime(true, download::Mode::Plain, id, false, None, true),
        )
        .await
        .expect("masked GPU should not wait for an installer")
        .unwrap();
        assert_eq!(hidden, None);
        assert_waits_for_gpu(&worker, true, &runtime, installer).await;
    }
    // A cached CPU archive is still usable when the GPU build is gone.
    // Model the installer's verification stamps with sparse release files.
    #[cfg(unix)]
    if assets::supported() {
        let archive = |asset: &Value| {
            let path = root()
                .unwrap()
                .join(format!("{}.tgz", asset["sha256"].as_str().unwrap()));
            std::fs::File::create_new(&path)
                .unwrap()
                .set_len(asset["bytes"].as_u64().unwrap())
                .unwrap();
            std::fs::write(
                path.with_extension("verified"),
                assets::signature(&path).unwrap(),
            )
            .unwrap();
            path
        };
        let (cpu, _) = assets::binary(Execution::Cpu, true, None, true).unwrap();
        let cpu_archive = archive(&release["engines"][assets::engine_key(&cpu).unwrap()]);
        // With a verified CPU archive, offline selection must finish while
        // the CUDA installer still holds the lock.
        let installer = assets::acquire(&cuda_archive, download::Mode::Plain, id)
            .await
            .unwrap();
        let fallback =
            tokio::time::timeout(std::time::Duration::from_secs(2), selected(&worker, true))
                .await
                .expect("offline selection waited despite a restorable CPU runtime");
        assert_eq!(fallback, None);

        // A second installer can claim the CPU archive before conversion.
        // Publishing the GPU tool should unblock conversion and serving even
        // while the CPU lock remains held.
        {
            let cpu_lock = assets::acquire(&cpu_archive, download::Mode::Plain, id)
                .await
                .unwrap();
            let offline = DownloadArgs {
                offline: true,
                ..Default::default()
            };
            let install = assets::install(
                &cpu,
                download::Mode::Plain,
                id,
                &offline,
                Some("cuda-sm103-x64"),
            );
            use std::os::unix::fs::PermissionsExt;
            let quantizer = runtime.with_file_name("llama-quantize");
            std::fs::write(&quantizer, []).unwrap();
            std::fs::write(&runtime, []).unwrap();
            tokio::pin!(install);
            tokio::select! {
                biased;
                _ = &mut install => panic!("accepted a non-executable quantizer"),
                _ = std::future::ready(()) => {}
            }
            std::fs::set_permissions(&quantizer, std::fs::Permissions::from_mode(0o755)).unwrap();
            let binary = tokio::time::timeout(std::time::Duration::from_secs(2), install)
                .await
                .expect("waited for the CPU archive after GPU publication")
                .unwrap();
            assert_eq!(binary, runtime);
            assert_eq!(selected(&worker, true).await, Some("cuda-x64"));
            std::fs::remove_file(quantizer).unwrap();
            drop(cpu_lock);
            std::fs::remove_file(&cpu_archive).unwrap();
            // The exporter can use PATH or convert an adapter directly.
            let fallback = assets::install(
                &cpu,
                download::Mode::Plain,
                id,
                &offline,
                Some("cuda-sm103-x64"),
            )
            .await
            .unwrap();
            assert_eq!(fallback, runtime);
            std::fs::remove_file(&runtime).unwrap();
            let missing = assets::install(
                &cpu,
                download::Mode::Plain,
                id,
                &offline,
                Some("cuda-sm103-x64"),
            )
            .await
            .unwrap_err();
            assert_eq!(missing.code, "offline_cache_miss");
            archive(&release["engines"][assets::engine_key(&cpu).unwrap()]);
        }

        // A GPU-resident model can be reusable and still exceed the CPU budget.
        let mut constrained = Snapshot {
            supports_sm103: true,
            available: 1 << 30,
            loaded: snapshot.loaded.clone(),
        };
        constrained.loaded.get_mut(id).unwrap().estimated_bytes = memory::minimum_host(id);
        let same = constrained
            .recommend_for(id, Usage::Text, &opts, Execution::LlamaCpp)
            .unwrap();
        assert_eq!(same.fits, Some(true));
        let fits = cpu_fallback_fits(same.bytes, constrained.capacity(id));
        assert!(!fits);
        assert!(cpu_fallback_fits(same.bytes, same.bytes * 2));
        assert!(!cpu_fallback_fits(same.bytes, 0));
        assert_waits_for_gpu(&worker, fits, &runtime, installer).await;
        assert_eq!(selected(&worker, true).await, None);
        archive(&release["engines"]["cuda-x64"]);
        assert_eq!(selected(&worker, true).await, None);
        let libs = archive(&release["engines"]["cudart-x64"]);
        assert_eq!(selected(&worker, true).await, Some("cuda-x64"));
        worker.execution = Execution::CompactCpu;
        assert_eq!(selected(&worker, true).await, Some("cuda-x64"));
        assert_eq!(selected(&worker, false).await, None);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            // Even a CPU-only load needs an executable understood by the daemon.
            let sm103 = root()
                .unwrap()
                .join(
                    release["engines"]["cuda-sm103-x64"]["sha256"]
                        .as_str()
                        .unwrap(),
                )
                .join("llama-server");
            std::fs::create_dir(sm103.parent().unwrap()).unwrap();
            std::fs::write(&sm103, []).unwrap();
            let offline_cpu = |usage| {
                assets::binary(Execution::Cpu, true, None, snapshot.allows_sm103(usage))
                    .unwrap()
                    .0
            };
            assert_ne!(offline_cpu(Usage::Text), sm103);
            assert_eq!(offline_cpu(Usage::Pull), sm103);
            // An unsupported cached executable must not displace a restorable
            // compact CPU runtime from the legacy manager's own release.
            let restored = worker
                .active_runtime(true, download::Mode::Plain, id, true, None, false)
                .await
                .unwrap();
            assert_eq!(restored, Some("cuda-x64"));
            std::fs::remove_file(sm103).unwrap();
        }
        std::fs::write(libs, b"incomplete").unwrap();
        assert_eq!(selected(&worker, true).await, None);
        std::fs::create_dir_all(cpu.parent().unwrap()).unwrap();
        std::fs::write(&cpu, []).unwrap();
        assert_eq!(selected(&worker, true).await, None);
        worker.execution = Execution::LlamaCpp;
        assert_eq!(selected(&worker, true).await, None);
        assert_eq!(selected(&worker, false).await, None);
        worker.in_use = true;
        assert_eq!(selected(&worker, false).await, Some("cuda-x64"));
        assert_eq!(selected(&worker, true).await, Some("cuda-x64"));
    }

    let weights = root().unwrap().join("weights");
    std::fs::create_dir(&weights).unwrap();
    let cache = |q: &str| {
        let asset = &release["models"][id][q];
        let path = weights.join(format!("{}.gguf", asset["sha256"].as_str().unwrap()));
        std::fs::File::create_new(path)
            .unwrap()
            .set_len(asset["bytes"].as_u64().unwrap())
            .unwrap();
    };
    cache("q8");
    opts.offline = true;
    assert!(snapshot.runtime_worker(id, Usage::Pull, &opts).is_some());
    let offline = snapshot.recommend(id, Usage::Agent, &opts).unwrap();
    assert_eq!((offline.quant, offline.fits), ("q8", Some(false)));
    cache("q4");
    assert_eq!(
        snapshot.recommend(id, Usage::Agent, &opts).unwrap().quant,
        "q4"
    );

    snapshot.loaded.get_mut(id).unwrap().in_use = true;
    assert!(snapshot.reuse_catalog(id, &plan, plan.execution).is_err());
    opts.quantization = Some(Quantization::Q8);
    let plan = snapshot.recommend(id, Usage::Agent, &opts).unwrap();
    assert_eq!((plan.quant, plan.fits), ("q8", Some(false)));
}

#[cfg(unix)]
#[test]
fn bundle_upgrade_preserves_only_a_matching_pinned_cpu_worker() {
    let dir = tempfile::tempdir().unwrap();
    let cpu = assets::gpu::test_spec(dir.path(), "ubuntu-x64", "");
    let mut worker = Settings {
        managed_runtime: assets::managed_runtime(&cpu),
        execution: cpu.execution,
        context: cpu.context,
        quant: cpu.quant.clone(),
        estimated_bytes: 0,
        in_use: true,
    };
    assert!(worker.pinned_cpu_bundle(&cpu.binary, &cpu.quant, cpu.context));
    assert!(!worker.pinned_cpu_bundle(&cpu.binary, "q8", cpu.context));
    assert!(!worker.pinned_cpu_bundle(&cpu.binary, &cpu.quant, cpu.context * 2));
    worker.in_use = false;
    assert!(!worker.pinned_cpu_bundle(&cpu.binary, &cpu.quant, cpu.context));
    worker.in_use = true;
    worker.managed_runtime = Some("cuda-x64".into());
    assert!(!worker.pinned_cpu_bundle(&cpu.binary, &cpu.quant, cpu.context));
    worker.managed_runtime = None;
    worker.execution = Execution::CpuFallback;
    let fallback = assets::gpu::test_spec(dir.path(), "vulkan-x64", "");
    assert!(worker.pinned_cpu_bundle(&fallback.binary, &cpu.quant, cpu.context));
}

#[test]
fn offline_cpu_budget_tracks_replaced_weights_and_adapters() {
    let weights = tempfile::NamedTempFile::new().unwrap();
    let adapter = tempfile::NamedTempFile::new().unwrap();
    let ready = bundle::Prepared {
        path: weights.path().into(),
        base: Some("qwen/qwen3.5-0.8b".into()),
        quant: "q4",
        adapter: Some(adapter.path().into()),
    };
    let capacity = 2 << 30;
    let fits = || {
        cpu_fallback_fits(
            ready
                .estimated_bytes("fixture.grad.tar.gz", TEXT_CONTEXT)
                .unwrap(),
            capacity,
        )
    };
    weights.as_file().set_len(capacity).unwrap();
    assert!(!fits());
    weights.as_file().set_len(1 << 20).unwrap();
    assert!(fits());
    adapter.as_file().set_len(capacity).unwrap();
    assert!(!fits());
}

#[test]
fn pinned_catalog_worker_uses_resolved_offline_execution() {
    let id = "qwen/qwen3.5-0.8b";
    let active = Settings {
        managed_runtime: None,
        execution: Execution::CpuFallback,
        context: TEXT_CONTEXT,
        quant: "q4".into(),
        estimated_bytes: 0,
        in_use: true,
    };
    let snapshot = Snapshot {
        supports_sm103: true,
        available: 1,
        loaded: BTreeMap::from([(id.into(), active)]),
    };
    let plan = snapshot
        .recommend_for(
            id,
            Usage::Text,
            &DownloadArgs::default(),
            Execution::LlamaCpp,
        )
        .unwrap();
    assert_eq!(plan.fits, Some(false));
    assert!(snapshot
        .reuse_catalog(id, &plan, Execution::CpuFallback)
        .unwrap());
    assert!(snapshot
        .reuse_catalog(id, &plan, Execution::LlamaCpp)
        .is_err());
}
