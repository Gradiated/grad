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
    Pull,
}

#[derive(Serialize, Deserialize)]
pub struct Snapshot {
    pub available: u64,
    pub(super) loaded: BTreeMap<String, Settings>,
}
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Settings {
    pub context: u32,
    pub quant: String,
    pub estimated_bytes: u64,
    #[serde(default)]
    pub in_use: bool,
}

pub async fn snapshot() -> Snapshot {
    // A recommendation or download should never start a daemon.
    if let Some(state) = control(Control::Plan)
        .await
        .ok()
        .and_then(|v| serde_json::from_value(v).ok())
    {
        return state;
    }
    Snapshot {
        available: memory::available_memory(0),
        loaded: BTreeMap::new(),
    }
}
pub struct Recommendation {
    pub quant: &'static str,
    pub context: u32,
    pub bytes: u64,
    pub fits: Option<bool>,
}
fn context(usage: Usage, explicit: Option<u32>, running: Option<u32>) -> u32 {
    explicit.unwrap_or_else(|| match usage {
        Usage::Agent => running.unwrap_or_default().max(AGENT_CONTEXT),
        Usage::Text | Usage::Pull => running.unwrap_or(TEXT_CONTEXT),
    })
}
fn preference(explicit: Option<Quantization>, active: Option<&str>) -> Quantization {
    match (explicit, active) {
        (None | Some(Quantization::Auto), Some("q4" | "q4_k_m")) => Quantization::Q4,
        (None | Some(Quantization::Auto), Some("q8" | "q8_0")) => Quantization::Q8,
        (q, _) => q.unwrap_or(Quantization::Auto),
    }
}
impl Snapshot {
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
    fn check_replacement(&self, id: &str, plan: &Recommendation) -> CliResult {
        if let Some(active) = self.loaded.get(id) {
            if active.in_use && (active.context != plan.context || active.quant != plan.quant) {
                return Err(err(format!(
                    "{id} is in use with different settings. Finish the session or run grad stop {id} before reloading."
                )));
            }
        }
        Ok(())
    }

    pub fn recommend(
        &self,
        id: &str,
        usage: Usage,
        opts: &DownloadArgs,
    ) -> CliResult<Recommendation> {
        let (context, preference) = self.settings(id, usage, opts);
        let available = self.capacity(id);
        let (q4, cached4) = assets::variant(id, "q4")?;
        let (q8, cached8) = assets::variant(id, "q8")?;
        let high = memory::estimate(q8, context);
        let use_high = match preference {
            Quantization::Q4 => false,
            // Inherited Q8 is a preference when a larger context needs more RAM.
            Quantization::Q8 => {
                matches!(opts.quantization, Some(Quantization::Q8))
                    || self.loaded.get(id).is_some_and(|s| s.context == context)
                    || memory::fits(high, available)
            }
            Quantization::Auto if cached4 != cached8 => cached8 && memory::fits(high, available),
            Quantization::Auto => high <= available.saturating_mul(8) / 10,
        };
        let (quant, bytes) = if use_high {
            ("q8", high)
        } else {
            ("q4", memory::estimate(q4, context))
        };
        let fits = if self
            .loaded
            .get(id)
            .is_some_and(|s| s.context == context && s.quant == quant)
        {
            Some(true)
        } else {
            (available != 0).then(|| memory::fits(bytes, available))
        };
        Ok(Recommendation {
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
    let id = model.id();
    let mode = download::mode(ctx);
    let state = snapshot().await;
    let result = async {
        // Resolve platform support and custom binary paths before fetching weights.
        let (binary, managed) = assets::binary()?;
        let (path, quant, context) = match model {
            ModelRef::Catalog(id) => {
                let plan = state.recommend(id, usage, opts)?;
                // Pull is also useful for preparing files for another machine.
                if usage != Usage::Pull {
                    state.check_replacement(id, &plan)?;
                    if plan.fits == Some(false) {
                        memory::check(plan.bytes, state.capacity(id))?;
                    }
                }
                (
                    assets::materialize(id, plan.quant, mode, opts).await?,
                    plan.quant,
                    plan.context,
                )
            }
            ModelRef::Gguf(path) => {
                if matches!(opts.quantization, Some(Quantization::Q4 | Quantization::Q8)) {
                    return Err(CliError::usage(
                        "A GGUF file already specifies its quantization",
                    ));
                }
                let path = Path::new(path).canonicalize()?;
                let (context, _) = state.settings(id, usage, opts);
                let required = memory::estimate(path.metadata()?.len(), context);
                if !state
                    .loaded
                    .get(id)
                    .is_some_and(|w| w.context == context && w.estimated_bytes == required)
                {
                    memory::check(required, state.capacity(id))?;
                }
                (path, "file", context)
            }
            ModelRef::Bundle(id) => {
                let (context, precision) = state.settings(id, usage, opts);
                let (path, quant) = bundle::convert(ctx, id, opts, precision, &binary).await?;
                (path, quant, context)
            }
        };
        assets::install(&binary, mode, id, opts).await?;
        Ok(Spec {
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

#[test]
fn growing_agent_context_can_downshift_inherited_q8_but_respects_explicit_q8() {
    let id = "qwen/qwen3.5-4b";
    let q8 = assets::variant(id, "q8").unwrap().0;
    let active = Settings {
        context: TEXT_CONTEXT,
        quant: "q8".into(),
        estimated_bytes: memory::estimate(q8, TEXT_CONTEXT),
        in_use: false,
    };
    let mut snapshot = Snapshot {
        available: 7 * 1024 * 1024 * 1024 - active.estimated_bytes,
        loaded: BTreeMap::from([(id.into(), active)]),
    };
    let mut opts = DownloadArgs::default();
    let plan = snapshot.recommend(id, Usage::Agent, &opts).unwrap();
    assert_eq!((plan.quant, plan.fits), ("q4", Some(true)));
    snapshot.check_replacement(id, &plan).unwrap();
    snapshot.loaded.get_mut(id).unwrap().in_use = true;
    assert!(snapshot.check_replacement(id, &plan).is_err());
    opts.quantization = Some(Quantization::Q8);
    let plan = snapshot.recommend(id, Usage::Agent, &opts).unwrap();
    assert_eq!((plan.quant, plan.fits), ("q8", Some(false)));
}
