//! Explicit, offline calibration. Reuse an observation only for identical
//! hardware, release pins, model, precision and context. Never time user prompts.
use super::*;
use rusqlite::{params, Connection, OpenFlags};
use sha2::{Digest, Sha256};
use std::sync::LazyLock;

fn fingerprint() -> &'static str {
    static KEY: LazyLock<String> = LazyLock::new(|| {
        let mut hash = Sha256::new();
        hash.update(env!("CARGO_PKG_VERSION"));
        hash.update(std::env::consts::ARCH);
        hash.update(include_bytes!("releases.json"));
        hash.update(include_bytes!("mlx.json"));
        hash.update(include_bytes!("../../mlx/Package.resolved"));
        hash.update(include_bytes!("launch.rs"));
        hash.update(include_bytes!("engine.rs"));
        hash.update(b"short-prefill-v1");
        hash.update(assets::gpu::runtime().unwrap_or("cpu"));
        hash.update(serde_json::to_vec(&*HARDWARE).expect("hardware descriptor"));
        hex::encode(hash.finalize())
    });
    &KEY
}

fn database() -> CliResult<PathBuf> {
    Ok(root()?.join("performance.sqlite3"))
}

pub(super) fn lookup(id: &str, q: &str, context: u32) -> Option<Execution> {
    // Missing, busy or corrupt optional state must never prevent inference.
    let db =
        Connection::open_with_flags(database().ok()?, OpenFlags::SQLITE_OPEN_READ_ONLY).ok()?;
    db.busy_timeout(Duration::ZERO).ok()?;
    let profile = read(&db, id, q, context)?;
    if profile == Execution::CompactCpu
        && !assets::binary(Execution::LlamaCpp, false, None)
            .ok()?
            .0
            .is_file()
    {
        return None;
    }
    Some(profile)
}

fn read(db: &Connection, id: &str, q: &str, context: u32) -> Option<Execution> {
    let profile: String = db
        .query_row(
            "SELECT profile FROM measurements WHERE host=? AND model=? AND quant=? AND context=?",
            params![fingerprint(), id, q, context],
            |r| r.get(0),
        )
        .ok()?;
    serde_json::from_str(&profile).ok()
}

fn save(
    db: &Connection,
    id: &str,
    q: &str,
    context: u32,
    winner: Execution,
    results: &Value,
) -> CliResult {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS measurements(
        host TEXT, model TEXT, quant TEXT, context INTEGER, profile TEXT, results TEXT,
        PRIMARY KEY(host,model,quant,context));",
    )
    .map_err(err)?;
    db.execute(
        "INSERT OR REPLACE INTO measurements VALUES(?,?,?,?,?,?)",
        params![
            fingerprint(),
            id,
            q,
            context,
            json!(winner).to_string(),
            results.to_string()
        ],
    )
    .map_err(err)?;
    Ok(())
}

// Normal workers share the reservation for their lifetime. Calibration holds
// it exclusively across all trials, including gaps between measurements.
pub fn reservation_path() -> CliResult<PathBuf> {
    Ok(database()?.with_extension("lock"))
}

#[cfg(unix)]
fn reservation() -> CliResult<fs::File> {
    Ok(fs::File::options()
        .create(true)
        .read(true)
        .append(true)
        .open(reservation_path()?)?)
}

#[cfg(unix)]
fn lock_error(error: fs::TryLockError, busy: &str) -> CliError {
    match error {
        fs::TryLockError::WouldBlock => err(busy),
        fs::TryLockError::Error(io) => io.into(),
    }
}

#[cfg(unix)]
pub fn reserve_worker() -> CliResult<fs::File> {
    let file = reservation()?;
    file.try_lock_shared().map_err(|e| {
        lock_error(
            e,
            "Calibration or a private training job is in progress. Retry after it finishes.",
        )
    })?;
    Ok(file)
}

#[cfg(unix)]
pub async fn optimize(
    ctx: &Ctx,
    model: ModelRef,
    quant: Option<crate::cli::Quantization>,
    context: Option<u32>,
) -> CliResult {
    use crate::cli::{DownloadArgs, LocalEngine};
    use engine::Host;
    if std::env::var_os("GRAD_LLAMA_SERVER").is_some() {
        return Err(CliError::usage(
            "Calibration requires Grad's managed runtime.",
        ));
    }
    let mut opts = DownloadArgs {
        context,
        quantization: quant,
        offline: true,
        engine: Some(LocalEngine::LlamaCpp),
        ..Default::default()
    };
    let _reservation = exclusive().await?;
    let id = model.pinned().to_owned();
    if matches!(model, ModelRef::Catalog(_)) {
        let state = snapshot().await;
        let plan = state.recommend(&id, Usage::Text, &opts)?;
        if !assets::variant(&id, plan.quant)?.1 {
            return Err(err(format!(
            "Run grad models pull {id} --engine llama-cpp --quantization {} before calibrating.",
            plan.quant
        )));
        }
        // Keep every trial on the exact same context and precision, even if the
        // machine's available memory changes while verifying weights.
        opts.quantization = Some(plan.precision());
        opts.context = Some(plan.context);
    } else if !matches!(model, ModelRef::Trained { .. }) {
        return Err(CliError::usage(
            "Calibrate a catalog model or registered local version",
        ));
    }
    let base = prepare(ctx, &model, &opts, Usage::Text).await?;
    if base.binary != assets::binary(Execution::LlamaCpp, false, None)?.0 {
        return Err(err(format!(
            "The preferred runtime is missing. Run grad models pull {id} --engine llama-cpp before calibrating."
        )));
    }
    let precision = base.quant.clone();
    let window = base.context;
    let mut candidates = vec![base.clone()];
    match HARDWARE.host {
        Host::AppleSilicon => {
            candidates.push(Spec {
                execution: Execution::Cpu,
                ..base.clone()
            });
            if matches!(model, ModelRef::Catalog(_))
                && HARDWARE.mlx_installed
                && assets::mlx::variant(&id, &precision)?.1
            {
                let mlx = DownloadArgs {
                    engine: Some(LocalEngine::Mlx),
                    ..opts
                };
                match prepare(ctx, &model, &mlx, Usage::Text).await {
                    Ok(spec) => candidates.push(spec),
                    Err(e) => ctx.out.line(format!("Skipping MLX: {}", e.message)),
                }
            }
        }
        Host::VirtualMac => {
            candidates[0].execution = Execution::Cpu;
            candidates.push(Spec {
                execution: Execution::CompactCpu,
                ..base
            });
        }
        Host::Linux if HARDWARE.logical_cpus > 1 => {
            candidates.push(Spec {
                execution: Execution::CompactCpu,
                ..base
            });
        }
        _ => return Err(err("No alternative managed settings for this machine.")),
    }
    let mut measurements = vec![];
    let mut shutdown = ctx.shutdown.subscribe();
    for spec in candidates {
        let profile = spec.execution;
        ctx.out.line(format!("Measuring {profile:?}"));
        let trial = tokio::select! {
            _=shutdown.recv()=>return Err(CliError::interrupted("Calibration interrupted")),
            result=tokio::time::timeout(Duration::from_secs(240),measure(spec))=>result.unwrap_or_else(|_| Err(err("Calibration timed out"))),
        };
        let measurement = match trial {
            Ok(measurement) => measurement,
            Err(e) if measurements.is_empty() => return Err(e),
            Err(e) => {
                ctx.out.line(format!("Skipping {profile:?}: {}", e.message));
                continue;
            }
        };
        ctx.out.line(format!(
            "{profile:?}  {:.0} ms short, {:.0} ms with context",
            measurement.short_ms, measurement.prefill_ms
        ));
        measurements.push(measurement);
    }
    if measurements.len() < 2 {
        return Err(err(
            "No alternative completed calibration. Existing settings were preserved.",
        ));
    }
    let winner = choose(&measurements);
    let results = json!(measurements);
    let db = Connection::open(database()?).map_err(err)?;
    save(&db, &id, &precision, window, winner, &results)?;
    ctx.out.line(format!(
        "Selected {winner:?} for {id} at {} context",
        window
    ));
    ctx.out.done(
        &json!({"model":id,"context":window,"quantization":&precision,
        "profile":winner,"measurements":results,"hardware":&*HARDWARE}),
    )
}

#[derive(Clone, Copy, Serialize)]
struct Measurement {
    profile: Execution,
    short_ms: f64,
    prefill_ms: f64,
}

#[cfg(unix)]
async fn measure(spec: Spec) -> CliResult<Measurement> {
    use std::time::Instant;
    let profile = spec.execution;
    let model = spec.model.clone();
    let mut worker = manager::trial_worker(spec).await?;
    let mut short = [0.; 3];
    let mut prefill = [0.; 3];
    // Warm up once, then interleave short and context-heavy samples. Vary
    // the prefix so engines cannot serve the whole document from cache.
    for index in 0..7 {
        let start = 10 + index;
        let padding = if index > 0 && index % 2 == 0 {
            "Example text for context. ".repeat(60)
        } else {
            String::new()
        };
        let prompt = format!("Task {start}. {padding}Starting at {start}, list the next 100 integers separated by commas.");
        let request = json!({
            "model": model, "messages":[{"role":"user","content":prompt}],
            "stream":false, "temperature":0.0, "max_tokens":24,
            "chat_template_kwargs":{"enable_thinking":false}
        });
        let t = Instant::now();
        let reply: Value = worker
            .acquire()
            .client
            .chat(request)
            .await
            .map_err(|(_, msg)| err(msg))?
            .json()
            .await
            .map_err(err)?;
        let ms = t.elapsed().as_secs_f64() * 1000.;
        if reply["usage"]["completion_tokens"] != 24
            || reply["choices"][0]["message"]["content"]
                .as_str()
                .is_none_or(|s| s.trim().is_empty())
        {
            return Err(err("Calibration requires a complete 24-token sample."));
        }
        if index > 0 {
            let group = if index % 2 == 0 {
                &mut prefill
            } else {
                &mut short
            };
            group[(index - 1) / 2] = ms;
        }
    }
    worker.stop().await?;
    short.sort_by(f64::total_cmp);
    prefill.sort_by(f64::total_cmp);
    Ok(Measurement {
        profile,
        short_ms: short[1],
        prefill_ms: prefill[1],
    })
}

// Weight both workloads equally. Never trade a material slowdown in either
// for an improvement on the other or switch on a noise-sized difference.
fn choose(times: &[Measurement]) -> Execution {
    let baseline = times[0];
    let mut winner = baseline.profile;
    let mut best = 0.90;
    for m in &times[1..] {
        let short = m.short_ms / baseline.short_ms;
        let prefill = m.prefill_ms / baseline.prefill_ms;
        let score = (short + prefill) / 2.;
        if short <= 1.05 && prefill <= 1.05 && score < best {
            best = score;
            winner = m.profile;
        }
    }
    winner
}

#[test]
fn prefer_stability_on_close_timings_or_regressions() {
    use Execution::*;
    let m = |profile, short_ms, prefill_ms| Measurement {
        profile,
        short_ms,
        prefill_ms,
    };
    let base = m(LlamaCpp, 100., 500.);
    assert_eq!(choose(&[base, m(Mlx, 92., 460.)]), LlamaCpp);
    assert_eq!(choose(&[base, m(Mlx, 25., 560.)]), LlamaCpp);
    assert_eq!(choose(&[base, m(Mlx, 108., 200.)]), LlamaCpp);
    assert_eq!(choose(&[base, m(Mlx, 60., 500.), m(Cpu, 73., 365.)]), Cpu);
}

#[test]
fn results_are_scoped_and_invalidated() {
    let db = Connection::open_in_memory().unwrap();
    let get = |id, quant, context| read(&db, id, quant, context);
    assert_eq!(get("a", "q4", 2048), None);
    save(&db, "a", "q4", 2048, Execution::CompactCpu, &json!([])).unwrap();
    assert_eq!(get("a", "q4", 2048), Some(Execution::CompactCpu));
    assert_eq!(get("b", "q4", 2048), None);
    assert_eq!(get("a", "q8", 2048), None);
    assert_eq!(get("a", "q4", 8192), None);
    db.execute("UPDATE measurements SET host='different'", [])
        .unwrap();
    assert_eq!(get("a", "q4", 2048), None);
}

#[cfg(unix)]
pub async fn exclusive() -> CliResult<fs::File> {
    let calibration = reservation()?;
    calibration.try_lock().map_err(|e| {
        let mut failure = lock_error(
            e,
            "Stop local workers or wait for the other calibration to finish.",
        );
        // Darwin has no Linux parent-death signal. An orphaned worker can
        // still own its reservation after an abrupt manager exit.
        if cfg!(target_os = "macos") {
            if let Ok(path) = database() {
                let lock = path.with_extension("lock");
                failure.message.push_str(&format!(
                    " If grad ps is empty, check processes using {} with lsof.",
                    lock.display()
                ));
            }
        }
        failure
    })?;
    let state = snapshot().await;
    if !state.loaded.is_empty() {
        return Err(err(
            "Stop local workers before calibrating. Existing sessions were left alone.",
        ));
    }
    Ok(calibration)
}
