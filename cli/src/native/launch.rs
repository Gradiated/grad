//! Translate a resolved execution plan into one child command and its paired transport.
use super::*;
use std::collections::BTreeMap;
use tokio::process::Command;

pub(super) fn isolate(cmd: &mut std::process::Command) {
    cmd.env_clear();
    for k in ["PATH", "HOME", "XDG_DATA_HOME", "TMPDIR"] {
        if let Some(v) = std::env::var_os(k) {
            cmd.env(k, v);
        }
    }
}

pub(super) fn worker(
    spec: &Spec,
    path: &Path,
    worker_env: &BTreeMap<String, String>,
) -> CliResult<(Command, transport::Client)> {
    let client = transport::Client::new(spec.execution, path)?;
    let binary = &spec.binary;
    let mut cmd = Command::new(binary);
    isolate(cmd.as_std_mut());
    if spec.execution == Execution::Mlx {
        cmd.arg(&spec.path).arg(path).arg(spec.context.to_string());
    } else {
        cmd.envs(worker_env);
        tune_worker(
            &mut cmd,
            spec.managed,
            HARDWARE.tuned_cpu,
            spec.execution,
            HARDWARE.logical_cpus,
        );
        if matches!(spec.execution, Execution::Cpu | Execution::CompactCpu) {
            cmd.args(["--device", "none", "--n-gpu-layers", "0"]);
        }
        let library_var = if cfg!(target_os = "macos") {
            "DYLD_LIBRARY_PATH"
        } else {
            "LD_LIBRARY_PATH"
        };
        let mut dirs = vec![binary
            .parent()
            .ok_or_else(|| err("Invalid runtime path"))?
            .to_owned()];
        if let Some(existing) = worker_env.get(library_var) {
            dirs.extend(std::env::split_paths(existing).filter(|p| !p.as_os_str().is_empty()));
        }
        // A directory containing ':' cannot be represented in a Unix search path.
        // Leave the original search path intact and let the runtime use its rpath.
        if let Ok(paths) = std::env::join_paths(dirs) {
            cmd.env(library_var, paths);
        }
        cmd.arg("-m").arg(&spec.path).arg("--host").arg(path).args([
            "--alias",
            &spec.model,
            "--ctx-size",
            &spec.context.to_string(),
            "--parallel",
            "1",
            "--no-webui",
            "--no-slots",
            "--no-mmproj",
            "--jinja",
            "--reasoning",
            "off",
            "--cache-ram",
            "0",
        ]);
    }

    Ok((cmd, client))
}

fn tune_worker(
    cmd: &mut Command,
    managed: bool,
    tuned_cpu: bool,
    execution: Execution,
    threads: usize,
) {
    if !managed {
        return;
    }
    // Recurrent checkpoints can each cost tens of MiB, even with --cache-ram 0.
    // Keep recent turns fast and recompute older branches from the prompt.
    cmd.arg("--ctx-checkpoints")
        .arg(memory::CHECKPOINTS.to_string());
    if execution == Execution::CompactCpu {
        let compact = threads.div_ceil(if tuned_cpu { 4 } else { 2 });
        cmd.arg("--threads").arg(compact.to_string());
    } else if tuned_cpu {
        cmd.args(["--threads", "8"]);
    }
    if tuned_cpu {
        // Decode saturates bandwidth before prefill. Keep weights file-backed
        // instead of retaining a second packed copy on this CPU build.
        cmd.args(["--threads-batch", "12", "--no-repack"]);
    }
}

#[test]
fn managed_workers_bound_checkpoints_independently_of_cpu_tuning() {
    let args = |managed, tuned| {
        let mut cmd = Command::new("llama-server");
        tune_worker(&mut cmd, managed, tuned, Execution::LlamaCpp, 16);
        cmd.as_std()
            .get_args()
            .map(|arg| arg.to_owned())
            .collect::<Vec<_>>()
    };
    assert!(args(false, true).is_empty());
    assert_eq!(args(true, false), ["--ctx-checkpoints", "8"]);
    let wide = args(true, true);
    assert_eq!(&wide[..2], ["--ctx-checkpoints", "8"]);
    assert_eq!(
        &wide[2..],
        ["--threads", "8", "--threads-batch", "12", "--no-repack"]
    );
}
