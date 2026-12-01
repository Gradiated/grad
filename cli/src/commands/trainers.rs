//! `grad trainers`: list, get, watch, snapshots and close trainers (LoRAs a client drives op by op).

use grad_sdk::{
    models::Snapshot, Client, Error as SdkError, ListParams, SnapshotStatus, Trainer, TrainerOp,
    TrainerStatus,
};
use serde_json::json;
use std::time::{Duration, Instant};

use super::train::parse_ts;
use super::{more_hint, on_interrupt, page, Ctx};
use crate::cli::{TrainerSnapshotsCmd, TrainersCmd};
use crate::output::{
    compact, num, opt, thousands, trainer_status_detail, trainer_status_label, usd, when, CliError,
    CliResult, Out, EXIT_CONFLICT, EXIT_NOT_FOUND,
};
use crate::tui;

/// Closed and failed trainers take no more ops.
pub(crate) fn is_open(t: &Trainer) -> bool {
    !matches!(t.status, TrainerStatus::Closed | TrainerStatus::Failed)
}

/// A trainer id, or the trainer with this exact name. Names aren't unique: `show`
/// takes the newest (and says so); `close` needs exactly one open trainer.
async fn resolve(c: &Client, out: &Out, arg: &str, to_close: bool) -> CliResult<Trainer> {
    if arg.starts_with("trn_") {
        return Ok(c.trainers().get(arg).await?);
    }
    let named: Vec<Trainer> = c
        .trainers()
        .list_all(Some(arg))
        .await?
        .into_iter()
        .filter(|t| t.name == arg)
        .collect();
    let Some(newest) = named.first() else {
        return Err(CliError::new(
            EXIT_NOT_FOUND,
            "trainer_not_found",
            format!("no trainer with id or name '{}'", arg),
        )
        .hint("List trainers with `grad trainers list`."));
    };
    if !to_close {
        if named.len() > 1 {
            out.warn(format!(
                "{} trainers match '{}'; showing the newest ({}). Pass a trainer id to choose.",
                named.len(),
                arg,
                newest.id
            ));
        }
        return Ok(newest.clone());
    }
    let open: Vec<&Trainer> = named.iter().filter(|t| is_open(t)).collect();
    match open.as_slice() {
        [] => Ok(newest.clone()),
        [one] => Ok((*one).clone()),
        many => Err(CliError::new(
            EXIT_CONFLICT,
            "ambiguous_trainer_name",
            format!(
                "{} open trainers are named '{}': {}",
                many.len(),
                arg,
                many.iter()
                    .map(|t| {
                        format!(
                            "{} ({}, created {})",
                            t.id,
                            trainer_status_label(&t.status),
                            t.created_at
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
        .hint(format!(
            "Pass a trainer id: `grad trainers close {}`.",
            many[0].id
        ))),
    }
}

fn trainer_rows(ts: &[Trainer]) -> Vec<Vec<String>> {
    ts.iter()
        .map(|t| {
            vec![
                t.id.clone(),
                t.name.clone(),
                t.model.clone(),
                trainer_status_label(&t.status),
                t.step.to_string(),
                usd(t.usage.cost_usd),
                when(&t.created_at),
            ]
        })
        .collect()
}

fn trainer_kv_rows(t: &Trainer) -> Vec<(&'static str, String)> {
    let status = trainer_status_detail(&t.status, t.queue_message.as_deref());
    let reserved = if t.reserved_cost_usd > 0.0 {
        format!(", {} reserved", usd(t.reserved_cost_usd))
    } else {
        String::new()
    };
    let from = t
        .from_artifact
        .as_ref()
        .map(|a| format!("artifact {}", a))
        .or_else(|| {
            t.from_checkpoint
                .as_ref()
                .map(|k| format!("checkpoint {}", k))
        });
    let checkpoint = match (&t.last_checkpoint, t.checkpoint_ttl_s) {
        (Some(id), Some(ttl)) => format!("{id} (auto TTL {})", super::train::fmt_duration(ttl)),
        (Some(id), None) => id.clone(),
        (None, Some(ttl)) => format!("- (auto TTL {})", super::train::fmt_duration(ttl)),
        (None, None) => "-".into(),
    };
    let tokens = match (t.usage.prompt_tokens, t.usage.sampled_tokens) {
        (Some(p), Some(s)) if p > 0 || s > 0 => format!(
            "{} ({} prompt, {} sampled) at {} / M",
            thousands(t.usage.tokens),
            thousands(p),
            thousands(s),
            usd(t.price_per_million_tokens)
        ),
        _ => format!(
            "{} at {} / M",
            thousands(t.usage.tokens),
            usd(t.price_per_million_tokens)
        ),
    };
    let step = match t.total_steps {
        Some(tot) if tot > 0 => format!("{} / {}", thousands(t.step), thousands(tot)),
        _ => t.step.to_string(),
    };
    let sample_queue = format!(
        "{} running, {} queued",
        t.sample_queue.running, t.sample_queue.queued
    );
    let mut rows = vec![
        ("id", t.id.clone()),
        ("name", t.name.clone()),
        ("mode", t.mode.as_str().into()),
        ("status", status),
        ("model", t.model.clone()),
        (
            "adapter",
            format!(
                "{} rank {} alpha {}{}",
                t.adapter.kind.as_str(),
                t.adapter.rank,
                t.adapter.alpha,
                if t.adapter.train_multimodal_projector == Some(true) {
                    " projector"
                } else {
                    ""
                }
            ),
        ),
        ("from", from.unwrap_or_else(|| "-".into())),
        ("step", step),
        (
            "ops",
            format!("{} pending, next seq {}", t.pending_ops, t.next_seq),
        ),
        ("samples", sample_queue),
        ("tokens", tokens),
        (
            "cost",
            format!(
                "{} of {} cap{}",
                usd(t.usage.cost_usd),
                usd(t.max_cost_usd),
                reserved
            ),
        ),
        ("checkpoint", checkpoint),
        ("error", opt(&t.error)),
        ("created", when(&t.created_at)),
        (
            "closed",
            t.closed_at
                .as_deref()
                .map(when)
                .unwrap_or_else(|| "-".into()),
        ),
    ];
    if let Some(last_pt) = t.logged_metrics.as_deref().and_then(|pts| pts.last()) {
        if !last_pt.metrics.is_empty() {
            let summary = last_pt
                .metrics
                .iter()
                .map(|(k, v)| format!("{k}={}", num(*v)))
                .collect::<Vec<_>>()
                .join(", ");
            rows.push(("metrics", format!("step {}: {summary}", last_pt.step)));
        }
    }
    if let Some(url) = &t.console_url {
        rows.push(("console", url.clone()));
    }
    rows
}

fn print_trainer(out: &Out, t: &Trainer) {
    out.kv(&trainer_kv_rows(t));
}

/// One line for an op's outcome: its error, or the result's headline number.
pub(crate) fn op_outcome(op: &TrainerOp) -> String {
    if let Some(e) = &op.error {
        return format!("{}: {}", e.code, e.message);
    }
    let Some(r) = &op.result else {
        return if op.result_url.is_some() {
            "large result (fetch it with an SDK)".into()
        } else {
            "-".into()
        };
    };
    match op.r#type.as_str() {
        "forward_backward" | "forward" => match r.loss {
            Some(l) => format!("loss {}", num(l)),
            None => format!("{} log-prob rows", r.logprobs.as_ref().map_or(0, Vec::len)),
        },
        "optim_step" if r.skipped == Some(true) => "skipped (no gradients)".into(),
        "optim_step" => {
            let gn = format!(
                "grad_norm {}",
                r.grad_norm.map(num).unwrap_or_else(|| "-".into())
            );
            match r.lr {
                Some(lr) => format!("{gn}, lr {}", num(lr)),
                None => gn,
            }
        }
        "sample" => format!(
            "{} samples",
            r.results
                .iter()
                .flatten()
                .map(|p| p.samples.len())
                .sum::<usize>()
        ),
        "save_state" => r
            .checkpoint
            .as_ref()
            .map(|k| {
                let mut parts = vec![format!("checkpoint {}", k.id)];
                if let Some(exp) = &k.expires_at {
                    parts.push(format!("expires {}", when(exp)));
                }
                if let Some(meta) = &k.metadata {
                    if !meta.is_empty() {
                        parts.push(format!(
                            "{} metadata key{}",
                            meta.len(),
                            if meta.len() == 1 { "" } else { "s" }
                        ));
                    }
                }
                parts.join(", ")
            })
            .unwrap_or_else(|| "-".into()),
        "export" => r
            .artifact
            .as_ref()
            .map(|a| format!("artifact {}", a.reference()))
            .unwrap_or_else(|| "-".into()),
        "render" => format!("{} rendered", r.data.as_ref().map_or(0, Vec::len)),
        "snapshot" => r
            .snapshot
            .as_ref()
            .map(|s| format!("snapshot #{} (step {})", s.seq, s.step))
            .unwrap_or_else(|| "-".into()),
        _ => "-".into(),
    }
}

/// Milliseconds since the epoch, keeping an RFC 3339 timestamp's fraction.
pub(crate) fn ts_ms(ts: &str) -> Option<i64> {
    let secs = parse_ts(ts)?;
    let frac = ts
        .get(19..)
        .and_then(|rest| rest.strip_prefix('.'))
        .map(|f| {
            let digits: String = f.chars().take_while(char::is_ascii_digit).take(3).collect();
            format!("{:0<3}", digits).parse::<i64>().unwrap_or(0)
        })
        .unwrap_or(0);
    Some(secs * 1000 + frac)
}

/// How long an op ran: `0.18s`, `2.4s`, `1m05s`; `running` or `queued` before it ends.
pub(crate) fn op_duration(op: &TrainerOp) -> String {
    let (Some(start), Some(end)) = (op.started_at.as_deref(), op.finished_at.as_deref()) else {
        return if op.started_at.is_some() {
            "running"
        } else {
            "queued"
        }
        .into();
    };
    match (ts_ms(start), ts_ms(end)) {
        (Some(s), Some(e)) => {
            let ms = (e - s).max(0);
            if ms < 10_000 {
                format!("{:.2}s", ms as f64 / 1000.0)
            } else {
                super::train::fmt_duration(ms / 1000)
            }
        }
        _ => "-".into(),
    }
}

fn op_rows(ops: &[TrainerOp]) -> Vec<Vec<String>> {
    ops.iter()
        .map(|op| {
            vec![
                op.seq.map_or_else(|| "-".to_string(), |s| s.to_string()),
                op.r#type.as_str().to_string(),
                op.status.as_str().to_string(),
                op_outcome(op),
                if op.usage.tokens > 0 {
                    compact(op.usage.tokens)
                } else {
                    "-".into()
                },
                op_duration(op),
            ]
        })
        .collect()
}

fn watch_plain_line(t: &Trainer) -> String {
    let phase = tui::trainer::trainer_phase(t).label;
    let step = match t.total_steps {
        Some(tot) if tot > 0 => format!("{}/{}", t.step, tot),
        _ => t.step.to_string(),
    };
    let latest_metrics = t
        .logged_metrics
        .as_deref()
        .and_then(|pts| pts.last())
        .filter(|pt| !pt.metrics.is_empty())
        .map(|pt| {
            let s = pt
                .metrics
                .iter()
                .take(4)
                .map(|(k, v)| format!("{k}={}", num(*v)))
                .collect::<Vec<_>>()
                .join(" ");
            format!("  {s}")
        })
        .unwrap_or_default();
    format!(
        "  {}  step {}  samples {}/{}  ops {}  tokens {}  {}{}",
        phase,
        step,
        t.sample_queue.running,
        t.sample_queue.queued,
        t.pending_ops,
        compact(t.usage.tokens),
        usd(t.usage.cost_usd),
        latest_metrics
    )
}

async fn watch_plain(
    ctx: &Ctx,
    c: &Client,
    initial: Trainer,
    timeout: Duration,
    cmd_group: &str,
) -> CliResult<Trainer> {
    let out = &ctx.out;
    on_interrupt(format!(
        "stopped watching; trainer {} keeps running on the server (`grad {} watch {}`)",
        initial.id, cmd_group, initial.id
    ));
    let started = Instant::now();
    let mut current = initial;
    let mut last_line = String::new();
    loop {
        let line = watch_plain_line(&current);
        if line != last_line {
            out.line(&line);
            last_line = line;
        }
        if !is_open(&current) {
            return Ok(current);
        }
        if started.elapsed() >= timeout {
            return Err(SdkError::WaitTimeout {
                what: "trainer".into(),
                id: current.id.clone(),
                status: current.status.as_str().to_string(),
                after: started.elapsed(),
            }
            .into());
        }
        tokio::time::sleep(Duration::from_millis(1500)).await;
        current = c.trainers().get(&current.id).await?;
    }
}

fn snapshot_rows(snaps: &[Snapshot]) -> Vec<Vec<String>> {
    snaps
        .iter()
        .map(|s| {
            vec![
                s.seq.to_string(),
                s.step.map_or_else(|| "-".into(), |v| v.to_string()),
                s.status.as_str().to_string(),
                when(&s.created_at),
                s.last_sample_at
                    .as_deref()
                    .map(when)
                    .unwrap_or_else(|| "-".into()),
                s.released_at
                    .as_deref()
                    .map(when)
                    .unwrap_or_else(|| "-".into()),
            ]
        })
        .collect()
}

fn validate_release_args(seq: Option<i64>, all: bool) -> CliResult<Option<i64>> {
    match (seq, all) {
        (Some(_), true) => Err(CliError::usage("pass either SEQ or --all, not both")),
        (None, false) => Err(CliError::usage(
            "pass a snapshot SEQ to release, or --all to release every live snapshot",
        )),
        (Some(s), false) if s <= 0 => Err(CliError::usage(format!(
            "snapshot SEQ must be positive, got {s}"
        ))),
        (Some(s), false) => Ok(Some(s)),
        (None, true) => Ok(None),
    }
}

/// Print a trainer summary and its latest ops (shared by `grad trainers get` and `grad runs get`).
pub(crate) async fn show_trainer(
    out: &Out,
    c: &Client,
    t: Trainer,
    ops: u32,
    cmd_group: &str,
) -> CliResult {
    let page = if ops == 0 {
        None
    } else {
        Some(
            c.trainers()
                .ops(
                    &t.id,
                    &ListParams {
                        limit: Some(ops),
                        cursor: None,
                    },
                )
                .await?,
        )
    };
    print_trainer(out, &t);
    if let Some(p) = &page {
        out.line("");
        out.line(format!("Last {} ops (newest first):", p.data.len()));
        out.table(
            &["seq", "type", "status", "result", "tokens", "took"],
            op_rows(&p.data),
        );
        if p.next_cursor.is_some() {
            out.note(format!(
                "more: grad {} get {} --ops {}",
                cmd_group,
                t.id,
                (ops * 2).min(grad_sdk::LIST_TRAINER_OPS_LIMIT_MAX)
            ));
        }
    }
    let ops = page.map(|p| p.data).unwrap_or_default();
    out.done(&json!({ "trainer": t, "ops": ops }))
}

/// Watch a trainer live in TUI or plain mode (shared by `grad trainers watch` and `grad runs watch`).
pub(crate) async fn watch_trainer(
    ctx: &Ctx,
    c: &Client,
    t: Trainer,
    timeout: Duration,
    cmd_group: &str,
) -> CliResult {
    let out = &ctx.out;
    let close_verb = if cmd_group == "runs" {
        "cancel"
    } else {
        "close"
    };
    let final_t = if tui::enabled(ctx.out.json, ctx.global.plain) {
        let initial_ops = c
            .trainers()
            .ops(
                &t.id,
                &ListParams {
                    limit: Some(100),
                    cursor: None,
                },
            )
            .await
            .map(|p| p.data)
            .unwrap_or_default();
        match tui::trainer::watch(c, &t, initial_ops, timeout).await? {
            tui::trainer::WatchOutcome::Finished(done) => done,
            tui::trainer::WatchOutcome::Detached(cur) => {
                return Err(CliError::interrupted(format!(
                    "detached; trainer {} keeps running on the server",
                    cur.id
                ))
                .hint(format!(
                    "Reattach with `grad {} watch {}`; close with `grad {} {} {}`",
                    cmd_group, cur.id, cmd_group, close_verb, cur.id
                )));
            }
            tui::trainer::WatchOutcome::TimedOut(cur) => {
                return Err(SdkError::WaitTimeout {
                    what: "trainer".into(),
                    id: cur.id.clone(),
                    status: cur.status.as_str().to_string(),
                    after: timeout,
                }
                .into());
            }
        }
    } else {
        watch_plain(ctx, c, t, timeout, cmd_group).await?
    };
    print_trainer(out, &final_t);
    out.done(&final_t)
}

/// Close an interactive trainer (shared by `grad trainers close` and `grad runs cancel`/`stop`).
pub(crate) async fn close_trainer(out: &Out, c: &Client, t: Trainer, abort: bool) -> CliResult {
    let pending = t.pending_ops;
    let t = c.trainers().close(&t.id, abort).await?;
    if !is_open(&t) {
        out.line(format!("✓ Trainer {} is {}", t.id, t.status.as_str()));
    } else if abort {
        // The ops its worker already took finish (the final state includes them).
        let taken = t.pending_ops;
        let failed = pending.saturating_sub(taken);
        out.line(format!(
            "✓ Closing trainer {}: {} pending op{} failed (trainer_closed){}; it saves its final state and releases the GPU",
            t.id,
            failed,
            if failed == 1 { "" } else { "s" },
            if taken > 0 {
                format!(
                    ", the {} its worker took finish{} first",
                    taken,
                    if taken == 1 { "es" } else { "" }
                )
            } else {
                String::new()
            }
        ));
    } else {
        out.line(format!(
            "✓ Closing trainer {}: {} pending op{} run{} first, then it saves its final state and releases the GPU",
            t.id,
            pending,
            if pending == 1 { "" } else { "s" },
            if pending == 1 { "s" } else { "" }
        ));
    }
    if let Some(k) = &t.last_checkpoint {
        out.line(format!(
            "  Its saved state: checkpoint {} (resume with from_checkpoint)",
            k
        ));
    }
    out.done(&t)
}

pub async fn trainers(ctx: &Ctx, action: TrainersCmd) -> CliResult {
    let c = ctx.client().await?;
    let out = &ctx.out;
    match action {
        TrainersCmd::List { search, page: p } => {
            let res = c.trainers().list(search.as_deref(), &page(&p)).await?;
            out.table(
                &["id", "name", "model", "status", "step", "cost", "created"],
                trainer_rows(&res.data),
            );
            more_hint(
                out,
                "/v1/trainers",
                &p,
                res.data.len(),
                res.next_cursor.as_deref(),
            )?;
            out.done(&res)
        }
        TrainersCmd::Get { trainer, ops } => {
            let t = resolve(&c, out, &trainer, false).await?;
            show_trainer(out, &c, t, ops, "trainers").await
        }
        TrainersCmd::Watch { trainer, timeout } => {
            let t = resolve(&c, out, &trainer, false).await?;
            watch_trainer(ctx, &c, t, Duration::from_secs(timeout), "trainers").await
        }
        TrainersCmd::Snapshots { action } => match action {
            TrainerSnapshotsCmd::List { trainer } => {
                let t = resolve(&c, out, &trainer, false).await?;
                let snaps = c.trainers().snapshots(&t.id).await?;
                out.table(
                    &[
                        "seq",
                        "step",
                        "status",
                        "created",
                        "last sample",
                        "released",
                    ],
                    snapshot_rows(&snaps),
                );
                out.done(&json!({ "trainer_id": t.id, "data": snaps }))
            }
            TrainerSnapshotsCmd::Release { trainer, seq, all } => {
                let target_seq = validate_release_args(seq, all)?;
                let t = resolve(&c, out, &trainer, false).await?;
                match target_seq {
                    Some(s) => {
                        let snap = c.trainers().release_snapshot(&t.id, s).await?;
                        out.line(format!(
                            "✓ Released snapshot #{} (step {}) on {}",
                            snap.seq,
                            snap.step.map_or_else(|| "-".into(), |v| v.to_string()),
                            t.id
                        ));
                        out.done(&snap)
                    }
                    None => {
                        let snaps = c.trainers().snapshots(&t.id).await?;
                        let active: Vec<Snapshot> = snaps
                            .into_iter()
                            .filter(|s| s.status != SnapshotStatus::Released)
                            .collect();
                        if active.is_empty() {
                            out.line(format!("No active snapshots to release on {}", t.id));
                            return out.done(&json!({ "trainer_id": t.id, "released": [] }));
                        }
                        let mut released = Vec::with_capacity(active.len());
                        for s in active {
                            let r = c.trainers().release_snapshot(&t.id, s.seq).await?;
                            released.push(r);
                        }
                        out.line(format!(
                            "✓ Released {} snapshot{} on {}",
                            released.len(),
                            if released.len() == 1 { "" } else { "s" },
                            t.id
                        ));
                        out.done(&json!({ "trainer_id": t.id, "released": released }))
                    }
                }
            }
        },
        TrainersCmd::Close { trainer, abort } => {
            let t = resolve(&c, out, &trainer, true).await?;
            close_trainer(out, &c, t, abort).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn op(v: Value) -> TrainerOp {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn outcomes_name_the_headline_number_or_the_error() {
        let cases = [
            (
                json!({"type": "forward_backward", "status": "done", "result": {"type": "forward_backward", "loss": 2.34567}}),
                "loss 2.3457",
            ),
            (
                json!({"type": "forward", "status": "done", "result": {"type": "forward", "loss": null, "logprobs": [{}, {}]}}),
                "2 log-prob rows",
            ),
            (
                json!({"type": "optim_step", "status": "done", "result": {"type": "optim_step", "step": 3, "grad_norm": 0.5, "skipped": false}}),
                "grad_norm 0.5",
            ),
            (
                json!({"type": "optim_step", "status": "done", "result": {"type": "optim_step", "step": 4, "grad_norm": 0.25, "skipped": false, "lr": 0.00004}}),
                "grad_norm 0.25, lr 4.0e-5",
            ),
            (
                json!({"type": "optim_step", "status": "done", "result": {"type": "optim_step", "step": 3, "grad_norm": null, "skipped": true}}),
                "skipped (no gradients)",
            ),
            (
                json!({"type": "sample", "status": "done", "result": {"type": "sample", "results": [{"samples": [{}, {}]}, {"samples": [{}]}]}}),
                "3 samples",
            ),
            (
                json!({"type": "save_state", "status": "done", "result": {"type": "save_state", "checkpoint": {"id": "ckpt_1", "step": 3}}}),
                "checkpoint ckpt_1",
            ),
            (
                json!({"type": "save_state", "status": "done", "result": {"type": "save_state", "checkpoint": {"id": "ckpt_2", "step": 4, "expires_at": "2026-11-30T00:00:00Z", "metadata": {"score": 0.9}}}}),
                "checkpoint ckpt_2, expires 2026-11-30 00:00, 1 metadata key",
            ),
            (
                json!({"type": "export", "status": "done", "result": {"type": "export", "artifact": {"id": "a@1", "name": "a", "version": "1"}}}),
                "artifact a@1",
            ),
            (
                json!({"type": "render", "status": "done", "result": {"type": "render", "data": [{}]}}),
                "1 rendered",
            ),
            (
                json!({"type": "snapshot", "status": "done", "result": {"type": "snapshot", "snapshot": {"seq": 4, "step": 2}}}),
                "snapshot #4 (step 2)",
            ),
            (
                json!({"type": "forward", "status": "done", "result_url": "https://s3/x"}),
                "large result (fetch it with an SDK)",
            ),
            (json!({"type": "sample", "status": "queued"}), "-"),
            (
                json!({"type": "forward_backward", "status": "failed", "error": {"code": "invalid_datum", "message": "weights[0] must be 0"}}),
                "invalid_datum: weights[0] must be 0",
            ),
        ];
        for (v, want) in cases {
            assert_eq!(op_outcome(&op(v.clone())), want, "{}", v);
        }
    }

    #[test]
    fn durations_keep_milliseconds() {
        let d = |s: Value, f: Value| op_duration(&op(json!({"started_at": s, "finished_at": f})));
        assert_eq!(
            d(
                json!("2026-11-29T10:00:01.040Z"),
                json!("2026-11-29T10:00:01.220Z")
            ),
            "0.18s"
        );
        assert_eq!(
            d(
                json!("2026-11-29T10:00:01Z"),
                json!("2026-11-29T10:00:03.4Z")
            ),
            "2.40s"
        );
        assert_eq!(
            d(json!("2026-11-29T10:00:00Z"), json!("2026-11-29T10:01:05Z")),
            "1m05s"
        );
        assert_eq!(d(json!("2026-11-29T10:00:00Z"), Value::Null), "running");
        assert_eq!(d(Value::Null, Value::Null), "queued");
    }

    #[test]
    fn trainer_summary_always_surfaces_sample_queue_and_total_steps() {
        let t: Trainer = serde_json::from_value(json!({
            "id": "trn_000000000000000000000001",
            "name": "grpo-math",
            "model": "qwen/qwen3-8b",
            "mode": "train",
            "adapter": { "kind": "lora", "rank": 32, "alpha": 64 },
            "status": "ready",
            "step": 12,
            "total_steps": 100,
            "next_seq": 40,
            "pending_ops": 0,
            "sample_queue": { "running": 16, "queued": 4 },
            "usage": { "tokens": 50000, "cost_usd": 0.06 },
            "max_cost_usd": 10.0,
            "price_per_million_tokens": 1.2,
            "created_at": "2026-11-30T10:00:00Z",
            "logged_metrics": [
                { "step": 12, "metrics": { "mean_reward": 0.65 }, "timestamp": "2026-11-30T10:05:00Z" }
            ]
        }))
        .unwrap();
        let rows = trainer_kv_rows(&t);
        let get = |k: &str| {
            rows.iter()
                .find(|(rk, _)| *rk == k)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(get("step"), Some("12 / 100"));
        assert_eq!(get("ops"), Some("0 pending, next seq 40"));
        assert_eq!(get("samples"), Some("16 running, 4 queued"));
        assert_eq!(get("metrics"), Some("step 12: mean_reward=0.65"));

        let line = watch_plain_line(&t);
        assert!(line.contains("Sampling · 16 running, 4 queued"), "{line}");
        assert!(line.contains("step 12/100"), "{line}");
        assert!(line.contains("mean_reward=0.65"), "{line}");
    }

    #[test]
    fn parked_trainer_displays_paused_copy_in_table_kv_and_watch_line() {
        let t: Trainer = serde_json::from_value(json!({
            "id": "trn_000000000000000000000002",
            "name": "grpo-idle",
            "model": "qwen/qwen3-8b",
            "mode": "train",
            "adapter": { "kind": "lora", "rank": 32, "alpha": 64 },
            "status": "parked",
            "step": 7,
            "next_seq": 21,
            "pending_ops": 0,
            "sample_queue": { "running": 0, "queued": 0 },
            "usage": { "tokens": 10000, "cost_usd": 0.02 },
            "max_cost_usd": 10.0,
            "price_per_million_tokens": 1.2,
            "created_at": "2026-11-30T10:00:00Z"
        }))
        .unwrap();

        let table = trainer_rows(std::slice::from_ref(&t));
        assert_eq!(table[0][3], "Paused ($0/hr)");

        let kv = trainer_kv_rows(&t);
        let status = kv
            .iter()
            .find(|(k, _)| *k == "status")
            .map(|(_, v)| v.as_str());
        assert_eq!(
            status,
            Some("Paused ($0/hr) — Idle — state saved, no GPU held; resumes on next op")
        );

        let line = watch_plain_line(&t);
        assert!(line.contains("Paused ($0/hr)"), "{line}");
        assert_eq!(serde_json::to_value(&t).unwrap()["status"], "parked");
    }

    #[test]
    fn snapshot_release_arg_validation() {
        assert_eq!(validate_release_args(Some(12), false).unwrap(), Some(12));
        assert_eq!(validate_release_args(None, true).unwrap(), None);
        assert!(validate_release_args(None, false).is_err());
        assert!(validate_release_args(Some(12), true).is_err());
        assert!(validate_release_args(Some(0), false).is_err());
    }
}
