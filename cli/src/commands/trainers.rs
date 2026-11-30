//! `grad trainers`: list, show and close trainers (LoRAs a client drives op by op).

use grad_sdk::{Client, ListParams, Trainer, TrainerOp, TrainerStatus};
use serde_json::json;

use super::train::parse_ts;
use super::{more_hint, page, Ctx};
use crate::cli::TrainersCmd;
use crate::output::{
    compact, num, opt, thousands, usd, when, CliError, CliResult, Out, EXIT_CONFLICT,
    EXIT_NOT_FOUND,
};

/// Closed and failed trainers take no more ops.
fn is_open(t: &Trainer) -> bool {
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
                    .map(|t| format!("{} ({}, created {})", t.id, t.status.as_str(), t.created_at))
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
                t.status.as_str().to_string(),
                t.step.to_string(),
                usd(t.usage.cost_usd),
                when(&t.created_at),
            ]
        })
        .collect()
}

fn print_trainer(out: &Out, t: &Trainer) {
    let mut status = t.status.as_str().to_string();
    if let Some(m) = &t.queue_message {
        status = format!("{} ({})", status, m);
    }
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
        ("step", t.step.to_string()),
        (
            "ops",
            format!("{} pending, next seq {}", t.pending_ops, t.next_seq),
        ),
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
    if let Some(url) = &t.console_url {
        rows.push(("console", url.clone()));
    }
    out.kv(&rows);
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
fn ts_ms(ts: &str) -> Option<i64> {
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
        TrainersCmd::Show { trainer, ops } => {
            let t = resolve(&c, out, &trainer, false).await?;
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
                        "more: grad trainers show {} --ops {}",
                        t.id,
                        (ops * 2).min(grad_sdk::LIST_TRAINER_OPS_LIMIT_MAX)
                    ));
                }
            }
            let ops = page.map(|p| p.data).unwrap_or_default();
            out.done(&json!({ "trainer": t, "ops": ops }))
        }
        TrainersCmd::Close { trainer, abort } => {
            let t = resolve(&c, out, &trainer, true).await?;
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
}
