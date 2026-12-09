//! `grad sources`.

use grad_sdk::{
    Client, ImportJob, Source, SourceOptions, SourceProvider, SourceSyncOptions, SourceUpdate,
    WaitOptions,
};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

use super::data::print_import;
use super::{more_hint, on_interrupt, page, Ctx};
use crate::cli::{SourceLimitArgs, SourcesCmd};
use crate::output::{when, CliError, CliResult};

/// `KEY=VALUE`: VALUE is parsed as JSON when it is valid JSON, else kept as a string.
fn parse_filter(spec: &str) -> CliResult<(String, Value)> {
    let (k, v) = spec
        .split_once('=')
        .ok_or_else(|| CliError::usage(format!("--filter expects KEY=VALUE, got '{}'", spec)))?;
    let key = k.trim();
    if key.is_empty() {
        return Err(CliError::usage(format!("--filter has no key: '{}'", spec)));
    }
    let value = serde_json::from_str(v.trim()).unwrap_or_else(|_| Value::String(v.to_string()));
    Ok((key.to_string(), value))
}

fn parse_filters(specs: &[String]) -> CliResult<serde_json::Map<String, Value>> {
    specs.iter().map(|f| parse_filter(f)).collect()
}

/// The effective filters, sampling and caps in one line: `environment=["production"] · 10% · ≤100000/day`.
fn limits(s: &Source) -> String {
    let mut parts: Vec<String> = s
        .filters()
        .iter()
        .map(|(k, v)| format!("{}={}", k, v))
        .collect();
    if s.sample_rate < 1.0 {
        parts.push(format!("{}% sampled", s.sample_rate * 100.0));
    }
    if let Some(n) = s.max_records_per_sync {
        parts.push(format!("≤{}/sync", n));
    }
    if let Some(n) = s.max_records_per_day {
        parts.push(format!("≤{}/day", n));
    }
    if parts.is_empty() {
        "-".into()
    } else {
        parts.join(" · ")
    }
}

/// `--max-records-per-*` on `update`: 0 removes the cap.
fn cap(n: Option<u64>) -> Option<Option<u64>> {
    n.map(|n| (n > 0).then_some(n))
}

fn describe(s: &Source) -> String {
    let mut parts = vec![s.provider.kind.to_string()];
    if let Some(i) = &s.provider.integration {
        parts.push(format!("via {}", i));
    }
    if let Some(p) = &s.provider.project {
        parts.push(format!("project {}", p));
    }
    parts.join(" ")
}

/// `active`, `active (2 failed)` or `paused`.
fn status(s: &Source) -> String {
    match (s.status.as_str(), s.consecutive_failures) {
        ("paused", _) => "paused".into(),
        (_, 0) => "active".into(),
        (_, n) => format!("active ({} failed)", n),
    }
}

fn last_error(s: &Source) -> String {
    match &s.last_error {
        None => "-".into(),
        Some(e) if e.chars().count() > 60 => {
            format!("{}…", e.chars().take(59).collect::<String>())
        }
        Some(e) => e.clone(),
    }
}

fn last_sync(s: &Source) -> String {
    match &s.last_sync {
        None => "never".into(),
        Some(l) => match l.dataset_version {
            Some(v) => format!("{} (v{})", l.status, v),
            None => l.status.to_string(),
        },
    }
}

pub async fn sources(ctx: &Ctx, action: SourcesCmd) -> CliResult {
    let out = &ctx.out;
    match action {
        SourcesCmd::Add {
            dataset,
            integration,
            provider,
            project,
            schedule,
            filters,
            limits:
                SourceLimitArgs {
                    sample_rate,
                    max_records_per_sync,
                    max_records_per_day,
                    version_interval,
                },
            idempotency_key,
        } => {
            if integration.is_none() && provider.is_none() {
                return Err(CliError::usage(
                    "name the integration to sync from with --from NAME (`grad integrations list`), or a provider with --provider",
                ));
            }
            let mut p = SourceProvider::new(
                provider
                    .map(|k| k.trim().to_ascii_lowercase())
                    .unwrap_or_default(),
            );
            p.integration = integration;
            p.project = project;
            p.filters = parse_filters(&filters)?;
            let opts = SourceOptions {
                schedule,
                sample_rate,
                max_records_per_sync,
                max_records_per_day,
                version_interval,
                idempotency_key,
            };
            let c = ctx.client().await?;
            let s = c.sources().create_with(&dataset, &p, &opts).await?;
            out.line(format!(
                "✓ Created source {} ({}) for dataset {}",
                s.id,
                describe(&s),
                s.dataset
            ));
            match &s.schedule {
                Some(cron) => out.line(format!(
                    "  Syncs on \"{}\" (UTC); next at {}",
                    cron,
                    s.next_sync_at
                        .as_deref()
                        .map(when)
                        .unwrap_or_else(|| "-".into())
                )),
                None => out.line(format!("  Sync it with: grad sources sync {} --wait", s.id)),
            }
            if limits(&s) != "-" {
                out.line(format!("  Filters: {}", limits(&s)));
            }
            out.done(&s)
        }
        SourcesCmd::Get { id } => {
            let c = ctx.client().await?;
            let s = c.sources().get(&id).await?;
            let rows = [
                ("source", s.id.clone()),
                ("dataset", s.dataset.clone()),
                ("provider", describe(&s)),
                (
                    "schedule",
                    s.schedule.clone().unwrap_or_else(|| "on request".into()),
                ),
                (
                    "next sync",
                    s.next_sync_at
                        .as_deref()
                        .map(when)
                        .unwrap_or_else(|| "-".into()),
                ),
                ("status", status(&s)),
                ("filters", limits(&s)),
                (
                    "recovery",
                    s.reconciliation_seconds
                        .map(|seconds| format!("last {seconds}s"))
                        .unwrap_or_else(|| "-".into()),
                ),
                (
                    "today",
                    match s.max_records_per_day {
                        Some(n) => format!("{} of {} new traces", s.records_today, n),
                        None => format!("{} new traces", s.records_today),
                    },
                ),
                (
                    "versions",
                    match (s.version_interval, s.pending_records) {
                        (0, _) => "every sync".into(),
                        (secs, 0) => format!("at most every {}s", secs),
                        (secs, n) => {
                            format!("at most every {}s; {} records wait for the next", secs, n)
                        }
                    },
                ),
                ("last sync", last_sync(&s)),
                (
                    "last error",
                    s.last_error.clone().unwrap_or_else(|| "-".into()),
                ),
            ];
            for (k, v) in rows {
                out.line(format!("{:<11}{}", k, v));
            }
            out.done(&s)
        }
        SourcesCmd::Update {
            id,
            filters,
            clear_filters,
            schedule,
            no_schedule,
            limits:
                SourceLimitArgs {
                    sample_rate,
                    max_records_per_sync,
                    max_records_per_day,
                    version_interval,
                },
        } => {
            let change = SourceUpdate {
                filters: if clear_filters || !filters.is_empty() {
                    Some(parse_filters(&filters)?)
                } else {
                    None
                },
                schedule: if no_schedule {
                    Some(None)
                } else {
                    schedule.map(Some)
                },
                sample_rate,
                max_records_per_sync: cap(max_records_per_sync),
                max_records_per_day: cap(max_records_per_day),
                version_interval,
            };
            if change == SourceUpdate::default() {
                return Err(CliError::usage(
                    "nothing to change: pass --filter, --clear-filters, --schedule, --no-schedule, --sample-rate, --version-interval or a --max-records-* cap",
                ));
            }
            let c = ctx.client().await?;
            let s = c.sources().update(&id, &change).await?;
            out.line(format!("✓ Updated source {} (from its next sync)", s.id));
            out.line(format!("  Filters: {}", limits(&s)));
            out.line(format!(
                "  Rescan all provider history with: grad sources sync {} --full",
                s.id
            ));
            out.done(&s)
        }
        SourcesCmd::List { dataset, page: p } => {
            let c = ctx.client().await?;
            let res = c.sources().list(dataset.as_deref(), &page(&p)).await?;
            out.table(
                &[
                    "id",
                    "dataset",
                    "provider",
                    "schedule",
                    "status",
                    "filters",
                    "last sync",
                    "synced",
                    "last error",
                ],
                res.data
                    .iter()
                    .map(|s| {
                        vec![
                            s.id.clone(),
                            s.dataset.clone(),
                            describe(s),
                            s.schedule.clone().unwrap_or_else(|| "-".into()),
                            status(s),
                            limits(s),
                            last_sync(s),
                            s.last_synced_at
                                .as_deref()
                                .map(when)
                                .unwrap_or_else(|| "-".into()),
                            last_error(s),
                        ]
                    })
                    .collect(),
            );
            for s in res.data.iter().filter(|s| s.status == "paused") {
                out.line(format!(
                    "! {} is paused: {}",
                    s.id,
                    s.paused_reason
                        .as_deref()
                        .unwrap_or("too many failed syncs")
                ));
            }
            more_hint(
                out,
                "/v1/sources",
                &p,
                res.data.len(),
                res.next_cursor.as_deref(),
            )?;
            out.done(&res)
        }
        SourcesCmd::Sync {
            id,
            full,
            from,
            to,
            replay,
            wait,
            timeout,
        } => {
            let c = ctx.client().await?;
            let job = c
                .sources()
                .sync_with(
                    &id,
                    &SourceSyncOptions {
                        full,
                        range: from.zip(to),
                        replay,
                        ..Default::default()
                    },
                )
                .await?;
            let request = job.sync_request.clone().unwrap_or_default();
            // A full sync asked for while another runs is queued to run right after it.
            let full_after = full && request.disposition.as_str() == "active" && !is_full(&job);
            match request.disposition.as_str() {
                "active" if full_after => out.line(format!(
                    "Source {} already has active sync {}; the full sync is queued to run after it",
                    id, job.id
                )),
                "active" => out.line(format!("Source {} already has active sync {}", id, job.id)),
                "reused" => match request.retry_after_seconds {
                    Some(seconds) => out.line(format!(
                        "Sync cooldown returned existing job {} ({}). Retry in {}s.",
                        job.id, job.status, seconds
                    )),
                    None => out.line(format!(
                        "Sync cooldown returned existing job {} ({}).",
                        job.id, job.status
                    )),
                },
                _ => out.line(format!(
                    "Queued {}sync {} for source {} into {}",
                    if full { "full " } else { "" },
                    job.id,
                    id,
                    job.dataset
                )),
            }
            if !wait {
                out.line(format!("  Check it with: grad imports get {}", job.id));
                return out.done(&job);
            }
            wait_sync(ctx, &c, &id, job, full_after, timeout).await
        }
        SourcesCmd::Delete { id } => {
            let c = ctx.client().await?;
            c.sources().delete(&id).await?;
            out.line(format!("✓ Deleted source {} (the dataset stays)", id));
            out.done(&json!({ "id": id, "removed": true }))
        }
    }
}

/// Waits for the sync and the continuations the server queues while its bounded batches stop
/// early (`has_more`), all within `timeout`; with `full_after`, then for the full sync queued
/// after it. A batch stopped at a record cap, or work left with no successor queued, is
/// reported as incomplete (exit 0).
async fn wait_sync(
    ctx: &Ctx,
    c: &Client,
    source: &str,
    job: ImportJob,
    full_after: bool,
    timeout: u64,
) -> CliResult {
    let deadline = Instant::now() + Duration::from_secs(timeout);
    let request = job.sync_request;
    let mut job_id = job.id;
    loop {
        on_interrupt(format!(
            "stopped waiting; sync {} keeps running (check it with `grad imports get {}`)",
            job_id, job_id
        ));
        let left = deadline.saturating_duration_since(Instant::now());
        let opts = WaitOptions::default().timeout(left);
        let mut done = match c.imports().wait(&job_id, &opts).await {
            Ok(done) => done,
            Err(grad_sdk::Error::ImportFailed(mut failed)) => {
                failed.sync_request = request;
                return Err(grad_sdk::Error::ImportFailed(failed).into());
            }
            Err(error) => return Err(error.into()),
        };
        done.sync_request = request.clone();
        print_import(&ctx.out, &done);
        let more = done.sync.as_ref().is_some_and(|s| s.has_more);
        let capped = done.sync.as_ref().is_some_and(|s| s.capped_rows > 0);
        let (next, missing) = if more && capped {
            ctx.out.warn(format!(
                "sync incomplete: it stopped at the source's record cap; the rest syncs after the cap is raised or on the next UTC day (`grad sources get {}`)",
                source
            ));
            return ctx.out.done(&done);
        } else if more {
            (
                continuation(c, source, &done.id).await?,
                format!("sync incomplete: it has more to fetch but no continuation was queued; run `grad sources sync {}` again", source),
            )
        } else if full_after && !is_full(&done) {
            (
                continuation(c, source, &done.id).await?,
                format!("the full sync was not queued (is the source paused?); run `grad sources sync {} --full` again", source),
            )
        } else {
            return ctx.out.done(&done);
        };
        match next {
            Some(id) => {
                ctx.out.note(format!("  Following sync {}", id));
                job_id = id;
            }
            None => {
                ctx.out.warn(missing);
                return ctx.out.done(&done);
            }
        }
    }
}

/// Whether the import is a full source sync.
fn is_full(job: &ImportJob) -> bool {
    job.source.get("full").and_then(Value::as_bool) == Some(true)
}

/// The sync the server queued to continue `finished`: the source's current one, if newer.
async fn continuation(c: &Client, source: &str, finished: &str) -> CliResult<Option<String>> {
    let source = c.sources().get(source).await?;
    Ok(source
        .last_sync
        .map(|last| last.import_id)
        .filter(|id| id != finished))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_parse_json_or_strings() {
        assert_eq!(
            parse_filter("tags=[\"prod\"]").unwrap(),
            ("tags".into(), json!(["prod"]))
        );
        assert_eq!(
            parse_filter("event=$ai_generation").unwrap(),
            ("event".into(), json!("$ai_generation"))
        );
        assert_eq!(parse_filter("n=3").unwrap(), ("n".into(), json!(3)));
        assert!(parse_filter("novalue").is_err());
        assert!(parse_filter("=x").is_err());
    }
}
