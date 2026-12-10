//! `grad sources`.

use grad_sdk::{
    Client, ImportJob, Source, SourceOptions, SourceProvider, SourceSyncOptions, SourceUpdate,
    WaitOptions,
};
use serde_json::{json, Value};
use std::time::Duration;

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
            // Older servers send no sync_request: the job's status tells.
            let disposition = match &job.sync_request {
                Some(request) => request.disposition.as_str(),
                None => match job.status.as_str() {
                    "queued" => "queued",
                    "running" => "active",
                    _ => "reused",
                },
            };
            // A full sync asked for while another is active is queued to run right after it.
            let full_after = full && disposition == "active" && !is_full(&job);
            match disposition {
                "active" => out.line(format!(
                    "Already running: sync {} of source {}{}",
                    job.id,
                    id,
                    if full_after {
                        "; the full sync is queued to run after it"
                    } else {
                        ""
                    }
                )),
                "reused" => out.line(format!(
                    "Synced recently: returned sync {} ({}); a source syncs at most once a minute{}",
                    job.id,
                    job.status,
                    job.sync_request
                        .as_ref()
                        .and_then(|r| r.retry_after_seconds)
                        .map(|s| format!(". Retry in {s}s."))
                        .unwrap_or_default()
                )),
                _ => out.line(format!(
                    "Queued {}sync {} for source {} into {}",
                    if full { "full " } else { "" },
                    job.id,
                    id,
                    job.dataset
                )),
            }
            if !wait {
                out.line(format!(
                    "  Check it with: grad datasets imports get {}",
                    job.id
                ));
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

/// Waits for the job the server returned. Work it leaves (a batch that stopped early, a full
/// sync queued after it) runs as later sync jobs, which `grad sources get` shows.
async fn wait_sync(
    ctx: &Ctx,
    c: &Client,
    source: &str,
    job: ImportJob,
    full_after: bool,
    timeout: u64,
) -> CliResult {
    on_interrupt(format!(
        "stopped waiting; sync {} keeps running (check it with `grad datasets imports get {}`)",
        job.id, job.id
    ));
    let opts = WaitOptions::default().timeout(Duration::from_secs(timeout));
    let mut done = match c.imports().wait(&job.id, &opts).await {
        Ok(done) => done,
        Err(grad_sdk::Error::ImportFailed(mut failed)) => {
            failed.sync_request = job.sync_request;
            return Err(grad_sdk::Error::ImportFailed(failed).into());
        }
        Err(error) => return Err(error.into()),
    };
    done.sync_request = job.sync_request;
    print_import(&ctx.out, ctx.global.plain, &done);
    match done.sync.as_ref().map(|s| (s.has_more, s.capped_rows > 0)) {
        // The schedule resumes only incremental syncs: a full rescan, repair, replay or
        // manifest import is repeated by hand, and resumes from its saved cursor.
        Some((true, true)) if is_full(&done) || is_explicit(&done) => ctx.out.warn(
            "sync incomplete: it stopped at the source's record cap with pages left; repeat the same command when capacity is available, and it resumes from the saved cursor",
        ),
        // A capped batch queues no successor.
        Some((true, true)) => ctx.out.warn(format!(
            "sync incomplete: it stopped at the source's record cap; once the cap allows (raise it, or wait for the next UTC day), the source's next scheduled sync picks up the rest, or rerun `grad sources sync {}` if it has no schedule",
            source
        )),
        Some((true, false)) => ctx.out.note(format!(
            "  More to fetch: the rest continues in follow-up sync jobs; watch them with `grad sources get {}`",
            source
        )),
        _ => {}
    }
    if full_after {
        ctx.out.note(format!(
            "  The full sync is queued to run after it; watch it with `grad sources get {}`",
            source
        ));
    }
    ctx.out.done(&done)
}

/// Whether the import is a full source sync.
fn is_full(job: &ImportJob) -> bool {
    job.source.get("full").and_then(Value::as_bool) == Some(true)
}

/// Whether the import is a repair (`--from`/`--to`), a replay or a manifest import.
fn is_explicit(job: &ImportJob) -> bool {
    job.source.get("from").is_some_and(|from| !from.is_null())
        || job.source.get("replay").and_then(Value::as_bool) == Some(true)
        || job.source.get("manifest").is_some_and(|m| !m.is_null())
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
