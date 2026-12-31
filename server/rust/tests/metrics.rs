//! Exercise the real metrics listener and KEDA queue projection over PostgreSQL.
use promql_parser::{
    label::{MatchOp, Matcher},
    parser::{parse, Expr, VectorSelector},
};
use regex::Regex;
use reqwest::Client;
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    time::Duration,
};
use tokio::{
    net::{TcpListener, TcpStream},
    process::Command,
    time::{sleep, timeout},
};
use uuid::Uuid;

#[test]
fn invalid_metrics_settings_fail_before_database_access() {
    let addr = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_grad-server"))
        .env_clear()
        .envs(std::env::vars_os().filter(|(k, _)| k == "LLVM_PROFILE_FILE"))
        .env("PORT", addr.port().to_string())
        .env("AUTH_MODE", "none")
        .env("DATABASE_URL", "invalid database configuration")
        .env("METRICS_ENABLED", "true")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("Set METRICS_TOKEN"), "{stderr}");
}

const NOT_RESTORED: &str = "not restored, so the panels that read it stay empty";

/// Series the chart's alerts or the dashboard read that grad-server does not
/// export, each named exactly as read: the issue restoring it, or why it is
/// missing. See CONTRIBUTING.md.
const NOT_EXPORTED: &[(&str, &str)] = &[
    (
        "grad_run_phase_duration_seconds_bucket",
        "gradiated-internal#208",
    ),
    (
        "grad_run_phase_duration_seconds_sum",
        "gradiated-internal#208",
    ),
    ("grad_auth_cache_lookups_total", NOT_RESTORED),
    ("grad_billed_cost_usd_total", NOT_RESTORED),
    ("grad_billing_checks_total", NOT_RESTORED),
    (
        "grad_checkpoint_upload_bytes_total",
        "gradiated-internal#200",
    ),
    (
        "grad_checkpoint_upload_duration_seconds_bucket",
        "gradiated-internal#200",
    ),
    ("grad_cloud_auth_lookups_total", NOT_RESTORED),
    ("grad_dataset_part_bytes_total", NOT_RESTORED),
    ("grad_db_pool_connections", NOT_RESTORED),
    ("grad_eval_inference_errors_total", NOT_RESTORED),
    ("grad_eval_judge_calls_total", NOT_RESTORED),
    ("grad_eval_outputs_total", NOT_RESTORED),
    ("grad_import_records_total", NOT_RESTORED),
    ("grad_job_requeues_total", NOT_RESTORED),
    ("grad_jobs_unfit", NOT_RESTORED),
    (
        "grad_maintenance_step_duration_seconds_bucket",
        NOT_RESTORED,
    ),
    ("grad_source_records_synced_total", NOT_RESTORED),
    ("grad_source_score_updates_total", NOT_RESTORED),
    ("grad_source_syncs_total", NOT_RESTORED),
    ("grad_sse_dispatch_latency_seconds_bucket", NOT_RESTORED),
    ("grad_sse_hub_fetches_total", NOT_RESTORED),
    ("grad_sse_hub_listening", NOT_RESTORED),
    ("grad_sse_hub_notifications_total", NOT_RESTORED),
    ("grad_sse_streams", NOT_RESTORED),
    ("grad_training_tokens_total", NOT_RESTORED),
    ("grad_worker_auth_total", NOT_RESTORED),
    ("grad_worker_heartbeats_total", NOT_RESTORED),
    (
        "grad_http_request_duration_seconds_bucket",
        "not restored: only _count and _sum are written, so the latency panels stay empty",
    ),
];

/// Families the Cloud-mode scrape may list with a `# TYPE` line and no samples:
/// the test has no sources or worker phases, and a backlog sample can time out.
const MAY_LACK_SAMPLES: &[&str] = &[
    "grad_sources",
    "grad_sources_paused",
    "grad_source_consecutive_failures",
    "grad_source_sync_lag_seconds",
    "grad_worker_phase",
    "grad_usage_export_lag_seconds",
    "grad_usage_export_pending_rows",
    "grad_usage_parked_rows",
];

/// `# TYPE` families with no samples in a scrape, so a `# TYPE` line can't stand
/// in for samples renamed under it. A histogram's samples carry its suffixes,
/// and a summary's are its quantiles, `_sum` and `_count`.
fn typed_without_samples(scrape: &str) -> Vec<&str> {
    let typed = scrape.lines().filter_map(|l| l.strip_prefix("# TYPE "));
    let silent = typed.filter_map(|family| {
        let (name, kind) = family.split_once(' ').unwrap();
        let suffixes: &[&str] = match kind {
            "histogram" => &["_bucket", "_sum", "_count"],
            "summary" => &["", "_sum", "_count"],
            _ => &[""],
        };
        let sampled = scrape.lines().any(|line| {
            let rest = line.strip_prefix(name);
            suffixes.iter().any(|suffix| {
                let rest = rest.and_then(|r| r.strip_prefix(suffix));
                rest.is_some_and(|r| r.starts_with(['{', ' ']))
            })
        });
        (!sampled).then_some(name)
    });
    silent
        .filter(|name| !MAY_LACK_SAMPLES.contains(name))
        .collect()
}

/// The series a scrape has samples of.
fn sampled(scrape: &str) -> BTreeSet<String> {
    let lines = scrape
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    lines
        .map(|line| line[..line.find(['{', ' ']).unwrap()].to_owned())
        .collect()
}

/// The series a scrape exports: its samples, and the families that have only
/// a `# TYPE` line. A histogram or summary counts by its samples alone, as
/// Prometheus stores only its suffixed series (and a summary's quantiles).
fn exported(scrape: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for line in scrape.lines().filter(|l| !l.is_empty()) {
        if let Some(family) = line.strip_prefix("# TYPE ") {
            let (name, kind) = family.split_once(' ').unwrap();
            if !matches!(kind, "histogram" | "summary") {
                names.insert(name.to_owned());
            }
        } else if !line.starts_with('#') {
            names.insert(line[..line.find(['{', ' ']).unwrap()].to_owned());
        }
    }
    names
}

/// The chart's templates rendered as tests/helm/alerts.sh does, with the
/// alerts and KEDA's Prometheus trigger on: one JSON value per YAML document.
fn render(root: &Path, templates: &[&str]) -> Vec<Value> {
    let mut helm = std::process::Command::new("helm");
    helm.current_dir(root)
        .args(["template", "g", "server/helm/grad", "-n", "t"]);
    for value in [
        "storage.s3Bucket=b",
        "secrets.databaseUrl=postgres://x",
        "metrics.prometheusRule.enabled=true",
        "keda.enabled=true",
        "keda.trigger=prometheus",
        "keda.prometheus.serverAddress=http://prometheus:9090",
    ] {
        helm.args(["--set", value]);
    }
    for template in templates {
        helm.args(["-s", template]);
    }
    let out = helm
        .output()
        .unwrap_or_else(|e| panic!("this check runs `helm template` (mise.toml pins helm): {e}"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "helm template failed: {stderr}");
    let yaml = String::from_utf8(out.stdout).unwrap();
    serde_norway::Deserializer::from_str(&yaml)
        .map(|doc| Value::deserialize(doc).unwrap())
        .filter(|doc| !doc.is_null())
        .collect()
}

/// Grafana's interval variables and what mimirtool fills in for them before it
/// parses a dashboard query (grafana/mimir, pkg/mimirtool/analyze/grafana.go).
const GRAFANA_INTERVALS: &[(&str, &str)] = &[
    ("$__rate_interval", "15s"),
    ("$__interval", "5m"),
    ("$__range", "1d"),
    ("$__auto", "5m"),
    ("$rate_interval", "15s"),
    ("$interval", "5m"),
    ("$resolution", "5s"),
];

/// Every selector in a parsed query.
fn selectors<'a>(expr: &'a Expr, found: &mut Vec<&'a VectorSelector>) {
    match expr {
        Expr::Aggregate(e) => {
            selectors(&e.expr, found);
            if let Some(param) = &e.param {
                selectors(param, found);
            }
        }
        Expr::Unary(e) => selectors(&e.expr, found),
        Expr::Binary(e) => {
            selectors(&e.lhs, found);
            selectors(&e.rhs, found);
        }
        Expr::Paren(e) => selectors(&e.expr, found),
        Expr::Subquery(e) => selectors(&e.expr, found),
        Expr::VectorSelector(vs) => found.push(vs),
        Expr::MatrixSelector(ms) => found.push(&ms.vs),
        Expr::Call(call) => call.args.args.iter().for_each(|arg| selectors(arg, found)),
        Expr::NumberLiteral(_) | Expr::StringLiteral(_) | Expr::Extension(_) => {}
    }
}

/// The `grad_` series a PromQL query reads, parsed as Prometheus does. Grafana's
/// interval variables get mimirtool's stand-in values first; any other
/// variable fails to parse. A selector names its series by its metric or by
/// `__name__="…"`, quoted Prometheus 3 names included. It's an error when that
/// can't be checked: a selector that names none, a `__name__` regex other than
/// a plain name, a variable in a name, or a recorded series (`job:x:rate5m`),
/// which depends on rules this check can't see.
fn series(promql: &str) -> Result<Vec<String>, String> {
    // Only whole variables in a duration's place, a range or an offset, so one
    // anywhere else (`$interval_metric`, `grad_x$__interval`) stays a variable.
    // Comments and strings come first in the alternation, so a range or offset
    // is matched only outside them.
    let literal = r#"#[^\n]*|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`[^`]*`"#;
    let range = r"\[[^\[\]]*\]";
    let offset = r"(?i:\boffset)\s+(?:-\s*)?\$\{?\w+\}?";
    let durations = Regex::new(&format!("{literal}|{range}|{offset}")).unwrap();
    let query = durations.replace_all(promql, |found: &regex::Captures| {
        let mut duration = found[0].to_owned();
        if duration.starts_with(['#', '"', '\'', '`']) {
            return duration;
        }
        for (variable, value) in GRAFANA_INTERVALS {
            let name = regex::escape(&variable[1..]);
            let whole = Regex::new(&format!(r"\$(?:\{{{name}\}}|{name}\b)")).unwrap();
            duration = whole.replace_all(&duration, *value).into_owned();
        }
        duration
    });
    let expr = parse(&query).map_err(|e| format!("can't parse it as PromQL: {e}"))?;
    let mut found = Vec::new();
    selectors(&expr, &mut found);
    let variable = Regex::new(r"\$\{|\$[A-Za-z_]|\[\[[A-Za-z_]").unwrap();
    let plain = Regex::new(r"^[A-Za-z_:][A-Za-z0-9_:]*$").unwrap();
    let mut names = Vec::new();
    for vs in found {
        names.extend(vs.name.clone());
        // Each `or` branch selects on its own; a metric before the braces names them all.
        let groups: Vec<&[Matcher]> = match vs.matchers.or_matchers.as_slice() {
            [] => vec![&vs.matchers.matchers],
            branches => branches.iter().map(Vec::as_slice).collect(),
        };
        for group in groups {
            let mut named = vs.name.is_some();
            for matcher in group.iter().filter(|m| m.name == "__name__") {
                if variable.is_match(&matcher.value) {
                    return Err("write a series name without template variables".into());
                }
                // Any regex beyond a plain name could match a grad series or one
                // recorded from it (`job.*` matches `job:grad_x:rate5m`).
                match &matcher.op {
                    MatchOp::Equal => {
                        named = true;
                        names.push(matcher.value.clone());
                    }
                    MatchOp::Re(_) if plain.is_match(&matcher.value) => {
                        named = true;
                        names.push(matcher.value.clone());
                    }
                    MatchOp::Re(_) => {
                        return Err("match __name__ exactly, not by regex".into());
                    }
                    MatchOp::NotEqual | MatchOp::NotRe(_) => {}
                }
            }
            // `{job="x"}` or `{__name__!~"kube_.*"}` reads every series.
            if !named {
                return Err("name the series a selector reads".into());
            }
        }
    }
    // A recorded series' name (`job:x:rate5m`) says nothing reliable about
    // which series its rule reads, so the read can't be checked.
    if names.iter().any(|name| name.contains(':')) {
        return Err("read grad-server's series, not a recorded one".into());
    }
    names.retain(|name| name.starts_with("grad_"));
    Ok(names)
}

/// Every `grad_` series in the PromQL of the chart's rendered alerts and KEDA
/// queries and of the dashboard, except the workers' `grad_trainer_*`, with the
/// alert, ScaledObject or panel that reads it. A recording rule fails the test.
fn referenced() -> BTreeMap<String, BTreeSet<String>> {
    let mut refs = BTreeMap::<String, BTreeSet<String>>::new();
    let mut read = |file: &str, place: &str, expr: &str| {
        let names = series(expr).unwrap_or_else(|e| panic!("{file} ({place}): {e}"));
        for name in names
            .into_iter()
            .filter(|n| !n.starts_with("grad_trainer_"))
        {
            refs.entry(name)
                .or_default()
                .insert(format!("{file} ({place})"));
        }
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let file = "server/helm/grad/templates/prometheusrule.yaml";
    let [rules] = &render(&root, &["templates/prometheusrule.yaml"])[..] else {
        panic!("{file} must render one PrometheusRule");
    };
    let groups = rules["spec"]["groups"].as_array().unwrap();
    for rule in groups.iter().flat_map(|g| g["rules"].as_array().unwrap()) {
        let key = ["alert", "record"]
            .into_iter()
            .find(|k| rule[k].is_string());
        let key = key.unwrap_or_else(|| panic!("{file}: a rule with no alert or record: {rule}"));
        let name = rule[key].as_str().unwrap();
        // The chart has none, and the check can't tell where a recorded series
        // exists (a KEDA-only install has no rules): extend it before adding one.
        assert_eq!(
            key, "alert",
            "{file}: record {name}: this check can't handle recording rules yet (CONTRIBUTING.md)"
        );
        let place = format!("{key} {name}");
        // The operator also takes an integer expr, such as a watchdog's `1`.
        match &rule["expr"] {
            Value::String(expr) => read(file, &place, expr),
            Value::Number(n) if n.is_i64() || n.is_u64() => {}
            Value::Null => panic!("{place} has no expr"),
            other => panic!("{place}: expr must be PromQL or an integer, not {other}"),
        }
    }
    let file = "server/helm/grad/templates/keda-scaledobject.yaml";
    let rendered = render(&root, &["templates/keda-scaledobject.yaml"]);
    for scaler in rendered.iter().filter(|doc| doc["kind"] == "ScaledObject") {
        let place = format!(
            "ScaledObject {}",
            scaler["metadata"]["name"].as_str().unwrap()
        );
        for trigger in scaler["spec"]["triggers"].as_array().unwrap() {
            if trigger["type"] == "prometheus" {
                read(file, &place, trigger["metadata"]["query"].as_str().unwrap());
            }
        }
    }
    let file = "deploy/grafana/grad.json";
    let dashboard: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(file)).unwrap()).unwrap();
    // The dashboard's import inputs and datasource variables, by plugin.
    let mut sources = BTreeMap::new();
    for input in dashboard["__inputs"].as_array().into_iter().flatten() {
        sources.insert(input["name"].as_str(), input["pluginId"].as_str());
    }
    for variable in dashboard["templating"]["list"]
        .as_array()
        .into_iter()
        .flatten()
    {
        if variable["type"] == "datasource" {
            sources.insert(variable["name"].as_str(), variable["query"].as_str());
        }
    }
    // A datasource's type, or the plugin its `${name}` or `$name` selects. A
    // Mixed panel's says nothing about its targets.
    let kind = |datasource: &Value| -> Option<String> {
        let uid = datasource["uid"].as_str().or(datasource.as_str());
        match datasource["type"].as_str() {
            Some("datasource") if uid == Some("-- Mixed --") => None,
            Some(kind) => Some(kind.to_owned()),
            None => {
                let uid = uid?;
                // Grafana's own sources, as older dashboards name them.
                match uid {
                    "-- Grafana --" => return Some("grafana".into()),
                    "-- Dashboard --" => return Some("datasource".into()),
                    _ => {}
                }
                let name = uid.strip_prefix("${").and_then(|u| u.strip_suffix('}'));
                // `${name:format}` names the same variable.
                let name = name.or(uid.strip_prefix('$'))?.split(':').next();
                let plugin = sources.get(&name);
                plugin.copied().flatten().map(str::to_owned)
            }
        }
    };
    // Prometheus queries count. Loki, Grafana expressions and other sources
    // don't, and a source the test can't tell fails rather than going unchecked.
    let promql = |place: &str, own: &Value, inherited: &Value| match kind(own)
        .or_else(|| kind(inherited))
        .as_deref()
    {
        Some(kind) => kind == "prometheus",
        None => panic!("{file} ({place}): can't tell a query's datasource"),
    };
    let missing =
        |place: &str| -> &str { panic!("{file} ({place}): a Prometheus query has no PromQL") };
    let mut panels: Vec<&Value> = dashboard["panels"].as_array().unwrap().iter().collect();
    while let Some(panel) = panels.pop() {
        panels.extend(panel["panels"].as_array().into_iter().flatten());
        let place = format!(
            "panel \"{}\"",
            panel["title"].as_str().unwrap_or("(untitled)")
        );
        // A library panel's queries live outside the dashboard JSON.
        let library = panel.get("libraryPanel").is_some();
        assert!(
            !library,
            "{file} ({place}): inline library panels so they're checked"
        );
        for target in panel["targets"].as_array().into_iter().flatten() {
            if promql(&place, &target["datasource"], &panel["datasource"]) {
                let expr = target["expr"].as_str();
                read(file, &place, expr.unwrap_or_else(|| missing(&place)));
            }
        }
    }
    let variables = dashboard["templating"]["list"]
        .as_array()
        .into_iter()
        .flatten();
    for variable in variables.filter(|v| v["type"] == "query") {
        let place = format!(
            "variable {}",
            variable["name"].as_str().unwrap_or("(unnamed)")
        );
        if promql(&place, &variable["datasource"], &Value::Null) {
            let query = &variable["query"];
            let query = query["query"].as_str().or(query.as_str());
            let query = query.unwrap_or_else(|| missing(&place));
            // Grafana's query functions, read as mimirtool reads them.
            let query = query.trim();
            let call = |name: &str| {
                let args = query.strip_prefix(name)?.trim_start().strip_prefix('(')?;
                args.strip_suffix(')')
            };
            if let Some(args) = call("label_values") {
                // `label_values(label)` reads no series; `label_values(query, label)`
                // reads its query.
                if let Some((series, _label)) = args.rsplit_once(',') {
                    read(file, &place, series);
                }
            } else if let Some(matcher) = call("label_names") {
                // `label_names()` reads no series; `label_names(match)` reads its match.
                if !matcher.trim().is_empty() {
                    read(file, &place, matcher);
                }
            } else if let Some(expr) = call("query_result") {
                read(file, &place, expr);
            } else {
                // `metrics(regex)` lists series by a name regex, which can't be checked.
                let listing = call("metrics").is_some();
                assert!(
                    !listing,
                    "{file} ({place}): name the series, not metrics(…)"
                );
                read(file, &place, query);
            }
        }
    }
    for annotation in dashboard["annotations"]["list"]
        .as_array()
        .into_iter()
        .flatten()
    {
        let name = annotation["name"].as_str().unwrap_or("(unnamed)");
        let place = format!("annotation \"{name}\"");
        if promql(&place, &annotation["datasource"], &Value::Null) {
            let expr = annotation["expr"].as_str();
            let expr = expr.or(annotation["target"]["expr"].as_str());
            read(file, &place, expr.unwrap_or_else(|| missing(&place)));
        }
    }
    for file in [
        "prometheusrule.yaml",
        "keda-scaledobject.yaml",
        "deploy/grafana/grad.json",
    ] {
        let found = refs.values().flatten().any(|place| place.contains(file));
        assert!(found, "found no grad_ metric in {file}");
    }
    refs
}

/// A default install has Cloud billing off, so the series KEDA queries read
/// need samples in that scrape too.
fn check_scalers(refs: &BTreeMap<String, BTreeSet<String>>, scrape: &str) {
    let sampled = sampled(scrape);
    let scaler =
        |places: &BTreeSet<String>| places.iter().any(|p| p.contains("keda-scaledobject.yaml"));
    let missing: Vec<_> = refs
        .iter()
        .filter(|(name, places)| scaler(places) && !sampled.contains(*name))
        .map(|(name, _)| name)
        .collect();
    assert!(
        missing.is_empty(),
        "KEDA queries read series a server with Cloud billing off doesn't sample: {missing:?}"
    );
}

/// Fail on a series an alert or panel reads but the scrape lacks, and on a
/// `NOT_EXPORTED` entry that is exported now or that nothing reads.
fn check_references(refs: &BTreeMap<String, BTreeSet<String>>, scrape: &str) {
    let exported = exported(scrape);
    // A KEDA query needs real samples, not a `# TYPE` line alone.
    let sampled = sampled(scrape);
    let listed = |name: &str| NOT_EXPORTED.iter().any(|(entry, _)| *entry == name);
    let mut problems = Vec::new();
    for (name, places) in refs {
        // A scaler's `or vector(0)` turns a missing series into no work, so a
        // KEDA query is never excused.
        let scaler = places.iter().any(|p| p.contains("keda-scaledobject.yaml"));
        let missing = !exported.contains(name) || (scaler && !sampled.contains(name));
        if missing && (scaler || !listed(name)) {
            let places = places.iter().cloned().collect::<Vec<_>>().join("\n    ");
            let problem = if exported.contains(name) {
                "has only a `# TYPE` line, and a KEDA query needs samples"
            } else if listed(name) {
                "is not exported, and NOT_EXPORTED doesn't excuse a KEDA query"
            } else {
                "is not exported"
            };
            problems.push(format!(
                "{name} {problem}, but these read it:\n    {places}"
            ));
        }
    }
    for (entry, why) in NOT_EXPORTED {
        if exported.contains(*entry) {
            problems.push(format!(
                "{entry} is exported now: remove it from NOT_EXPORTED ({why})"
            ));
        }
        if !refs.contains_key(*entry) {
            problems.push(format!(
                "{entry} is read by no alert or panel: remove it from NOT_EXPORTED"
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "Alerts and dashboards must read only exported metrics (see CONTRIBUTING.md):\n{}",
        problems.join("\n")
    );
}

#[test]
fn series_are_read_from_selectors() {
    let read = |promql| series(promql).unwrap();
    let structure = r#"sum by (grad_pool) (grad_jobs{grad_ws="grad_api"}) / on(grad_pool) group_left(grad_x) grad_y"#;
    assert_eq!(read(structure), ["grad_jobs", "grad_y"]);
    let quoted = r#"{"grad_jobs_open", kind="train"} or {kind="train", "grad_jobs.extra"}"#;
    assert_eq!(read(quoted), ["grad_jobs_open", "grad_jobs.extra"]);
    let by_name = r#"{__name__="grad_jobs"} or {__name__="up"} or {"__name__"="grad_q"}"#;
    assert_eq!(read(by_name), ["grad_jobs", "grad_q"]);
    let branches = r#"{__name__="grad_a" or __name__="grad_b"} or grad_c{a="1" or b="2"}"#;
    assert_eq!(read(branches), ["grad_a", "grad_b", "grad_c"]);
    let strings = r#"label_replace(grad_jobs, "grad_pool", "$1", "k", "(.*)")"#;
    assert_eq!(read(strings), ["grad_jobs"]);
    let intervals = "rate(grad_a[$__rate_interval]) + rate(grad_b[${__interval}] offset -1h)";
    assert_eq!(read(intervals), ["grad_a", "grad_b"]);
    let comment = "max(grad_a) # don't touch\n+ rate(grad_b[$__rate_interval]) + label_replace(grad_c, 'x', '', 'y', '')";
    assert_eq!(read(comment), ["grad_a", "grad_b", "grad_c"]);
    let offsets = "grad_c offset $__interval + grad_d OFFSET - $__range";
    assert_eq!(read(offsets), ["grad_c", "grad_d"]);
    assert_eq!(read(r#"{__name__=~"grad_e"}"#), ["grad_e"]);
    assert_eq!(
        read("max(grad_a) # was grad_b\n+ grad_c"),
        ["grad_a", "grad_c"]
    );
}

#[test]
fn unchecked_reads_fail() {
    for promql in [
        r#"{__name__=~"gr.d_jobs_open"}"#,
        r#"{"__name__"=~"grad_.*"}"#,
        r#"{__name__=~"up\x7cgrad_jobs_openn"}"#,
        r#"{__name__=~"kube_pod_info${extra:raw}"}"#,
        r#"{"grad_${kind}"}"#,
        "sum(grad_${kind})",
        "sum(${prefix}_jobs_open)",
        "sum([[metric]])",
        r#"sum({namespace="x"})"#,
        r#"grad_jobs or {job="x"}"#,
        r#"grad_x unless {__name__!~"kube_.*"}"#,
        "sum(instance:grad_requests:rate5m)",
        r#"{"job:grad_x:rate5m"}"#,
        r#"{__name__="instance:grad_requests:rate5m"}"#,
        r#"{__name__=~"job:grad_.*"}"#,
        r#"{__name__="grad_jobs" or job="api"}"#,
        r#"{__name__="$interval_metric"}"#,
        r#"{__name__="grad_trainer_x$__interval"}"#,
        r#"{__name__=~"job:.*"}"#,
        r#"{__name__=~"job.*"}"#,
        r#"{__name__=~"kube_deployment_.*"}"#,
        r#"{__name__=~"kube_grad_exporter_.*:grad_jobs_open:sum"}"#,
        r#"{__name__="[$interval]"}"#,
        r#"{__name__="grad_x[$__interval]"}"#,
        "sum(level_grad_x:rate5m)",
        "sum(namespace:jobs_open:sum)",
        r#"{__name__=~"instance_grad_requests:rate5m"}"#,
    ] {
        assert!(series(promql).is_err(), "{promql}");
    }
}

#[test]
fn a_summary_counts_by_sum_and_count() {
    let scrape = "# TYPE grad_x_seconds summary\ngrad_x_seconds_sum 1\ngrad_x_seconds_count 2\n";
    assert!(typed_without_samples(scrape).is_empty());
}

#[tokio::test]
async fn metrics_listener() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    // Rendered first: `helm template` blocks, and nothing has started yet.
    let refs = referenced();
    let (client, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("telemetry_{}", Uuid::new_v4().simple());
    client
        .batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let sep = if url.contains('?') { '&' } else { '?' };
    let task = tokio::spawn(exercise(
        format!("{url}{sep}options=-csearch_path%3D{schema}"),
        refs,
    ))
    .await;
    client
        .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    task.unwrap();
}

// Cut only this server's Valkey connection, leaving the shared test service up.
async fn valkey_proxy(command: &mut Command) -> Option<tokio::task::JoinHandle<()>> {
    let mut url = reqwest::Url::parse(&std::env::var("GRAD_TEST_REDIS_URL").ok()?).unwrap();
    if url.scheme() != "redis" {
        return None;
    }
    let upstream = (
        url.host_str().unwrap().to_owned(),
        url.port().unwrap_or(6379),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    url.set_host(Some("127.0.0.1")).unwrap();
    url.set_port(Some(listener.local_addr().unwrap().port()))
        .unwrap();
    command
        .env("REDIS_URL", url.as_str())
        .env("REDIS_REQUIRED_AT_STARTUP", "1");
    Some(tokio::spawn(async move {
        // Refuse the initial connection manager's four attempts. The required
        // startup check must retry, then the established socket must still
        // work when new connections are blocked again.
        for _ in 0..4 {
            drop(listener.accept().await.unwrap());
        }
        let (mut client, _) = listener.accept().await.unwrap();
        let mut server = TcpStream::connect(upstream).await.unwrap();
        drop(listener);
        let _ = tokio::io::copy_bidirectional(&mut client, &mut server).await;
    }))
}

async fn exercise(url: String, refs: BTreeMap<String, BTreeSet<String>>) {
    grad_server::migrate(&url).await.unwrap();
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    db.batch_execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at)
      SELECT id,'example',kind,status,3,now(),now() FROM (VALUES
          ('leased','train','running'),('waiting','train','queued'),('train','train','queued'),('blocked','train','queued'),
          ('sampler','trainer','queued'),('import','import','queued'),('sync','import','queued'),
          ('dataset','dataset','queued'),('eval','eval','queued'),('closed','trainer','completed')
      ) AS j(id,kind,status);
      UPDATE grad_jobs SET worker_id='worker',lease_expires_at=now()+interval '60 seconds' WHERE id='leased';
      UPDATE grad_jobs SET waiting_on='eval' WHERE id='blocked';
      UPDATE grad_jobs SET updated_at=now()-interval '1 hour',
          payload=jsonb_build_object('eval_retry_at',now()-interval '5 seconds') WHERE id='eval';
      UPDATE grad_jobs SET payload='{\"source\":{\"source_id\":\"seed\"}}' WHERE id='sync';
      INSERT INTO grad_job_events(job_id,attempt,type,key,step,payload,created_at) VALUES
          ('waiting',0,'phase','wait',0,'{\"phase\":\"waiting_for_compute\"}',now());").await.unwrap();
    let http = Client::builder()
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let cloud = tempfile::tempdir().unwrap();
    let token = Uuid::new_v4().to_string();
    let ui = tempfile::tempdir().unwrap();
    std::fs::write(ui.path().join("index.html"), "fixture").unwrap();
    for mode in ["separate", "public", "default", "disabled", "anonymous"] {
        let public = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let private = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = public.local_addr().unwrap();
        let internal = private.local_addr().unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_grad-server"));
        command
            .env_clear()
            .envs(std::env::vars_os().filter(|(k, _)| k == "LLVM_PROFILE_FILE"))
            .env("DATABASE_URL", &url)
            .env("PORT", addr.port().to_string())
            .env("UI_ENABLED", "1")
            .env("UI_DIR", ui.path())
            .env("GRAD_STORAGE_DIR", tmp.path())
            .env("AUTH_MODE", "none")
            .env("DEFAULT_WORKSPACE_ID", "example")
            .env("GRAD_MAX_QUEUED_PER_WORKSPACE", "1")
            .env("GRAD_MAX_RUNNING_PER_WORKSPACE_TRAIN", "2")
            .kill_on_drop(true);
        if mode == "separate" {
            command
                .env("METRICS_TOKEN", &token)
                .env("METRICS_PORT", internal.port().to_string())
                .env("METRICS_WORKSPACE_LABEL", "1");
            // Cloud billing writes its gauges with no billing service to reach.
            let assertion = cloud.path().join("assertion");
            std::fs::write(&assertion, "unused").unwrap();
            // Hold the port for the whole test, closing each connection.
            let stub = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let billing = format!("http://{}", stub.local_addr().unwrap());
            tokio::spawn(async move {
                loop {
                    if stub.accept().await.is_err() {
                        sleep(Duration::from_millis(10)).await;
                    }
                }
            });
            command
                .env("BILLING_MODE", "cloud")
                .env("GRAD_CLOUD_TOKEN_URL", format!("{billing}/token"))
                .env("GRAD_CLOUD_CLIENT_ASSERTION_FILE", &assertion)
                .env("GRAD_CLOUD_JWT_ISSUER", "https://issuer.test")
                .env("GRAD_CLOUD_BILLING_URL", &billing)
                .env("GRAD_CLOUD_PRICES_URL", format!("{billing}/prices"));
        } else if mode == "public" {
            command.env("METRICS_TOKEN", format!(" {token}\n"));
        } else if mode == "anonymous" {
            command.env("METRICS_PORT", internal.port().to_string());
        } else if mode == "disabled" {
            command
                .env("METRICS_ENABLED", "0")
                .env("METRICS_TOKEN", &token);
        }
        let proxy = if mode == "public" {
            valkey_proxy(&mut command).await
        } else {
            None
        };
        drop((public, private));
        let mut worker = command.spawn().unwrap();
        timeout(Duration::from_secs(12), async {
            while http
                .get(format!("http://{addr}/health/ready"))
                .send()
                .await
                .is_err()
            {
                assert!(worker.try_wait().unwrap().is_none());
                sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .unwrap();
        // The queue is full in the seeded workspace, even with metrics off.
        let refusal = http
            .post(format!("http://{addr}/v1/datasets/queued/imports"))
            .json(&serde_json::json!({"source":{"kind":"hf","repo":"example/data"}}))
            .send()
            .await
            .unwrap();
        assert_eq!(refusal.status(), 429);
        assert_eq!(
            refusal.json::<Value>().await.unwrap()["code"],
            "queue_limit"
        );
        // The extractor refuses a malformed body before the handler runs.
        let malformed = http
            .post(format!("http://{addr}/v1/datasets/queued/imports"))
            .header("content-type", "application/json")
            .body(r#"{"source":"#)
            .send()
            .await
            .unwrap();
        assert_eq!(malformed.status(), 422);
        assert_eq!(
            malformed.json::<Value>().await.unwrap()["code"],
            "validation_error"
        );
        let url = format!("http://{addr}/metrics");
        if mode != "public" {
            for route in ["", "/queue"] {
                for accept in ["*/*", "text/html"] {
                    assert_eq!(
                        http.get(format!("{url}{route}"))
                            .header("accept", accept)
                            .send()
                            .await
                            .unwrap()
                            .status(),
                        404
                    );
                }
            }
        }
        if mode == "anonymous" {
            for route in ["", "/queue"] {
                assert_eq!(
                    http.get(format!("http://{internal}/metrics{route}"))
                        .send()
                        .await
                        .unwrap()
                        .status(),
                    200
                );
            }
            worker.kill().await.unwrap();
            continue;
        }
        if matches!(mode, "disabled" | "default") {
            worker.kill().await.unwrap();
            continue;
        }
        let base = if mode == "separate" {
            format!("http://{internal}/metrics")
        } else {
            url
        };
        if mode == "separate" {
            assert_eq!(
                http.get(format!("http://{internal}/health/ready"))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                404
            );
        }
        for route in ["", "/queue"] {
            let denied = http.get(format!("{base}{route}")).send().await.unwrap();
            assert_eq!(denied.status(), 401);
            assert_eq!(
                denied.headers()["www-authenticate"],
                "Bearer realm=\"metrics\""
            );
            assert_eq!(
                http.get(format!("{base}{route}"))
                    .bearer_auth("invalid")
                    .send()
                    .await
                    .unwrap()
                    .status(),
                401
            );
        }
        for separator in ["  ", "\t"] {
            let response = http
                .get(format!("{base}/queue"))
                .header("authorization", format!("Bearer{separator}{token}"))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), 200);
        }
        let get = |route: &str| http.get(format!("{base}{route}")).bearer_auth(&token);
        let res = get("").send().await.unwrap();
        assert_eq!(res.status(), 200);
        assert!(res.headers()["content-type"]
            .to_str()
            .unwrap()
            .contains("text/plain"));
        let text = res.text().await.unwrap();
        if mode == "separate" {
            // Cloud mode writes every family. Check it before the asserts
            // below, so a dropped metric names the alerts and panels that read it.
            check_references(&refs, &text);
            let silent = typed_without_samples(&text);
            assert!(
                silent.is_empty(),
                "# TYPE lines with no samples: {silent:?}"
            );
        }
        if mode == "public" {
            check_scalers(&refs, &text);
        }
        assert!(text.contains("grad_maintenance_last_tick_timestamp_seconds "));
        assert!(text.contains(r#"grad_maintenance_step_errors_total{step="jobs"} 0"#));
        // Only Cloud billing prices work; this one never reaches its price list.
        for line in [
            "grad_price_list_age_seconds",
            "grad_price_list_confirmed",
            "grad_price_list_age_seconds +Inf",
        ] {
            assert_eq!(text.contains(line), mode == "separate", "{line}");
        }
        if let Some(proxy) = proxy {
            assert!(text.contains("grad_valkey_up 1"));
            timeout(Duration::from_secs(5), async {
                loop {
                    let body = get("").send().await.unwrap().text().await.unwrap();
                    assert!(body.contains("grad_valkey_up 1"));
                    if body.contains("grad_redis_probe_failures_total 1") {
                        assert!(body.contains("grad_redis_probe_last_success_timestamp_seconds 0"));
                        break;
                    }
                    sleep(Duration::from_millis(50)).await;
                }
            })
            .await
            .unwrap();
            proxy.abort();
            let _ = proxy.await;
            let degraded = get("").send().await.unwrap();
            assert_eq!(degraded.status(), 200);
            assert!(degraded.text().await.unwrap().contains("grad_valkey_up 0"));
            let ready = http
                .get(format!("http://{addr}/health/ready"))
                .send()
                .await
                .unwrap();
            assert_eq!(ready.status(), 200);
        } else {
            assert!(!text.contains("grad_valkey_up"));
            assert!(!text.contains("grad_redis_probe_"));
        }
        for line in [
            "grad_queue_limit_rejections_total{kind=\"import\"} 1",
            "grad_jobs_open{kind=\"train\"} 2",
            "grad_jobs{kind=\"train\",status=\"blocked\"} 1",
            "grad_workers_online{kind=\"train\"} 1",
            "grad_jobs_open{kind=\"sync\"} 1",
            "grad_jobs_over_workspace_limit{kind=\"train\"} 1",
            // Before any job finishes, the alerts' series exist at 0.
            "grad_job_failures_total{kind=\"train\",recipe_kind=\"sft\",error_code=\"job_error\"} 0",
            "grad_job_duration_seconds_count{kind=\"import\",recipe_kind=\"none\",status=\"failed\"} 0",
            "grad_token_reviews_total{result=\"authenticated\"} 0",
            "grad_token_reviews_total{result=\"rejected\"} 0",
            "grad_token_reviews_total{result=\"error\"} 0",
            "grad_token_reviews_total{result=\"saturated\"} 0",
            "grad_token_review_duration_seconds_count 0",
            "grad_token_reviews_in_flight 0",
        ] {
            assert!(text.contains(line), "{line} missing from {text}");
        }
        // Each problem+json response counts once, by its code.
        for code in [
            "lease_lost",
            "auth_unavailable",
            "worker_auth_unavailable",
            "database_unavailable",
            "internal_error",
            "worker_host_mismatch",
            "shutting_down",
        ] {
            let line = format!("grad_http_errors_total{{code=\"{code}\"}} 0");
            assert!(
                text.lines().any(|l| l == line),
                "{line} missing from {text}"
            );
        }
        for code in ["queue_limit", "validation_error"] {
            let line = format!("grad_http_errors_total{{code=\"{code}\"}} 1");
            assert!(
                text.lines().any(|l| l == line),
                "{line} missing from {text}"
            );
        }
        let age = text
            .lines()
            .find_map(|line| {
                line.strip_prefix(r#"grad_job_oldest_queued_age_seconds{kind="eval"} "#)
            })
            .unwrap()
            .parse::<f64>()
            .unwrap();
        assert!(
            (5.0..300.0).contains(&age),
            "queue age includes cooldown: {age}"
        );
        assert_eq!(text.contains("workspace=\"example\""), mode == "separate");
        assert!(text.contains(
            "grad_http_requests_total{method=\"GET\",route=\"/health/ready\",status_class=\"2xx\"}"
        ));
        for (kinds, open) in [
            ("", 6),
            ("?kinds=train,trainer", 3),
            ("?kinds=eval", 1),
            ("?kinds=import,dataset", 3),
            ("?kinds=unknown", 0),
        ] {
            let depth: Value = get(&format!("/queue{kinds}"))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(depth["open"], open);
            assert!(depth["sampled_at"].is_string());
            if kinds.is_empty() {
                assert_eq!(depth["queued"], 5);
                assert_eq!(depth["waiting_for_compute"], 1);
                assert_eq!(depth["running"], 1);
            }
        }
        worker.kill().await.unwrap();
    }
}
