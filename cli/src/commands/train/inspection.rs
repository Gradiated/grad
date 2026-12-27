use std::collections::{BTreeMap, BTreeSet};

use grad_sdk::deploy::{Deployments, ModelVersion};
use grad_sdk::{Client, Error as SdkError, EvalReport, RecipeKind, Run};
use serde::Serialize;
use serde_json::{json, Value};

use super::{attempt_of, print_report, Ctx};
use crate::output::{num, opt, pct, thousands, usd, when, CliError, CliResult, Out};

pub(super) fn show(out: &Out, run: &Run) -> CliResult {
    let id = &run.id;
    let mut commands = vec![
        ("examples", format!("grad runs examples {id}")),
        ("metrics", format!("grad runs metrics {id}")),
        ("events", format!("grad runs events {id}")),
        ("checkpoints", format!("grad runs checkpoints {id}")),
        ("deployments", format!("grad runs deployments {id}")),
        ("watch", format!("grad runs watch {id}")),
        ("view", format!("grad runs view {id}")),
    ];
    if run.dataset_sha256.is_some() {
        commands.retain(|(label, _)| *label != "examples");
    }
    if let Some(artifact) = &run.artifact_id {
        commands.insert(4, ("artifact", format!("grad artifacts get {artifact}")));
    }
    if let Some(eval) = &run.resolved_config.label_eval_id {
        commands.push(("labeling eval", format!("grad evals get {eval}")));
    }
    if out.json {
        #[derive(Serialize)]
        struct Inspection<'a> {
            #[serde(flatten)]
            run: &'a Run,
            commands: BTreeMap<&'static str, String>,
        }
        return out.done(&Inspection {
            run,
            commands: commands.into_iter().collect(),
        });
    }

    let config = &run.resolved_config;
    out.line(format!("{}  ·  {}", run.name, run.status));
    if let Some(compute) = &run.compute {
        out.line(format!("Compute  {compute}"));
    }
    if run.cancel_requested == Some(true) {
        out.line("Cancellation requested. Waiting for the training machine to confirm.");
    }
    let mut fields = vec![
        ("run", id.clone()),
        ("recipe", format!("{} · {}", run.recipe_kind, config.model)),
        (
            "dataset",
            run.dataset_sha256.as_ref().map_or_else(
                || format!("{} v{}", run.dataset_name, run.dataset_version),
                |digest| format!("local input · SHA-256 {digest}"),
            ),
        ),
        (
            "configuration",
            format!(
                "{} epochs · batch {} · LR {}",
                config.epochs,
                config.batch_size,
                num(config.lr)
            ),
        ),
        (
            "progress",
            format!(
                "step {}/{} · attempt {}",
                run.current_step,
                run.total_steps,
                attempt_of(run)
            ),
        ),
        (
            "cost",
            format!(
                "{}{} · {} tokens",
                usd(run.cost_usd),
                run.max_cost_usd
                    .map(|cap| format!(" of {} cap", usd(cap)))
                    .unwrap_or_default(),
                thousands(run.tokens_processed)
            ),
        ),
        ("created", when(&run.created_at)),
    ];
    if let Some(finished) = &run.finished_at {
        fields.push(("finished", when(finished)));
    }
    if let Some(phase) = &run.phase {
        fields.push(("phase", phase.to_string()));
    }
    if let Some(note) = &run.queue_message {
        fields.push(("queue", note.clone()));
    }
    if let Some(error) = &run.error {
        fields.push(("error", error.clone()));
    }
    if let Some(artifact) = &run.artifact_id {
        fields.push(("artifact", artifact.clone()));
    }
    out.kv(&fields);
    write_results(out, run);
    if !run.checkpoint_evals.is_empty() {
        out.line("\nCheckpoint evaluations");
        out.table(
            &["step", "name", "status", "score", "eval id"],
            run.checkpoint_evals
                .iter()
                .map(|eval| {
                    vec![
                        eval.step.to_string(),
                        eval.name.clone(),
                        eval.status.to_string(),
                        number(eval.score),
                        opt(&eval.eval_id),
                    ]
                })
                .collect(),
        );
    }
    out.line("\nInspect this run");
    out.kv(&commands);
    Ok(())
}

pub(super) fn write_results(out: &Out, run: &Run) {
    if out.json {
        return;
    }
    let Some(report) = &run.eval_report else {
        if let Some(metric) = &run.latest_metric {
            out.line(format!(
                "Latest loss {} at step {}",
                num(metric.loss),
                metric.step
            ));
        }
        return;
    };
    match run.recipe_kind {
        RecipeKind::Router => router_report(out, run, report),
        RecipeKind::Decision => decision_report(out, report),
        _ => print_report(out, report),
    }
}

fn number(value: Option<f64>) -> String {
    value.map(num).unwrap_or_else(|| "—".into())
}

fn percent(value: Option<f64>) -> String {
    value.map(pct).unwrap_or_else(|| "—".into())
}

fn router_report(out: &Out, run: &Run, report: &EvalReport) {
    let fallback = report.fallback_model.as_deref().or_else(|| {
        run.resolved_config
            .recipe_params
            .get("fallback")
            .and_then(Value::as_str)
    });
    let sample_size = report
        .router
        .as_ref()
        .map(|r| r.data.prompts.report)
        .or(report.eval_examples);
    let selection_size = report
        .router
        .as_ref()
        .map(|r| r.data.prompts.selection)
        .or(report.selection_examples);
    let candidates: Vec<&str> = report
        .candidates
        .as_ref()
        .filter(|v| !v.is_empty())
        .map(|v| v.iter().map(String::as_str).collect())
        .unwrap_or_else(|| {
            ["candidates", "models"]
                .iter()
                .find_map(|key| {
                    run.resolved_config
                        .recipe_params
                        .get(*key)?
                        .as_array()
                        .filter(|v| !v.is_empty())
                })
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect()
        });

    out.line("\nRouter results");
    let mut fields = vec![("candidates", candidates.len().to_string())];
    if let Some(size) = sample_size {
        fields.push(("report sample", format!("{} prompts", thousands(size))));
    }
    if let Some(size) = selection_size {
        fields.push(("selection sample", format!("{} prompts", thousands(size))));
    }
    if let Some(fallback) = fallback {
        fields.push(("fallback", fallback.to_string()));
    }
    if let Some(quality) = report.fallback_quality {
        fields.push(("fallback quality", num(quality)));
    }
    if let Some(summary) = &report.pareto_summary {
        fields.extend([
            ("offload rate", percent(summary.offload_rate)),
            ("estimated savings", percent(summary.cost_savings_pct)),
            (
                "quality change vs fallback",
                summary
                    .quality_drop
                    .map(|drop| {
                        format!("{} pts", num(if drop == 0.0 { 0.0 } else { -100.0 * drop }))
                    })
                    .unwrap_or_else(|| "—".into()),
            ),
        ]);
    }
    out.kv(&fields);
    if !candidates.is_empty() {
        out.table(
            &["candidate", "report picks", "share"],
            candidates
                .iter()
                .map(|candidate| {
                    let entry = report
                        .candidate_breakdown
                        .as_ref()
                        .and_then(|b| b.get(*candidate));
                    vec![
                        candidate.to_string(),
                        entry
                            .map(|b| thousands(b.routed_count))
                            .unwrap_or_else(|| "—".into()),
                        percent(entry.and_then(|b| b.routed_share)),
                    ]
                })
                .collect(),
        );
    }
    for warning in &report.warnings {
        out.line(format!("  ! {warning}"));
    }
}

fn decision_report(out: &Out, report: &EvalReport) {
    let Some(heads) = &report.heads else {
        return print_report(out, report);
    };
    out.line("\nDecision results");
    out.table(
        &[
            "question",
            "type",
            "report examples",
            "accuracy",
            "macro F1",
            "MAE",
        ],
        heads
            .iter()
            .filter_map(|(name, head)| {
                let head = head.as_ref()?;
                Some(vec![
                    name.clone(),
                    head.r#type.to_string(),
                    thousands(head.examples),
                    percent(head.accuracy),
                    number(head.macro_f1),
                    number(head.mae),
                ])
            })
            .collect(),
    );
    for warning in &report.warnings {
        out.line(format!("  ! {warning}"));
    }
}

#[derive(Serialize)]
struct DeploymentVersion {
    model: String,
    id: String,
    version: String,
    model_id: String,
    status: String,
    is_production: bool,
    created_at: String,
}

fn for_artifact(version: &ModelVersion, artifact: &str) -> bool {
    version
        .adapter
        .pointer("/source/artifact_id")
        .and_then(Value::as_str)
        == Some(artifact)
}

async fn known_versions(
    deploy: Deployments<'_>,
    workspace: &str,
    model: &str,
    artifact_version: &str,
) -> Result<Vec<ModelVersion>, SdkError> {
    let task = deploy.model(workspace, model).await?;
    let mut ids = BTreeSet::from([artifact_version]);
    if let Some(id) = &task.production_version_id {
        ids.insert(id);
    }
    let mut versions: Vec<ModelVersion> = Vec::new();
    for id in ids {
        match deploy.version(workspace, model, id).await {
            Ok(mut version) => {
                version.is_production |=
                    task.production_version_id.as_deref() == Some(version.id.as_str());
                if versions.iter().all(|other| other.id != version.id) {
                    versions.push(version);
                }
            }
            Err(SdkError::NotFound(_)) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(versions)
}

struct DeploymentLookup {
    scope: &'static str,
    checked: Vec<String>,
    versions: Vec<DeploymentVersion>,
    gaps: Vec<String>,
}

impl DeploymentLookup {
    fn new() -> Self {
        Self {
            scope: "unavailable",
            checked: Vec::new(),
            versions: Vec::new(),
            gaps: Vec::new(),
        }
    }
}

async fn lookup_deployments(
    ctx: &Ctx,
    client: &Client,
    run: &Run,
    mut models: Vec<String>,
    all_models: bool,
    lookup: &mut DeploymentLookup,
) -> CliResult {
    let Some(artifact) = &run.artifact_id else {
        lookup.scope = "no_artifact";
        return Ok(());
    };
    let (default_model, artifact_version) = artifact.rsplit_once('@').unwrap_or((&run.name, ""));
    let via_login = ctx.login_token()?.is_some();
    if all_models && via_login {
        lookup.gaps.push("Workspace-wide lookup requires a Cloud API key. With a login, check the default model or pass --model NAME.".into());
        return Ok(());
    }
    let deploy = if via_login {
        client.deployments_via_grad_server()
    } else {
        client.deployments()
    };
    let identity = deploy.credential().await?;
    if identity.workspace_id != run.workspace_id {
        lookup
            .gaps
            .push("The deployment credential is for a different workspace than this run.".into());
        return Ok(());
    }
    if all_models {
        models = deploy
            .list_models(&identity.workspace_id)
            .await?
            .into_iter()
            .map(|m| m.name)
            .collect();
    } else if models.is_empty() {
        models.push(default_model.to_string());
    }
    models.sort_unstable();
    models.dedup();
    if via_login {
        lookup.gaps.push("The login API checks the artifact's original version name and the current production version. Use a Cloud API key to discover additional versions or search all models.".into());
    }

    let mut pending = tokio::task::JoinSet::new();
    let mut models = models.into_iter();
    loop {
        while pending.len() < 8 {
            let Some(model) = models.next() else {
                break;
            };
            let client = client.clone();
            let workspace = identity.workspace_id.clone();
            let artifact_version = artifact_version.to_string();
            pending.spawn(async move {
                let result = if via_login {
                    known_versions(
                        client.deployments_via_grad_server(),
                        &workspace,
                        &model,
                        &artifact_version,
                    )
                    .await
                } else {
                    client.deployments().list_versions(&workspace, &model).await
                };
                (model, result)
            });
        }
        let Some(result) = pending.join_next().await else {
            break;
        };
        let (model, result) = result.map_err(|error| {
            CliError::general("deployment_lookup_interrupted", error.to_string())
        })?;
        match result {
            Ok(found) => {
                for version in found.into_iter().filter(|v| for_artifact(v, artifact)) {
                    lookup.versions.push(DeploymentVersion {
                        model: model.clone(),
                        id: version.id,
                        model_id: format!(
                            "{}/{}/{}",
                            identity.organization_slug, model, version.name
                        ),
                        version: version.name,
                        status: version.status,
                        is_production: version.is_production,
                        created_at: version.created_at,
                    });
                }
                lookup.checked.push(model);
            }
            Err(SdkError::NotFound(error))
                if matches!(
                    error.code.as_str(),
                    "not_found" | "task_not_found" | "model_not_found"
                ) =>
            {
                lookup.checked.push(model)
            }
            Err(error) => lookup
                .gaps
                .push(format!("Could not inspect model {model}: {error}")),
        }
    }
    lookup.scope = if via_login {
        "known_versions"
    } else if all_models {
        "workspace"
    } else {
        "named_models"
    };
    Ok(())
}

pub(super) async fn deployments(
    ctx: &Ctx,
    client: &Client,
    run: &Run,
    models: Vec<String>,
    all_models: bool,
) -> CliResult {
    let out = &ctx.out;
    let mut lookup = DeploymentLookup::new();
    if let Err(error) = lookup_deployments(ctx, client, run, models, all_models, &mut lookup).await
    {
        lookup.gaps.push(format!(
            "Cloud deployment lookup unavailable: {}",
            error.message
        ));
    }
    let DeploymentLookup {
        scope,
        mut checked,
        mut versions,
        gaps,
    } = lookup;

    checked.sort_unstable();
    versions.sort_by(|a, b| {
        a.model
            .cmp(&b.model)
            .then(b.created_at.cmp(&a.created_at))
            .then(a.version.cmp(&b.version))
    });
    out.kv(&[("run", run.id.clone()), ("artifact", opt(&run.artifact_id))]);
    match scope {
        "no_artifact" => out.line("This run has no released artifact."),
        "unavailable" => {}
        _ if versions.is_empty() && gaps.is_empty() => {
            out.line("No versions of this artifact were found in the models checked.")
        }
        _ if !versions.is_empty() => out.table(
            &["model", "version", "status", "production"],
            versions
                .iter()
                .map(|v| {
                    vec![
                        v.model.clone(),
                        v.version.clone(),
                        v.status.clone(),
                        if v.is_production { "yes" } else { "—" }.into(),
                    ]
                })
                .collect(),
        ),
        _ => {}
    }
    if scope == "named_models" {
        out.note(format!(
            "To check other models: grad runs deployments {} --all-models",
            run.id
        ));
    }
    for gap in &gaps {
        out.warn(gap);
    }
    out.done(&json!({"run_id": run.id, "artifact_id": run.artifact_id, "lookup_scope": scope, "complete": gaps.is_empty(), "models_checked": checked, "versions": versions}))
}
