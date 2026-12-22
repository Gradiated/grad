//! Project selection and free, non-executing source checkout.
pub(crate) mod cache;
mod fork;
mod workspace;
pub(super) use workspace::launch;
pub use workspace::{execute, listing_project_id, listing_selection, selection, submission};
pub(super) mod repository;
use super::Ctx;
use crate::output::{CliError, CliResult};
pub use fork::fork;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn label(v: &Value) -> String {
    v.as_str()
        .map(|s| s.chars().filter(|c| !c.is_control()).collect())
        .unwrap_or_else(|| {
            if v.is_null() {
                "—".into()
            } else {
                v.to_string()
            }
        })
}
fn items(v: &Value) -> CliResult<Vec<Value>> {
    v["data"]
        .as_array()
        .cloned()
        .ok_or_else(|| CliError::usage("Missing project data. Check your Grad server version."))
}
fn state(root: &Path) -> CliResult<PathBuf> {
    let d = root.join(".grad");
    if d.is_symlink() {
        return Err(CliError::usage("Refusing to follow a .grad symlink."));
    }
    fs::create_dir_all(&d)?;
    let ignore = d.join(".gitignore");
    if !ignore.try_exists()? {
        use std::io::Write;
        fs::File::create_new(ignore)?.write_all(b"*\n")?;
    }
    Ok(d)
}
fn save_new(path: &Path, v: &Value) -> CliResult {
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    serde_json::to_writer(&mut tmp, v).map_err(|_| CliError::usage("Invalid project metadata."))?;
    tmp.persist_noclobber(path).map_err(|e| e.error)?;
    Ok(())
}
pub(super) fn source(root: &Path, origin: &str, revision: &str) -> CliResult {
    save_new(
        &state(root)?.join("source.json"),
        &json!({"origin":origin,"revision":revision}),
    )
}
fn read(name: &str) -> CliResult<Option<Value>> {
    let dir = repository::here()?.join(".grad");
    let file = dir.join(name);
    if dir.is_symlink() || file.is_symlink() {
        return Err(CliError::usage("Refusing to read a linked .grad path."));
    }
    if !file.try_exists()? {
        return Ok(None);
    }
    serde_json::from_slice(&fs::read(file)?)
        .map(Some)
        .map_err(|_| CliError::usage(format!("Invalid .grad/{name}")))
}
async fn scoped(ctx: &Ctx, v: &Value) -> CliResult {
    let c = ctx.client().await?;
    if v["base_url"].as_str().map(|s| s.trim_end_matches('/'))
        != Some(c.base_url().trim_end_matches('/'))
        || v["workspace_id"] != c.whoami().await?.workspace_id
    {
        return Err(CliError::usage(
            "Different workspace or server. Switch profile or run grad unlink.",
        ));
    }
    Ok(())
}
async fn record_selection(ctx: &Ctx, project: Option<String>, offline: bool) -> CliResult<String> {
    if let Some(target) = project.or_else(workspace::environment_project) {
        return workspace::name(&target);
    }
    if let Some(link) = read("project.json")? {
        scoped(ctx, &link).await?;
        return link["project_id"]
            .as_str()
            .map(String::from)
            .ok_or_else(|| CliError::usage("Invalid project association."));
    }
    if offline && repository::here()?.join("runs").is_dir() {
        return Ok(".".into());
    }
    if let Some(name) = selection(None, None)? {
        return Ok(name);
    }
    let index = ctx.client().await?.projects().list().await?;
    match index.projects.as_slice() {
        [one] => Ok(one.id.clone()),
        _ => Err(CliError::usage("Select a project with --project NAME.")),
    }
}
fn directory_slug(dir: &Path) -> String {
    let name = dir.file_name().unwrap_or_default().to_string_lossy();
    let mut slug = name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-")
        .to_ascii_lowercase();
    slug.truncate(200);
    if slug.is_empty() {
        return "training".into();
    }
    slug.trim_end_matches('-').into()
}

pub async fn link(ctx: &Ctx, project: Option<String>) -> CliResult {
    if read("project.json")?.is_some() {
        return Err(CliError::usage("Already linked. Use grad unlink first."));
    }
    let c = ctx.client().await?;
    let ws = c.whoami().await?.workspace_id;
    let dir = repository::here()?;
    let slug = match project.or_else(workspace::environment_project) {
        Some(value) => workspace::name(&value)?,
        None => repository::name()?.unwrap_or_else(|| directory_slug(&dir)),
    };
    let index = c.projects().list_named(Some(&slug)).await?;
    let p = if index.projects.is_empty() {
        c.projects().create(&slug).await?
    } else {
        workspace::resolve(&index, &slug)?
    };
    let value = json!({"workspace_id":ws,"base_url":c.base_url().trim_end_matches('/'),"project_id":p.id,"name":p.name});
    repository::init(&dir, &p.name)?;
    save_new(&state(&dir)?.join("project.json"), &value)?;
    ctx.out
        .line(format!("Linked project {}", label(&value["name"])));
    ctx.out.done(&value)
}
pub fn unlink(ctx: &Ctx) -> CliResult {
    let dir = repository::here()?.join(".grad");
    let file = dir.join("project.json");
    if dir.is_symlink() {
        return Err(CliError::usage("Refusing to follow a .grad symlink."));
    }
    if file.try_exists()? || file.is_symlink() {
        fs::remove_file(file)?;
    }
    ctx.out.line("Unlinked this directory.");
    ctx.out.done(&json!({"linked":false}))
}
fn local_list(ctx: &Ctx) -> CliResult {
    let rows = repository::discover()?;
    ctx.out.table(
        &["PROJECT", "DIRECTORY", "RUNS"],
        rows.iter()
            .map(|p| {
                vec![
                    label(&p["name"]),
                    label(&p["directory"]),
                    label(&p["run_count"]),
                ]
            })
            .collect(),
    );
    ctx.out.line(format!("{} projects", rows.len()));
    ctx.out.done(&json!({"data":rows}))
}
fn valid(part: &str) -> bool {
    !part.is_empty()
        && part.len() <= 128
        && part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
        && !part.starts_with('.')
}
async fn public(ctx: &Ctx, path: &str) -> CliResult<Value> {
    let client = ctx.client_sync()?;
    let url = format!("{}/v1/{path}", client.base_url().trim_end_matches('/'));
    let err = |_: reqwest::Error| {
        CliError::usage("Public project or publication unavailable. Check the server and link.")
    };
    let mut r = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(err)?
        .get(url)
        .send()
        .await
        .map_err(err)?
        .error_for_status()
        .map_err(err)?;
    let mut bytes = Vec::new();
    while let Some(chunk) = r.chunk().await.map_err(err)? {
        if bytes.len() + chunk.len() > 8 * 1024 * 1024 {
            return Err(CliError::usage("Publication exceeds 8 MB."));
        }
        bytes.extend(chunk);
    }
    serde_json::from_slice(&bytes).map_err(|_| CliError::usage("Invalid publication."))
}
pub async fn data(ctx: &Ctx, target: &str) -> CliResult<Vec<Value>> {
    if target == "." {
        return repository::records(&repository::here()?);
    }
    if let Some((owner, project)) = target.split_once('/') {
        if !valid(owner) || !valid(project) {
            return Err(CliError::usage("Expected workspace/project."));
        }
        let mut runs = Vec::<Value>::new();
        for p in items(&public(ctx, &format!("public-projects/{target}")).await?)? {
            for run in p["runs"].as_array().into_iter().flatten() {
                let i = runs
                    .iter()
                    .position(|v| v["id"] == run["id"])
                    .unwrap_or_else(|| {
                        runs.push(run.clone());
                        runs.len() - 1
                    });
                if let Some(cp) = run["checkpoint"].as_object() {
                    let mut cp = Value::Object(cp.clone());
                    cp["publication_id"] = p["id"].clone();
                    if !runs[i]["checkpoints"].is_array() {
                        runs[i]["checkpoints"] = json!([]);
                    }
                    runs[i]["checkpoints"].as_array_mut().unwrap().push(cp);
                }
            }
        }
        Ok(runs)
    } else {
        items(&ctx.client().await?.project_runs(target, None).await?)
    }
}
fn scores(run: &Value) -> Vec<f64> {
    run["metrics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|row| {
            ["reward", "mean_reward"]
                .into_iter()
                .find_map(|k| row["metrics"][k].as_f64())
        })
        .collect()
}
pub fn display(ctx: &Ctx, runs: Vec<Value>) -> CliResult {
    let rows = runs
        .iter()
        .map(|r| {
            let values = scores(r);
            let spark = values
                .iter()
                .rev()
                .take(24)
                .rev()
                .map(|v| {
                    ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█']
                        [(v.clamp(0., 1.) * 7.).round() as usize]
                })
                .collect();
            vec![
                label(&r["id"]),
                label(&r["name"]),
                label(&r["model"]),
                label(&r["step"]),
                label(&r["status"]),
                values
                    .last()
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "—".into()),
                spark,
            ]
        })
        .collect();
    ctx.out.table(
        &["ID", "RUN", "MODEL", "STEP", "STATUS", "REWARD", "HISTORY"],
        rows,
    );
    if runs.is_empty() {
        ctx.out.line("No runs available.")
    }
    ctx.out.done(&json!({"data":runs}))
}
fn resolve<'a>(runs: &'a [Value], name: &str) -> CliResult<&'a Value> {
    if let Some(row) = runs.iter().find(|r| r["id"] == name) {
        return Ok(row);
    }
    let mut choices = runs
        .iter()
        .filter(|r| r["name"] == name || r["record"] == name);
    let r = choices
        .next()
        .ok_or_else(|| CliError::usage("Run unavailable. Check grad runs list."))?;
    if choices.next().is_some() {
        return Err(CliError::usage("Ambiguous run name. Select a run ID."));
    }
    Ok(r)
}

fn check_source_path(name: &str) -> CliResult {
    if name.len() > 256
        || !name.split('/').all(|s| valid(s) && !s.ends_with('.'))
        || ![".py", ".jsonl", ".md", ".txt", ".json", ".toml", ".lock"]
            .iter()
            .any(|ext| name.ends_with(ext))
    {
        return Err(CliError::usage("Invalid project source path."));
    }
    Ok(())
}

fn checkout(root: &Path, files: &Value) -> CliResult {
    let files = files
        .as_object()
        .filter(|v| v.keys().any(|name| name.ends_with(".py")) && v.len() <= 256)
        .ok_or_else(|| CliError::usage("No runnable source in this publication."))?;
    for (name, content) in files {
        check_source_path(name)?;
        let path = root.join(name);
        fs::create_dir_all(path.parent().unwrap())?;
        use std::io::Write;
        fs::File::create_new(path)?.write_all(
            content
                .as_str()
                .ok_or_else(|| CliError::usage("Expected a text file."))?
                .as_bytes(),
        )?;
    }
    Ok(())
}
pub async fn compare(
    ctx: &Ctx,
    names: Vec<String>,
    project: Option<String>,
    web: bool,
) -> CliResult {
    let git_only = !names.is_empty() && names.iter().all(|n| n.contains(':'));
    let target = if git_only {
        ".".into()
    } else {
        record_selection(ctx, project, true).await?
    };
    let data = if git_only {
        vec![]
    } else {
        data(ctx, &target).await?
    };
    let rows = if names.is_empty() {
        let latest =
            read("latest.json")?.ok_or_else(|| CliError::usage("Select at least two runs."))?;
        scoped(ctx, &latest).await?;
        let child = resolve(
            &data,
            latest["child"]
                .as_str()
                .ok_or_else(|| CliError::usage("No latest fork."))?,
        )?;
        let parent = if let Some(id) = child["parent_publication"].as_str().filter(|id| valid(id)) {
            public(ctx, &format!("publications/{id}")).await?["runs"][0].take()
        } else if let Some(p) = child["parent_project_id"].as_str() {
            ctx.client()
                .await?
                .project_runs(p, child["parent_id"].as_str())
                .await?["data"][0]
                .take()
        } else {
            return Err(CliError::usage("Parent unavailable or revoked."));
        };
        if parent["id"] != child["parent_id"] {
            return Err(CliError::usage("Parent unavailable."));
        }
        vec![parent, child.clone()]
    } else {
        if names.len() < 2 {
            return Err(CliError::usage("Choose at least two runs."));
        }
        names
            .iter()
            .map(|s| match s.split_once(':') {
                Some((reference, name)) => cache::historic(reference, name),
                None => resolve(&data, s).cloned(),
            })
            .collect::<CliResult<Vec<_>>>()?
    };
    if web {
        let mut url = ctx
            .client()
            .await?
            .whoami()
            .await?
            .console_url
            .and_then(|u| url::Url::parse(&u).ok())
            .filter(|u| matches!(u.scheme(), "https" | "http"))
            .ok_or_else(|| CliError::usage("No console URL configured."))?;
        url.set_path("/training/projects");
        url.set_query(None);
        url.query_pairs_mut()
            .append_pair("project", &target)
            .append_pair(
                "compare",
                &rows
                    .iter()
                    .map(|r| label(&r["id"]))
                    .collect::<Vec<_>>()
                    .join(","),
            );
        super::ui::open_browser(url.as_str()).map_err(CliError::usage)?;
    }
    let baseline = &rows[0];
    for other in &rows[1..] {
        ctx.out.line(format!(
            "{} → {}",
            label(&baseline["name"]),
            label(&other["name"])
        ));
        let mut table = vec![];
        for key in [
            "group_size",
            "max_tokens",
            "seed",
            "steps",
            "reward",
            "loss",
            "correct_tokens",
            "incorrect_tokens",
            "cost_usd",
        ] {
            let value = |r: &Value| {
                if key == "cost_usd" {
                    r[key].as_f64()
                } else if key == "reward" {
                    scores(r).last().copied()
                } else {
                    r["launch"]["settings"][key].as_f64().or_else(|| {
                        r["metrics"]
                            .as_array()?
                            .iter()
                            .rev()
                            .find_map(|p| p["metrics"][key].as_f64())
                    })
                }
            };
            let (a, b) = (value(baseline), value(other));
            if a.is_none() && b.is_none() {
                continue;
            }
            let fmt = |v: Option<f64>| v.map(|n| format!("{n:.4}")).unwrap_or_else(|| "—".into());
            table.push(vec![
                key.to_string(),
                fmt(a),
                fmt(b),
                a.zip(b)
                    .map(|(x, y)| format!("{:+.4}", y - x))
                    .unwrap_or_else(|| "—".into()),
            ]);
        }
        ctx.out.table(&["MEASURE", "BASELINE", "OTHER", "Δ"], table);
        if baseline["step"] != other["step"] {
            ctx.out
                .line("Different final steps. Values are the last observations.");
        }
    }
    display(ctx, rows)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn directory_names_become_project_slugs() {
        assert_eq!(
            directory_slug(Path::new("Reasoning__Experiments 2")),
            "reasoning-experiments-2"
        );
        assert_eq!(directory_slug(Path::new("---")), "training");
        let long = format!("{} extra", "a".repeat(199));
        assert_eq!(directory_slug(Path::new(&long)), "a".repeat(199));
    }

    #[test]
    fn only_explicit_project_files() {
        for name in [
            "../bad.py",
            "/tmp/x.py",
            ".git/config",
            ".grad/project.json",
            "x\\y.py",
            "a/.env",
            "a/../b.py",
            "a:secret.py",
        ] {
            let d = tempfile::tempdir().unwrap();
            assert!(checkout(d.path(), &json!({"train.py":"",name:"bad"})).is_err());
        }
    }
    #[test]
    fn duplicate_names_require_ids() {
        let rows = [
            json!({"name":"run","id":"a"}),
            json!({"name":"run","id":"b"}),
        ];
        assert!(resolve(&rows, "run").is_err());
        assert_eq!(resolve(&rows, "b").unwrap()["id"], "b");
    }
}
