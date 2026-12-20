//! Project selection and free, non-executing source checkout.
pub(crate) mod cache;
pub(super) mod repository;
use super::{library, Ctx};
use crate::{
    cli::LibraryPull,
    output::{CliError, CliResult},
};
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
pub async fn selection(ctx: &Ctx, project: Option<String>) -> CliResult<Option<String>> {
    if let Some(target) = project.or_else(|| std::env::var("GRAD_PROJECT").ok()) {
        return Ok(Some(target));
    }
    if let Some(link) = read("project.json")? {
        scoped(ctx, &link).await?;
        return link["project_id"]
            .as_str()
            .map(|s| Some(s.into()))
            .ok_or_else(|| CliError::usage("Invalid project association."));
    }
    if repository::name()?.is_some() || repository::here()?.join("runs").is_dir() {
        return Ok(Some(".".into()));
    }
    Ok(None)
}
pub async fn link(ctx: &Ctx, project: Option<String>) -> CliResult {
    if read("project.json")?.is_some() {
        return Err(CliError::usage("Already linked. Use grad unlink first."));
    }
    let c = ctx.client().await?;
    let ws = c.whoami().await?.workspace_id;
    let dir = repository::here()?;
    let slug = project
        .or_else(|| std::env::var("GRAD_PROJECT").ok())
        .or(repository::name()?)
        .unwrap_or_else(|| {
            std::env::current_dir()
                .ok()
                .and_then(|d| d.file_name().map(|s| s.to_string_lossy().to_lowercase()))
                .unwrap_or_default()
        });
    let p = match items(&c.projects().await?)?
        .into_iter()
        .find(|p| p["slug"] == slug || p["id"] == slug)
    {
        Some(p) => p,
        None => c.create_project(&slug).await?,
    };
    let value = json!({"workspace_id":ws,"base_url":c.base_url().trim_end_matches('/'),"project_id":p["id"],"slug":p["slug"]});
    repository::init(&dir, &label(&p["slug"]))?;
    save_new(&state(&dir)?.join("project.json"), &value)?;
    ctx.out
        .line(format!("Linked project {}", label(&p["slug"])));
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
pub async fn list(ctx: &Ctx, workspace: bool) -> CliResult {
    if !workspace {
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
        return ctx.out.done(&json!({"data":rows}));
    }
    let value = ctx.client().await?.projects().await?;
    ctx.out.table(
        &["PROJECT", "RUNS", "ACTIVE", "SOURCE"],
        items(&value)?
            .iter()
            .map(|p| {
                vec![
                    label(&p["slug"]),
                    label(&p["run_count"]),
                    label(&p["active"]),
                    label(&p["origin"]),
                ]
            })
            .collect(),
    );
    ctx.out.done(&value)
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
pub async fn fork(ctx: &Ctx, a: LibraryPull, run: Option<String>, step: Option<u32>) -> CliResult {
    if a.name == "." {
        if a.library.source.is_some() {
            return Err(CliError::usage(
                "Run records use the current project. Omit --source.",
            ));
        }
        let name = run.ok_or_else(|| CliError::usage("Use grad fork . --run NAME [--step N]."))?;
        let (r, metadata) = repository::from_record(&name, step)?;
        let origin = format!("run/{}", label(&r["id"]));
        return materialize(ctx, a.out, &origin, r, None, metadata);
    }
    let url = url::Url::parse(&a.name).ok();
    let from_link = url.is_some();
    if run.is_some() && step.is_none() {
        return Err(CliError::usage(
            "Choose a checkpoint with --step when using --run.",
        ));
    }
    let mut origin = a.name.clone();
    if url.is_none()
        && run.is_none()
        && step.is_none()
        && (a.name.starts_with("openfrontier/")
            || a.name.starts_with("grad/")
            || !a.name.contains('/'))
    {
        return library::pull(ctx, library::Resource::Paper, a);
    }
    if a.library.source.is_some() {
        return Err(CliError::usage("Use --source for a base checkout only."));
    }
    let client = ctx.client_sync()?;
    let base = client.base_url().trim_end_matches('/');
    let mut link = None;
    let mut publication = None;
    let mut selected = None;
    if let Some(url) = url {
        let id = url
            .path_segments()
            .and_then(|mut s| s.next_back())
            .unwrap_or_default();
        if !matches!(url.scheme(), "https" | "http")
            || !id.starts_with("pub_")
            || !valid(id)
            || run.is_some()
        {
            return Err(CliError::usage("Expected a Grad publication URL."));
        }
        publication = Some(id.to_owned());
        origin = "publication".to_owned();
    } else {
        let runs = data(ctx, &a.name).await?;
        let r = if let Some(name) = run {
            resolve(&runs, &name)?
        } else {
            runs.iter()
                .find(|r| r["checkpoints"].as_array().is_some_and(|c| !c.is_empty()))
                .ok_or_else(|| CliError::usage("No published source available."))?
        };
        let cps = r["checkpoints"].as_array().cloned().unwrap_or_default();
        let available: Vec<_> = cps.iter().filter(|c| c["can_restore"] != false).collect();
        let cp = available
            .iter()
            .find(|c| step.is_none_or(|s| c["step"] == s))
            .ok_or_else(|| {
                CliError::usage(format!(
                    "Checkpoint unavailable. Retained steps: {}",
                    available
                        .iter()
                        .map(|c| label(&c["step"]))
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?;
        if let Some(id) = cp["publication_id"].as_str() {
            publication = Some(id.to_owned())
        } else {
            let c = ctx.client().await?;
            let detail = c.project_runs(&a.name, r["id"].as_str()).await?;
            let mut item = detail["data"][0].clone();
            item["source"] = item["launch"].take();
            for key in ["driver", "cursor"] {
                item["source"][key] = cp["metadata"][key].clone();
            }
            item["checkpoint"] = (*cp).clone();
            link = Some(
                json!({"base_url":base,"workspace_id":c.whoami().await?.workspace_id,"project_id":r["project_id"],"slug":a.name}),
            );
            selected = Some(item);
        }
    }
    let r = if let Some(id) = &publication {
        if !valid(id) {
            return Err(CliError::usage("Invalid publication."));
        }
        public(ctx, &format!("publications/{id}?source=true")).await?["runs"][0].take()
    } else {
        selected.unwrap()
    };
    if step.is_some_and(|s| r["checkpoint"]["step"] != s) {
        return Err(CliError::usage("This link does not authorize that step."));
    }
    let metadata = (step.is_some() || from_link).then(|| {
        let src = &r["source"];
        json!({"base_url":base,"workspace_id":link.as_ref().map(|v|&v["workspace_id"]),"publication_id":publication,"parent_id":r["id"],"checkpoint_id":r["checkpoint"]["id"],"step":r["checkpoint"]["step"],"metrics":r["metrics"],"settings":src["settings"],"variant":src["variant"],"cursor":src["cursor"],"driver":src["driver"]})
    });
    materialize(ctx, a.out, &origin, r, link, metadata)
}

fn materialize(
    ctx: &Ctx,
    out: Option<PathBuf>,
    origin: &str,
    mut r: Value,
    link: Option<Value>,
    metadata: Option<Value>,
) -> CliResult {
    let src = r["source"].take();
    let name = src["settings"]["name"]
        .as_str()
        .filter(|s| valid(s))
        .unwrap_or("project");
    let dest = out.unwrap_or_else(|| PathBuf::from(name));
    if dest.try_exists()? || dest.is_symlink() {
        return Err(CliError::usage(
            "Destination exists. Choose a new --out directory.",
        ));
    }
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temp = tempfile::tempdir_in(parent)?;
    let root = temp.path().join("checkout");
    checkout(&root, &src["files"])?;
    let script = src["script"].as_str().unwrap_or("train.py");
    if !script.ends_with(".py") || script.starts_with('-') || src["files"].get(script).is_none() {
        return Err(CliError::usage("The captured entrypoint is unavailable."));
    }
    source(&root, origin, src["revision"].as_str().unwrap_or_default())?;
    if let Some(v) = &link {
        save_new(&root.join(".grad/project.json"), v)?;
    }
    if let Some(metadata) = metadata {
        save_new(&root.join(".grad/fork.json"), &metadata)?;
        ctx.out.line(format!(
            "Checkpoint   {} · step {}",
            label(&r["id"]),
            label(&r["checkpoint"]["step"])
        ));
    }
    fs::rename(root, &dest)?;
    let check = if src["driver"].is_string() {
        " --check"
    } else {
        ""
    };
    ctx.out.line(format!("Source       {}\nDataset      {}\nDestination  {}\nReview the code before running it.\n  cd {}\n  grad run {}{check}",label(&src["revision"]),label(&src["settings"]["dataset"]),dest.display(),super::deploy::shell_quote(&dest.to_string_lossy()),script));
    ctx.out
        .done(&json!({"path":dest,"parent":r["id"],"step":r["checkpoint"]["step"]}))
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
        selection(ctx, project)
            .await?
            .unwrap_or_else(|| "default".into())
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
