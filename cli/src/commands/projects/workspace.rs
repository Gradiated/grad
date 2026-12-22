use super::Ctx;
use crate::{
    cli::ProjectsCmd,
    output::{CliError, CliResult},
    tui::inline::sanitize_inline_text,
};
use grad_sdk::projects::{Project, ProjectList};
use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
};
use toml_edit::DocumentMut;

pub(super) fn name(value: &str) -> CliResult<String> {
    grad_core::validate_project_slug(value)
        .map(str::to_owned)
        .map_err(CliError::usage)
}

// Ignore unrelated broken TOML, but don't silently inherit a different
// project if a local project declaration is malformed.
fn declares_project(line: &str) -> bool {
    let line = line.trim_start();
    let key = line.trim_start_matches('[').trim_start();
    ["project", "'project'", "\"project\""]
        .iter()
        .any(|prefix| {
            key.strip_prefix(prefix).is_some_and(|rest| {
                rest.trim().is_empty() || rest.trim_start().starts_with([']', '.', '=', '#'])
            })
        })
}

pub(super) fn read(file: &Path, discover: bool) -> CliResult<Option<DocumentMut>> {
    let meta = match file.symlink_metadata() {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if discover && !meta.is_file() {
        return Ok(None);
    }
    if !meta.is_file() || meta.len() > 65536 {
        return Err(CliError::usage(
            "grad.toml must be a regular file up to 64 KiB.",
        ));
    }
    let invalid = || {
        CliError::usage(format!(
            "Invalid {}. Expected TOML with an optional [project] table and a string name.",
            file.display()
        ))
    };
    let text = fs::read_to_string(file)?;
    let doc = match text.parse::<DocumentMut>() {
        Ok(doc) => doc,
        Err(_) if discover && !text.lines().any(declares_project) => return Ok(None),
        Err(_) => return Err(invalid()),
    };
    let project = doc.get("project");
    if project.is_some_and(|p| !p.is_table_like()) {
        return Err(invalid());
    }
    match project.and_then(|p| p.get("name")) {
        Some(value) if !value.is_str() => Err(invalid()),
        None if discover => Ok(None),
        _ => Ok(Some(doc)),
    }
}

pub fn selection(explicit: Option<String>, entry: Option<&Path>) -> CliResult<Option<String>> {
    if let Some(value) = explicit {
        return name(&value).map(Some);
    }
    configured(entry)?.as_deref().map(name).transpose()
}

pub(super) fn environment_project() -> Option<String> {
    env::var("GRAD_PROJECT")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn configured(entry: Option<&Path>) -> CliResult<Option<String>> {
    if let Some(value) = environment_project() {
        return Ok(Some(value));
    }
    let start = match entry {
        // The link's directory selects the project, even for shared scripts.
        Some(file) => std::path::absolute(file)?
            .parent()
            .ok_or_else(|| CliError::usage("Missing project directory."))?
            .canonicalize()?,
        None => env::current_dir()?.canonicalize()?,
    };
    Ok(discover(&start, false)?.and_then(|(_, name)| name))
}

pub(super) fn discover(
    start: &Path,
    bindings: bool,
) -> CliResult<Option<(PathBuf, Option<String>)>> {
    let home = env::home_dir().map(|path| path.canonicalize().unwrap_or(path));
    for dir in start.ancestors() {
        #[cfg(unix)]
        if dir != start {
            use std::os::unix::fs::PermissionsExt;
            // A shared ancestor such as /tmp can contain another user's link.
            if dir.metadata()?.permissions().mode() & 0o002 != 0 {
                break;
            }
        }
        if bindings && dir.join(".grad/project.json").is_file() {
            return Ok(Some((dir.into(), None)));
        }
        let file = dir.join("grad.toml");
        match read(&file, true) {
            Ok(Some(doc)) => {
                let name = doc["project"]["name"].as_str().unwrap().trim().to_owned();
                return Ok(Some((dir.into(), Some(name))));
            }
            Ok(None) => {}
            Err(e) if e.code == "io_error" => {
                return Err(CliError::general(
                    "project_read_error",
                    format!(
                        "Cannot read {}. Set GRAD_PROJECT or pass --project to override discovery.",
                        sanitize_inline_text(&file.display().to_string())
                    ),
                ));
            }
            Err(e) => return Err(e),
        }
        let git = dir.join(".git");
        if home.as_deref() == Some(dir) || git.is_symlink() || git.try_exists()? {
            break;
        }
    }
    Ok(None)
}

pub(in crate::commands) fn launch(
    project: Option<String>,
    script: &Path,
) -> CliResult<(Option<PathBuf>, Option<String>)> {
    let working_dir = script
        .parent()
        .ok_or_else(|| CliError::usage("Missing project directory."))?
        .canonicalize()?;
    let override_name = project.or_else(environment_project);
    let discovered = match discover(&working_dir, true) {
        Ok(value) => value,
        Err(_) if override_name.is_some() => None,
        Err(error) => return Err(error),
    };
    let (root, configured) = match discovered {
        Some((dir, selected)) => (Some(dir), selected),
        None => (None, None),
    };
    Ok((
        root,
        override_name
            .or(configured)
            .as_deref()
            .map(name)
            .transpose()?,
    ))
}

pub fn listing_selection(ctx: &Ctx, explicit: Option<String>) -> CliResult<Option<String>> {
    if let Some(value) = explicit {
        return name(&value).map(Some);
    }
    current(ctx)
}

fn current(ctx: &Ctx) -> CliResult<Option<String>> {
    match configured(None) {
        Err(e) if e.code == "project_read_error" => {
            ctx.out
                .warn(format!("{} Stopping project discovery.", e.message));
            Ok(None)
        }
        result => result,
    }
}

pub async fn listing_project_id(
    ctx: &Ctx,
    c: &grad_sdk::Client,
    selected: Option<&str>,
    explicit: bool,
) -> CliResult<Option<String>> {
    let Some(name) = selected else {
        return Ok(None);
    };
    if !explicit && grad_core::validate_project_slug(name).is_err() {
        ctx.out.warn("The configured project is not a slug. Showing all runs. Check grad projects list and update GRAD_PROJECT or grad.toml.");
        return Ok(None);
    }
    let index = match c.projects().list_named(Some(name)).await {
        Ok(index) => index,
        Err(e) if !explicit && matches!(e.status(), 404 | 501) => {
            ctx.out
                .warn("This server does not support projects. Showing all runs.");
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    };
    match resolve(&index, name) {
        Ok(project) => Ok(Some(project.id)),
        Err(_) if !explicit => {
            ctx.out.warn(format!(
                "Project '{}' not found in this workspace. Showing all runs.",
                sanitize_inline_text(name)
            ));
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

fn link(project: &Project) -> CliResult {
    let file = Path::new("grad.toml");
    let existing = read(file, false)?;
    let replace = existing.is_some();
    let mut doc = existing.unwrap_or_default();
    if !doc.contains_key("project") {
        doc["project"] = toml_edit::table();
    }
    doc["project"]["name"] = toml_edit::value(&project.name);
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    if !replace {
        use std::os::unix::fs::PermissionsExt;
        // New links are shared like other checkout files, subject to umask.
        builder.permissions(fs::Permissions::from_mode(0o666));
    }
    let mut tmp = builder.tempfile_in(".")?;
    let contents = doc.to_string();
    if contents.len() > 65536 {
        return Err(CliError::usage("Linked grad.toml would exceed 64 KiB."));
    }
    tmp.write_all(contents.as_bytes())?;
    if replace {
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let original = file.metadata()?;
            if tmp.as_file().metadata()?.gid() != original.gid() {
                rustix::fs::fchown(
                    &tmp,
                    None,
                    Some(rustix::process::Gid::from_raw(original.gid())),
                )
                .map_err(io::Error::from)?;
            }
            let mode = original.permissions().mode() & 0o777;
            tmp.as_file()
                .set_permissions(fs::Permissions::from_mode(mode))?;
        }
        tmp.persist(file).map_err(|e| e.error)?;
    } else {
        tmp.persist_noclobber(file).map_err(|e| e.error)?;
    }
    Ok(())
}

pub fn resolve(index: &ProjectList, value: &str) -> CliResult<Project> {
    let project = index.projects.iter().find(|p| p.name == value);
    project.cloned().ok_or_else(|| CliError::usage(format!(
        "Project '{}' not found in this workspace. Check grad projects list or use grad projects create.",
        sanitize_inline_text(value)
    )))
}

pub async fn submission(
    ctx: &Ctx,
    client: &grad_sdk::Client,
    explicit: Option<String>,
    entry: Option<&Path>,
) -> CliResult<Option<String>> {
    let implicit = explicit.is_none();
    let Some(value) = selection(explicit, entry)? else {
        return Ok(None);
    };
    match client.projects().list_named(Some(&value)).await {
        Ok(index) => {
            resolve(&index, &value)?;
            // Request hashes include the spelling supplied by the caller.
            Ok(Some(value))
        }
        Err(e) if implicit && matches!(e.status(), 404 | 501) => {
            // A lookup can hit an older replica than the subsequent write.
            if env::var("GRAD_ALLOW_LEGACY_PROJECTS").as_deref() != Ok("1") {
                ctx.out.warn("Project lookup is unavailable. Keeping the selected project on submission. Only for a server known to predate projects, set GRAD_ALLOW_LEGACY_PROJECTS=1.");
                return Ok(Some(value));
            }
            ctx.out.warn("This server does not support projects. Ignoring the folder or environment selection.");
            Ok(None)
        }
        // A write-only token cannot list projects. Let the server validate the name on submission.
        Err(e) if e.status() == 403 => Ok(Some(value)),
        Err(e) => Err(e.into()),
    }
}

pub async fn execute(ctx: &Ctx, action: ProjectsCmd) -> CliResult {
    let out = &ctx.out;
    if matches!(action, ProjectsCmd::List { local: true }) {
        return super::local_list(ctx);
    }
    if matches!(action, ProjectsCmd::Current) {
        let project = current(ctx)?;
        out.line(sanitize_inline_text(
            project.as_deref().unwrap_or("No project configured."),
        ));
        return out.done(&serde_json::json!({"name":project}));
    }
    let client = ctx.client().await?;
    let api = client.projects();
    let (project, write) = match action {
        ProjectsCmd::List { .. } => {
            let index = api.list().await?;
            out.table(
                &["PROJECT", "ID"],
                index
                    .projects
                    .iter()
                    .map(|p| vec![sanitize_inline_text(&p.name), sanitize_inline_text(&p.id)])
                    .collect(),
            );
            return out.done(&index.projects);
        }
        ProjectsCmd::Create { name: value, link } => {
            if link {
                read(Path::new("grad.toml"), false)?;
            }
            (api.create(&name(&value)?).await?, link)
        }
        ProjectsCmd::Link { name: value } => (
            resolve(&api.list_named(Some(&name(&value)?)).await?, &value)?,
            true,
        ),
        ProjectsCmd::Move {
            run_id,
            name: value,
        } => {
            let moved = api.move_run(&run_id, &name(&value)?).await?;
            out.line(format!(
                "Moved {} to {}",
                sanitize_inline_text(&run_id),
                sanitize_inline_text(&moved.project)
            ));
            return out.done(&moved);
        }
        ProjectsCmd::Current => unreachable!(),
    };
    if write {
        link(&project).map_err(|e| {
            CliError::general(
                "project_link_failed",
                format!("Project exists, but could not link grad.toml: {}. Retry with grad projects link.", e.message),
            )
        })?;
        out.line(format!(
            "Linked grad.toml to {}",
            sanitize_inline_text(&project.name)
        ));
    } else {
        out.line(format!("Created {}", sanitize_inline_text(&project.name)));
    }
    out.done(&project)
}
