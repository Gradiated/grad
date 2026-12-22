use super::Ctx;
use crate::{
    cli::ProjectsCmd,
    output::{CliError, CliResult},
    tui::inline::sanitize_inline_text,
};
use grad_sdk::projects::{Project, ProjectList};
use std::{env, fs, io::Write, path::Path};
use toml_edit::DocumentMut;

fn name(value: &str) -> CliResult<String> {
    let value = value.trim();
    if value.is_empty() || value.chars().count() > 200 || value.chars().any(char::is_control) {
        return Err(CliError::usage(
            "Expected a project name of 1–200 characters.",
        ));
    }
    Ok(value.into())
}

fn read(file: &Path, discover: bool) -> CliResult<Option<DocumentMut>> {
    if file.is_symlink() || (file.try_exists()? && !file.is_file()) {
        return Err(CliError::usage("grad.toml must be a regular file."));
    }
    if !file.try_exists()? {
        return Ok(None);
    }
    let invalid = || {
        if discover {
            Ok(None)
        } else {
            Err(CliError::usage(format!(
                "Invalid {}. Expected [project] with a name.",
                file.display()
            )))
        }
    };
    if file.metadata()?.len() > 65536 {
        return invalid();
    }
    let Ok(doc) = fs::read_to_string(file)?.parse::<DocumentMut>() else {
        return invalid();
    };
    if doc
        .get("project")
        .and_then(|p| p.get("name"))
        .and_then(|v| v.as_str())
        .is_none()
    {
        return invalid();
    }
    Ok(Some(doc))
}

pub fn selection(explicit: Option<String>, entry: Option<&Path>) -> CliResult<Option<String>> {
    if let Some(value) = explicit.or_else(|| {
        env::var("GRAD_PROJECT")
            .ok()
            .filter(|v| !v.trim().is_empty())
    }) {
        return name(&value).map(Some);
    }
    let start = match entry {
        Some(file) => file
            .canonicalize()?
            .parent()
            .ok_or_else(|| CliError::usage("Missing project directory."))?
            .to_owned(),
        None => env::current_dir()?,
    };
    for dir in start.ancestors() {
        if let Some(doc) = read(&dir.join("grad.toml"), true)? {
            return name(doc["project"]["name"].as_str().unwrap()).map(Some);
        }
        let git = dir.join(".git");
        if git.is_symlink() || git.try_exists()? {
            break;
        }
    }
    Ok(None)
}

fn link(project: &Project) -> CliResult {
    let file = Path::new("grad.toml");
    let existing = read(file, false)?;
    let replace = existing.is_some();
    let mut doc = existing.unwrap_or_default();
    if !replace {
        doc["project"] = toml_edit::table();
    }
    doc["project"]["name"] = toml_edit::value(&project.name);
    let mut tmp = tempfile::NamedTempFile::new_in(".")?;
    tmp.write_all(doc.to_string().as_bytes())?;
    if replace {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = file.metadata()?.permissions().mode() & 0o777;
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
    let [project] = index.projects.as_slice() else {
        return Err(CliError::usage(format!(
            "Project '{}' not found in this workspace. Check grad projects list or use grad projects create.",
            sanitize_inline_text(value)
        )));
    };
    Ok(project.clone())
}

pub async fn execute(ctx: &Ctx, action: ProjectsCmd) -> CliResult {
    let out = &ctx.out;
    if matches!(action, ProjectsCmd::Current) {
        let project = selection(None, None)?;
        out.line(sanitize_inline_text(
            project.as_deref().unwrap_or("No project configured."),
        ));
        return out.done(&serde_json::json!({"name":project}));
    }
    let client = ctx.client().await?;
    let api = client.projects();
    let (project, write) = match action {
        ProjectsCmd::List => {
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
            let project = resolve(&api.list_named(Some(&name(&value)?)).await?, &value)?;
            api.move_run(&run_id, &project.name).await?;
            out.line(format!(
                "Moved {} to {}",
                sanitize_inline_text(&run_id),
                sanitize_inline_text(&project.name)
            ));
            return out.done(&project);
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
