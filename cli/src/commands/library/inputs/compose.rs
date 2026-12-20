//! Collect local Compose dependencies without executing Docker during --plan.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use super::{checked_target, walk_error, CliError, CliResult, Inputs, Kind, Tree};
use serde_norway::Value;

struct Project<'a> {
    root: &'a Path,
    suite: &'a Path,
    boundary: PathBuf,
    vars: BTreeMap<String, String>,
}

impl Inputs {
    pub(super) fn compose(&mut self, manifest: &Path, suite: &Path) -> CliResult<()> {
        let root = manifest.parent().unwrap();
        let boundary = root.canonicalize()?;
        let mut project = Project {
            root,
            suite,
            boundary,
            vars: BTreeMap::new(),
        };
        let env = root.join(".env");
        if env.is_file() {
            let path = compose_input(suite, root, &env)?;
            self.file(path.clone());
            // Read project defaults without changing this process's environment.
            project.vars = dotenvy::from_path_iter(path)
                .map_err(|_| CliError::usage("Cannot read Compose .env"))?
                .collect::<Result<_, _>>()
                .map_err(|_| CliError::usage("Invalid project .env for Compose"))?;
        }
        let mut pending = vec![(manifest.to_owned(), None::<String>)];
        let mut seen = BTreeSet::new();
        while let Some((path, selected)) = pending.pop() {
            if !seen.insert((path.clone(), selected.clone())) {
                continue;
            }
            if !path.is_file() {
                return Err(CliError::usage("Expected a regular Compose manifest"));
            }
            let dir = path.parent().unwrap();
            let mut doc: Value = serde_norway::from_str(&fs::read_to_string(&path)?)
                .map_err(|e| CliError::usage(format!("{}: {e}", path.display())))?;
            doc.apply_merge()
                .map_err(|e| CliError::usage(format!("{}: {e}", path.display())))?;
            self.file(path.clone());
            if let Some(includes) = doc["include"].as_sequence() {
                for include in includes {
                    let files = include.get("path").unwrap_or(include);
                    for file in entries(files).iter().filter_map(Value::as_str) {
                        pending.push((project.import(dir, file)?, None));
                    }
                }
            }
            let services = doc["services"]
                .as_mapping()
                .ok_or_else(|| CliError::usage("Missing Compose services"))?;
            if let Some(name) = &selected {
                if !services.contains_key(name.as_str()) {
                    return Err(CliError::usage("Missing inherited Compose service"));
                }
            }
            for (name, service) in services {
                if selected.is_some() && selected.as_deref() != name.as_str() {
                    continue;
                }
                if let Some(base) = service.get("extends") {
                    let file = match base["file"].as_str() {
                        Some(file) => project.import(dir, file)?,
                        None => path.clone(),
                    };
                    let service = base
                        .as_str()
                        .or_else(|| base["service"].as_str())
                        .ok_or_else(|| CliError::usage("Missing extends.service"))?;
                    pending.push((file, Some(service.to_owned())));
                }
                project.service(self, dir, service)?;
            }
            for key in ["configs", "secrets"] {
                if let Some(items) = doc[key].as_mapping() {
                    for item in items.values() {
                        if let Some(name) = item["file"].as_str() {
                            project.file(self, dir, name, true)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn compose_bind(
        &mut self,
        project: &Path,
        source: &str,
        boundary: &Path,
        create: bool,
    ) -> CliResult<()> {
        // Keep the logical name used by grad.lock, including aliases, without
        // inserting a spurious "./" for a mount of the entire project.
        let mut root = project.to_owned();
        for part in Path::new(source).components() {
            match part {
                std::path::Component::Normal(name) => root.push(name),
                std::path::Component::CurDir => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "Use a relative Compose mount inside the project: {source}"
                    )));
                }
            }
        }
        // Short syntax creates absent host directories at launch. Check
        // every existing parent, without creating anything while planning.
        if create && !root.try_exists()? {
            let mut parent = root.as_path();
            while !parent.try_exists()? && !parent.is_symlink() {
                parent = parent
                    .parent()
                    .ok_or_else(|| CliError::usage("Invalid bind source"))?;
            }
            checked_target(parent, boundary)?;
            if !parent.is_dir() {
                return Err(CliError::usage("Compose bind parent must be a directory"));
            }
            return Ok(());
        }
        checked_target(&root, boundary)?;
        if !root.is_dir() {
            self.file(root);
            return Ok(());
        }
        if root != project && root.is_symlink() {
            if root.canonicalize()? == boundary {
                return Err(CliError::usage(format!(
                    "Recursive Compose mount {}",
                    root.display()
                )));
            }
            self.0.insert(root.clone(), Kind::Link);
        }
        // Docker resolves the bind source, then exposes its entire tree.
        // Nested links are visible as links inside the container, not as the
        // contents of their targets on the host (e.g. .venv/bin/python).
        for entry in walkdir::WalkDir::new(&root).min_depth(1) {
            let entry = entry.map_err(walk_error)?;
            if entry.path_is_symlink() {
                self.0.entry(entry.into_path()).or_insert(Kind::Link);
            } else if !entry.file_type().is_dir() {
                self.file(entry.into_path());
            }
        }
        Ok(())
    }
}

fn entries(value: &Value) -> &[Value] {
    value
        .as_sequence()
        .map(Vec::as_slice)
        .unwrap_or(std::slice::from_ref(value))
}

impl Project<'_> {
    fn import(&self, dir: &Path, name: &str) -> CliResult<PathBuf> {
        let path = dir.join(self.expand(name)?);
        checked_target(&path, &self.boundary).map_err(|_| {
            CliError::usage(format!(
                "Expected local Compose import {name} inside the project"
            ))
        })?;
        compose_input(self.suite, self.root, &path)
    }

    fn file(&self, inputs: &mut Inputs, dir: &Path, name: &str, required: bool) -> CliResult<()> {
        let path = dir.join(self.expand(name)?);
        if required || path.try_exists()? {
            let input = self.input(&path, name)?;
            if !input.is_file() {
                return Err(CliError::usage(format!(
                    "Expected a regular Compose file for {name}"
                )));
            }
            inputs.file(input);
        }
        Ok(())
    }

    // Keep expanded values out of diagnostics, including missing paths.
    fn input(&self, path: &Path, expression: &str) -> CliResult<PathBuf> {
        compose_input(self.suite, self.root, path).map_err(|err| {
            if expression.contains('$') {
                CliError::usage(format!(
                    "Cannot resolve Compose input {expression} inside the task suite"
                ))
            } else {
                err
            }
        })
    }

    fn service(&self, inputs: &mut Inputs, dir: &Path, service: &Value) -> CliResult<()> {
        for key in ["env_file", "label_file"] {
            if let Some(value) = service.get(key) {
                for entry in entries(value) {
                    if let Some(name) = entry.as_str().or_else(|| entry["path"].as_str()) {
                        self.file(
                            inputs,
                            dir,
                            name,
                            entry["required"].as_bool().unwrap_or(true),
                        )?;
                    }
                }
            }
        }
        if let Some(build) = service.get("build") {
            self.build(inputs, dir, build)?;
        }
        if let Some(mounts) = service["volumes"].as_sequence() {
            for mount in mounts {
                let source = if let Some(short) = mount.as_str() {
                    short
                        .split_once(':')
                        .map(|(src, _)| src.trim())
                        .filter(|src| src.starts_with('.') || src.starts_with('/'))
                } else if mount["type"].as_str() == Some("bind") {
                    mount["source"].as_str()
                } else {
                    None
                };
                if let Some(source) = source {
                    if source.contains('$') {
                        return Err(CliError::usage(
                            "The sandbox requires literal relative Compose bind sources",
                        ));
                    }
                    let create = mount["bind"]["create_host_path"]
                        .as_bool()
                        .unwrap_or(mount.as_str().is_some());
                    inputs.compose_bind(dir, source, &self.boundary, create)?;
                }
            }
        }
        Ok(())
    }

    fn build(&self, inputs: &mut Inputs, dir: &Path, build: &Value) -> CliResult<()> {
        let context = build
            .as_str()
            .or_else(|| build["context"].as_str())
            .unwrap_or(".");
        let location = build_path(dir, &self.expand(context)?)?;
        let root = self.input(&location, context)?;
        let mut ignore = root.join(".dockerignore");
        if build.get("dockerfile_inline").is_none() {
            let explicit = build["dockerfile"].as_str();
            let name = explicit.unwrap_or("Dockerfile");
            let mut recipe = build_path(&location, &self.expand(name)?)?;
            if explicit.is_none() && !recipe.is_file() {
                recipe = location.join("dockerfile");
            }
            if explicit.is_some() || recipe.is_file() {
                let input = self.input(&recipe, name)?;
                if !input.is_file() {
                    return Err(CliError::usage(format!(
                        "Expected a regular Dockerfile for {name}"
                    )));
                }
                inputs.file(input);
                // The selected recipe can be outside the context. Its rules
                // replace the context rules for this service only.
                let mut specific = recipe.into_os_string();
                specific.push(".dockerignore");
                let specific = PathBuf::from(specific);
                if specific.is_file() {
                    ignore = specific;
                }
            }
        }
        if ignore.is_file() {
            ignore = self.input(&ignore, context)?;
            inputs.file(ignore.clone());
        }
        inputs.tree(&root, Tree::ComposeBuild(&ignore))
    }

    fn expand(&self, value: &str) -> CliResult<String> {
        let mut rest = value;
        let mut result = String::new();
        while let Some((literal, suffix)) = rest.split_once('$') {
            result.push_str(literal);
            if let Some(tail) = suffix.strip_prefix('$') {
                result.push('$');
                rest = tail;
                continue;
            }
            let braced = suffix.starts_with('{');
            let expression = if braced { &suffix[1..] } else { suffix };
            let end = expression
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .unwrap_or(expression.len());
            let name = &expression[..end];
            if name.is_empty() {
                return Err(CliError::usage("Invalid Compose path variable"));
            }
            rest = &expression[end..];
            let mut var = std::env::var(name)
                .ok()
                .or_else(|| self.vars.get(name).cloned());
            if braced {
                let (op, tail) = rest
                    .split_once('}')
                    .ok_or_else(|| CliError::usage("Unclosed Compose path variable"))?;
                rest = tail;
                let op = if let Some(op) = op.strip_prefix(':') {
                    var = var.filter(|v| !v.is_empty());
                    op
                } else {
                    op
                };
                if let Some(default) = op.strip_prefix('-') {
                    var.get_or_insert_with(|| default.to_owned());
                } else if let Some(alternate) = op.strip_prefix('+') {
                    var = var.map(|_| alternate.to_owned());
                } else if op.starts_with('?') {
                    if var.is_none() {
                        return Err(CliError::usage(format!("Set {name} for this Compose path")));
                    }
                } else if !op.is_empty() {
                    return Err(CliError::usage("Unsupported Compose path expression"));
                }
            }
            result.push_str(var.as_deref().unwrap_or_default());
        }
        result.push_str(rest);
        Ok(result)
    }
}

// Compose cleans paths lexically. In "work/..", work may be absent or a
// symlink. Resolving it before removing ".." would select the wrong context.
fn build_path(base: &Path, name: &str) -> CliResult<PathBuf> {
    let mut clean = PathBuf::new();
    for component in std::path::absolute(base.join(name))?.components() {
        if component == std::path::Component::ParentDir {
            clean.pop();
        } else {
            clean.push(component);
        }
    }
    Ok(clean)
}

// Build contexts, env files and configs may live above environment/. Use
// checkout-relative names even if the task or project is itself a link.
fn compose_input(suite: &Path, project: &Path, path: &Path) -> CliResult<PathBuf> {
    let target = path
        .canonicalize()
        .map_err(|e| CliError::usage(format!("Cannot resolve {}: {e}", path.display())))?;
    for base in [project, project.parent().unwrap(), suite] {
        if let Ok(rel) = target.strip_prefix(base.canonicalize()?) {
            return Ok(if rel.as_os_str().is_empty() {
                base.to_owned()
            } else {
                base.join(rel)
            });
        }
    }
    Err(CliError::usage(format!(
        "Compose input {} is outside the task suite",
        path.display()
    )))
}
