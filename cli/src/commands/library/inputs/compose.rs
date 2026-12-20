//! Collect local Compose dependencies without executing Docker during --plan.
mod interpolation;

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use super::{checked_target, CliError, CliResult, Inputs, Kind, Tree};
use serde_norway::Value;
use sha2::{Digest, Sha256};

#[derive(Clone)]
struct Project<'a> {
    dir: PathBuf,
    root: &'a Path,
    suite: &'a Path,
    boundary: PathBuf,
    task_env: &'a toml::Table,
    defaults: BTreeMap<String, interpolation::DefaultValue>,
    variables: &'a RefCell<BTreeSet<String>>,
}

impl Inputs {
    pub(super) fn compose(
        &mut self,
        manifest: &Path,
        suite: &Path,
        task_env: &toml::Table,
    ) -> CliResult<()> {
        let root = manifest.parent().unwrap();
        let variables = RefCell::default();
        let mut project = Project {
            dir: root.to_owned(),
            root,
            suite,
            boundary: root.canonicalize()?,
            task_env,
            defaults: BTreeMap::new(),
            variables: &variables,
        };
        project.load_defaults(self, None, root)?;
        self.collect_compose(project, manifest)?;
        self.compose_variables.extend(variables.into_inner());
        Ok(())
    }

    fn collect_compose(&mut self, project: Project<'_>, manifest: &Path) -> CliResult<()> {
        let mut pending = vec![(manifest.to_owned(), project)];
        let mut seen = BTreeSet::new();
        while let Some((path, project)) = pending.pop() {
            let dir = &project.dir;
            let identity = if self.check_shell_env {
                (path.canonicalize()?, dir.canonicalize()?)
            } else {
                (path.clone(), dir.clone())
            };
            if !seen.insert(identity) {
                continue;
            }
            let doc = self.compose_document(&path)?;
            if self.check_shell_env {
                project.check_shell_document(&doc)?;
            }
            if let Some(value) = doc.get("include") {
                self.compose_imports = true;
                let includes = value
                    .as_sequence()
                    .ok_or_else(|| CliError::usage("Expected a list of Compose includes"))?;
                for include in includes {
                    let files = entries(include.get("path").unwrap_or(include))
                        .iter()
                        .map(|file| {
                            let name = file.as_str().ok_or_else(|| {
                                CliError::usage("Expected a Compose include path")
                            })?;
                            project.import(self, dir, name)
                        })
                        .collect::<CliResult<Vec<_>>>()?;
                    let first = files
                        .first()
                        .ok_or_else(|| CliError::usage("Empty Compose include"))?;
                    let child = project.included(self, include, first)?;
                    for file in files {
                        pending.push((file, child.clone()));
                    }
                }
            }
            // The root has already passed Harbor's service validation.
            // Imported fragments may contain only includes or configs.
            if let Some(services) = doc.get("services") {
                let services = services
                    .as_mapping()
                    .ok_or_else(|| CliError::usage("Expected a Compose services mapping"))?;
                for service in services.values() {
                    project.service(self, &path, dir, service)?;
                }
            }
            if self.check_shell_env {
                continue;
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

    fn compose_document(&mut self, path: &Path) -> CliResult<Value> {
        if !path.is_file() {
            return Err(CliError::usage("Expected a regular Compose manifest"));
        }
        let invalid = |e: serde_norway::Error| {
            if self.check_shell_env {
                // Both the path and the offending text can contain private values.
                let location = e
                    .location()
                    .map(|pos| format!(" at line {}, column {}", pos.line(), pos.column()))
                    .unwrap_or_default();
                CliError::usage(format!("Invalid Compose YAML in local project{location}"))
            } else {
                CliError::usage(format!("Invalid Compose YAML: {e}"))
            }
        };
        let mut doc: Value = serde_norway::from_str(&fs::read_to_string(path)?).map_err(invalid)?;
        doc.apply_merge().map_err(invalid)?;
        self.file(path.to_owned());
        Ok(doc)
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
        if source.is_empty()
            || source.starts_with(['/', '~'])
            || source.contains(['$', '\\'])
            || source.as_bytes().get(1) == Some(&b':')
        {
            return Err(CliError::usage("The Harbor sandbox requires a literal relative Compose mount inside the project. Absolute and home-relative paths are unsupported."));
        }
        let mut root = project.to_owned();
        let declaring_dir = project.canonicalize()?;
        let imported = declaring_dir != boundary;
        for part in Path::new(source).components() {
            match part {
                std::path::Component::Normal(name) => root.push(name),
                std::path::Component::CurDir => {}
                std::path::Component::ParentDir if imported => {
                    root.pop();
                }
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
            check_bind(parent, boundary, source)?;
            if !parent.is_dir() {
                return Err(CliError::usage("Compose bind parent must be a directory"));
            }
            return Ok(());
        }
        check_bind(&root, boundary, source)?;
        if !root.is_dir() {
            self.file(root);
            return Ok(());
        }
        if root != project && root.is_symlink() {
            if root.canonicalize()? == declaring_dir {
                return Err(CliError::usage(format!("Recursive Compose mount {source}")));
            }
            self.files.insert(root.clone(), Kind::Link);
        }
        // Docker resolves the bind source, then exposes its entire tree.
        // Nested links are visible as links inside the container, not as the
        // contents of their targets on the host (e.g. .venv/bin/python).
        for entry in walkdir::WalkDir::new(&root).min_depth(1) {
            let entry = entry
                .map_err(|_| CliError::usage(format!("Cannot read Compose mount {source}")))?;
            if entry.path_is_symlink() {
                self.files.entry(entry.into_path()).or_insert(Kind::Link);
            } else if !entry.file_type().is_dir() {
                self.file(entry.into_path());
            }
        }
        Ok(())
    }
}

// Use the original expression in diagnostics. Resolved paths can contain
// values supplied by the shell or a private environment file.
fn check_bind(path: &Path, boundary: &Path, source: &str) -> CliResult<()> {
    let target = path
        .canonicalize()
        .map_err(|e| CliError::usage(format!("Cannot resolve Compose mount {source}: {e}")))?;
    if !target.starts_with(boundary) {
        return Err(CliError::usage(format!("Compose mount {source} links outside the project. Copy the file into the bundle or link the whole directory.")));
    }
    Ok(())
}

fn entries(value: &Value) -> &[Value] {
    value
        .as_sequence()
        .map(Vec::as_slice)
        .unwrap_or(std::slice::from_ref(value))
}

impl Project<'_> {
    fn included(&self, inputs: &mut Inputs, include: &Value, first: &Path) -> CliResult<Self> {
        let dir = if let Some(name) = include["project_directory"].as_str() {
            let path = build_path(&self.dir.canonicalize()?, &self.expand(name)?)?;
            if inputs.check_shell_env {
                path
            } else {
                self.input(&path, name)?
            }
        } else {
            first.parent().unwrap().to_owned()
        };
        if !dir.is_dir() {
            return Err(CliError::usage("Expected a Compose project directory"));
        }
        // Nested projects can import shared manifests from the parent.
        // A sibling project has its own import boundary, never the whole suite.
        let resolved = dir.canonicalize()?;
        let mut child = Self {
            boundary: if resolved.starts_with(&self.boundary) {
                self.boundary.clone()
            } else {
                resolved
            },
            dir,
            ..self.clone()
        };
        child.load_defaults(inputs, include.get("env_file"), &self.dir)?;
        Ok(child)
    }

    // Explicit env files are relative to the including project. The implicit
    // .env belongs to the child. Parent variables win over the child's defaults.
    fn load_defaults(
        &mut self,
        inputs: &mut Inputs,
        files: Option<&Value>,
        parent: &Path,
    ) -> CliResult<()> {
        let mut paths = Vec::new();
        if let Some(files) = files {
            for file in entries(files) {
                let name = file
                    .as_str()
                    .ok_or_else(|| CliError::usage("Expected a Compose include env_file path"))?;
                paths.push(parent.join(self.expand(name)?));
            }
        } else {
            let path = self.dir.join(".env");
            if path.is_file() {
                paths.push(path);
            }
        }
        let inherited = self.defaults.keys().cloned().collect();
        for path in paths {
            let path = if inputs.check_shell_env {
                if !path.is_file() {
                    return Err(CliError::usage(
                        "Expected a regular Compose environment file",
                    ));
                }
                path
            } else {
                compose_input(self.suite, self.root, &path)?
            };
            let text = fs::read_to_string(&path)
                .map_err(|_| CliError::usage("Cannot read Compose environment file"))?;
            self.read_defaults(&text, &inherited)?;
            inputs.file(path);
        }
        Ok(())
    }

    fn input(&self, path: &Path, expression: &str) -> CliResult<PathBuf> {
        compose_input(self.suite, self.root, path)
            .map_err(|error| self.path_hint(expression, error))
    }

    fn import(&self, inputs: &Inputs, dir: &Path, name: &str) -> CliResult<PathBuf> {
        let resolved = self.expand(name)?;
        // Local Compose may use a sibling project. Only offline plans must
        // confine imported files to the fingerprinted project.
        if inputs.check_shell_env {
            return build_path(dir, &resolved);
        }
        let path = dir.join(resolved);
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

    fn service_layers(
        &self,
        inputs: &mut Inputs,
        path: &Path,
        dir: &Path,
        service: &Value,
    ) -> CliResult<Vec<(PathBuf, Value)>> {
        // Follow only the selected service, retaining each layer's path base.
        let mut layers = vec![(dir.to_owned(), service.clone())];
        let mut manifest = path.to_owned();
        let mut seen = BTreeSet::new();
        while let Some((base_dir, base)) = layers
            .last()
            .and_then(|(dir, svc)| svc.get("extends").map(|v| (dir, v)))
        {
            let name = base
                .as_str()
                .or_else(|| base["service"].as_str())
                .ok_or_else(|| CliError::usage("Missing extends.service"))?;
            let name = self.expand(name)?;
            let parent_dir = if let Some(file) = base["file"].as_str() {
                manifest = self.import(inputs, base_dir, file)?;
                manifest.parent().unwrap().to_owned()
            } else {
                base_dir.clone()
            };
            let identity = if inputs.check_shell_env {
                manifest.canonicalize()?
            } else {
                manifest.clone()
            };
            if !seen.insert((identity, name.clone())) {
                return Err(CliError::usage("Circular Compose service inheritance"));
            }
            let doc = inputs.compose_document(&manifest)?;
            let parent = doc["services"]
                .get(name.as_str())
                .ok_or_else(|| CliError::usage("Missing inherited Compose service"))?;
            if inputs.check_shell_env {
                self.check_shell_values(parent)?;
            }
            layers.push((parent_dir, parent.clone()));
        }
        Ok(layers)
    }

    fn service(
        &self,
        inputs: &mut Inputs,
        path: &Path,
        dir: &Path,
        service: &Value,
    ) -> CliResult<()> {
        let layers = self.service_layers(inputs, path, dir, service)?;
        // Shell validation only needs the substitutions in the loaded
        // manifests, not a walk of unrelated mounts and build contexts.
        if inputs.check_shell_env {
            return Ok(());
        }
        inputs.compose_imports |= layers.len() > 1;
        // Merge base to child. File lists accumulate, mounts replace by
        // destination, and the context and Dockerfile override independently.
        let mut has_build = false;
        let mut context = None;
        let mut recipe = None;
        let mut inline = false;
        let mut files = BTreeMap::<_, Vec<_>>::new();
        let mut mounts = BTreeMap::new();
        let mut additional = BTreeMap::new();
        for (dir, layer) in layers.iter().rev() {
            for key in ["env_file", "label_file"] {
                let pending = files.entry(key).or_default();
                if let Some(value) = merged_field(layer, key, || pending.clear()) {
                    pending.extend(entries(value).iter().map(|entry| (dir, entry)));
                }
            }
            if let Some(build) = layer.get("build") {
                has_build = true;
                if let Some(name) = build.as_str().or_else(|| build["context"].as_str()) {
                    context = Some((dir.as_path(), name));
                }
                if let Some(extra) =
                    merged_field(build, "additional_contexts", || additional.clear())
                {
                    for (key, value) in additional_contexts(extra)? {
                        additional.insert(key, (dir, value));
                    }
                }
                if let Some(name) = build["dockerfile"].as_str() {
                    recipe = Some(name);
                    inline = false;
                } else if build.get("dockerfile_inline").is_some() {
                    inline = true;
                }
            }
            if let Some(volumes) =
                merged_field(layer, "volumes", || mounts.clear()).and_then(Value::as_sequence)
            {
                for mount in volumes {
                    if let Some(target) = self.mount_target(mount)? {
                        mounts.insert(target, (dir, mount));
                    }
                }
            }
        }
        for (dir, entry) in files.into_values().flatten() {
            if let Some(name) = entry.as_str().or_else(|| entry["path"].as_str()) {
                self.file(
                    inputs,
                    dir,
                    name,
                    entry["required"].as_bool().unwrap_or(true),
                )?;
            }
        }
        if has_build {
            // Only explicit contexts inherit the declaring layer's directory.
            let (base, name) = context.unwrap_or((dir, "."));
            self.build(inputs, base, name, recipe, inline)?;
        }
        for (key, (dir, name)) in additional {
            let value = self.expand(name)?;
            // Different references can use the same local files. Keep only a
            // digest of each effective mapping, never its interpolated value.
            let mut reference = Sha256::new();
            reference.update(key);
            reference.update([0]);
            reference.update(&value);
            inputs
                .compose_contexts
                .entry(path.to_owned())
                .or_default()
                .push(reference.finalize().into());
            // Images, other services and remote references have no local tree.
            if is_remote(&value)
                || value.starts_with("service:")
                || value.starts_with("docker-image:")
            {
                continue;
            }
            let path = build_path(&dir.canonicalize()?, &value)?;
            let root = self.input(&path, name)?;
            self.build_tree(inputs, &root, root.join(".dockerignore"), name)?;
        }
        for (dir, mount) in mounts.values() {
            self.mount(inputs, dir, mount)?;
        }
        Ok(())
    }

    fn mount_target(&self, mount: &Value) -> CliResult<Option<String>> {
        // Expand before splitting so a fallback's colon isn't a separator.
        // Keep the original source for the sandbox's literal bind checks.
        if let Some(short) = mount.as_str() {
            let expanded = self.expand(short)?;
            let target = expanded.split(':').nth(1).unwrap_or(&expanded);
            Ok(Some(target.to_owned()))
        } else {
            mount["target"].as_str().map(|s| self.expand(s)).transpose()
        }
    }

    fn mount(&self, inputs: &mut Inputs, dir: &Path, mount: &Value) -> CliResult<()> {
        let source = if let Some(short) = mount.as_str() {
            short
                .split_once(':')
                .map(|(src, _)| src.trim())
                .filter(|src| {
                    src.starts_with(['.', '/', '~', '$', '\\'])
                        || src.contains('/')
                        || src.len() == 1 && short.as_bytes().get(2) == Some(&b'\\')
                })
        } else if mount["type"].as_str() == Some("bind") {
            mount["source"].as_str()
        } else {
            None
        };
        if let Some(source) = source {
            let create = mount["bind"]["create_host_path"]
                .as_bool()
                .unwrap_or(mount.as_str().is_some());
            // The provider validates every resolved host bind against the
            // original manifest directory, including imported services.
            inputs.compose_bind(dir, source, &self.root.canonicalize()?, create)?;
        }
        Ok(())
    }

    fn build(
        &self,
        inputs: &mut Inputs,
        dir: &Path,
        context: &str,
        explicit: Option<&str>,
        inline: bool,
    ) -> CliResult<()> {
        // The provider resolves the project first, then Compose cleans the
        // relative path. A linked environment's parent can differ from its task.
        let value = self.expand(context)?;
        if is_remote(&value) {
            return Err(CliError::usage("Remote Compose build contexts cannot be fingerprinted offline. Check out the build inside the task suite or use a pinned image."));
        }
        let location = build_path(&dir.canonicalize()?, &value)?;
        let root = self.input(&location, context)?;
        let mut ignore = root.join(".dockerignore");
        if !inline {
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
        self.build_tree(inputs, &root, ignore, context)
    }

    fn build_tree(
        &self,
        inputs: &mut Inputs,
        root: &Path,
        mut ignore: PathBuf,
        context: &str,
    ) -> CliResult<()> {
        if !root.is_dir() {
            return Err(CliError::usage(format!(
                "Expected a directory for Compose context {context}"
            )));
        }
        if ignore.is_file() {
            ignore = compose_input(self.suite, self.root, &ignore)?;
            inputs.file(ignore.clone());
        }
        inputs.tree(root, Tree::ComposeBuild(&ignore))
    }
}

fn is_remote(context: &str) -> bool {
    context.contains("://") || context.starts_with("git@") || context.starts_with("github.com/")
}

// Merge tags discard inherited entries before checking any removed paths.
fn merged_field<'a>(layer: &'a Value, key: &str, clear: impl FnOnce()) -> Option<&'a Value> {
    let value = layer.get(key)?;
    match value {
        Value::Tagged(tag) if tag.tag == "reset" => {
            clear();
            None
        }
        Value::Tagged(tag) if tag.tag == "override" => {
            clear();
            Some(&tag.value)
        }
        _ => Some(value),
    }
}

fn additional_contexts(value: &Value) -> CliResult<Vec<(&str, &str)>> {
    let invalid = || {
        CliError::usage("Declare additional_contexts as a mapping or a list of name=path entries")
    };
    if let Some(map) = value.as_mapping() {
        map.iter()
            .map(|(key, value)| {
                Ok((
                    key.as_str().ok_or_else(invalid)?,
                    value.as_str().ok_or_else(invalid)?,
                ))
            })
            .collect()
    } else {
        value
            .as_sequence()
            .ok_or_else(invalid)?
            .iter()
            .map(|entry| {
                entry
                    .as_str()
                    .and_then(|s| s.split_once('='))
                    .ok_or_else(invalid)
            })
            .collect()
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
        .map_err(|e| CliError::usage(format!("Cannot resolve Compose input: {e}")))?;
    for base in [project, project.parent().unwrap(), suite] {
        if let Ok(rel) = target.strip_prefix(base.canonicalize()?) {
            return Ok(if rel.as_os_str().is_empty() {
                base.to_owned()
            } else {
                base.join(rel)
            });
        }
    }
    Err(CliError::usage("Cannot resolve Compose input outside the task suite. Copy the file into the bundle or link the whole directory."))
}
