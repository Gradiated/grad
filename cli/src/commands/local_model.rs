//! Commands for using a completed local model. Preserve an existing pin.
use super::deploy::shell_quote;
use crate::native::library;
use std::path::Path;

pub(crate) fn next(a: &library::Artifact) -> Vec<String> {
    if a.base_model.starts_with("test/") {
        return demo(&a.path);
    }
    let mut lines = commands(&a.name, &a.id, a.selected);
    if a.format == "peft_lora" {
        let variants = crate::native::assets::variants(&a.base_model.to_ascii_lowercase());
        if let Some(bytes) = variants["q4"]["bytes"].as_u64() {
            if variants["q4"]["cached"] != true && variants["q8"]["cached"] != true {
                lines.push(format!(
                    "First use may download a separate Q4 base ({:.2} GB) and runtime.",
                    bytes as f64 / 1e9
                ));
            }
        }
    }
    lines
}

pub(crate) fn for_version(reference: &str) -> Option<Vec<String>> {
    let a = library::resolve(reference).ok()?;
    (a.size_bytes > 0).then(|| next(&a))
}

fn commands(name: &str, version: &str, selected: bool) -> Vec<String> {
    let target = shell_quote(if selected { name } else { version });
    // Bare names and SHA pins resolve on device. Date IDs can also exist in Cloud.
    let grad = if version
        .split_once('@')
        .is_some_and(|(_, v)| v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        "grad"
    } else {
        "grad --profile local"
    };
    let mut lines = vec![];
    if !selected {
        lines.push(format!(
            "Using the exact version to preserve the current selection for {name}."
        ));
    }
    lines.push(format!("  Chat     {grad} chat {target} --local"));
    lines.push(format!("  Serve    {grad} serve {target} --detach"));
    lines
}

pub(crate) fn demo(path: &Path) -> Vec<String> {
    vec![
        "Test model · randomly initialized weights. Use this bundle to check serving.".into(),
        format!(
            "  Serve    grad serve {}",
            shell_quote(&path.to_string_lossy())
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_name_only_when_it_selects_this_version() {
        let short = commands("blue", &format!("blue@{}", "a".repeat(64)), true).join("\n");
        assert!(short.contains("grad chat blue --local"));
        assert!(short.contains("grad serve blue --detach"));
        let pinned = commands("blue", "blue@2026-12-29-2", false).join("\n");
        assert!(pinned.contains("grad --profile local chat blue@2026-12-29-2 --local"));
        assert!(pinned.contains("grad --profile local serve blue@2026-12-29-2 --detach"));
        assert!(
            demo(Path::new("run one/model.grad.tar.gz"))[1].contains("'run one/model.grad.tar.gz'")
        );
    }
}
