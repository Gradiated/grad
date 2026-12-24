//! A model name is stable across quantizations. The manager separately tracks
//! the revision of the actual file loaded by a worker.
use super::*;

#[derive(Clone, Debug)]
pub enum ModelRef {
    Catalog(String),
    Trained {
        id: String,
        artifact: Box<library::Artifact>,
    },
    Gguf(String),
    Bundle(String),
}

impl ModelRef {
    pub fn file(raw: &str) -> CliResult<Option<Self>> {
        let (suffix, kind): (&str, fn(String) -> Self) = if raw.ends_with(".gguf") {
            (".gguf", Self::Gguf)
        } else if raw.ends_with(".grad.tar.gz") {
            (".grad.tar.gz", Self::Bundle)
        } else {
            return Ok(None);
        };
        let path = file_id(Path::new(raw), suffix)?;
        let name = path
            .into_os_string()
            .into_string()
            .map_err(|_| CliError::usage("Model paths must be UTF-8"))?;
        Ok(Some(kind(name)))
    }

    pub fn pinned(&self) -> &str {
        match self {
            Self::Trained { artifact, .. } => &artifact.id,
            _ => self.id(),
        }
    }
    pub fn id(&self) -> &str {
        match self {
            Self::Trained { id: s, .. } | Self::Catalog(s) | Self::Gguf(s) | Self::Bundle(s) => s,
        }
    }
}
// Named model files share a worker across symlinks. Retain the alias when
// the underlying blob lacks the suffix required to identify its format.
fn file_id(path: &Path, suffix: &str) -> std::io::Result<PathBuf> {
    if let Ok(target) = path.canonicalize() {
        if target
            .as_os_str()
            .as_encoded_bytes()
            .ends_with(suffix.as_bytes())
        {
            return Ok(target);
        }
    }
    let path = std::path::absolute(path)?;
    match (path.parent(), path.file_name()) {
        (Some(parent), Some(name)) => Ok(parent.canonicalize()?.join(name)),
        _ => Err(std::io::Error::other("Expected a model file")),
    }
}
// Only trained IDs have a bare name. An @ in a file path is literal.
pub(super) fn version_name(id: &str) -> Option<&str> {
    let (name, _) = id.split_once('@')?;
    (!id.contains('/')).then_some(name)
}

pub(super) fn lookup_id(raw: String) -> String {
    match ModelRef::file(&raw) {
        Ok(Some(model)) => model.id().to_owned(),
        Ok(None) => raw.trim().to_ascii_lowercase(),
        Err(_) => raw,
    }
}
