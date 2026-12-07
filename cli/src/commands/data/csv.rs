use std::borrow::Cow;
use std::fs::{self, DirBuilder, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use grad_sdk::{Client, DatasetDownloadOptions};
use serde_json::Value;

use crate::output::{CliError, CliResult};

const FIELDS: &[&str] = &[
    "id",
    "source",
    "timestamp",
    "session_id",
    "group_id",
    "prompt",
    "completion",
    "messages",
    "state",
    "questions",
    "expected_output",
    "scores",
    "metadata",
];

struct ExportDirectory(PathBuf);

impl ExportDirectory {
    fn new(target: &Path) -> CliResult<Self> {
        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|e| io_error(parent, e))?;
        let mut random = [0; 16];
        getrandom::getrandom(&mut random).map_err(|e| {
            CliError::general("io_error", format!("could not name export files: {e}"))
        })?;
        let path = parent.join(format!(".grad-export-{}", hex::encode(random)));
        let mut builder = DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&path).map_err(|e| io_error(&path, e))?;
        Ok(Self(path))
    }
}

impl Drop for ExportDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn io_error(path: &Path, error: io::Error) -> CliError {
    CliError::general("io_error", format!("{}: {error}", path.display()))
}

pub(super) async fn download(
    client: &Client,
    name: &str,
    target: &Path,
    options: &DatasetDownloadOptions,
) -> CliResult<PathBuf> {
    let staging = ExportDirectory::new(target)?;
    let source = staging.0.join("source.jsonl");
    let csv = staging.0.join("export.csv");
    client.datasets().download(name, &source, options).await?;

    let input = BufReader::new(File::open(&source).map_err(|e| io_error(&source, e))?);
    let mut output = BufWriter::new(File::create(&csv).map_err(|e| io_error(target, e))?);
    write_row(&mut output, FIELDS.iter().copied().chain(["record_json"]))
        .map_err(|e| io_error(target, e))?;
    for (index, line) in input.lines().enumerate() {
        let line = line.map_err(|e| io_error(&source, e))?;
        let record = serde_json::from_str::<Value>(&line).map_err(|e| {
            CliError::general(
                "invalid_export",
                format!("export record {} is invalid JSON: {e}", index + 1),
            )
        })?;
        let record = record.as_object().ok_or_else(|| {
            CliError::general(
                "invalid_export",
                format!("export record {} must be a JSON object", index + 1),
            )
        })?;
        let fields = FIELDS.iter().map(|name| match record.get(*name) {
            Some(Value::String(s)) => Cow::Borrowed(s.as_str()),
            Some(value) => Cow::Owned(value.to_string()),
            None => Cow::Borrowed(""),
        });
        let fields: Vec<_> = fields.collect();
        write_row(
            &mut output,
            fields.iter().map(Cow::as_ref).chain([line.as_str()]),
        )
        .map_err(|e| io_error(target, e))?;
    }
    output.flush().map_err(|e| io_error(target, e))?;
    drop(output);
    fs::rename(&csv, target).map_err(|e| io_error(target, e))?;
    Ok(target.to_path_buf())
}

fn write_row<'a>(
    out: &mut impl Write,
    fields: impl IntoIterator<Item = &'a str>,
) -> io::Result<()> {
    for (index, field) in fields.into_iter().enumerate() {
        if index != 0 {
            out.write_all(b",")?;
        }
        if field.contains([',', '"', '\r', '\n']) {
            write!(out, "\"{}\"", field.replace('"', "\"\""))?;
        } else {
            out.write_all(field.as_bytes())?;
        }
    }
    out.write_all(b"\r\n")
}
