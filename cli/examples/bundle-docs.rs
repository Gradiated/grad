//! Package reference articles and an optional Markdown website export for offline use.
use clap::Parser;
use regex::Regex;
use serde::Serialize;
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    sync::LazyLock,
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    check: bool,
    #[arg(long)]
    website: Option<PathBuf>,
}

#[derive(Serialize)]
struct Article {
    topic: String,
    title: String,
    source: String,
    markdown: String,
}

fn collect(dir: &Path, files: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            collect(&path, files)?;
        } else if kind.is_file() && path.extension().is_some_and(|ext| ext == "md") {
            files.push(path);
        }
    }
    Ok(())
}

fn bundle(root: &Path, website: bool, check: bool) -> Result<(), Box<dyn Error>> {
    static KEY: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)Idempotency-Key: [0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}").unwrap()
    });
    let mut files = vec![];
    collect(root, &mut files)?;
    let mut articles = vec![];
    for file in files {
        let raw = fs::read_to_string(&file)?;
        let markdown = KEY
            .replace_all(&raw, "Idempotency-Key: <request-id>")
            .into_owned();
        let title = markdown
            .lines()
            .find_map(|line| line.strip_prefix("# "))
            .map(str::trim)
            .filter(|title| !title.is_empty())
            .ok_or_else(|| format!("Missing title in {}", file.display()))?
            .to_owned();
        let rel = file
            .strip_prefix(root)?
            .to_string_lossy()
            .replace('\\', "/");
        let slug = rel.strip_suffix(".md").unwrap();
        let (topic, source) = if website {
            let topic = match slug {
                "training" => "training/overview".into(),
                path if path.starts_with("training/") => path.to_owned(),
                _ => format!("website/{slug}"),
            };
            let page = if slug == "index" {
                String::new()
            } else {
                format!("{slug}/")
            };
            (topic, format!("https://gradiated.com/docs/{page}"))
        } else {
            (
                format!("reference/{}", slug.to_lowercase().replace('_', "-")),
                format!("https://github.com/Gradiated/grad/blob/main/docs/{rel}"),
            )
        };
        articles.push(Article {
            topic,
            title,
            source,
            markdown,
        });
    }
    articles.sort_by(|a, b| a.topic.cmp(&b.topic));
    if let Some(pair) = articles.windows(2).find(|p| p[0].topic == p[1].topic) {
        return Err(format!("Duplicate topic {}", pair[0].topic).into());
    }
    let lines = articles
        .iter()
        .map(serde_json::to_string)
        .collect::<Result<Vec<_>, _>>()?;
    let text = format!("[\n{}\n]\n", lines.join(",\n"));
    let name = if website { "website" } else { "reference" };
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("docs/{name}.generated.json"));
    if check {
        if fs::read_to_string(path)? != text {
            return Err(format!("Stale {name} bundle. Rerun without --check").into());
        }
    } else {
        fs::write(path, text)?;
    }
    println!("{name}: {} articles", articles.len());
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    bundle(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs"),
        false,
        args.check,
    )?;
    if let Some(website) = args.website {
        bundle(&website, true, args.check)?;
    }
    Ok(())
}
