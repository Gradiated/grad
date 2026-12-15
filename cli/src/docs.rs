use std::io::IsTerminal;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    cli::DocsCmd,
    output::{CliError, CliResult, Out},
};

#[derive(Deserialize, Serialize)]
struct Article {
    topic: String,
    title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    markdown: String,
}

const GUIDES: &[(&str, &str, &str)] = &[
    ("agents", "Automate Grad", include_str!("../docs/agents.md")),
    ("auth", "Authenticate", include_str!("../docs/auth.md")),
    (
        "datasets",
        "Inspect training data",
        include_str!("../docs/datasets.md"),
    ),
    (
        "evaluation",
        "Evaluate and inspect results",
        include_str!("../docs/evaluation.md"),
    ),
    (
        "training",
        "Train and diagnose a model",
        include_str!("../docs/training.md"),
    ),
];

fn articles() -> &'static [Article] {
    static ARTICLES: OnceLock<Vec<Article>> = OnceLock::new();
    ARTICLES.get_or_init(|| {
        let mut articles: Vec<_> = GUIDES
            .iter()
            .map(|(topic, title, markdown)| Article {
                topic: (*topic).into(),
                title: (*title).into(),
                source: None,
                markdown: (*markdown).into(),
            })
            .collect();
        for bundle in [
            include_str!("../docs/reference.generated.json"),
            include_str!("../docs/website.generated.json"),
        ] {
            articles.extend(serde_json::from_str::<Vec<Article>>(bundle).expect("generated docs"));
        }
        articles
    })
}

pub fn run(out: &Out, topic: Option<String>, action: Option<DocsCmd>) -> CliResult {
    match action {
        Some(DocsCmd::List) => list(out),
        Some(DocsCmd::Show { topic, section }) => show(out, &topic, section.as_deref()),
        Some(DocsCmd::Search { query, limit }) => search(out, &query.join(" "), limit as usize),
        None => match topic {
            Some(topic) => show(out, &topic, None),
            None => list(out),
        },
    }
}

fn list(out: &Out) -> CliResult {
    let articles = articles();
    out.table(
        &["topic", "title"],
        articles
            .iter()
            .map(|doc| vec![doc.topic.clone(), doc.title.clone()])
            .collect(),
    );
    if out.tty && std::io::stderr().is_terminal() {
        out.note("Use grad docs show TOPIC or grad docs search WORDS.");
    }
    out.done(
        &articles
            .iter()
            .map(|doc| {
                json!({
                    "topic": doc.topic, "title": doc.title, "source": doc.source,
                })
            })
            .collect::<Vec<_>>(),
    )
}

const TOPIC_ALIASES: &[(&str, &str)] = &[("training/custom-loops", "training/trainer-api")];

fn resolve_topic(topic: &str) -> &str {
    TOPIC_ALIASES
        .iter()
        .find_map(|(alias, target)| (*alias == topic).then_some(*target))
        .unwrap_or(topic)
}

fn show(out: &Out, topic: &str, section: Option<&str>) -> CliResult {
    let resolved = resolve_topic(topic);
    let doc = articles()
        .iter()
        .find(|doc| doc.topic == resolved)
        .ok_or_else(|| {
            CliError::usage(format!("unknown article {topic}"))
                .hint("Run grad docs list to list topics or grad docs search WORDS to search.")
        })?;
    let Some(wanted) = section else {
        out.line(doc.markdown.trim_end());
        return out.done(doc);
    };

    let line = wanted.parse::<usize>().ok();
    let sections = sections(doc);
    let matched = sections
        .iter()
        .find(|section| line == Some(section.line) || section.heading.eq_ignore_ascii_case(wanted))
        .ok_or_else(|| {
            CliError::usage(format!("unknown section {wanted} in {topic}")).hint(format!(
                "Run grad docs show {topic} to read the full article."
            ))
        })?;
    let markdown = matched.lines.join("\n");
    out.line(&markdown);
    out.done(&json!({
        "topic": doc.topic, "title": doc.title, "source": doc.source,
        "section": matched.heading, "line": matched.line, "markdown": markdown,
    }))
}

struct Section<'a> {
    heading: &'a str,
    line: usize,
    lines: Vec<&'a str>,
}

// Ignore heading-like lines inside fenced code and preserve original line numbers.
fn sections(doc: &Article) -> Vec<Section<'_>> {
    let mut sections = Vec::new();
    let mut current = Section {
        heading: &doc.title,
        line: 1,
        lines: Vec::new(),
    };
    let mut fence: Option<(u8, usize)> = None;
    for (index, line) in doc.markdown.lines().enumerate() {
        let trimmed = line.trim_start();
        let marker = trimmed.as_bytes().first().copied();
        if let Some(marker @ (b'`' | b'~')) = marker {
            let count = trimmed.bytes().take_while(|&ch| ch == marker).count();
            if let Some((start, width)) = fence {
                if marker == start && count >= width && trimmed[count..].trim().is_empty() {
                    fence = None;
                }
            } else if count >= 3 && line.len() - trimmed.len() < 4 {
                fence = Some((marker, count));
            }
        }
        if fence.is_none() && line.starts_with('#') {
            let hashes = line.bytes().take_while(|&ch| ch == b'#').count();
            if let Some(heading) = line[hashes..].strip_prefix(' ').filter(|_| hashes <= 6) {
                if current.lines.iter().any(|line| !line.trim().is_empty()) {
                    sections.push(current);
                }
                current = Section {
                    heading: heading.trim(),
                    line: index + 1,
                    lines: Vec::new(),
                };
            }
        }
        current.lines.push(line);
    }
    if !current.lines.is_empty() {
        sections.push(current);
    }
    sections
}

#[derive(Serialize)]
struct Match<'a> {
    topic: &'a str,
    title: &'a str,
    section: &'a str,
    line: usize,
    snippet: String,
}

fn search(out: &Out, query: &str, limit: usize) -> CliResult {
    let mut terms: Vec<_> = query.split_whitespace().map(str::to_lowercase).collect();
    terms.sort_unstable();
    terms.dedup();
    if terms.is_empty() {
        return Err(CliError::usage("enter at least one search word"));
    }

    let mut found = Vec::new();
    for doc in articles() {
        let title = doc.title.to_lowercase();
        let topic = doc.topic.to_lowercase();
        for section in sections(doc) {
            let heading = section.heading.to_lowercase();
            let text = section.lines.join("\n").to_lowercase();
            if !terms.iter().all(|term| {
                title.contains(term)
                    || topic.contains(term)
                    || heading.contains(term)
                    || text.contains(term)
            }) {
                continue;
            }

            let heading_score = terms.iter().filter(|term| heading.contains(*term)).count();
            let title_score = terms
                .iter()
                .filter(|term| title.contains(*term) || topic.contains(*term))
                .count();
            let (line_score, best_line) = section
                .lines
                .iter()
                .filter(|line| !line.trim().is_empty())
                .map(|line| {
                    let text = line.to_lowercase();
                    (
                        terms.iter().filter(|term| text.contains(*term)).count(),
                        *line,
                    )
                })
                .max_by_key(|(score, _)| *score)
                .unwrap_or((0, section.heading));
            let snippet = best_line.trim().chars().take(180).collect();
            found.push((
                (heading_score, title_score, line_score),
                Match {
                    topic: &doc.topic,
                    title: &doc.title,
                    section: section.heading,
                    line: section.line,
                    snippet,
                },
            ));
        }
    }

    found.sort_by(|(left_score, left), (right_score, right)| {
        right_score
            .cmp(left_score)
            .then_with(|| left.topic.cmp(right.topic))
            .then_with(|| left.line.cmp(&right.line))
    });
    let total = found.len();
    let matches: Vec<_> = found
        .into_iter()
        .take(limit)
        .map(|(_, item)| item)
        .collect();
    if matches.is_empty() {
        out.line("No matching sections.");
    }
    for item in &matches {
        out.line(format!("{} · {}", item.title, item.section));
        out.line(format!("  {}", item.snippet));
        out.line(format!(
            "  grad docs show {} --section {}",
            item.topic, item.line
        ));
    }
    if total > matches.len() {
        out.note(format!(
            "Showing {} of {total} matches. Use --limit or refine the search.",
            matches.len()
        ));
    }
    out.done(&json!({ "query": query, "total": total, "matches": matches }))
}
