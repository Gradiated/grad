use assert_cmd::Command;
use serde_json::Value;

fn grad() -> Command {
    let mut command = assert_cmd::cargo::cargo_bin_cmd!("grad");
    command
        .env_remove("GRADIATED_PROFILE")
        .env("GRAD_TELEMETRY_DISABLED", "1")
        .env("GRADIATED_BASE_URL", "http://127.0.0.1:1");
    command
}

fn json(args: &[&str]) -> Value {
    let output = grad().args(args).arg("--json").output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice::<Value>(&output.stdout).unwrap()["data"].clone()
}

#[test]
fn standard_help_is_the_discovery_entry_point() {
    let root = grad().arg("--help").output().unwrap();
    assert!(root.status.success());
    let help = String::from_utf8(root.stdout).unwrap();
    assert!(help.contains("docs"));
    assert!(help.contains("Browse and search offline documentation"));
    assert!(help.contains("Coding agents: read grad docs agents first."));
    assert!(!help
        .lines()
        .any(|line| line.trim_start().starts_with("commands ")));

    let docs_help = grad().args(["docs", "--help"]).output().unwrap();
    assert!(docs_help.status.success());
    let docs_help = String::from_utf8(docs_help.stdout).unwrap();
    assert!(docs_help.contains("grad docs list"));
    assert!(docs_help.contains("grad docs search"));

    let child = grad()
        .args(["runs", "examples", "--help"])
        .output()
        .unwrap();
    assert!(child.status.success());
    let help = String::from_utf8(child.stdout).unwrap();
    assert!(help.contains("--fold"));
    assert!(help.contains("selection, report"));
}

#[test]
fn piped_docs_list_has_only_the_table() {
    let output = grad().args(["docs", "list"]).output().unwrap();
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    assert!(output.stdout.starts_with(b"TOPIC"));
    assert!(output.stdout.ends_with(b"\n"));
}

#[test]
fn lists_and_opens_guides_reference_and_website_articles() {
    let index = json(&["docs", "list"]);
    assert_eq!(json(&["docs"]), index);
    let entries = index.as_array().unwrap();
    for topic in [
        "agents",
        "reference/self-hosting",
        "reference/production/rust",
        "training/recipes/router",
        "website/api-reference",
    ] {
        assert!(
            entries.iter().any(|entry| entry["topic"] == topic),
            "{topic}"
        );
    }
    assert!(entries.len() > 60);
    assert_eq!(
        json(&["docs", "training"]),
        json(&["docs", "show", "training"])
    );
    assert_eq!(
        json(&["docs", "show", "training/custom-loops"]),
        json(&["docs", "show", "training/trainer-api"])
    );
    assert!(json(&["docs", "show", "training"])["markdown"]
        .as_str()
        .unwrap()
        .contains("--progress-jsonl"));

    grad()
        .args(["docs", "show", "not-an-article"])
        .assert()
        .failure()
        .code(2);
}

#[test]
fn offline_training_reference_matches_the_planner_schema() {
    let spec: Value = serde_norway::from_str(include_str!("../../spec/openapi.yaml")).unwrap();
    let article = json(&["docs", "show", "website/reference/training-api"]);
    let markdown = article["markdown"].as_str().unwrap();
    for (schema, field) in [
        ("PlanRunResponse", "usable_records"),
        ("RecipeSpec", "batch_size"),
        ("RecipeSpec", "loggers"),
        ("ResolvedRunConfig", "rule_version"),
        ("ResolvedRunConfig", "lr_source"),
    ] {
        let description = spec["components"]["schemas"][schema]["properties"][field]["description"]
            .as_str()
            .unwrap();
        let (_, section) = markdown.split_once(&format!("### {schema}\n")).unwrap();
        let section = section.split("\n### ").next().unwrap();
        let prefix = format!("- `{field}` ");
        assert!(
            section
                .lines()
                .any(|line| line.starts_with(&prefix) && line.ends_with(description)),
            "Stale docs for {schema}.{field}"
        );
    }
}

#[test]
fn search_returns_bounded_results_and_opens_the_matching_section() {
    let response = json(&["docs", "search", "resume", "checkpoint", "--limit", "3"]);
    assert!(response["total"].as_u64().unwrap() >= 3);
    let hits = response["matches"].as_array().unwrap();
    assert_eq!(hits.len(), 3);
    let first = &hits[0];
    let section = json(&[
        "docs",
        "show",
        first["topic"].as_str().unwrap(),
        "--section",
        &first["line"].to_string(),
    ]);
    assert_eq!(section["section"], first["section"]);
    assert!(!section["markdown"].as_str().unwrap().is_empty());
    assert_eq!(
        json(&["docs", "search", "qz-no-article-such-term"])["total"],
        0
    );
    grad()
        .args(["docs", "search", " ", "--json"])
        .assert()
        .failure()
        .code(2);
}
