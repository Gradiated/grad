//! Embed the ordered SQL migrations in the server binary.
use std::{env, fs, path::PathBuf};

fn main() {
    let dir = PathBuf::from("../api/migrations");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut names = fs::read_dir(&dir)
        .expect("read Grad migrations")
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".sql"))
        .collect::<Vec<_>>();
    names.sort();
    assert!(!names.is_empty(), "no Grad migrations found");

    let mut source = String::from("&[\n");
    let mut previous = None;
    for name in &names {
        let (version, slug) = name
            .strip_suffix(".sql")
            .unwrap()
            .split_once('_')
            .expect("migration must be NNNN_name.sql");
        assert!(
            version.len() == 4
                && version.bytes().all(|b| b.is_ascii_digit())
                && !slug.is_empty()
                && slug
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
            "invalid migration name {name}"
        );
        assert_ne!(
            previous.replace(version),
            Some(version),
            "duplicate migration {version}"
        );
        // Online migrations contain one retryable statement. Validate the
        // identifier here because interrupted builds may need DROP INDEX.
        let sql = fs::read_to_string(dir.join(name)).expect("read migration SQL");
        let words = sql
            .lines()
            .filter(|line| !line.trim_start().starts_with("--"))
            .flat_map(str::split_whitespace)
            .collect::<Vec<_>>();
        let concurrent_index = if words.iter().any(|w| w.eq_ignore_ascii_case("CONCURRENTLY")) {
            let prefix = ["CREATE", "INDEX", "CONCURRENTLY", "IF", "NOT", "EXISTS"];
            assert!(
                words.len() > prefix.len() + 2
                    && words[prefix.len() + 1].eq_ignore_ascii_case("ON")
                    && prefix
                        .iter()
                        .zip(&words)
                        .all(|(a, b)| a.eq_ignore_ascii_case(b)),
                "expected CREATE INDEX CONCURRENTLY IF NOT EXISTS in {name}"
            );
            Some((words[prefix.len()], words[prefix.len() + 2]))
        } else {
            None
        };
        if let Some((index, table)) = concurrent_index {
            assert!(
                index
                    .bytes()
                    .chain(table.bytes())
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
                    && sql.matches(';').count() == 1,
                "invalid concurrent index migration {name}"
            );
        }
        source.push_str(&format!(
            "Migration {{ version: {version:?}, name: {name:?}, concurrent_index: {concurrent_index:?}, sql: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../api/migrations/{name}\")) }},\n"
        ));
    }
    source.push(']');
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(out.join("migrations.rs"), source).expect("write migration index");
}
