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
        let concurrent_index = sql
            .lines()
            .next()
            .and_then(|line| line.strip_prefix("-- online-index: "))
            .map(|pair| {
                pair.split_once(' ')
                    .expect("online-index requires an index and a table")
            });
        if sql.to_ascii_uppercase().contains("CONCURRENTLY") {
            assert!(
                concurrent_index.is_some(),
                "missing -- online-index: header in {name}"
            );
        }
        if let Some((index, table)) = concurrent_index {
            let statement = sql
                .lines()
                .filter(|line| !line.trim_start().starts_with("--"))
                .flat_map(str::split_whitespace)
                .take(9)
                .collect::<Vec<_>>()
                .join(" ");
            assert_eq!(
                statement,
                format!("CREATE INDEX CONCURRENTLY IF NOT EXISTS {index} ON {table}"),
                "online-index header and statement must agree in {name}"
            );
            assert!(
                !index.is_empty()
                    && !table.is_empty()
                    && index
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
