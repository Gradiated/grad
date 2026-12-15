//! Package exactly the migrations consumed by server/api/src/store/migrate.ts.
use std::{env, fs, path::PathBuf};

fn main() {
    let dir = PathBuf::from("../api/migrations");
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut names = fs::read_dir(dir)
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
        source.push_str(&format!(
            "Migration {{ version: {version:?}, name: {name:?}, sql: include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../api/migrations/{name}\")) }},\n"
        ));
    }
    source.push(']');
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(out.join("migrations.rs"), source).expect("write migration index");
}
