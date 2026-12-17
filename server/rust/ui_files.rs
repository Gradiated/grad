//! Shared by the build step and the runtime UI_DIR override. Never join a
//! user-supplied request path to the host filesystem.
use std::{
    fs, io,
    path::{Path, PathBuf},
};

pub fn ui_files(directory: &Path) -> io::Result<Vec<(String, PathBuf)>> {
    let mut files = Vec::new();
    for file in ["index.html", "favicon.svg"] {
        let path = directory.join(file);
        if path.is_file() && !path.is_symlink() {
            files.push((format!("/{file}"), path));
        }
    }
    let assets = directory.join("assets");
    if assets.is_dir() && !assets.is_symlink() {
        walk(&assets, "/assets", &mut files)?;
    }
    files.sort_unstable();
    Ok(files)
}

fn walk(directory: &Path, url: &str, files: &mut Vec<(String, PathBuf)>) -> io::Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let path = format!("{url}/{name}");
        let ty = entry.file_type()?;
        if ty.is_file() {
            files.push((path, entry.path()));
        } else if ty.is_dir() {
            walk(&entry.path(), &path, files)?;
        }
    }
    Ok(())
}
