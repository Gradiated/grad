mod ui_files;

use std::{
    env, fs,
    io::{self, Write},
    path::PathBuf,
};

fn main() -> io::Result<()> {
    let spec_path = "../../spec/openapi.yaml";
    println!("cargo:rerun-if-changed={spec_path}");
    let spec: serde_json::Value =
        serde_norway::from_slice(&fs::read(spec_path)?).map_err(io::Error::other)?;
    fs::write(
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("openapi.json"),
        serde_json::to_vec(&spec)?,
    )?;
    println!("cargo:rerun-if-env-changed=GRAD_UI_ASSETS");
    println!("cargo:rerun-if-changed=ui_files.rs");
    let explicit = env::var_os("GRAD_UI_ASSETS");
    let dir = explicit
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../ui/dist"));
    let mut out = fs::File::create(PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("ui.rs"))?;
    writeln!(out, "&[")?;
    if dir.join("index.html").is_file() {
        println!("cargo:rerun-if-changed={}", dir.display());
        for (url, path) in ui_files::ui_files(&dir)? {
            writeln!(
                out,
                "({url:?}, include_bytes!({:?}) as &[u8]),",
                path.canonicalize()?
            )?;
        }
    } else if explicit.is_some() {
        return Err(io::Error::other(
            "GRAD_UI_ASSETS must point to a built UI containing index.html",
        ));
    } else {
        // Watch the parent so an initial frontend build invalidates this output.
        println!("cargo:rerun-if-changed=../ui");
    }
    writeln!(out, "]")
}
