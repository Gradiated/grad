//! Extract the closed set of DatasetRecord definitions used by both validators.
use serde_json::{json, Map, Value};
use std::{error::Error, fs, path::Path};

fn visit(name: &str, schemas: &Value, defs: &mut Map<String, Value>) -> Result<(), Box<dyn Error>> {
    if defs.contains_key(name) {
        return Ok(());
    }
    let mut schema = schemas
        .get(name)
        .ok_or_else(|| format!("Unknown schema {name}"))?
        .clone();
    // Mark before walking references so recursive definitions terminate.
    defs.insert(name.to_owned(), Value::Null);
    let mut pending = vec![&mut schema];
    while let Some(node) = pending.pop() {
        match node {
            Value::String(s) => {
                if let Some(target) = s.strip_prefix("#/components/schemas/") {
                    visit(target, schemas, defs)?;
                    *s = format!("#/$defs/{target}");
                }
            }
            Value::Array(items) => pending.extend(items.iter_mut().rev()),
            Value::Object(object) => pending.extend(object.values_mut().rev()),
            _ => {}
        }
    }
    defs.insert(name.to_owned(), schema);
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let check = std::env::args().skip(1).any(|s| s == "--check");
    let api: Value = serde_json::from_str(include_str!(concat!(env!("OUT_DIR"), "/openapi.json")))?;
    let mut defs = Map::new();
    visit("DatasetRecord", &api["components"]["schemas"], &mut defs)?;
    let schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$comment": "Generated from spec/openapi.yaml by cargo run -p grad-server --example record-schema",
        "$ref": "#/$defs/DatasetRecord",
        "$defs": defs
    });
    let text = serde_json::to_string_pretty(&schema)? + "\n";
    for path in [
        "core/data/record.schema.json",
        "server/trainer/grad_trainer/record.schema.json",
    ] {
        let file = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(path);
        if check {
            let actual: Value = serde_json::from_slice(&fs::read(file)?)?;
            if actual != schema {
                return Err(format!(
                    "Stale {path}. Run cargo run -p grad-server --example record-schema"
                )
                .into());
            }
        } else {
            fs::write(file, &text)?;
        }
    }
    Ok(())
}
