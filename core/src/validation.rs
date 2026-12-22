//! Validation shared by the CLI and server.
use serde_json::Value;
use std::sync::LazyLock;

/// A workspace project name can be passed directly as a CLI argument.
pub fn validate_project_slug(name: &str) -> Result<&str, &'static str> {
    if name.len() > 200
        || !name.split('-').all(|part| {
            !part.is_empty()
                && part
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        })
    {
        return Err(
            "Use up to 200 lowercase letters (a-z) and digits, with single hyphens between words.",
        );
    }
    Ok(name)
}

static RECORD: LazyLock<jsonschema::Validator> = LazyLock::new(|| {
    let schema = serde_json::from_str(include_str!("../data/record.schema.json"))
        .expect("bundled DatasetRecord schema is JSON");
    jsonschema::validator_for(&schema).expect("bundled DatasetRecord schema is valid")
});

/// Report paths only. Validation errors must not echo customer prompts.
pub fn validate_record(record: &Value) -> Result<(), String> {
    RECORD.validate(record).map_err(|error| {
        let path = error.instance_path().to_string();
        let rule = error.schema_path().to_string();
        format!(
            "invalid dataset record at ${path} ({})",
            rule.rsplit('/').next().unwrap_or("schema")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn checks_nested_records_without_echoing_content() {
        let valid = json!({"messages":[{"role":"user","content":"hello"}]});
        assert!(validate_record(&valid).is_ok());
        let err = validate_record(&json!({"messages":[{"role":"private message"}]})).unwrap_err();
        assert!(err.contains("/messages/0/role"));
        assert!(!err.contains("private message"));
        assert!(validate_record(&json!({"messages":[],"typo":"secret"})).is_err());
    }
}
