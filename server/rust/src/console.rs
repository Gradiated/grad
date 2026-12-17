//! Add console links to resource responses without persisting deployment URLs.
use axum::Json;
use percent_encoding::{utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use serde_json::Value;

const COMPONENT: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~')
    .remove(b'!')
    .remove(b'*')
    .remove(b'\'')
    .remove(b'(')
    .remove(b')');

#[derive(Clone, Copy)]
pub(crate) enum Resource {
    Run,
    Trainer,
    Eval,
    Dataset,
    Artifact,
    Checkpoint,
}

pub(crate) fn base() -> Option<String> {
    std::env::var("GRAD_CONSOLE_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_owned())
        .filter(|s| !s.is_empty())
}

impl Resource {
    fn console_path(self, row: &Value) -> Option<String> {
        let (prefix, field) = match self {
            Self::Run => ("/runs/", "id"),
            Self::Trainer => ("/trainers/", "id"),
            Self::Eval => ("/evals/", "id"),
            Self::Dataset => ("/datasets/", "name"),
            Self::Artifact => ("/artifacts/", "id"),
            Self::Checkpoint => ("/artifacts?checkpoint=", "id"),
        };
        let id = row.get(field)?.as_str()?;
        Some(format!("{prefix}{}", utf8_percent_encode(id, COMPONENT)))
    }

    fn link(self, base: &str, row: &mut Value) {
        if let Some(path) = self.console_path(row) {
            row["console_url"] = Value::String(format!("{base}{path}"));
        }
    }

    pub(crate) fn decorate(self, mut response: Value) -> Value {
        if let Some(base) = base() {
            if let Some(rows) = response.get_mut("data").and_then(Value::as_array_mut) {
                for row in rows {
                    self.link(&base, row);
                }
            } else {
                self.link(&base, &mut response);
            }
        }
        response
    }

    pub(crate) fn json(self, response: Value) -> Json<Value> {
        Json(self.decorate(response))
    }
}

#[test]
fn links_encode_one_identifier_and_leave_payloads_alone() {
    use serde_json::json;
    use Resource::*;
    for (resource, expected) in [
        (Run, "/runs/"),
        (Trainer, "/trainers/"),
        (Eval, "/evals/"),
        (Artifact, "/artifacts/"),
        (Checkpoint, "/artifacts?checkpoint="),
    ] {
        let mut row = json!({"id":"a@1/b?x#","metadata":{"id":"other"}});
        resource.link("https://example.test/t", &mut row);
        assert_eq!(
            row["console_url"],
            format!("https://example.test/t{expected}a%401%2Fb%3Fx%23")
        );
        assert_eq!(row["metadata"], json!({"id":"other"}));
    }
    assert_eq!(
        Dataset
            .console_path(&json!({"name":"my-dataset"}))
            .as_deref(),
        Some("/datasets/my-dataset")
    );
    assert!(Run.console_path(&json!({"name":"x"})).is_none());
}
