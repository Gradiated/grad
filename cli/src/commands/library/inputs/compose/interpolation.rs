//! Compose substitutions in local paths. Never evaluate shell commands.
use super::{BTreeSet, CliError, CliResult, Project};

#[derive(Clone)]
pub(super) struct DefaultValue {
    value: String,
    dependencies: BTreeSet<String>,
}

// Defer interpolation to the project's lookup. dotenvy strips one backslash
// outside single quotes, while expand_at treats $$ as a literal dollar.
fn defer_dollars(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut quote = None;
    let mut chars = text.trim_start_matches('\u{feff}').chars().peekable();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (None, '#') if out.is_empty() || out.ends_with(char::is_whitespace) => {
                out.push(c);
                for ch in chars.by_ref() {
                    out.push(ch);
                    if ch == '\n' {
                        break;
                    }
                }
            }
            (None, '\'' | '"') => {
                quote = Some(c);
                out.push(c);
            }
            (Some(q), _) if c == q => {
                quote = None;
                out.push(c);
            }
            (Some('\''), '$') => out.push_str("$$"),
            (Some('\''), _) => out.push(c),
            (Some('"'), '\\') if chars.next_if_eq(&'$').is_some() => out.push_str(r"\$\$"),
            (None, '\\') if chars.peek() == Some(&'$') => out.push_str(r"\\"),
            (_, '\\') => {
                out.push(c);
                if let Some(next) = chars.next() {
                    out.push(next);
                }
            }
            (_, '$') => out.push_str(r"\$"),
            _ => out.push(c),
        }
    }
    out
}

impl Project<'_> {
    pub(super) fn expand(&self, value: &str) -> CliResult<String> {
        let mut names = BTreeSet::new();
        let result = self.expand_at(value, 0, &mut names)?;
        self.variables.borrow_mut().extend(names);
        Ok(result)
    }

    pub(super) fn path_hint(&self, expression: &str, error: CliError) -> CliError {
        let mut names = BTreeSet::new();
        let _ = self.expand_at(expression, 0, &mut names);
        if names.is_empty() {
            return error;
        }
        error.hint(format!(
            "Check Compose path variables: {}",
            names.into_iter().collect::<Vec<_>>().join(", ")
        ))
    }

    pub(super) fn read_defaults(
        &mut self,
        text: &str,
        inherited: &BTreeSet<String>,
    ) -> CliResult<()> {
        let escaped = defer_dollars(text);
        for pair in dotenvy::from_read_iter(escaped.as_bytes()) {
            let (name, value) =
                pair.map_err(|_| CliError::usage("Invalid Compose environment file"))?;
            if !inherited.contains(&name) {
                let mut dependencies = BTreeSet::new();
                let value = self
                    .expand_at(&value, 0, &mut dependencies)
                    .map_err(|error| {
                        CliError::usage(format!(
                            "Compose environment variable {name}: {}",
                            error.message
                        ))
                    })?;
                self.defaults.insert(
                    name,
                    DefaultValue {
                        value,
                        dependencies,
                    },
                );
            }
        }
        Ok(())
    }

    fn lookup(&self, name: &str, names: &mut BTreeSet<String>) -> CliResult<Option<String>> {
        // Harbor overlays task variables on the shell using Python str().
        // Only require explicit spelling when a value affects interpolation.
        if let Some(value) = self.task_env.get(name) {
            return match value {
                toml::Value::String(s) => Ok(Some(s.clone())),
                toml::Value::Integer(n) => Ok(Some(n.to_string())),
                toml::Value::Boolean(b) => Ok(Some(if *b { "True" } else { "False" }.into())),
                _ => Err(CliError::usage(format!(
                    "Quote environment.env.{name} in task.toml to specify its exact Compose value"
                ))),
            };
        }
        Ok(std::env::var(name).ok().or_else(|| {
            let default = self.defaults.get(name)?;
            names.extend(default.dependencies.iter().cloned());
            Some(default.value.clone())
        }))
    }

    fn expand_at(
        &self,
        value: &str,
        depth: usize,
        names: &mut BTreeSet<String>,
    ) -> CliResult<String> {
        if depth > 64 {
            return Err(CliError::usage("Too many nested Compose path expressions"));
        }
        let mut rest = value;
        let mut result = String::new();
        while let Some((literal, suffix)) = rest.split_once('$') {
            result.push_str(literal);
            if let Some(tail) = suffix.strip_prefix('$') {
                result.push('$');
                rest = tail;
                continue;
            }
            let braced = suffix.starts_with('{');
            let expression = if braced { &suffix[1..] } else { suffix };
            if !expression.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
                if braced {
                    return Err(CliError::usage("Invalid Compose path variable"));
                }
                result.push('$');
                rest = suffix;
                continue;
            }
            let end = expression
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .unwrap_or(expression.len());
            let name = &expression[..end];
            rest = &expression[end..];
            names.insert(name.to_owned());
            let mut var = self.lookup(name, names)?;
            if braced {
                let (op, tail) = split_expression(rest)?;
                rest = tail;
                let op = if let Some(op) = op.strip_prefix(':') {
                    var = var.filter(|v| !v.is_empty());
                    op
                } else {
                    op
                };
                if let Some(default) = op.strip_prefix('-') {
                    if var.is_none() {
                        var = Some(self.expand_at(default, depth + 1, names)?);
                    }
                } else if let Some(alternate) = op.strip_prefix('+') {
                    if var.is_some() {
                        var = Some(self.expand_at(alternate, depth + 1, names)?);
                    }
                } else if op.starts_with('?') {
                    if var.is_none() {
                        return Err(CliError::usage(format!("Set {name} for this Compose path")));
                    }
                } else if !op.is_empty() {
                    return Err(CliError::usage("Unsupported Compose path expression"));
                }
            }
            result.push_str(var.as_deref().unwrap_or_default());
        }
        result.push_str(rest);
        Ok(result)
    }
}

// Find the closing brace without evaluating a fallback that may be unused.
fn split_expression(value: &str) -> CliResult<(&str, &str)> {
    let mut depth = 0;
    for (i, ch) in value.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' if depth == 0 => return Ok((&value[..i], &value[i + 1..])),
            '}' => depth -= 1,
            _ => {}
        }
    }
    Err(CliError::usage("Unclosed Compose path variable"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::RefCell, collections::BTreeMap, path::Path};

    #[test]
    fn env_file_dollars_follow_compose_quoting() {
        let vars = toml::Table::from_iter([("BASE".to_owned(), toml::Value::from("selected"))]);
        let mut project = Project {
            dir: ".".into(),
            root: Path::new("."),
            suite: Path::new("."),
            boundary: ".".into(),
            task_env: &vars,
            defaults: BTreeMap::new(),
            variables: &RefCell::default(),
        };
        project
            .read_defaults(
                r#"
# A comment with an apostrophe shouldn't change quoting
ONE='a\$BASE'
TWO="a\$BASE"
THREE=a\$BASE
FOUR='a$BASE'
FIVE=a$BASE
SIX="a$BASE"
SEVEN='a\\$BASE'
EIGHT="a\\$BASE"
"#,
                &BTreeSet::new(),
            )
            .unwrap();
        assert_eq!(
            project
                .expand("$ONE $TWO $THREE $FOUR $FIVE $SIX $SEVEN $EIGHT")
                .unwrap(),
            r"a\$BASE a$BASE a\selected a$BASE aselected aselected a\\$BASE a\selected"
        );
    }
}
