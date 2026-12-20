//! Compose substitutions in local paths. Never evaluate shell commands.
use super::{BTreeSet, CliError, CliResult, Project};

// Compose also reads defaults used only by the container. Propagate a
// non-string dependency through aliases until a path needs its exact text.
#[derive(Clone)]
enum Expansion {
    Text(String),
    NeedsQuote(String),
}

#[derive(Clone)]
pub(super) struct DefaultValue {
    value: Expansion,
    dependencies: BTreeSet<String>,
}

// Compose only opens quotes at the start of a value. In particular,
// COLOR=#it's is a literal value and cannot affect the following line.
// Return the raw expression for expand_at, escaping literal dollars as $$.
fn env_value(raw: &str, lines: &mut std::str::Lines<'_>) -> CliResult<String> {
    let raw = raw.trim_start();
    let Some(quote @ ('\'' | '"')) = raw.chars().next() else {
        return Ok(raw
            .split_once(" #")
            .map_or(raw, |(s, _)| s)
            .trim_end()
            .to_owned());
    };

    let mut value = String::new();
    let mut line = &raw[1..];
    loop {
        let mut chars = line.chars().peekable();
        while let Some(c) = chars.next() {
            if c == quote {
                let tail = chars.collect::<String>();
                if !tail.trim().is_empty() && !tail.trim_start().starts_with('#') {
                    return Err(CliError::usage(
                        "Unexpected text after quoted Compose value",
                    ));
                }
                return Ok(value);
            }
            match (quote, c) {
                ('\'', '$') => value.push_str("$$"),
                // Single quotes preserve backslash pairs. Only an unpaired
                // backslash escapes the following apostrophe.
                ('\'', '\\') if chars.next_if_eq(&'\\').is_some() => value.push_str(r"\\"),
                ('\'', '\\') if chars.next_if_eq(&'\'').is_some() => value.push('\''),
                ('"', '\\') => match chars.next() {
                    Some('$') => value.push_str("$$"),
                    Some('n') => value.push('\n'),
                    Some('r') => value.push('\r'),
                    Some('t') => value.push('\t'),
                    Some(c @ ('"' | '\\')) => value.push(c),
                    Some(c) => {
                        value.push('\\');
                        value.push(c);
                    }
                    None => value.push('\\'),
                },
                _ => value.push(c),
            }
        }
        line = lines
            .next()
            .ok_or_else(|| CliError::usage("Unclosed quoted Compose value"))?;
        value.push('\n');
    }
}

impl Project<'_> {
    pub(super) fn check_shell_document(&self, doc: &super::Value) -> CliResult<()> {
        self.check_shell_values(doc)?;
        for section in ["secrets", "configs"] {
            if let Some(items) = doc[section].as_mapping() {
                for item in items.values() {
                    if let Some(source) = item["environment"].as_str() {
                        self.check_shell_name(&self.expand(source)?)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn check_shell_values(&self, value: &super::Value) -> CliResult<()> {
        use super::Value;
        match value {
            Value::Mapping(map) => {
                for (key, item) in map {
                    // List and null entries can pass through variables without a $.
                    if matches!(key.as_str(), Some("environment" | "args")) {
                        if let Some(keys) = item.as_sequence() {
                            for name in keys
                                .iter()
                                .filter_map(Value::as_str)
                                .filter(|s| !s.contains('='))
                            {
                                self.check_shell_name(name)?;
                            }
                        } else if let Some(keys) = item.as_mapping() {
                            for (name, value) in keys {
                                if value.is_null() {
                                    if let Some(name) = name.as_str() {
                                        self.check_shell_name(name)?;
                                    }
                                }
                            }
                        }
                    }
                    self.check_shell_values(item)?;
                }
            }
            Value::Sequence(items) => {
                for item in items {
                    self.check_shell_values(item)?;
                }
            }
            Value::Tagged(tag) => self.check_shell_values(&tag.value)?,
            Value::String(text) if text.contains('$') => {
                let mut names = BTreeSet::new();
                // An earlier invalid or required expression must not hide a
                // later task reference. Retain normal fallback semantics when
                // expansion succeeds.
                if self.expand_at(text, 0, &mut names).is_err() {
                    let mut rest = text.as_str();
                    while let Some((_, tail)) = rest.split_once('$') {
                        if let Some(literal) = tail.strip_prefix('$') {
                            rest = literal;
                            continue;
                        }
                        rest = tail.strip_prefix('{').unwrap_or(tail);
                        let name = rest
                            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                            .next()
                            .unwrap();
                        if !name.is_empty() {
                            names.insert(name.to_owned());
                        }
                    }
                }
                for name in names {
                    self.check_shell_name(&name)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn check_shell_name(&self, name: &str) -> CliResult<()> {
        if let Some(Expansion::NeedsQuote(key)) = self.lookup(name, &mut BTreeSet::new()) {
            return Err(CliError::usage(format!(
                "Quote environment.env.{key} in task.toml to specify its exact Compose value"
            )));
        }
        Ok(())
    }

    pub(super) fn expand(&self, value: &str) -> CliResult<String> {
        let mut names = BTreeSet::new();
        let result = self.expand_at(value, 0, &mut names)?;
        self.variables.borrow_mut().extend(names);
        match result {
            Expansion::Text(text) => Ok(text),
            Expansion::NeedsQuote(name) => Err(CliError::usage(format!(
                "Quote environment.env.{name} in task.toml to specify its exact Compose value"
            ))),
        }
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
        let mut lines = text.trim_start_matches('\u{feff}').lines();
        while let Some(line) = lines.next() {
            let line = line.trim_start();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line = line
                .strip_prefix("export")
                .filter(|s| s.starts_with(char::is_whitespace))
                .map(str::trim_start)
                .unwrap_or(line);
            let (name, raw) = line
                .split_once(['=', ':'])
                .map_or((line, None), |(key, value)| (key, Some(value)));
            let name = name.trim_end();
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
            {
                return Err(CliError::usage("Invalid Compose environment variable name"));
            }
            // Bare keys inherit the existing value. KEY= explicitly sets an empty value.
            let Some(raw) = raw else { continue };
            let value = env_value(raw, &mut lines)?;
            if !inherited.contains(name) {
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
                    name.to_owned(),
                    DefaultValue {
                        value,
                        dependencies,
                    },
                );
            }
        }
        Ok(())
    }

    fn lookup(&self, name: &str, names: &mut BTreeSet<String>) -> Option<Expansion> {
        if let Some(value) = self.task_env.get(name) {
            return Some(match crate::commands::envs_verify::harbor_scalar(value) {
                Some(text) => Expansion::Text(text),
                None => Expansion::NeedsQuote(name.to_owned()),
            });
        }
        std::env::var(name).ok().map(Expansion::Text).or_else(|| {
            let default = self.defaults.get(name)?;
            names.extend(default.dependencies.iter().cloned());
            Some(default.value.clone())
        })
    }

    fn expand_at(
        &self,
        value: &str,
        depth: usize,
        names: &mut BTreeSet<String>,
    ) -> CliResult<Expansion> {
        if depth > 64 {
            return Err(CliError::usage("Too many nested Compose path expressions"));
        }
        let mut rest = value;
        let mut result = String::new();
        let mut deferred = None;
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
            let mut var = self.lookup(name, names);
            if braced {
                let (op, tail) = split_expression(rest)?;
                rest = tail;
                let op = if let Some(op) = op.strip_prefix(':') {
                    var = var.filter(|v| !matches!(v, Expansion::Text(t) if t.is_empty()));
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
            match var {
                Some(Expansion::Text(text)) => result.push_str(&text),
                // Keep parsing so a later required variable still gets checked.
                Some(value @ Expansion::NeedsQuote(_)) => deferred = Some(value),
                None => {}
            }
        }
        result.push_str(rest);
        Ok(deferred.unwrap_or(Expansion::Text(result)))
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
COLOR=#it's
CACHE='C:\logs\\'
ODD='left\\\'right'
GRAD_UNSET_TEST
GRAD_EMPTY_TEST=
CTX=$BASE/ctx
LABEL=it's plain text # ignored '
export NOTE='first
second $BASE'
QUOTED="it's $BASE" # ignored '
SINGLE='it\'s $BASE'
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
        // A lookup would give the caller's shell precedence over these defaults.
        assert!(!project.defaults.contains_key("GRAD_UNSET_TEST"));
        for (key, expected) in [
            ("GRAD_EMPTY_TEST", ""),
            ("COLOR", "#it's"),
            ("CACHE", r"C:\logs\\"),
            ("ODD", r"left\\'right"),
            ("CTX", "selected/ctx"),
            ("LABEL", "it's plain text"),
            ("NOTE", "first\nsecond $BASE"),
            ("QUOTED", "it's selected"),
            ("SINGLE", "it's $BASE"),
            ("ONE", r"a\$BASE"),
            ("TWO", "a$BASE"),
            ("THREE", r"a\selected"),
            ("FOUR", "a$BASE"),
            ("FIVE", "aselected"),
            ("SIX", "aselected"),
            ("SEVEN", r"a\\$BASE"),
            ("EIGHT", r"a\selected"),
        ] {
            let Expansion::Text(actual) = &project.defaults[key].value else {
                panic!("expected a string for {key}");
            };
            assert_eq!(actual, expected, "{key}");
        }
    }
}
