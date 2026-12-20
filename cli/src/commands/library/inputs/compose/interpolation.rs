//! Compose substitutions in local paths. Never evaluate shell commands.
use super::{CliError, CliResult, Project};

impl Project<'_> {
    pub(super) fn expand(&self, value: &str) -> CliResult<String> {
        self.expand_at(value, 0)
    }

    fn expand_at(&self, value: &str, depth: usize) -> CliResult<String> {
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
            self.variables.borrow_mut().insert(name.to_owned());
            // The provider overlays task variables on the process environment.
            let mut var = self
                .task_env
                .get(name)
                .cloned()
                .or_else(|| std::env::var(name).ok())
                .or_else(|| self.defaults.get(name).cloned());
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
                        var = Some(self.expand_at(default, depth + 1)?);
                    }
                } else if let Some(alternate) = op.strip_prefix('+') {
                    if var.is_some() {
                        var = Some(self.expand_at(alternate, depth + 1)?);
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
