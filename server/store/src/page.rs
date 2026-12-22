use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde_json::{json, Value};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

use crate::{text, Store, StoreError};

#[derive(Clone, Debug)]
pub struct RunQuery {
    pub limit: u32,
    pub cursor: Option<String>,
    pub status: Vec<String>,
    pub q: Option<String>,
    pub project_id: Option<String>,
}

impl Default for RunQuery {
    fn default() -> Self {
        Self {
            limit: 50,
            cursor: None,
            status: Vec::new(),
            q: None,
            project_id: None,
        }
    }
}

pub(crate) fn encode_cursor(value: &Value) -> String {
    URL_SAFE_NO_PAD.encode(value.to_string())
}

pub(crate) fn decode_cursor(cursor: &str) -> Result<Value, StoreError> {
    if cursor.len() > 512 {
        return Err(StoreError::InvalidCursor);
    }
    let bytes = URL_SAFE_NO_PAD
        .decode(cursor)
        .map_err(|_| StoreError::InvalidCursor)?;
    serde_json::from_slice(&bytes).map_err(|_| StoreError::InvalidCursor)
}

fn page_key(cursor: &str) -> Result<(String, String), StoreError> {
    let (at, id): (String, String) =
        serde_json::from_value(decode_cursor(cursor)?).map_err(|_| StoreError::InvalidCursor)?;
    if id.contains('\0') || OffsetDateTime::parse(&at, &Rfc3339).is_err() || at.starts_with("0000")
    {
        return Err(StoreError::InvalidCursor);
    }
    Ok((at, id))
}

pub(crate) fn search(q: Option<&str>) -> Result<Option<&str>, StoreError> {
    let q = q.map(str::trim);
    if q.is_some_and(|s| s.is_empty() || s.chars().count() > 200 || s.contains('\0')) {
        return Err(StoreError::InvalidFilter);
    }
    Ok(q)
}

pub(crate) enum Filter<'a> {
    Any,
    Status,
    Eval,
    Import,
    Provider(Option<&'a str>),
    Name(Option<&'a str>),
}

impl Store {
    /// Imports use `query.q` as an exact dataset name and `query.status` for job states.
    pub async fn imports(&self, workspace: &str, query: &RunQuery) -> Result<Value, StoreError> {
        self.page(workspace, query, include_str!("import.sql"), Filter::Import)
            .await
    }

    pub async fn evals(&self, workspace: &str, query: &RunQuery) -> Result<Value, StoreError> {
        self.page(workspace, query, include_str!("eval.sql"), Filter::Eval)
            .await
    }

    pub async fn trainers(&self, workspace: &str, query: &RunQuery) -> Result<Value, StoreError> {
        self.page(workspace, query, include_str!("trainer.sql"), Filter::Any)
            .await
    }

    /// Each private SELECT projects only public fields and aliases its primary
    /// table to j. Bind every user filter, including the opaque cursor.
    pub(crate) async fn page(
        &self,
        workspace: &str,
        query: &RunQuery,
        select: &'static str,
        filter: Filter<'_>,
    ) -> Result<Value, StoreError> {
        if query.limit == 0 {
            return Err(StoreError::InvalidFilter);
        }
        let limit = query.limit.min(200) as usize;
        let q = search(query.q.as_deref())?;
        let key = query.cursor.as_deref().map(page_key).transpose()?;
        let (at, id) = key.unzip();
        let fetch = (limit + 1) as i64;
        let mut args: Vec<&(dyn deadpool_postgres::tokio_postgres::types::ToSql + Sync)> =
            vec![&workspace, &q, &at, &id, &fetch];
        let predicate = match &filter {
            Filter::Eval if !query.status.is_empty() => {
                args.push(&query.status);
                "AND publication.status = ANY($6::text[])"
            }
            Filter::Status | Filter::Import if !query.status.is_empty() => {
                args.push(&query.status);
                "AND j.status = ANY($6::text[])"
            }
            Filter::Provider(Some(provider)) => {
                args.push(provider);
                "AND j.provider=$6"
            }
            Filter::Name(Some(name)) => {
                args.push(name);
                "AND name = $6"
            }
            _ => "",
        };
        let project_filter = if let Some(id) = &query.project_id {
            args.push(id);
            format!("AND j.project_id = ${}", args.len())
        } else {
            String::new()
        };
        let matches_name = match filter {
            Filter::Import => "name = $2",
            _ => "strpos(lower(name), lower($2)) > 0 OR j.id = $2",
        };
        let sql = format!(
            r#"{select} AND j.workspace_id = $1
            AND ($2::text IS NULL OR {matches_name})
            AND ($3::text IS NULL OR (j.created_at, j.id COLLATE "C") < ($3::text::timestamptz, $4::text))
            {predicate} {project_filter}
            ORDER BY j.created_at DESC, j.id COLLATE "C" DESC LIMIT $5"#
        );
        let rows = self.db().await?.query(&sql, &args).await?;
        render(&rows, limit, |item| {
            Ok(json!([text(item, "created_at")?, text(item, "id")?]))
        })
    }

    pub async fn run_checkpoints(
        &self,
        workspace: &str,
        id: &str,
        query: &RunQuery,
    ) -> Result<Option<Value>, StoreError> {
        if query.limit == 0 {
            return Err(StoreError::InvalidFilter);
        }
        if self.run(workspace, id).await?.is_none() {
            return Ok(None);
        }
        let limit = query.limit.min(200) as usize;
        let (step, attempt, key) = if let Some(cursor) = &query.cursor {
            let (step, attempt, id): (i32, i32, String) =
                serde_json::from_value(decode_cursor(cursor)?)
                    .map_err(|_| StoreError::InvalidCursor)?;
            if step < 0 || attempt < 0 || id.contains('\0') {
                return Err(StoreError::InvalidCursor);
            }
            (Some(step), Some(attempt), Some(id))
        } else {
            (None, None, None)
        };
        let rows = self
            .db()
            .await?
            .query(
                include_str!("checkpoint.sql"),
                &[
                    &workspace,
                    &id,
                    &step,
                    &attempt,
                    &key,
                    &((limit + 1) as i64),
                ],
            )
            .await?;
        render(&rows, limit, |item| {
            Ok(json!([item["step"], item["attempt"], text(item, "id")?]))
        })
        .map(Some)
    }
}

fn render(
    rows: &[deadpool_postgres::tokio_postgres::Row],
    limit: usize,
    key: impl FnOnce(&Value) -> Result<Value, StoreError>,
) -> Result<Value, StoreError> {
    let data = rows
        .iter()
        .take(limit)
        .map(|row| row.try_get(0))
        .collect::<Result<Vec<Value>, _>>()?;
    let next = if rows.len() > limit {
        Some(encode_cursor(&key(&data[limit - 1])?))
    } else {
        None
    };
    Ok(json!({"data":data, "next_cursor":next}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cursor_keys_require_an_iso_timestamp_and_text() {
        for v in [
            json!([10]),
            json!(["no", "one"]),
            json!(["2026-02-29T00:00:00Z", "a"]),
            json!(["2026-05-01T10:00:00Z", "\0"]),
        ] {
            assert!(page_key(&encode_cursor(&v)).is_err());
        }
        let value = json!(["2026-01-02T03:04:05.001Z", "a_b"]);
        assert_eq!(page_key(&encode_cursor(&value)).unwrap().1, "a_b");
        assert!(decode_cursor(&"x".repeat(513)).is_err());
        assert!(search(Some(" ")).is_err());
    }
}
