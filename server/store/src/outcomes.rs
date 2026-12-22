//! A statement that may finish jobs returns `columns` for each row it writes.
//! Its caller records them once the transaction commits, so a rolled-back
//! finish is never counted. A status or error code a kind newly reaches also
//! goes in `metrics::REACHABLE_OUTCOMES`, so its series starts at 0.
use crate::{db::Transaction, metrics, StoreError};
use deadpool_postgres::tokio_postgres::Row;

/// Why a job failed when its row doesn't say. As the TypeScript server's
/// `failureCode`, an artifact import's code comes first, then a failure count
/// at `max_attempts`.
#[derive(Clone, Copy)]
pub(crate) enum Failure {
    JobError,
    AttemptsExhausted,
    PreemptionsExhausted,
}

/// The metrics `kind` of `table`'s job: a source's import is a sync.
pub(crate) fn kind(table: &str) -> String {
    format!(
        "CASE WHEN {table}.kind='import' AND {table}.payload->'source' ? 'source_id' THEN 'sync'
           ELSE {table}.kind END"
    )
}

/// The outcome columns of `table`, its name or alias in the statement. A row
/// counts only if this transaction set its `finished_at`.
pub(crate) fn columns(table: &str) -> String {
    format!(
        "{} AS outcome_kind,
         coalesce((SELECT r.recipe_kind FROM grad_runs r WHERE r.id={table}.id),'none') AS outcome_recipe_kind,
         {table}.status AS outcome_status,
         greatest(0,extract(epoch FROM {table}.finished_at-{table}.created_at))::float8 AS outcome_seconds,
         {table}.payload->'artifact'->>'error_code' AS outcome_artifact_code,
         {table}.failed_attempts>={table}.max_attempts AS outcome_exhausted,
         coalesce({table}.finished_at=now(),false) AS outcome_finished",
        kind(table)
    )
}

/// `RETURNING` the outcome columns of an unaliased `grad_jobs`.
pub(crate) fn returning() -> String {
    format!(" RETURNING {}", columns("grad_jobs"))
}

/// grad_job_failures_total's `error_code` for a failed job.
fn error_code(artifact: Option<&str>, exhausted: bool, failure: Failure) -> &str {
    match artifact {
        Some(code @ ("invalid_artifact" | "source_unavailable")) => code,
        _ if exhausted => "attempts_exhausted",
        _ => match failure {
            Failure::JobError => "job_error",
            Failure::AttemptsExhausted => "attempts_exhausted",
            Failure::PreemptionsExhausted => "preemptions_exhausted",
        },
    }
}

struct Outcome {
    kind: String,
    recipe_kind: String,
    status: String,
    seconds: f64,
    error_code: Option<String>,
}

/// Jobs a transaction finished, not yet counted.
#[must_use = "record finished jobs once their transaction commits"]
#[derive(Default)]
pub(crate) struct Finished(Vec<Outcome>);

impl Finished {
    pub(crate) fn read(rows: &[Row], failure: Failure) -> Result<Self, StoreError> {
        let mut done = Vec::new();
        for row in rows {
            if !row.try_get::<_, bool>("outcome_finished")? {
                continue;
            }
            let status: String = row.try_get("outcome_status")?;
            let error_code = (status == "failed").then(|| {
                let artifact: Option<&str> = row.try_get("outcome_artifact_code")?;
                Ok::<_, StoreError>(error_code(
                    artifact,
                    row.try_get("outcome_exhausted")?,
                    failure,
                ))
            });
            done.push(Outcome {
                kind: row.try_get("outcome_kind")?,
                recipe_kind: row.try_get("outcome_recipe_kind")?,
                status,
                seconds: row.try_get("outcome_seconds")?,
                error_code: error_code.transpose()?.map(str::to_owned),
            });
        }
        Ok(Self(done))
    }

    pub(crate) fn add(&mut self, other: Self) {
        self.0.extend(other.0);
    }

    /// Count the jobs. Call this only after their transaction committed.
    pub(crate) fn record(self) {
        if self.0.is_empty() {
            return;
        }
        metrics::record(|outcomes| {
            for job in self.0 {
                if let Some(code) = job.error_code {
                    *outcomes
                        .failures
                        .entry((job.kind.clone(), job.recipe_kind.clone(), code))
                        .or_default() += 1;
                }
                outcomes
                    .durations
                    .entry((job.kind, job.recipe_kind, job.status))
                    .or_insert_with(|| metrics::Histogram::new(metrics::JOB_DURATION_BUCKETS))
                    .observe(job.seconds);
            }
        });
    }
}

/// Commit, then count the jobs the transaction finished.
pub(crate) async fn commit(tx: Transaction<'_>, done: Finished) -> Result<(), StoreError> {
    tx.commit().await?;
    done.record();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes_follow_the_typescript_precedence() {
        use Failure::*;
        for (artifact, exhausted, failure, code) in [
            (
                Some("invalid_artifact"),
                true,
                PreemptionsExhausted,
                "invalid_artifact",
            ),
            (
                Some("source_unavailable"),
                false,
                JobError,
                "source_unavailable",
            ),
            (Some("dataset_input"), false, JobError, "job_error"),
            (None, true, PreemptionsExhausted, "attempts_exhausted"),
            (None, false, AttemptsExhausted, "attempts_exhausted"),
            (None, false, PreemptionsExhausted, "preemptions_exhausted"),
            (None, false, JobError, "job_error"),
        ] {
            assert_eq!(error_code(artifact, exhausted, failure), code);
            assert!(metrics::JOB_ERROR_CODES.contains(&code));
        }
    }

    #[test]
    fn reachable_outcomes_cover_every_kind_with_known_codes() {
        let mut kinds = metrics::REACHABLE_OUTCOMES.map(|(kind, _, _)| kind);
        kinds.sort_unstable();
        let mut all = metrics::KINDS;
        all.sort_unstable();
        assert_eq!(kinds, all);
        for (_, _, codes) in metrics::REACHABLE_OUTCOMES {
            assert!(codes.iter().all(|c| metrics::JOB_ERROR_CODES.contains(c)));
        }
    }
}
