//! Dataset folds (docs/DATASET_STORAGE.md). Only a worker's `dataset` job
//! merges a dataset's parts (`dataset_jobs.run_fold`), one bounded chunk of
//! versions at a time, so the API never holds a dataset in memory. A minor
//! fold rewrites the delta; a major fold rewrites the base, bucket by bucket.
use crate::db::Transaction;
use crate::{
    limits::Pool,
    new_id,
    outcomes::{self, Failure, Finished},
    queue::job_blob,
    text,
    timing::{self, Timed},
    Store, StoreError,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, StoreError>;

/// Rows past which a major fold splits a dataset into 2^SPLIT_BITS buckets.
const SPLIT_ROWS: i64 = 4_000_000;
const SPLIT_BITS: i32 = 6;
/// Past SPLIT_ROWS a major fold keeps buckets at or under this many rows, two
/// bits at a time: a 2M-row bucket peaked at 1.4 GB in a 2 GiB worker.
const BUCKET_ROWS: i64 = 1_000_000;
const MAX_BITS: i32 = 12;
/// Rows per base file: a bucket spans a few files sorted by time.
const FOLD_FILE_ROWS: i64 = 256_000;
const FOLD_ATTEMPTS: i32 = 3;
const PREPARATION_LIMIT: i32 = 3;

#[derive(Clone, Copy)]
pub(crate) struct FoldSettings {
    /// The delta folds into the base past this fraction of the base's rows,
    major_ratio: f64,
    /// or past this many rows, whichever is smaller.
    major_rows: i64,
    /// Delta rows past which a dataset without a base gets one.
    base_min_rows: i64,
    /// A split dataset folds at most this often, on commits and in maintenance.
    interval_seconds: f64,
    /// One fold takes at most this many pending rows and parts (whole
    /// versions, at least one), so memory, disk and time per fold stay bounded.
    max_rows: i64,
    max_parts: usize,
    /// The most pending rows any one fold takes, however big the base.
    max_chunk_rows: i64,
}

pub(crate) const SETTINGS: FoldSettings = FoldSettings {
    major_ratio: 0.1,
    major_rows: 20_000_000,
    base_min_rows: 100_000,
    interval_seconds: 120.,
    max_rows: 16_000_000,
    max_parts: 10_000,
    max_chunk_rows: 128_000_000,
};

/// A version is indivisible. Reject oversized imports before advancing the head.
/// The default byte budget is the documented 128M-row scratch estimate.
pub(crate) fn import_fits(parts: usize, rows: i64, bytes: i64) -> bool {
    parts <= SETTINGS.max_parts && rows <= SETTINGS.max_chunk_rows && bytes <= input_budget()
}

fn input_budget() -> i64 {
    std::env::var("GRAD_DATASET_FOLD_MAX_INPUT_BYTES")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(57_600_000_000)
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct FoldFile {
    bucket: i32,
    ordinal: i32,
    key: String,
    rows: i64,
    records: i64,
    bytes: i64,
    min_ts: Option<String>,
    max_ts: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Fold {
    id: String,
    bucket_bits: i32,
    rows: i64,
    records: i64,
    /// Seconds since the epoch.
    created_at: f64,
    files: Vec<FoldFile>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Part {
    version: i32,
    key: String,
    rows: i64,
    bytes: i64,
    resets: bool,
}

/// What a fold reads: the last ready version's base and delta, and the parts
/// committed since, up to `version`. Kept on the job while it runs.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct FoldInput {
    dataset_id: String,
    workspace_id: String,
    pub(crate) version: i32,
    ready_version: i32,
    head: i32,
    base: Option<Fold>,
    delta: Option<Fold>,
    pub(crate) parts: Vec<Part>,
    #[serde(default)]
    mode: String,
    #[serde(default)]
    bucket_bits: i32,
}

impl FoldInput {
    /// A replay or URL refresh must still match the lease's workspace and dataset.
    fn check_keys(&self, objects: Option<&crate::Objects>, ws: &str, dataset: &str) -> Result<()> {
        if self.workspace_id != ws || self.dataset_id != dataset {
            return Err(StoreError::InvalidRecord);
        }
        for fold in self.base.iter().chain(&self.delta) {
            for file in &fold.files {
                super::check_dataset_key(objects, ws, &file.key)?;
            }
        }
        for part in &self.parts {
            super::check_dataset_key(objects, ws, &part.key)?;
        }
        Ok(())
    }
}

enum Window {
    Nothing,
    Unsupported,
    Input(Box<FoldInput>),
}

/// A major fold's bucket bits for `rows` rows.
pub(crate) fn split_bits(rows: i64) -> i32 {
    if rows <= SPLIT_ROWS {
        return 0;
    }
    let mut bits = SPLIT_BITS;
    while bits < MAX_BITS && rows > BUCKET_ROWS << bits {
        bits += 2;
    }
    bits
}

/// Minor or major, and the result's bucket bits. A dataset gets a base once
/// its delta passes `base_min_rows`, so a fold rewrites the delta and not the
/// whole dataset.
fn fold_plan(input: &FoldInput, s: &FoldSettings) -> (&'static str, i32) {
    let delta_rows = input.delta.as_ref().map_or(0, |d| d.rows)
        + input.parts.iter().map(|p| p.rows).sum::<i64>();
    let base_rows = input.base.as_ref().map_or(0, |b| b.rows);
    let bits = input
        .base
        .as_ref()
        .map_or(0, |b| b.bucket_bits)
        .max(split_bits(base_rows + delta_rows));
    if input.version == input.ready_version && input.delta.is_some() && input.parts.is_empty() {
        return ("major", bits);
    }
    match &input.base {
        None if delta_rows > s.base_min_rows => ("major", bits),
        None => ("minor", 0),
        Some(base) => {
            let cap = (s.major_ratio * base_rows as f64).min(s.major_rows as f64);
            if delta_rows as f64 > cap {
                ("major", bits)
            } else {
                ("minor", base.bucket_bits)
            }
        }
    }
}

/// A split dataset folds at most every interval, except while a backlog folds
/// in chunks (each chunk's completion queues the next at once).
fn throttled(input: &FoldInput, s: &FoldSettings, now: f64) -> bool {
    let Some(base) = &input.base else {
        return false;
    };
    if base.rows < SPLIT_ROWS || input.head > input.version {
        return false;
    }
    let last = base
        .created_at
        .max(input.delta.as_ref().map_or(0., |d| d.created_at));
    now - last < s.interval_seconds
}

/// Sets the fold's chunk: whole versions from `from` within `max_rows` and
/// `max_parts` (and at least the first), or every one up to the head, and
/// their parts in fold order.
async fn chunk(
    tx: &Transaction<'_>,
    input: &mut FoldInput,
    from: (i32, i32, i64),
    published: i32,
    max_rows: i64,
    max_parts: usize,
) -> Result<()> {
    const WINDOW: &str = "dataset_id=$1 AND version<=$2 AND key IS NOT NULL
        AND (version,coalesce(batch,2147483647),id)>=($3::int4,$4::int4,$5::int8)";
    let remaining = input_budget().saturating_sub(
        input
            .delta
            .iter()
            .flat_map(|d| &d.files)
            .map(|f| f.bytes)
            .sum::<i64>(),
    );
    let row = tx
        .query_one(
            &format!(
                "WITH v AS (SELECT version,sum(coalesce(rows,0)) AS r,count(*) AS n,sum(coalesce(bytes,0)) AS b,
                   bool_or((job_id IS NOT NULL OR push_sha256 IS NOT NULL) AND version>$8::int4) AS publish
                   FROM grad_dataset_parts WHERE {WINDOW} GROUP BY version),
                 c AS (SELECT version,publish,sum(r) OVER w<=$6::int8 AND sum(n) OVER w<=$7::int8 AND sum(b) OVER w<=$9::int8 AS fits FROM v
                   WINDOW w AS (ORDER BY version))
                 -- Publish each pending import or append separately so it gets a readable version.
                 SELECT least(min(version) FILTER (WHERE publish),
                   CASE WHEN coalesce(bool_and(fits),true) THEN $2::int4
                   ELSE coalesce(max(version) FILTER (WHERE fits),min(version)) END) FROM c"
            ),
            &[
                &input.dataset_id,
                &input.head,
                &from.0,
                &from.1,
                &from.2,
                &max_rows,
                &(max_parts as i64),
                &published,
                &remaining,
            ],
        )
        .await?;
    input.version = row.try_get(0)?;
    input.parts = tx
        .query(
            &format!(
                "SELECT version,key,coalesce(rows,0),coalesce(bytes,0),resets FROM grad_dataset_parts
                 WHERE {WINDOW} AND version<=$6 ORDER BY version,coalesce(batch,2147483647),id"
            ),
            &[
                &input.dataset_id,
                &input.head,
                &from.0,
                &from.1,
                &from.2,
                &input.version,
            ],
        )
        .await?
        .into_iter()
        .map(|r| {
            Ok(Part {
                version: r.try_get(0)?,
                key: r.try_get(1)?,
                rows: r.try_get(2)?,
                bytes: r.try_get(3)?,
                resets: r.try_get(4)?,
            })
        })
        .collect::<Result<_>>()?;
    // A previous fold can expand a small input into a wider delta after
    // admission. Compact it alone and resume the pending version afterwards.
    // An already committed version (or expanded delta) must be able to
    // progress by itself even after an operator lowers the admission limit.
    if input.delta.is_some() && input.parts.iter().map(|p| p.bytes).sum::<i64>() > remaining {
        input.parts.clear();
        input.version = input.ready_version;
    }
    Ok(())
}

fn files(fold: Option<&Fold>, records: bool) -> Vec<Value> {
    fold.into_iter()
        .flat_map(|f| &f.files)
        .map(|f| {
            let mut file = json!({"bucket":f.bucket,"key":f.key,"bytes":f.bytes,"rows":f.rows});
            if records {
                file["records"] = json!(f.records);
            }
            file
        })
        .collect()
}

fn integer(v: &Value, key: &str) -> Result<i64> {
    v[key]
        .as_i64()
        .filter(|n| *n >= 0)
        .ok_or(StoreError::InvalidRecord)
}

fn small(v: &Value, key: &str) -> Result<i32> {
    i32::try_from(integer(v, key)?).map_err(|_| StoreError::InvalidRecord)
}

fn digest(v: &Value, key: &str) -> Result<String> {
    let s = text(v, key)?;
    if s.len() != 64 || !s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(StoreError::InvalidRecord);
    }
    Ok(s.into())
}

async fn load_fold(tx: &Transaction<'_>, id: Option<String>) -> Result<Option<Fold>> {
    let Some(id) = id else {
        return Ok(None);
    };
    let Some(row) = tx
        .query_opt(
            "SELECT bucket_bits::int4,rows,records,extract(epoch FROM created_at)::float8
             FROM grad_dataset_folds WHERE id=$1",
            &[&id],
        )
        .await?
    else {
        return Ok(None);
    };
    let files = tx
        .query(
            "SELECT bucket,ordinal,key,rows,records,bytes,min_ts::text,max_ts::text
             FROM grad_dataset_fold_files WHERE fold_id=$1 ORDER BY bucket,ordinal",
            &[&id],
        )
        .await?
        .into_iter()
        .map(|f| {
            Ok(FoldFile {
                bucket: f.try_get(0)?,
                ordinal: f.try_get(1)?,
                key: f.try_get(2)?,
                rows: f.try_get(3)?,
                records: f.try_get(4)?,
                bytes: f.try_get(5)?,
                min_ts: f.try_get(6)?,
                max_ts: f.try_get(7)?,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Some(Fold {
        id,
        bucket_bits: row.try_get(0)?,
        rows: row.try_get(1)?,
        records: row.try_get(2)?,
        created_at: row.try_get(3)?,
        files,
    }))
}

/// A pending version below a ready one is covered by it (an inline merge read
/// its parts too), so it never folds: supersede it.
pub(super) async fn supersede_covered(tx: &Transaction<'_>, dataset: &str) -> Result<()> {
    // The published ready version counts too: its row is ready, whatever it said.
    // Persist terminal failures with the version change. Both upload dedupe
    // and the public endpoint must agree that a fresh attempt is possible.
    tx.execute(
        "WITH changed AS (
           UPDATE grad_dataset_versions v SET
             state=CASE WHEN v.version=d.ready_version THEN 'ready' ELSE 'superseded' END,
             ready_at=CASE WHEN v.version=d.ready_version THEN coalesce(v.ready_at,now()) ELSE v.ready_at END
           FROM grad_datasets d WHERE d.id=$1 AND v.dataset_id=$1 AND v.state='pending'
             AND v.version<=greatest(d.ready_version,(SELECT coalesce(max(version),0) FROM grad_dataset_versions
               WHERE dataset_id=$1 AND state='ready')) RETURNING v.version,v.state,d.ready_version),
         released AS (
           -- A reset dropped these rows. Allow a fresh import, preserving
           -- older keyed pushes whose only retry evidence is the digest.
           UPDATE grad_dataset_parts p SET push_sha256=NULL FROM changed c
           WHERE c.state='superseded' AND p.dataset_id=$1 AND p.version=c.version
             AND p.push_sha256 IS NOT NULL
             -- Older inline imports used the owning job ID as the append key.
             AND (p.idempotency_key IS NULL OR p.request_hash IS NOT NULL OR EXISTS (
                 SELECT FROM grad_jobs i WHERE i.id=p.idempotency_key AND i.kind='import'
                   AND i.payload->'source'->>'kind'='upload' AND i.payload->>'dataset_id'=p.dataset_id
                   AND i.payload->>'dataset_version'=p.version::text))
             AND EXISTS (SELECT FROM grad_dataset_parts r WHERE r.dataset_id=$1 AND r.resets
                         AND r.version>p.version AND r.version<=c.ready_version))
         UPDATE grad_jobs j SET status='failed',updated_at=now(),
            last_error='Import version superseded before publication. Check the latest dataset version.'
         -- Inline imports may share a push's version without owning a part.
         WHERE EXISTS (SELECT FROM changed WHERE state='superseded')
           AND j.workspace_id=(SELECT workspace_id FROM grad_datasets WHERE id=$1)
           AND j.kind='import' AND j.status='completed' AND j.payload->>'dataset_id'=$1
           AND j.payload->>'dataset_version' IN (SELECT version::text FROM changed WHERE state='superseded')",
        &[&dataset],
    ).await?;
    Ok(())
}

/// Closes the attempt. The worker's key stays, so only that worker's retried
/// completion is answered (`closed_fold`), as in v0.4.2.
async fn finish(
    tx: &Transaction<'_>,
    id: &str,
    status: &str,
    error: Option<&str>,
    cause: Failure,
) -> Result<Finished> {
    let rows = tx
        .query(
            &format!(
                "UPDATE grad_jobs SET status=$2,last_error=$3,worker_id=NULL,lease_expires_at=NULL,
           updated_at=now(),finished_at=CASE WHEN $2='queued' THEN NULL ELSE now() END WHERE id=$1{}",
                outcomes::returning()
            ),
            &[&id, &status, &error],
        )
        .await?;
    Finished::read(&rows, cause)
}

// The caller holds the job lock. Planning can write versions and supersede
// imports, so bind the dataset before any planning, including during recovery.
pub(super) async fn finish_unowned_fold(
    tx: &Transaction<'_>,
    job: &str,
    ws: &str,
    dataset: &str,
) -> Result<Option<(&'static str, Finished)>> {
    if tx
        .query_opt(
            "SELECT FROM grad_datasets WHERE id=$1 AND workspace_id=$2 FOR NO KEY UPDATE",
            &[&dataset, &ws],
        )
        .await?
        .is_some()
    {
        return Ok(None);
    }
    // A deleted dataset has no work left. Preserve successful no-op
    // completion without replaying a cached plan or queuing another fold.
    let (status, error) = if tx
        .query_opt("SELECT FROM grad_datasets WHERE id=$1", &[&dataset])
        .await?
        .is_some()
    {
        ("failed", Some("Invalid dataset input"))
    } else {
        ("completed", None)
    };
    let done = finish(tx, job, status, error, Failure::JobError).await?;
    Ok(Some((status, done)))
}

async fn lock(
    tx: &Transaction<'_>,
    id: &str,
    req: &Value,
) -> Result<deadpool_postgres::tokio_postgres::Row> {
    tx.query_opt(
        "SELECT payload,max_attempts,workspace_id FROM grad_jobs WHERE id=$1 AND kind='dataset' AND payload->>'op'='fold'
           AND status='running' AND attempt=$2 AND worker_id=$3 AND worker_key=$4 AND lease_expires_at>now() FOR UPDATE",
        &[&id, &small(req, "attempt")?, &text(req, "worker_id")?, &text(req, "worker_key")?],
    )
    .await?
    .ok_or(StoreError::Conflict)
}

impl Store {
    /// A fold's input, or none: nothing pending, or a part not in Parquet.
    pub(crate) async fn fold_input(
        &self,
        tx: &Transaction<'_>,
        dataset: &str,
    ) -> Result<Option<FoldInput>> {
        Ok(match self.fold_window(tx, dataset).await? {
            Window::Input(input) => Some(*input),
            Window::Nothing | Window::Unsupported => None,
        })
    }

    /// Whether the dataset's pending versions hold a part that no fold reads
    /// (JSONL, written before Parquet datasets).
    pub(crate) async fn fold_blocked(&self, tx: &Transaction<'_>, dataset: &str) -> Result<bool> {
        Ok(matches!(
            self.fold_window(tx, dataset).await?,
            Window::Unsupported
        ))
    }

    async fn fold_window(&self, tx: &Transaction<'_>, dataset: &str) -> Result<Window> {
        let Some(row) = tx
            .query_opt(
                "SELECT workspace_id,version FROM grad_datasets WHERE id=$1",
                &[&dataset],
            )
            .await?
        else {
            return Ok(Window::Nothing);
        };
        let head: i32 = row.try_get(1)?;
        if head == 0 {
            return Ok(Window::Nothing);
        }
        // A version committed without a state row becomes pending, so a fold can make it ready.
        tx.execute(
            "INSERT INTO grad_dataset_versions(dataset_id,version,created_at)
             SELECT $1,v,now() FROM generate_series(coalesce((SELECT max(version) FROM grad_dataset_versions
               WHERE dataset_id=$1),0)+1,$2::int) v ON CONFLICT DO NOTHING",
            &[&dataset, &head],
        )
        .await?;
        supersede_covered(tx, dataset).await?;
        let ready: i32 = tx
            .query_one(
                "SELECT greatest((SELECT ready_version FROM grad_datasets WHERE id=$1),
                   coalesce(max(version),0)) FROM grad_dataset_versions WHERE dataset_id=$1 AND state='ready'",
                &[&dataset],
            )
            .await?
            .try_get(0)?;
        if ready >= head {
            return Ok(Window::Nothing);
        }
        // A fold builds on the last version a fold wrote. Versions this server
        // made ready by merging inline have no files to build on: folds catch
        // them up in bounded chunks, each recording its files on its job, so a
        // ready version's read plan never changes under its readers.
        let folded = tx
            .query_opt(
                "SELECT version,base_fold,delta_fold FROM (
                   SELECT version,base_fold,delta_fold FROM grad_dataset_versions
                   WHERE dataset_id=$1 AND state IN ('ready','superseded')
                     AND (base_fold IS NOT NULL OR delta_fold IS NOT NULL)
                   UNION ALL
                   SELECT (payload#>>'{result,version}')::int,payload#>>'{result,base_fold}',payload#>>'{result,delta_fold}'
                   FROM grad_jobs WHERE kind='dataset' AND payload->>'op'='fold' AND status='completed'
                     AND payload->>'dataset_id'=$1 AND workspace_id=$2 AND payload#>>'{result,version}' IS NOT NULL) c
                 ORDER BY version DESC,delta_fold NULLS FIRST LIMIT 1",
                &[&dataset, &row.try_get::<_, &str>(0)?],
            )
            .await?;
        let (mut after, base, delta) = match folded {
            Some(r) => (r.try_get(0)?, r.try_get(1)?, r.try_get(2)?),
            None => (0, None, None),
        };
        let mut base = load_fold(tx, base).await?;
        let mut delta = load_fold(tx, delta).await?;
        // The parts since `after`, in the order the server's readers merge them
        // (load_parts: version, batch with NULLs last, id). A reset on a part
        // without a file counts too. PostgreSQL finds the reset and the chunk,
        // so the API holds only the chunk's parts, however long the backlog.
        let reset = tx
            .query_opt(
                "SELECT version,coalesce(batch,2147483647),id FROM grad_dataset_parts
                 WHERE dataset_id=$1 AND version>$2 AND version<=$3 AND resets
                 ORDER BY version DESC,coalesce(batch,2147483647) DESC,id DESC LIMIT 1",
                &[&dataset, &after, &head],
            )
            .await?;
        // A full resync since: the fold starts over from its resetting part.
        let from: (i32, i32, i64) = match reset {
            Some(r) => {
                base = None;
                delta = None;
                after = 0;
                (r.try_get(0)?, r.try_get(1)?, r.try_get(2)?)
            }
            None => (after + 1, i32::MIN, i64::MIN),
        };
        const WINDOW: &str = "dataset_id=$1 AND version<=$2 AND key IS NOT NULL
            AND (version,coalesce(batch,2147483647),id)>=($3::int4,$4::int4,$5::int8)";
        // Only a part the fold reads can block it.
        let blocked: bool = tx
            .query_one(
                &format!("SELECT EXISTS(SELECT 1 FROM grad_dataset_parts WHERE {WINDOW} AND (format<>'parquet' OR starts_with(key,'/encrypted/')))"),
                &[&dataset, &head, &from.0, &from.1, &from.2],
            )
            .await?
            .try_get(0)?;
        if blocked {
            return Ok(Window::Unsupported);
        }
        // A chunk is at least the base's size, so a major fold's base at least
        // doubles, and at most max_chunk_rows, so its inputs fit a worker's disk.
        let max_rows = SETTINGS
            .max_rows
            .max(base.as_ref().map_or(0, |b| b.rows))
            .min(SETTINGS.max_chunk_rows);
        let mut input = FoldInput {
            dataset_id: dataset.into(),
            workspace_id: row.try_get(0)?,
            version: head,
            ready_version: after,
            head,
            base,
            delta,
            parts: Vec::new(),
            mode: String::new(),
            bucket_bits: 0,
        };
        chunk(tx, &mut input, from, ready, max_rows, SETTINGS.max_parts).await?;
        Ok(Window::Input(Box::new(input)))
    }

    /// Queues a fold of the dataset's pending versions unless one is queued or
    /// running; whether a fold is now queued or running.
    pub(crate) async fn request_fold(
        &self,
        tx: &Transaction<'_>,
        dataset: &str,
        continuing: bool,
    ) -> Result<bool> {
        supersede_covered(tx, dataset).await?;
        let Some(row) = tx
            .query_opt(
                "SELECT d.workspace_id,d.version>greatest(d.ready_version,coalesce((SELECT max(version)
                   FROM grad_dataset_versions v WHERE v.dataset_id=d.id AND v.state='ready'),0)),d.metadata ? 'view'
                 FROM grad_datasets d WHERE d.id=$1",
                &[&dataset],
            )
            .await?
        else {
            return Ok(false);
        };
        if !row.try_get::<_, bool>(1)? {
            return Ok(false);
        }
        let active = tx
            .query_opt(
                "SELECT 1 FROM grad_jobs WHERE kind='dataset' AND payload->>'op'='fold'
                 AND status IN ('queued','running') AND payload->>'dataset_id'=$1",
                &[&dataset],
            )
            .await?;
        if active.is_some() {
            return Ok(true);
        }
        // A view folds once its filter has written its matches, never before.
        if row.try_get::<_, bool>(2)? {
            let filter = tx
                .query_opt(
                    "SELECT status FROM grad_jobs WHERE kind='dataset' AND payload->>'op'='filter'
                     AND payload->>'dataset_id'=$1 ORDER BY created_at DESC,id COLLATE \"C\" DESC LIMIT 1",
                    &[&dataset],
                )
                .await?;
            if filter.is_some_and(|f| f.get::<_, &str>(0) != "completed") {
                return Ok(false);
            }
        }
        // A fold that keeps failing backs off (1 min, doubling, at most an hour).
        let failures = tx
            .query_one(
                "SELECT count(*)::int4,extract(epoch FROM now()-max(finished_at))::float8 FROM grad_jobs
                 WHERE kind='dataset' AND payload->>'op'='fold' AND payload->>'dataset_id'=$1
                   AND workspace_id=$2 AND status='failed' AND finished_at>coalesce(
                     (SELECT max(created_at) FROM grad_dataset_folds WHERE dataset_id=$1),'epoch'::timestamptz)",
                &[&dataset, &row.try_get::<_, &str>(0)?],
            )
            .await?;
        let count: i32 = failures.try_get(0)?;
        if let Some(since) = failures.try_get::<_, Option<f64>>(1)? {
            let backoff = (60. * 2f64.powi(count - 1)).min(3600.);
            if count > 0 && since < backoff {
                return Ok(false);
            }
        }
        let Some(input) = self.fold_input(tx, dataset).await? else {
            return Ok(false);
        };
        let now: f64 = tx
            .query_one("SELECT extract(epoch FROM now())::float8", &[])
            .await?
            .try_get(0)?;
        if !continuing && throttled(&input, &SETTINGS, now) {
            return Ok(false);
        }
        // grad_jobs_one_active_fold: another replica may have queued it first.
        tx.execute(
            "INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
             VALUES($1,$2,'dataset','queued',$3,$4,now(),now()) ON CONFLICT DO NOTHING",
            &[
                &new_id("dsj"),
                &row.try_get::<_, &str>(0)?,
                &FOLD_ATTEMPTS,
                &json!({"dataset_id":dataset,"op":"fold","fold":null,"params":null,"result":null}),
            ],
        )
        .await?;
        Ok(true)
    }

    /// Leases a fold to a dataset worker with its input as storage keys; the
    /// API signs them. A fold with nothing left to fold completes unclaimed.
    pub async fn claim_fold(&self, req: &Value) -> Result<Option<Value>> {
        let mut client = self.db().await?;
        let tx = client.transaction().await?;
        let lease = req["lease_seconds"].as_i64().unwrap_or(120).clamp(10, 3600) as i32;
        let expired = tx
            .query(
                &format!(
                    "UPDATE grad_jobs SET status='failed',finished_at=now(),updated_at=now(),lease_expires_at=NULL,
               worker_key=NULL,worker_id=NULL,last_error='Dataset worker lease expired'
             WHERE kind='dataset' AND payload->>'op'='fold' AND status='running' AND attempt>=max_attempts
               AND lease_expires_at<=now(){}",
                    outcomes::returning()
                ),
                &[],
            )
            .await?;
        let mut done = Finished::read(&expired, Failure::AttemptsExhausted)?;
        let worker = text(req, "worker_id")?;
        let key = text(req, "worker_key")?;
        let held = crate::queue::held_job(&tx, "dataset", worker, key).await?;
        let replay = held.is_some();
        let mut skipped = Vec::new();
        let id = loop {
            let id = match &held {
                Some(id) => id.clone(),
                None => {
                    let Some(id) = self.candidate(&tx, Pool::Dataset(&skipped)).await? else {
                        outcomes::commit(tx, done).await?;
                        return Ok(None);
                    };
                    id
                }
            };
            // Never wait behind an append while holding the queue lock. Compare
            // visibility and lockability in one snapshot so a busy owner is
            // neither retired as foreign nor charged a lease attempt.
            let busy: bool = tx
                .query_one(
                    "SELECT EXISTS (SELECT FROM grad_datasets d
                   WHERE d.id=j.payload->>'dataset_id' AND d.workspace_id=j.workspace_id)
                 AND NOT EXISTS (SELECT FROM grad_datasets d
                   WHERE d.id=j.payload->>'dataset_id' AND d.workspace_id=j.workspace_id
                   FOR NO KEY UPDATE SKIP LOCKED)
                 FROM grad_jobs j WHERE j.id=$1",
                    &[&id],
                )
                .await?
                .try_get(0)?;
            if !busy {
                break id;
            }
            if replay {
                // held_job locked this worker's live attempt. Renew only its
                // lease until we can recheck ownership and return the plan.
                tx.execute(
                    "UPDATE grad_jobs SET lease_seconds=$2,updated_at=now(),
                       lease_expires_at=greatest(lease_expires_at,now()+make_interval(secs=>$2::int))
                     WHERE id=$1 AND payload->>'op'='fold'",
                    &[&id, &lease],
                )
                .await?;
                outcomes::commit(tx, done).await?;
                return Ok(None);
            }
            skipped.push(id);
        };
        let row = tx
            .query_one(
                &format!(
                    "UPDATE grad_jobs SET status='running',attempt=attempt+(NOT $5::bool)::int,worker_id=$1,worker_key=$2,
                   lease_seconds=$3,lease_expires_at=now()+make_interval(secs=>$3::int),updated_at=now(),last_error=NULL
                 WHERE id=$4 RETURNING workspace_id,attempt,to_jsonb(lease_expires_at),payload,{}",
                    timing::columns("grad_jobs")
                ),
                &[&worker, &key, &lease, &id, &replay],
            )
            .await?;
        let timed = if replay {
            Timed::default()
        } else {
            Timed::claim(&row)?
        };
        let ws: String = row.try_get(0)?;
        let attempt: i32 = row.try_get(1)?;
        let deadline: Value = row.try_get(2)?;
        let payload: Value = row.try_get(3)?;
        // Filters and exports run inside this server: the recovery loop
        // retires a legacy one (and its placeholder) once its lease expires.
        if payload["op"] != "fold" {
            return Ok(None);
        }
        let dataset = text(&payload, "dataset_id")?.to_owned();
        if let Some((_, closed)) = finish_unowned_fold(&tx, &id, &ws, &dataset).await? {
            done.add(closed);
            outcomes::commit(tx, done).await?;
            timed.record();
            return Ok(None);
        }
        // A replayed claim gets the fold its attempt already holds: planning it
        // again could name a later version than the one the worker is folding.
        let planned = payload
            .get("fold")
            .filter(|f| replay && !f.is_null())
            .map(|f| serde_json::from_value::<FoldInput>(f.clone()))
            .transpose()
            .map_err(|_| StoreError::InvalidRecord)?;
        let save_plan = planned.is_none();
        let input = match planned {
            Some(input) => input,
            None => {
                let Some(mut input) = self.fold_input(&tx, &dataset).await? else {
                    done.add(finish(&tx, &id, "completed", None, Failure::JobError).await?);
                    outcomes::commit(tx, done).await?;
                    timed.record();
                    return Ok(None);
                };
                let (mode, bits) = fold_plan(&input, &SETTINGS);
                input.mode = mode.into();
                input.bucket_bits = bits;
                input
            }
        };
        if input
            .check_keys(self.objects.as_ref(), &ws, &dataset)
            .is_err()
        {
            // Retire this job without aborting the worker's other claim kinds.
            done.add(
                finish(
                    &tx,
                    &id,
                    "failed",
                    Some("Invalid dataset input"),
                    Failure::JobError,
                )
                .await?,
            );
            outcomes::commit(tx, done).await?;
            timed.record();
            return Ok(None);
        }
        if save_plan {
            let fold = serde_json::to_value(&input).map_err(|_| StoreError::InvalidRecord)?;
            tx.execute(
                "UPDATE grad_jobs SET payload=payload||jsonb_build_object('fold',$2::jsonb) WHERE id=$1",
                &[&id, &fold],
            )
            .await?;
        }
        outcomes::commit(tx, done).await?;
        timed.record();
        let (mode, bits) = (input.mode.as_str(), input.bucket_bits);
        let base = input.base.as_ref();
        let spec = json!({
            "id": id, "workspace_id": ws, "dataset_id": dataset, "op": "fold",
            "version": input.version, "mode": mode,
            "input_bucket_bits": base.map_or(0, |b| b.bucket_bits), "bucket_bits": bits,
            // A minor fold rewrites the delta only: it never downloads the base.
            "base": if mode == "major" { files(base, true) } else { Vec::new() },
            "base_records": base.map_or(0, |b| b.records), "base_rows": base.map_or(0, |b| b.rows),
            "delta": files(input.delta.as_ref(), true),
            "parts": input.parts.iter().map(|p| json!({"key":p.key,"bytes":p.bytes,"rows":p.rows})).collect::<Vec<_>>(),
            "max_file_rows": FOLD_FILE_ROWS,
        });
        Ok(Some(json!({
            "id": id, "kind": "dataset", "attempt": attempt, "lease_seconds": lease,
            "lease_expires_at": deadline, "run": null, "import": null, "eval": null,
            "artifact_import": null, "dataset_job": spec, "price_per_million_tokens": null,
            "max_cost_usd": null, "dataset": null, "resume": null, "base": null,
        })))
    }

    /// Whether the oldest claimable fold (queued, or an expired attempt with
    /// attempts left) is older than the oldest claimable import, so a worker
    /// that runs both takes the older first.
    pub async fn fold_first(&self) -> Result<bool> {
        Ok(self
            .db()
            .await?
            .query_one(
                "WITH c AS (SELECT j.kind,j.created_at FROM grad_jobs j
                   WHERE j.kind IN ('dataset','import') AND j.waiting_on IS NULL
                     AND (j.kind<>'dataset' OR j.payload->>'op'='fold')
                     AND (j.status='queued' OR (j.status='running' AND j.lease_expires_at<=now()
                       AND j.attempt<j.max_attempts))
                     AND (j.payload->>'retry_at' IS NULL OR (j.payload->>'retry_at')::timestamptz<=now())
                     AND (j.kind<>'import' OR j.payload->'source'->>'kind' IS DISTINCT FROM 'provider'
                         OR NOT EXISTS (
                         SELECT FROM grad_datasets d WHERE d.id=j.payload->>'dataset_id'
                         AND (greatest(j.created_at,coalesce((SELECT min(v.created_at) FROM grad_dataset_versions v
                             WHERE v.dataset_id=d.id AND v.state='pending' AND v.version>d.ready_version),d.updated_at))
                             > now()-(CASE WHEN j.payload ? 'continuation' THEN interval '24 hours' ELSE interval '15 minutes' END) OR EXISTS (SELECT FROM grad_jobs f WHERE f.kind='dataset' AND f.payload->>'op'='fold'
                     AND f.payload->>'dataset_id'=d.id AND ((f.status='queued' AND f.created_at>now()-interval '15 minutes')
                     OR (f.status='running' AND f.lease_expires_at>now()))))
                         AND d.version>greatest(d.ready_version,
                             coalesce((SELECT max(v.version) FROM grad_dataset_versions v WHERE v.dataset_id=d.id AND v.state='ready'),0))))
                     -- Only workspaces with room, as candidate.sql decides.
                     AND (SELECT count(*) FROM grad_jobs a WHERE a.kind=j.kind AND a.workspace_id=j.workspace_id
                       AND a.status='running' AND a.lease_expires_at>now())<$1::int),
                 f AS (SELECT min(created_at) AS t FROM c WHERE kind='dataset'),
                 i AS (SELECT min(created_at) AS t FROM c WHERE kind='import')
                 SELECT coalesce(f.t<i.t, f.t IS NOT NULL) FROM f,i",
                &[&self.limits.import],
            )
            .await?
            .try_get(0)?)
    }

    /// Preparation failures have a separate per-job budget. Preserve worker
    /// attempts on hand-back, then let dataset recovery back off a failed job.
    pub async fn fold_unclaim(&self, id: &str, req: &Value) -> Result<()> {
        let rows = self
            .db()
            .await?
            .query(
                &format!(
                    "UPDATE grad_jobs SET failed_attempts=failed_attempts+1,
               last_error='Could not prepare dataset fold input links.',
               worker_id=NULL,worker_key=NULL,lease_expires_at=NULL,updated_at=now(),
               status=CASE WHEN failed_attempts+1 >= $5 THEN 'failed' ELSE 'queued' END,
               finished_at=CASE WHEN failed_attempts+1 >= $5 THEN now() END,
               max_attempts=max_attempts+(failed_attempts+1 < $5)::int,
               payload=CASE WHEN failed_attempts+1 >= $5 THEN payload-'retry_at'
                 ELSE payload||jsonb_build_object('retry_at',now()+interval '1 minute') END
             WHERE id=$1 AND kind='dataset' AND payload->>'op'='fold' AND status='running'
               AND attempt=$2 AND worker_id=$3 AND worker_key=$4{}",
                    outcomes::returning()
                ),
                &[
                    &id,
                    &small(req, "attempt")?,
                    &text(req, "worker_id")?,
                    &text(req, "worker_key")?,
                    &PREPARATION_LIMIT,
                ],
            )
            .await?;
        // Its preparation attempts ran out.
        Finished::read(&rows, Failure::AttemptsExhausted)?.record();
        Ok(())
    }

    /// Extends the lease of a fold the worker still holds.
    pub async fn fold_heartbeat(&self, id: &str, req: &Value) -> Result<Value> {
        let row = self
            .db()
            .await?
            .query_opt(
                "UPDATE grad_jobs SET lease_seconds=coalesce($5,lease_seconds),
                   lease_expires_at=now()+make_interval(secs=>coalesce($5::int,lease_seconds)),updated_at=now()
                 WHERE id=$1 AND kind='dataset' AND payload->>'op'='fold' AND status='running' AND attempt=$2
                   AND worker_id=$3 AND worker_key=$4 AND lease_expires_at>now()
                 RETURNING to_jsonb(lease_expires_at)",
                &[
                    &id,
                    &small(req, "attempt")?,
                    &text(req, "worker_id")?,
                    &text(req, "worker_key")?,
                    // The claim's bounds: never a lease that outlives a dead worker by a day.
                    &req.get("lease_seconds")
                        .map(|_| small(req, "lease_seconds").map(|n| n.clamp(10, 3600)))
                        .transpose()?,
                ],
            )
            .await?
            .ok_or(StoreError::Conflict)?;
        Ok(
            json!({"status":"running","lease_expires_at":row.try_get::<_, Value>(0)?,
            "should_stop":false,"stop_reason":null}),
        )
    }

    /// The workspace of a fold the worker still leases.
    pub async fn fold_lease(&self, id: &str, req: &Value) -> Result<String> {
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT workspace_id FROM grad_jobs WHERE id=$1 AND kind='dataset' AND payload->>'op'='fold'
                   AND status='running' AND attempt=$2 AND worker_id=$3 AND worker_key=$4 AND lease_expires_at>now()",
                &[&id, &small(req, "attempt")?, &text(req, "worker_id")?, &text(req, "worker_key")?],
            )
            .await?
            .ok_or(StoreError::Conflict)?;
        Ok(row.try_get(0)?)
    }

    /// A leased fold's input base and delta as a read plan of storage keys, so
    /// a long major fold can sign its base again.
    pub async fn fold_inputs(&self, id: &str, attempt: i32, key: &str) -> Result<Value> {
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT payload->'fold',workspace_id,payload->>'dataset_id' FROM grad_jobs WHERE id=$1 AND kind='dataset' AND payload->>'op'='fold'
                   AND attempt=$2 AND worker_key=$3 AND status='running' AND lease_expires_at>now()
                   AND EXISTS (SELECT FROM grad_datasets d WHERE d.id=grad_jobs.payload->>'dataset_id'
                               AND d.workspace_id=grad_jobs.workspace_id)",
                &[&id, &attempt, &key],
            )
            .await?
            .ok_or(StoreError::Conflict)?;
        let fold = row
            .try_get::<_, Option<Value>>(0)?
            .filter(|f| !f.is_null())
            .ok_or(StoreError::Conflict)?;
        let input: FoldInput =
            serde_json::from_value(fold).map_err(|_| StoreError::InvalidRecord)?;
        input.check_keys(self.objects.as_ref(), row.try_get(1)?, row.try_get(2)?)?;
        let base = input.base.as_ref();
        Ok(json!({
            "format": "grad.dataset/2", "version": input.version,
            "record_count": base.map_or(0, |b| b.records),
            "bucket_bits": base.map_or(0, |b| b.bucket_bits),
            "base": if input.mode == "major" { files(base, false) } else { Vec::new() },
            "deltas": files(input.delta.as_ref(), false),
        }))
    }

    /// A fold's completion. A completed fold's files become the version's base
    /// or delta, and the versions committed while it ran fold next.
    pub async fn fold_complete(&self, id: &str, req: &Value) -> Result<Value> {
        let attempt = small(req, "attempt")?;
        let status = text(req, "status")?;
        let ws = match self.fold_lease(id, req).await {
            Ok(ws) => ws,
            Err(StoreError::Conflict) => {
                return self
                    .closed_fold(id, attempt, text(req, "worker_key")?)
                    .await
            }
            Err(e) => return Err(e),
        };
        let result = req
            .get("fold")
            .filter(|f| f.is_object() && status == "completed");
        // A result that isn't its plan fails the attempt (below): another
        // attempt of the same worker would write the same.
        let mut invalid = false;
        let mut written = Vec::new();
        if let Some(r) = result {
            match self.fold_files(&ws, id, attempt, r).await {
                Ok(files) => written = files,
                Err(StoreError::InvalidRecord) => invalid = true,
                Err(e) => return Err(e),
            }
        }
        let mut client = self.db().await?;
        let mut tx = client.transaction().await?;
        let job = match lock(&tx, id, req).await {
            Ok(job) => job,
            Err(StoreError::Conflict) => {
                drop(tx);
                drop(client);
                return self
                    .closed_fold(id, attempt, text(req, "worker_key")?)
                    .await;
            }
            Err(e) => return Err(e),
        };
        let payload: Value = job.try_get(0)?;
        let dataset = text(&payload, "dataset_id")?;
        if let Some((status, closed)) =
            finish_unowned_fold(&tx, id, job.try_get(2)?, dataset).await?
        {
            outcomes::commit(tx, closed).await?;
            return Ok(fold_response(id, status));
        }
        // A plan this server can't read (one an older server stored) still
        // lets its worker fail or abandon the attempt; only a commit needs it.
        let input = payload
            .get("fold")
            .filter(|f| !f.is_null())
            .and_then(|f| serde_json::from_value::<FoldInput>(f.clone()).ok());
        let error = req["error"].as_str();
        let mut continuing = false;
        let done;
        let status = match (status, input, result) {
            ("completed", Some(input), Some(result))
                if !invalid
                    && job.try_get::<_, &str>(2)? == ws
                    && payload["dataset_id"].as_str().is_some_and(|dataset| {
                        input
                            .check_keys(self.objects.as_ref(), &ws, dataset)
                            .is_ok()
                    }) =>
            {
                // The orphan sweep keeps a running attempt's uploads, and this
                // transaction closes the job and records its files together,
                // so they need no lock of their own (one per file filled
                // PostgreSQL's lock table).
                let commit = tx.transaction().await?;
                let completed = finish(&commit, id, "completed", None, Failure::JobError).await?;
                match commit_fold(&commit, &input, id, result, written).await {
                    Ok(applied) => {
                        if applied {
                            retire_checkpoints(
                                &commit,
                                &input.dataset_id,
                                input.version,
                                &input.workspace_id,
                            )
                            .await?;
                        }
                        commit.commit().await?;
                        done = completed;
                        // A backlog's next chunk starts at once.
                        continuing = applied && input.head > input.version;
                        "completed"
                    }
                    Err(e) if mismatch(&e) => {
                        // The savepoint's rollback undoes the completion.
                        commit.rollback().await?;
                        drop(completed);
                        done = finish(&tx, id, "failed", Some(MISMATCH), Failure::JobError).await?;
                        "failed"
                    }
                    Err(e) => return Err(e),
                }
            }
            ("completed", Some(_), Some(_)) => {
                done = finish(&tx, id, "failed", Some(MISMATCH), Failure::JobError).await?;
                "failed"
            }
            ("completed", None, Some(_)) => {
                done = finish(
                    &tx,
                    id,
                    "failed",
                    Some("Could not read the stored fold plan."),
                    Failure::JobError,
                )
                .await?;
                "failed"
            }
            ("completed", ..) => {
                done = finish(
                    &tx,
                    id,
                    "failed",
                    Some("The fold completed without its result."),
                    Failure::JobError,
                )
                .await?;
                "failed"
            }
            ("abandoned", ..) => {
                let untouched = req["reason"] == "compute_reclaimed" && req["unstarted"] == true;
                if untouched {
                    // Preserve the retry budget without reusing the lease's attempt number.
                    tx.execute(
                        "UPDATE grad_jobs SET max_attempts=max_attempts+1 WHERE id=$1",
                        &[&id],
                    )
                    .await?;
                }
                let next = if untouched || attempt < job.try_get::<_, i32>(1)? {
                    "queued"
                } else {
                    "failed"
                };
                done = finish(&tx, id, next, error, Failure::AttemptsExhausted).await?;
                next
            }
            ("failed", ..) => {
                done = finish(
                    &tx,
                    id,
                    "failed",
                    Some(error.unwrap_or("The dataset worker reported 'failed'.")),
                    Failure::JobError,
                )
                .await?;
                "failed"
            }
            _ => return Err(StoreError::InvalidRecord),
        };
        // Versions committed while it ran fold next, queued in this transaction
        // whether or not it committed: their own requests found it active. A
        // failure rolls back to its savepoint, not the completion.
        if status != "queued" {
            let next = tx.transaction().await?;
            match self.request_fold(&next, dataset, continuing).await {
                Ok(_) => next.commit().await?,
                Err(e) => eprintln!("Could not queue the next fold of {dataset} ({e})."),
            }
        }
        outcomes::commit(tx, done).await?;
        Ok(fold_response(id, status))
    }

    /// A completed fold's files, at its attempt's upload keys.
    async fn fold_files(
        &self,
        ws: &str,
        id: &str,
        attempt: i32,
        result: &Value,
    ) -> Result<Vec<FoldFile>> {
        let files = result["files"]
            .as_array()
            .ok_or(StoreError::InvalidRecord)?;
        // Checked 32 at a time, in order: a base of thousands of files must
        // finish well within the fold's lease.
        let mut written = Vec::with_capacity(files.len());
        for batch in files.chunks(32) {
            written.extend(
                futures_util::future::try_join_all(
                    batch.iter().map(|f| self.fold_file(ws, id, attempt, f)),
                )
                .await?,
            );
        }
        Ok(written)
    }

    async fn fold_file(&self, ws: &str, id: &str, attempt: i32, f: &Value) -> Result<FoldFile> {
        let key = job_blob(ws, id, attempt, &digest(f, "upload_id")?);
        // A file the worker never uploaded is a result that can't commit.
        let bytes = match self.objects()?.head(&key).await {
            Ok(size) => size as i64,
            Err(StoreError::NotFound) => return Err(StoreError::InvalidRecord),
            Err(e) => return Err(e),
        };
        Ok(FoldFile {
            bucket: small(f, "bucket")?,
            ordinal: small(f, "ordinal")?,
            key,
            rows: integer(f, "rows")?,
            records: integer(f, "records")?,
            bytes,
            min_ts: f["min_ts"].as_str().map(String::from),
            max_ts: f["max_ts"].as_str().map(String::from),
        })
    }

    /// A retried completion of an attempt that already closed answers as the
    /// first one did.
    async fn closed_fold(&self, id: &str, attempt: i32, key: &str) -> Result<Value> {
        let row = self
            .db()
            .await?
            .query_opt(
                "SELECT status FROM grad_jobs WHERE id=$1 AND kind='dataset' AND attempt=$2
                   AND status IN ('queued','completed','failed') AND worker_id IS NULL AND worker_key=$3",
                &[&id, &attempt, &key],
            )
            .await?
            .ok_or(StoreError::Conflict)?;
        Ok(fold_response(id, row.try_get(0)?))
    }
}

const MISMATCH: &str = "The fold's result does not match its plan.";

/// A result the plan refuses, or one Postgres can't store (a malformed
/// timestamp: SQLSTATE class 22, data exception).
fn mismatch(e: &StoreError) -> bool {
    match e {
        StoreError::InvalidRecord => true,
        StoreError::Query(code) => code.starts_with("22"),
        _ => false,
    }
}

fn fold_response(id: &str, status: &str) -> Value {
    json!({"job_id":id,"kind":"dataset","status":status,"run":null,"artifact":null,"import":null})
}

/// Catch-up jobs store temporary checkpoints. A later commit replaces them,
/// even when it shares their base. Published versions remain immutable and
/// pin their own files until the version itself is removed.
async fn retire_checkpoints(
    tx: &Transaction<'_>,
    dataset: &str,
    version: i32,
    ws: &str,
) -> Result<()> {
    tx.execute(
        "UPDATE grad_jobs SET payload=payload-'result'
         WHERE kind='dataset' AND status='completed' AND workspace_id=$3 AND payload->>'op'='fold'
           AND payload->>'dataset_id'=$1 AND (payload#>>'{result,version}')::int<$2",
        &[&dataset, &version, &ws],
    )
    .await?;
    // Cascading file rows releases only unreferenced keys to the orphan sweep.
    tx.execute(
        "WITH pinned AS (
           SELECT unnest(ARRAY[base_fold,delta_fold]) AS id FROM grad_dataset_versions WHERE dataset_id=$1
           UNION ALL
           SELECT unnest(ARRAY[payload#>>'{result,base_fold}',payload#>>'{result,delta_fold}'])
             FROM grad_jobs WHERE kind='dataset' AND status='completed' AND workspace_id=$3
               AND payload->>'op'='fold' AND payload->>'dataset_id'=$1)
         DELETE FROM grad_dataset_folds f WHERE f.dataset_id=$1 AND f.version<$2
           AND NOT EXISTS (SELECT FROM pinned WHERE pinned.id=f.id)",
        &[&dataset, &version, &ws],
    )
    .await?;
    Ok(())
}

/// Records a completed fold and makes its pending version ready. For a version
/// made ready inline it only records the files later folds build on (on the
/// job: the version's read plan stays). One fold writes a version's files: a
/// stale one (another fold's, since) changes nothing.
async fn commit_fold(
    tx: &Transaction<'_>,
    input: &FoldInput,
    job: &str,
    result: &Value,
    written: Vec<FoldFile>,
) -> Result<bool> {
    // The result must be the fold it was planned as: a major fold writes a base.
    let kind = text(result, "kind")?;
    let bits = small(result, "bucket_bits")?;
    if kind
        != if input.mode == "major" {
            "base"
        } else {
            "delta"
        }
        || bits != input.bucket_bits
    {
        return Err(StoreError::InvalidRecord);
    }
    // A base that keeps buckets names the ones it rewrote (none when omitted,
    // as the wire schema says).
    let keeps = kind == "base" && input.base.as_ref().is_some_and(|b| b.bucket_bits == bits);
    let rewritten = match result.get("rewritten") {
        Some(Value::Array(r)) => r
            .iter()
            .map(|b| b.as_i64().ok_or(StoreError::InvalidRecord))
            .collect::<Result<Vec<_>>>()?,
        None => Vec::new(),
        _ => return Err(StoreError::InvalidRecord),
    };
    // Every file is in a bucket of the fold: a delta's one a bucket (the read
    // plan's rule), a base's once per ordinal; a base that keeps buckets
    // writes files only for the ones it rewrote.
    let buckets = 1i64 << bits;
    let mut seen = std::collections::HashSet::new();
    if rewritten.iter().any(|b| !(0..buckets).contains(b))
        || written.iter().any(|f| {
            !(0..buckets).contains(&i64::from(f.bucket))
                || !seen.insert((f.bucket, if kind == "delta" { 0 } else { f.ordinal }))
                || (keeps && !rewritten.contains(&i64::from(f.bucket)))
        })
    {
        return Err(StoreError::InvalidRecord);
    }
    let records = integer(result, "records")?;
    // The dataset's row first, as inline writers lock it: a version at or
    // below the published ready version may already be pinned by a reader in
    // its inline order, so a fold of it only records a checkpoint.
    let Some(dataset) = tx
        .query_opt(
            "SELECT ready_version,workspace_id FROM grad_datasets WHERE id=$1 FOR NO KEY UPDATE",
            &[&input.dataset_id],
        )
        .await?
    else {
        // Deleted while it ran: nothing to commit to.
        return Ok(false);
    };
    if dataset.try_get::<_, &str>(1)? != input.workspace_id {
        return Err(StoreError::InvalidRecord);
    }
    let published: i32 = dataset.try_get(0)?;
    // A version an older writer committed without a state row gets one: a
    // fold that ends there must still commit, not be retried for ever.
    tx.execute(
        "INSERT INTO grad_dataset_versions(dataset_id,version,created_at) VALUES($1,$2,now()) ON CONFLICT DO NOTHING",
        &[&input.dataset_id, &input.version],
    )
    .await?;
    let Some(target) = tx
        .query_opt(
            "SELECT state='pending',base_fold IS NULL AND delta_fold IS NULL FROM grad_dataset_versions
             WHERE dataset_id=$1 AND version=$2 FOR UPDATE",
            &[&input.dataset_id, &input.version],
        )
        .await?
    else {
        return Ok(false);
    };
    let caught_up: bool = tx
        .query_one(
            "SELECT EXISTS(SELECT 1 FROM grad_jobs WHERE kind='dataset' AND payload->>'op'='fold'
               AND status='completed' AND workspace_id=$3 AND payload->>'dataset_id'=$1 AND (payload#>>'{result,version}')::int=$2)",
            &[&input.dataset_id, &input.version, &input.workspace_id],
        )
        .await?
        .try_get(0)?;
    let compacting = input.version == input.ready_version
        && input.parts.is_empty()
        && input.delta.is_some()
        && kind == "base"
        && input.version <= published;
    if !compacting && (!target.try_get::<_, bool>(1)? || caught_up) {
        return Ok(false);
    }
    let pending = target.try_get::<_, bool>(0)? && input.version > published;
    // A base keeps the files of the buckets it didn't rewrite.
    let kept: Vec<FoldFile> = match &input.base {
        Some(base) if kind == "base" && base.bucket_bits == bits => base
            .files
            .iter()
            .filter(|f| !rewritten.contains(&i64::from(f.bucket)))
            .cloned()
            .collect(),
        _ => Vec::new(),
    };
    let all: Vec<FoldFile> = kept.into_iter().chain(written).collect();
    let rows = if kind == "base" {
        all.iter().map(|f| f.rows).sum()
    } else {
        // Optional in the wire schema: the files' rows when omitted, so the
        // delta's size still decides when it folds into the base.
        match result.get("rows") {
            None => all.iter().map(|f| f.rows).sum(),
            Some(_) => integer(result, "rows")?,
        }
    };
    let bytes = all.iter().map(|f| f.bytes).sum::<i64>();
    let fold = new_id("fld");
    tx.execute(
        "INSERT INTO grad_dataset_folds(id,dataset_id,kind,version,bucket_bits,rows,records,bytes,job_id,created_at)
         VALUES($1,$2,$3,$4,$5::int4::int2,$6,$7,$8,$9,now())",
        &[
            &fold,
            &input.dataset_id,
            &kind,
            &input.version,
            &bits,
            &rows,
            &records,
            &bytes,
            &job,
        ],
    )
    .await?;
    // One statement for every file: a base of 1,024 buckets has thousands.
    if !all.is_empty() {
        tx.execute(
            "INSERT INTO grad_dataset_fold_files(fold_id,bucket,ordinal,key,rows,records,bytes,min_ts,max_ts)
             SELECT $1,* FROM unnest($2::int4[],$3::int4[],$4::text[],$5::int8[],$6::int8[],$7::int8[],
               $8::text[]::timestamptz[],$9::text[]::timestamptz[])",
            &[
                &fold,
                &all.iter().map(|f| f.bucket).collect::<Vec<_>>(),
                &all.iter().map(|f| f.ordinal).collect::<Vec<_>>(),
                &all.iter().map(|f| f.key.as_str()).collect::<Vec<_>>(),
                &all.iter().map(|f| f.rows).collect::<Vec<_>>(),
                &all.iter().map(|f| f.records).collect::<Vec<_>>(),
                &all.iter().map(|f| f.bytes).collect::<Vec<_>>(),
                &all.iter().map(|f| f.min_ts.as_deref()).collect::<Vec<_>>(),
                &all.iter().map(|f| f.max_ts.as_deref()).collect::<Vec<_>>(),
            ],
        )
        .await?;
    }
    let (base, delta) = if kind == "base" {
        (Some(fold.as_str()), None)
    } else {
        (
            input.base.as_ref().map(|b| b.id.as_str()),
            Some(fold.as_str()),
        )
    };
    if !pending {
        // Made ready (or superseded, or covered by a ready version) inline: the
        // version keeps its read plan; the next fold finds these files on this job.
        // A later fold retires the checkpoint but the load report still
        // needs this job's measurements. Keep no storage keys in the stats.
        let summary = json!({
            "result": {"version":input.version,"base_fold":base,"delta_fold":delta},
            "fold_stats": {"kind":kind,"version":input.version,"bucket_bits":bits,
                "rows":rows,"records":records,"bytes":bytes,"files":all.len()}
        });
        tx.execute(
            "UPDATE grad_jobs SET payload=payload||$2::jsonb WHERE id=$1",
            &[&job, &summary],
        )
        .await?;
        return Ok(true);
    }
    tx.execute(
        "UPDATE grad_dataset_versions SET state='ready',record_count=$3,base_fold=$4,delta_fold=$5,ready_at=now()
         WHERE dataset_id=$1 AND version=$2",
        &[&input.dataset_id, &input.version, &records, &base, &delta],
    )
    .await?;
    crate::imports::publish_benchmark(tx, &input.dataset_id, published, input.version).await?;
    tx.execute(
        "UPDATE grad_datasets d SET ready_version=greatest(d.ready_version,$2),
           record_count=$3, updated_at=now(), metadata=d.metadata || coalesce(v.import_metadata,'{}')
         FROM grad_dataset_versions v WHERE d.id=$1 AND v.dataset_id=d.id AND v.version=$2",
        &[&input.dataset_id, &input.version, &records],
    )
    .await?;
    supersede_covered(tx, &input.dataset_id).await?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(version: i32, rows: i64) -> Part {
        Part {
            version,
            key: format!("p{version}"),
            rows,
            bytes: 1,
            resets: false,
        }
    }

    fn input(base: Option<i64>, delta: i64, parts: Vec<Part>) -> FoldInput {
        let fold = |rows| Fold {
            id: "f".into(),
            bucket_bits: 0,
            rows,
            records: rows,
            created_at: 0.,
            files: Vec::new(),
        };
        FoldInput {
            dataset_id: "d".into(),
            workspace_id: "w".into(),
            version: 2,
            ready_version: 1,
            head: 2,
            base: base.map(fold),
            delta: (delta > 0).then(|| fold(delta)),
            parts,
            mode: String::new(),
            bucket_bits: 0,
        }
    }

    #[test]
    fn fold_links_require_the_leased_workspace_and_dataset() {
        let mut plan = input(Some(1), 1, vec![part(2, 1)]);
        let part_key = |ws: &str| format!("ws/{ws}/part");
        plan.parts[0].key = part_key("w");
        assert!(plan.check_keys(None, "w", "d").is_ok());
        assert!(plan.check_keys(None, "other", "d").is_err());
        assert!(plan.check_keys(None, "w", "other").is_err());
        plan.parts[0].key = part_key("foreign");
        assert!(plan.check_keys(None, "w", "d").is_err());
        plan.parts.clear();
        let foreign = FoldFile {
            key: "ws/foreign/file".into(),
            bucket: 0,
            ordinal: 0,
            rows: 1,
            records: 1,
            bytes: 1,
            min_ts: None,
            max_ts: None,
        };
        plan.base.as_mut().unwrap().files.push(foreign.clone());
        assert!(plan.check_keys(None, "w", "d").is_err());
        plan.base = None;
        plan.delta.as_mut().unwrap().files.push(foreign);
        assert!(plan.check_keys(None, "w", "d").is_err());
    }

    #[test]
    fn split_bits_keep_buckets_near_a_million_rows() {
        assert_eq!(split_bits(4_000_000), 0);
        assert_eq!(split_bits(4_000_001), 6);
        assert_eq!(split_bits(64_000_000), 6);
        assert_eq!(split_bits(64_000_001), 8);
        assert_eq!(split_bits(i64::MAX / 2), 12);
    }

    #[test]
    fn small_changes_fold_into_the_delta_and_large_ones_into_the_base() {
        assert_eq!(
            fold_plan(&input(None, 0, vec![part(2, 10)]), &SETTINGS),
            ("minor", 0)
        );
        assert_eq!(
            fold_plan(&input(None, 0, vec![part(2, 100_001)]), &SETTINGS),
            ("major", 0)
        );
        assert_eq!(
            fold_plan(&input(Some(1_000), 50, vec![part(2, 50)]), &SETTINGS),
            ("minor", 0)
        );
        assert_eq!(
            fold_plan(&input(Some(1_000), 50, vec![part(2, 51)]), &SETTINGS),
            ("major", 0)
        );
        assert_eq!(
            fold_plan(
                &input(Some(4_000_000), 0, vec![part(2, 500_000)]),
                &SETTINGS
            ),
            ("major", 6)
        );
    }

    #[test]
    fn only_a_split_dataset_waits_between_folds() {
        let mut big = input(Some(SPLIT_ROWS), 0, vec![part(2, 1)]);
        assert!(throttled(&big, &SETTINGS, 60.));
        assert!(!throttled(&big, &SETTINGS, 121.));
        big.head = 3;
        assert!(
            !throttled(&big, &SETTINGS, 60.),
            "a backlog continues at once"
        );
        assert!(!throttled(
            &input(Some(SPLIT_ROWS - 1), 0, Vec::new()),
            &SETTINGS,
            0.
        ));
    }
}
