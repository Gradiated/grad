# Dataset storage: Parquet parts, DuckDB queries

This document specifies how `grad` stores dataset versions and how every reader and writer
uses them. It replaces gzip JSONL parts (`*.jsonl.gz`), the API's in-memory merge index and
the trainer's on-disk JSONL merge. The target is datasets of billions of records, synced every
minute from observability sources, filtered and sampled without loading them, and streamed
into training and evals with bounded memory.

The design stays inside the self-hosting invariant: PostgreSQL and S3-compatible storage are
the only services. DuckDB runs embedded in the Python workers. The API reads small pages with
a pure-JS Parquet reader (`hyparquet`) using S3 range requests.

## Summary

- A dataset version is a list of **Parquet segments** (zstd, typed columns, a JSON payload
  column) in S3. PostgreSQL is the version catalog. This is a small table format of our own,
  with no Iceberg or Delta.
- Every row carries `id_hash`, the first 8 bytes of `md5(id)`. A dataset has `2^k`
  **buckets**, and a row's bucket is the top `k` bits of `id_hash`. Segments written on ingest
  are sorted by `id_hash`, so every bucket is a contiguous row range in every segment.
  Compacted segments hold exactly one bucket each and are sorted by time within it.
- "Last write wins by `id`", with late scores, is one **associative merge**. Any run of
  segments can be pre-merged and the result composes, so compaction, readers and parallel
  workers all apply the same rule. In DuckDB it is a `GROUP BY id` over one bucket at a time.
- Writes only append. Small segments from pushes and syncs are merged on read. A
  **maintenance job** compacts them: first the new segments into a merged delta, then, when the
  delta grows past a fraction of the base, the touched buckets into a new time-sorted base.
- Filters, samples, exports, counts and compaction are **dataset jobs** on the CPU worker pool.
  They run async with progress, are resumable and idempotent, and are sharded by bucket range
  so a broad scan can fan out across workers.
- The API never scans a dataset. It reads pages bucket by bucket with S3 range reads, and
  takes counts and statistics from the catalog.
- JSONL exists only at the edges: push, import and download. Downloads default to JSONL and
  take `format="parquet"`.

## Records and the merge rule

A `DatasetRecord` (`server/api/src/contracts/datasets.ts`) is unchanged on the wire. Stored
rows are of two kinds:

- `record`: a full record (content plus optional `scores` and `expected_output`).
- `update`: a score update (`dataset.score()`, eval scoring, a source's late feedback). It has
  only `id`, `scores` and/or `expected_output`. On the wire it is still
  `metadata.score_update: true`; on disk the flag becomes the `kind` column.

A dataset's merged view holds one record per `id`:

1. **Content**: the latest `record` row for the id. Its payload, `timestamp`, `session_id`,
   `source`, `tags`, `metadata` and score filter win as a unit.
2. **Scores**: per score name, the latest write across `record` and `update` rows.
3. **`expected_output`**: the latest non-null write across both kinds.
4. An id with only `update` rows (feedback ahead of its trace) is **pending**. It is kept in
   storage and invisible to readers until a `record` row arrives.
5. **Score filter** (`metadata.score_filter`, a source's `has_feedback` / `min_score`): a
   merged record is visible only once its merged scores pass the rule, and the key is
   removed from what readers see. This is unchanged.
6. **Reset**: a full source resync drops everything before it. This now lives in the catalog
   (`resets` on a segment). The writer drops rows before the marker in its own segment, and
   readers start the version at the last resetting segment. No reset rows are stored.

"Latest" means ingestion order: segment order in the version, then `seq` within the segment.

**One intentional change.** Today a score update that arrives *before* its trace is applied on
top of the trace when the trace arrives (`pending` in `merge_records`). That makes the merge
non-associative, so a pre-merged delta can't be combined with a base. The new rule is plain
per-field last-write-wins. The two differ only when a score name is written both by an
update ingested before the trace's first content and by that content. A source syncs the trace
and the feedback from the same provider state, so the later ingestion is the fresher value.
`server/api/test/trainer-parity.test.ts` becomes a parity test between the TS and Python
implementations of the new rule.

Every row has an id. Writers give id-less records a deterministic id as they do today
(`pushRecordIds`, `PartWriter`), so "records without an id pass through" no longer arises.

### Merge as one aggregate

For one bucket, with `ord` = (segment rank, `seq`):

```sql
SELECT id,
       arg_max(payload, ord) FILTER (kind = 'record')            AS payload,
       arg_max(ts, ord)      FILTER (kind = 'record')            AS ts,
       -- session_id, source, tags, metadata, score_filter alike
       list_reduce(list(scores ORDER BY ord) FILTER (scores IS NOT NULL),
                   (a, b) -> map_concat(a, b))                   AS scores,
       arg_max(expected_output, ord)
         FILTER (expected_output IS NOT NULL AND expected_output <> 'null') AS expected_output,
       bool_or(kind = 'record')                                  AS has_content
FROM rows GROUP BY id
```

`map_concat` keeps the right-hand value for a repeated key, which gives per-name
last-write-wins. The aggregate is associative because each output column is a "latest
non-null" over an ordered input. A merged segment of versions (a, b] is therefore a valid input
to a later merge at rank b. The fast path skips the aggregate for ids that occur once in the
bucket (most of them), using `count(*) OVER (PARTITION BY id)` on the narrow `id` column and a
join back. That keeps the cost near a scan for append-mostly data.

## Segment file format (`grad.dataset/2`)

One Parquet file, zstd (level 3) in workers. The API writes small push and score segments
with snappy, because no pure-JS zstd encoder exists, and compaction rewrites them as zstd.

| Column | Parquet type | Notes |
| --- | --- | --- |
| `id` | `BYTE_ARRAY` UTF8, required | Record id. |
| `id_hash` | `INT64` `UINT_64`, required | First 8 bytes of `md5(utf8(id))`, big-endian. Sort key of ingest segments. |
| `seq` | `INT64`, required | Ingestion order within the segment (the row's position before sorting). |
| `kind` | `BYTE_ARRAY` UTF8, required | `record` or `update` (dictionary-encoded). |
| `ts` | `INT64` `TIMESTAMP_MICROS` (UTC) | Parsed from `timestamp`; null when absent or unparseable. Sort key of compacted segments. |
| `session_id` | `BYTE_ARRAY` UTF8 | Copied from the record. |
| `source` | `BYTE_ARRAY` UTF8 | Copied from the record. |
| `tags` | `LIST<UTF8>` | `metadata.tags` when it is a list of strings. |
| `scores` | `MAP<UTF8, DOUBLE>` | Record or update scores. |
| `metadata` | `MAP<UTF8, UTF8>` | Each value is the JSON encoding of the original value (`"prod"` → `"\"prod\""`), so a metadata filter is `metadata['env'] = '"prod"'` and values round-trip exactly. `score_update` and `score_filter` are not stored here. |
| `score_filter` | `BYTE_ARRAY` UTF8 (JSON) | The source score-filter rule, or null. |
| `expected_output` | `BYTE_ARRAY` UTF8 (JSON) | JSON of the value; SQL NULL when absent, `'null'` for an explicit null. |
| `payload` | `BYTE_ARRAY` UTF8 (JSON) | Every other field of the record, in the record's key order (`messages`, `tools`, `input`, `output`, `prompt`, `chosen`, `timestamp`, `session_id`, `source`, …). Null for `update` rows. |

A JSON string payload is the simplest exact round trip. The `DatasetRecord` union has
twenty-odd optional fields with arbitrary nested JSON (`state`, `questions`, tool schemas), so
a nested struct would need a schema union per file and still lose key order. Nothing filters on
payload fields. `timestamp`, `session_id` and `source` stay in the payload as written, so
round-tripping never depends on how a parsed column re-formats them. Decoding a record is
`{id, ...JSON.parse(payload), scores, expected_output, metadata}`. Readers compare records
deeply, not byte for byte.

**Layout.**
- *Ingest segments* (push, import, sync, score, filter output before compaction) are sorted by
  `id_hash`, with `seq` keeping arrival order. Bucket `b` at any `k` is therefore one
  contiguous row range, and row-group min/max on `id_hash` finds it.
- *Compacted segments* hold one bucket and are sorted by `(ts, id_hash)`. Row-group and file
  min/max on `ts` prune time filters, and the file split within a bucket follows time.
- Row groups: 64k rows or about 64 MiB uncompressed, whichever comes first. Data pages are
  about 1 MiB, with column statistics, and workers write the page index (offset and column
  index). The API reads a page of records by fetching only the data pages that cover its rows
  (`hyparquet` `useOffsetIndex`), not a whole row group. Statistics are truncated to 64 bytes
  for strings.
- Workers cap a segment at about 1M rows or 256 MiB. Compacted files cap at about 4M rows or
  512 MiB.

**Keys and integrity.** `ws/<ws>/datasets/<dataset>/<sha256>.parquet`, where `sha256` is the
logical content hash: the sha256 of the segment's records as canonical JSONL, in arrival
order. Identical pushes dedupe whatever the writer, as `push_sha256` does today. Uploads are
checksum-bound presigned PUTs (S3 verifies the bytes). Parquet's footer and page headers
catch truncation and corruption on read. Readers no longer hash a whole part before reading
it, which a range read can't do.

## Buckets

`bucket(id) = id_hash >> (64 - k)`, with `k = bucket_bits` (`0..12`, so 1 to 4096 buckets).
Taking the top bits means:

- in an `id_hash`-sorted segment, every bucket at every `k` is a contiguous range;
- doubling `k` splits each bucket into two adjacent ones, so a compaction that grows `k`
  rewrites bucket by bucket without a global reshuffle.

The maintenance job picks `k` at each major compaction so that a bucket holds about 4M merged
rows: `k = clamp(ceil(log2(rows / 4M)), 0, 12)`. That gives 256 buckets at 1B rows. `k` never
shrinks, and a dataset under 4M rows has one bucket.

What bucketing buys:

- **Bounded memory.** A merge, filter or dedupe processes one bucket at a time, so DuckDB's
  hash aggregate and the API's per-bucket delta both stay bounded at any dataset size.
- **Fan-out.** Buckets are independent, so a job shards into bucket ranges.
- **Incremental compaction.** A major compaction rewrites only the buckets whose delta rows
  cross the threshold. Untouched buckets keep their files: the new compaction's catalog rows
  point at the same keys.

What it doesn't buy, measured in the scale report: a delta whose ids are spread uniformly
touches every bucket once `delta_rows >> 2^k`. Minute syncs of new traces and 1% late scores
across a 1B dataset both do. That's why small deltas are merged on read and folded into a
merged delta first (below), never rewritten into the base per sync.

## Catalog (PostgreSQL)

`grad_dataset_parts` stays the table of ingest segments, so staging, idempotent pushes and a
source's settled parts keep working. It gains:

| Column | Meaning |
| --- | --- |
| `rows` | Physical rows (records plus updates). |
| `updates` | Update rows. |
| `min_ts`, `max_ts` | Over `record` rows (time pruning, console statistics). |
| `score_names` | `text[]`, the score names present (filter pre-checks, console). |

`count` keeps its meaning (distinct ids with content the segment adds), and `resets` and
`sha256` stay.

New tables:

```sql
-- A merged state of a dataset as of version `version`: a base (bucketed) or a delta.
CREATE TABLE grad_dataset_compactions (
  id TEXT PRIMARY KEY,                      -- cmp_...
  dataset_id TEXT NOT NULL REFERENCES grad_datasets (id) ON DELETE CASCADE,
  level TEXT NOT NULL CHECK (level IN ('base', 'delta')),
  from_version INTEGER NOT NULL,            -- covers versions (from_version, version]; base: 0 or the last reset
  version INTEGER NOT NULL,
  bucket_bits SMALLINT NOT NULL,
  rows BIGINT NOT NULL,                     -- stored rows (including pending ids)
  records BIGINT NOT NULL,                  -- visible merged records (after score filters)
  bytes BIGINT NOT NULL,
  min_ts TIMESTAMPTZ, max_ts TIMESTAMPTZ,
  score_names TEXT[] NOT NULL DEFAULT '{}',
  job_id TEXT REFERENCES grad_jobs (id) ON DELETE SET NULL,
  created_at TIMESTAMPTZ NOT NULL,
  UNIQUE (dataset_id, level, from_version, version)
);

CREATE TABLE grad_dataset_files (
  compaction_id TEXT NOT NULL REFERENCES grad_dataset_compactions (id) ON DELETE CASCADE,
  bucket INTEGER NOT NULL,                  -- delta files: -1 (id_hash-sorted, all buckets)
  ordinal INTEGER NOT NULL,                 -- file order within the bucket (time order)
  key TEXT NOT NULL,                        -- may be shared with an older compaction
  rows BIGINT NOT NULL,
  records BIGINT NOT NULL,
  bytes BIGINT NOT NULL,
  min_ts TIMESTAMPTZ, max_ts TIMESTAMPTZ,
  PRIMARY KEY (compaction_id, bucket, ordinal)
);
```

`grad_dataset_versions` (`dataset_id`, `version`, `record_count`, `count_exact`,
`created_at`) records each version's merged count as it settles. `grad_datasets.record_count`
stays the head's count.

**Resolving version N** (`resolveSegments`, one indexed query):

1. Let `r` be the last version ≤ N with a resetting part. Readers ignore everything before `r`.
2. **Base**: the latest base compaction with `from_version ≥ r` (or `= r`) and `version ≤ N`,
   which may be none.
3. **Deltas**: from the base's version, repeatedly take the delta compaction with the largest
   `version ≤ N` that starts where the cover ends, then the ingest parts of versions not
   covered, up to N, in `(version, batch, id)` order.

The read plan is the base files per bucket, then the deltas in rank order. Older pinned versions
resolve the same way, falling back to raw parts.

**Counts.** A version's `record_count` is exact once a maintenance job has counted it
(`count_exact = true`). A push or sync commit sets it to the previous exact count plus the new
parts' `count`, an upper bound that is exact for append-only data, and queues maintenance.
The count job reads only `id`, `kind`, `scores` and `score_filter` of the touched buckets. The
API never counts by reading.

**Catalog size at 1B rows** (derived, measured in the report): about 256 buckets × 2–3
files is about 700 `grad_dataset_files` rows per base, plus at most a few deltas and up to 64
ingest parts between compactions. Older compactions' file rows are kept only while a pinned
version needs them (retention, below).

## Compaction and maintenance

A **maintenance job** (one queued per dataset at a time; enqueuing while one is queued is a
no-op) runs after every commit and on a timer. It:

1. **Counts** the head version if its count isn't exact.
2. **Minor compaction** when the head has ≥ 16 uncovered ingest parts or ≥ 1M uncovered rows:
   it merges the newest delta (if small) and the uncovered parts into one **delta compaction**.
   This is a merged, `id_hash`-sorted segment set, one row per id, with pending ids kept. The
   cost is proportional to the delta, not the dataset.
3. **Major compaction** when the delta rows exceed 10% of the base rows (or there is no
   base), or `bucket_bits` should grow. For each bucket, it reads the base files of the bucket
   (or of its parent bucket when `k` grew) and the delta's row range for the bucket, merges
   them, sorts by `(ts, id_hash)`, and writes the bucket's files. A bucket with no delta rows
   at unchanged `k` reuses its files.
4. **Retention**: deletes compactions and ingest parts that no retained version reads. Kept
   are the head, versions pinned by runs, evals and views, and anything newer than
   `GRAD_DATASET_RETENTION_DAYS` (default unset: every version stays readable, as today).

The size-tiered policy caps write amplification: each record is rewritten about once per
minor compaction and once per 10% growth of the base. Minute syncs of a 1B-row dataset write
the base about every 100M new records, never per sync.

Every compaction is idempotent and resumable. Outputs are content-addressed and staged per
(job, attempt, bucket shard), and the catalog switch is one transaction that inserts the
compaction and its file rows. A crashed attempt's staged objects are deleted by the next
attempt or by the orphan sweep that already cleans staged import parts.

## Query paths (DuckDB in the Python workers)

Dataset jobs ride the existing `import` job kind, as `import.source.kind = "dataset_op"`.
The CPU worker pool already claims imports, so existing pools and worker keys run them with no
deploy change. Workers still hold no S3 credentials. A claim carries the **read plan**: the
segment list with presigned GET URLs, ranks, bucket bits and per-file row counts. DuckDB reads
the URLs with HTTP range requests (`httpfs`). Outputs upload through the existing upload ticket
and `/parts` registration.

| Op | What runs | Output |
| --- | --- | --- |
| `filter` | `merge(bucket) WHERE predicate`, per bucket | The view dataset's version 1, written directly as a base compaction (one bucket per file, time-sorted), with the exact count. |
| `sample` | Reservoir sampling on `hash(id, seed)`, by bucket; deterministic for a seed | A view, as `filter`. |
| `export` | `merge(bucket)` → JSONL.gz or Parquet files | Export files under `ws/<ws>/exports/<job>/`, then presigned download URLs. |
| `maintain` | Count, minor and major compaction (above) | Compactions in the catalog. |

**Filters compile to SQL** (`dataset_filter.py`, mirroring `dataset-filter.ts`'s validation):

- `created_after` / `created_before` → `ts >= ? AND ts < ?`. File-level pruning comes from
  `grad_dataset_files.min_ts/max_ts` before DuckDB opens anything, and row-group pruning from
  `ts` statistics.
- `scores: {name: ">=0.8"}` → `scores[name] >= 0.8`, applied **after** the merge, since a late
  score can change the result. Files whose `score_names` lack the name are skipped when the
  condition needs the score present.
- `metadata: {k: v}` → `metadata[k] = to_json(v)`.
- `ids` → `id IN (...)` on the narrow column, which prunes on `id_hash` ranges in ingest
  segments.

Only the predicate's columns are read for the scan, plus `id` and `ord` for the merge. Payload
columns are read for matching rows only, by a second pass joined on `(file, row)`. Selective
filters therefore read a small fraction of the bytes.

**Fan-out.** A dataset job carries a bucket range `[lo, hi)`. v1 runs one job per op over all
buckets. A broad op over a large dataset can be split into `ceil(rows / 250M)` sibling jobs
over disjoint bucket ranges, each staging parts under the parent's batch space. The parent
commits when all have staged; this uses the jobs table's `waiting_on`. Results are
bucket-disjoint and order-free, so no cross-shard merge is needed.

## API read path (TypeScript)

The API only reads small pages: `listRecords`, `render`, the run planner's ≤100k sample, and
the eval planner's sample. It uses `hyparquet` (MIT, pure JS, about 30 KB) with
`hyparquet-compressors` (zstd and snappy decode) over an `AsyncBuffer` that issues S3
`GetObject` range requests through the existing `ObjectStore`. Footers are cached per key in a
byte-bounded LRU. Files are immutable, so the cache never invalidates.

**Merged reading, bucket by bucket** (`dataset-read.ts`, shared with the eval worker):

1. For bucket `b`, read the **delta heads**: from each delta segment, the row range of `b`
   (`id_hash` row-group statistics), columns `id, seq, kind, scores, expected_output,
   score_filter`. Fold them into `Map<id, {contentAt?, scores, expected_output}>`. Memory is
   the bucket's delta. Maintenance keeps it small (≤ 10% of a 4M-row bucket), and it is cached
   per (version, bucket) in a byte-bounded LRU.
2. Stream the base files of `b` in order. Skip a row whose id has newer content in the delta,
   apply delta scores and `expected_output`, and drop rows failing the score filter.
3. Then emit the delta's content rows for `b` (the latest content per id, in arrival order),
   merged with base facts for ids the base had.

The merged order is bucket, then base order (time), then delta arrival. It is deterministic
for a version.

The `listRecords` cursor is keyset: `(bucket, phase, file, row)`. It never counts from zero.
`total` is the catalog's `record_count`. A cursor from an offset-based client still decodes,
mapped to bucket 0. The run planner samples about 100k records spread across buckets and files
by catalog row counts. `render` reads from the first bucket until it has `limit`
conversations. Media validation and estimates are unchanged.

**Memory bound.** Pages are read with the page index, so a page touches about 1 MiB per column
it reads. If a bucket's delta heads exceed `GRAD_DATASET_API_DELTA_ROWS` (2M), the API answers
`503 dataset_compacting` with `Retry-After`. This can only happen between a very large push or
import and its compaction, and maintenance is already queued.

If hyparquet proves unreliable on a file the workers wrote, the fallback is a `sample` dataset
job, whose result the console reads as a small view. The scale report records the measured
page and sample latency and the decision.

## Consumers

All of them stream. None hold a dataset in memory.

- **Trainer** (recipes, `MergedDataset`, Trainer API): the claim's `dataset` is the read plan.
  The worker runs `COPY (merged view) TO 'dataset.parquet'` with DuckDB, bucket by bucket
  (bounded memory, spilling to the job dir), then `MergedDataset` is a `Sequence` over that file.
  `len()` comes from the footer, iteration streams record batches, and indexing reads the row
  group holding the index through a small LRU. `select(indices)` keeps an index array. Split
  keys come from the `id`, `session_id` and `group_id` columns, not the payload. Peak memory is a
  row group plus the index arrays, not the dataset.
- **Eval worker** (TypeScript: evals, `dataset.score`, router labelling, distillation teacher
  answers): the same read plan, read with `dataset-read.ts` over presigned URLs, bucket by
  bucket, with no local copy. Task indices follow the merged order, which is deterministic per
  version, so a resumed attempt sees the same tasks. Memory is one bucket's delta heads plus a
  page.
- **Writes back** (`dataset.score`, eval score updates, router labels, failures written into a
  dataset): `update` or `record` rows written by the API's Parquet writer
  (`hyparquet-writer`, snappy) as ingest segments sorted by `id_hash`, appended as a version
  like today's score parts.
- **Imports and syncs** (Python `PartWriter`): buffer up to the segment cap, sort by `id_hash`,
  write with pyarrow (zstd, page index), upload, and register. The JSON Schema check stays on
  the per-record path. A **bulk fast path** (`import_bulk.py`) handles JSONL and Parquet files
  already in the `DatasetRecord` shape (`connector: grad_trajectories` or detected): DuckDB
  reads the file, validates the columns with SQL, computes `id_hash` and `seq`, and writes
  segments directly without a Python object per row. Provider syncs stay bound by the
  provider's API, and the report measures them separately.

## Pushes, downloads and exports

- `datasets.push` (inline ≤ 50k records or staged ≤ 200k, both synchronous) writes one ingest
  segment in the API with `hyparquet-writer`. Larger inputs use imports, as today. Import
  inputs are unchanged: JSONL, JSON, Parquet, Hugging Face and trace exports.
- **Downloads**: `POST /v1/datasets/{name}/exports` (`version`, `format: jsonl | parquet`,
  default `jsonl`) queues an `export` dataset job and returns an `Export`. `GET
  /v1/datasets/{name}/exports/{id}` returns its status and, when done, presigned URLs for its
  files: `part-00000.jsonl.gz` and so on, or Parquet with the same columns as the segment
  format, minus `kind` and `seq`. All four SDKs get `datasets.download(name, path,
  format="jsonl")`, which waits and writes one file (JSONL is concatenated; Parquet is a
  directory or a single file when there is one part). The CLI gets
  `grad datasets download NAME [-o PATH] [--format jsonl|parquet] [--version N]`.
- `records()` / `GET /records` keep paging JSON for small reads.

## Migration

There are no production training users, so JSONL parts are replaced outright. No reader keeps
a JSONL path.

- Migration `0028_parquet_datasets.sql` adds the columns and tables above and marks every
  existing part `format = 'jsonl'`.
- A one-off **converter** (`maintain` with `convert: true`, enqueued for each dataset with JSONL
  parts by a startup sweep) converts each legacy part 1:1: same rows, same order, reset
  handling moved to the catalog. It writes the Parquet segment, then swaps `key` and `sha256`
  in one update per part. Every version keeps its exact record set, and old objects are deleted
  after the swap. While a dataset still has JSONL parts, its reads answer `409
  dataset_converting`. On a dev stack the converter finishes in seconds.
- **Prod** holds a few test datasets and no training users. The converter runs there on
  deploy like anywhere else. If one fails (for example a part already missing from S3), the
  dataset is reported by the sweep's log line and can be deleted. Nothing depends on them. This
  agent has no prod access, so the deployer runs and checks this.
- The `.jsonl.gz` code paths are deleted in the same release: `dataset-pages.ts`,
  `worker/dataset-file.ts`, `streamVersionGzip`, `records.MergedDataset.from_parts` and
  JSONL `PartWriter`.

## Failure modes

| Failure | Effect | Recovery |
| --- | --- | --- |
| Worker dies mid-compaction or mid-filter | Attempt lost. | Lease expiry requeues it. The new attempt restages (content-addressed outputs make re-uploads no-ops). The catalog switch is one transaction, so readers see the old or the new compaction, never half. |
| Object missing (bucket restored without the DB) | Reads of that segment fail. | `410 dataset_part_missing`, as today. A compaction that can't read an input fails the job and leaves the catalog unchanged. |
| Maintenance falls behind (a huge import, a stuck pool) | More segments merge on read. Count is an upper bound. | Reads stay correct. The API's delta cap answers `503 dataset_compacting` past 2M delta rows per bucket. Workers have no such cap. |
| Concurrent commits during compaction | The compaction covers version V while V+1… arrive. | Deltas after V stay ingest parts, and the next maintenance run takes them. A compaction never covers an uncommitted version. |
| Retention deletes a version a new run wants | The run can't pin it. | Retention keeps pinned versions and the head, and a version resolvable at plan time is pinned on run creation (one transaction). |
| hyparquet bug on a worker-written file | API pages fail for that dataset. | Workers write a conservative subset (no `DELTA_LENGTH_BYTE_ARRAY` on payload, page index v1, no bloom filters), and CI round-trips files across pyarrow, DuckDB and hyparquet. The fallback is the `sample` job. |
| DuckDB out of memory on a skewed bucket | Job fails. | `memory_limit` is 60% of the pod, `temp_directory` is in the job dir (spills), and there is one bucket per query. A bucket over 4× target forces `k + 1` at the next major compaction. |

## Why not…

- **Lance.** It is fast at random access and vector search, but it is a second format that
  DuckDB reads only through an extension, and it has no JS reader for the API. We'd own a
  Rust-backed dependency on the read path for a feature (vectors) datasets don't need.
- **Iceberg / Delta.** Both bring a catalog (a REST catalog, Hive or Glue, or `_delta_log`
  JSON plus checkpoint files in S3) beside PostgreSQL, which we already use and must keep as
  the source of truth for versions, pins and idempotency. Their JS writers are immature, so the
  API's synchronous push would need a worker round trip. Snapshot pinning, compaction and
  retention are what we need from them, and with buckets that is about 400 lines of SQL and
  TypeScript over two tables. Migrating to Iceberg later stays possible: the files are plain
  Parquet and the catalog maps onto manifests.
- **JSONL plus stats.** Per-part statistics in PostgreSQL would prune time ranges, but every
  filter, merge and count still decompresses and parses whole parts as JSON. That costs about
  100 MB/s per core against several GB/s of column scans, and every reader pays it, including
  the API's merge index, whose `Int32Array` slots cap a version at about 2.1B lines. Column
  pruning (read `scores` and not `messages`) is most of the win at a billion rows, and JSONL
  can't do it.

## Where single-node DuckDB stops

DuckDB scans Parquet at roughly 0.5–1.5 GB/s per worker from S3 (network-bound). The
aggregate merge runs at a few million rows per second per worker, spilling past memory. Single
node is therefore comfortable for tens of billions of rows on narrow scans (filters reading
`ts` and `scores`), and for merges of a few billion rows per job. It stops being enough when a
broad job reads hundreds of GB of payload (a full export or major compaction of more than
about 5B records takes over an hour on one worker), or when per-minute syncs across thousands
of datasets saturate the pool. Bucket-range fan-out addresses the first case. The scale report
replaces these estimates with measurements at 100M and 1B rows.
