-- Dataset parts become Parquet segments (docs/DATASET_STORAGE.md). Every
-- existing part is gzip JSONL until grad-server's maintenance converts it
-- (one Parquet segment per part, same records): `format` says which it is.
ALTER TABLE grad_dataset_parts
  ADD COLUMN format TEXT NOT NULL DEFAULT 'jsonl' CHECK (format IN ('jsonl', 'parquet')),
  -- Stored rows: records plus score updates.
  ADD COLUMN rows BIGINT NOT NULL DEFAULT 0 CHECK (rows >= 0),
  ADD COLUMN updates BIGINT NOT NULL DEFAULT 0 CHECK (updates >= 0),
  -- Over the part's record rows (time pruning and statistics).
  ADD COLUMN min_ts TIMESTAMPTZ,
  ADD COLUMN max_ts TIMESTAMPTZ,
  ADD COLUMN score_names TEXT[] NOT NULL DEFAULT '{}',
  -- Legacy JSONL parts: failed conversion attempts (after 3, the part converts as empty).
  ADD COLUMN convert_failures INTEGER NOT NULL DEFAULT 0;

-- No 'parquet' default: during a rolling upgrade, older pods still write gzip JSONL parts
-- without naming a format; they land as 'jsonl' and the converter picks them up. New code
-- always writes `format` explicitly.

CREATE INDEX grad_dataset_parts_jsonl_idx
  ON grad_dataset_parts (dataset_id) WHERE format = 'jsonl' AND key IS NOT NULL;

-- A fold: the merged state of a dataset's versions <= `version` (from its
-- last reset), as a base (bucketed, time-sorted) or a delta over a base
-- (one row per id, id_hash-sorted). Only the worker's fold job merges parts;
-- readers read a version's base plus at most one delta.
CREATE TABLE grad_dataset_folds (
  id TEXT PRIMARY KEY,
  dataset_id TEXT NOT NULL REFERENCES grad_datasets (id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK (kind IN ('base', 'delta')),
  version INTEGER NOT NULL CHECK (version >= 1),
  -- 0 (one bucket) or 6 (64 buckets; the top bits of id_hash).
  bucket_bits SMALLINT NOT NULL CHECK (bucket_bits >= 0 AND bucket_bits <= 12),
  -- Stored rows (records and pending ids) and visible merged records.
  rows BIGINT NOT NULL CHECK (rows >= 0),
  records BIGINT NOT NULL CHECK (records >= 0),
  bytes BIGINT NOT NULL CHECK (bytes >= 0),
  job_id TEXT,
  created_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX grad_dataset_folds_dataset_idx ON grad_dataset_folds (dataset_id, version);

CREATE TABLE grad_dataset_fold_files (
  fold_id TEXT NOT NULL REFERENCES grad_dataset_folds (id) ON DELETE CASCADE,
  bucket INTEGER NOT NULL CHECK (bucket >= 0),
  ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
  -- A base fold reuses the files of buckets it didn't touch.
  key TEXT NOT NULL,
  rows BIGINT NOT NULL CHECK (rows >= 0),
  records BIGINT NOT NULL CHECK (records >= 0),
  bytes BIGINT NOT NULL CHECK (bytes >= 0),
  min_ts TIMESTAMPTZ,
  max_ts TIMESTAMPTZ,
  PRIMARY KEY (fold_id, bucket, ordinal)
);

CREATE INDEX grad_dataset_fold_files_key_idx ON grad_dataset_fold_files (key);

-- Each version's state: pending until a fold holds it, then ready (with its
-- exact merged count); superseded when a later version was folded first.
CREATE TABLE grad_dataset_versions (
  dataset_id TEXT NOT NULL REFERENCES grad_datasets (id) ON DELETE CASCADE,
  version INTEGER NOT NULL CHECK (version >= 1),
  state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending', 'ready', 'superseded')),
  record_count BIGINT,
  base_fold TEXT REFERENCES grad_dataset_folds (id),
  delta_fold TEXT REFERENCES grad_dataset_folds (id),
  created_at TIMESTAMPTZ NOT NULL,
  ready_at TIMESTAMPTZ,
  PRIMARY KEY (dataset_id, version)
);

CREATE INDEX grad_dataset_versions_pending_idx
  ON grad_dataset_versions (created_at) WHERE state = 'pending';

-- The latest ready version, kept by fold commits (0: none yet).
ALTER TABLE grad_datasets ADD COLUMN ready_version INTEGER NOT NULL DEFAULT 0;

-- Existing versions wait for their first fold.
INSERT INTO grad_dataset_versions (dataset_id, version, created_at)
SELECT d.id, v, d.updated_at
FROM grad_datasets d, generate_series(1, d.version) AS v
WHERE d.version >= 1;

-- Dataset jobs (folds; filters and exports later) run on the import pool.
ALTER TABLE grad_jobs DROP CONSTRAINT IF EXISTS grad_jobs_kind_check;
ALTER TABLE grad_jobs ADD CONSTRAINT grad_jobs_kind_check
  CHECK (kind IN ('train', 'import', 'eval', 'trainer', 'dataset')) NOT VALID;
ALTER TABLE grad_jobs VALIDATE CONSTRAINT grad_jobs_kind_check;

-- At most one queued or running fold per dataset, whichever replica's maintenance or
-- commit asks for it.
CREATE UNIQUE INDEX IF NOT EXISTS grad_jobs_one_active_fold
  ON grad_jobs ((payload->>'dataset_id'))
  WHERE kind = 'dataset' AND payload->>'op' = 'fold' AND status IN ('queued', 'running');
