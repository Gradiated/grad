-- A view's latest filter job, which maintenance's unfolded() and filterOf() look up by dataset:
-- without an index each lookup scans every dataset job (measured: 6k pending versions, 172k
-- dataset jobs, 204.8 s per maintenance tick; 19 ms with this index).
CREATE INDEX IF NOT EXISTS grad_jobs_dataset_filter_idx
  ON grad_jobs ((payload->>'dataset_id'), created_at DESC, id COLLATE "C" DESC)
  WHERE kind = 'dataset' AND payload->>'op' = 'filter';
