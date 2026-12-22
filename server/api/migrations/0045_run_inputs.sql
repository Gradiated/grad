-- Project membership, names and the initial backfill belong to 0043.
ALTER TABLE grad_projects ADD COLUMN source jsonb NOT NULL DEFAULT '{}'::jsonb;

-- Private immutable inputs live outside the job payload handed to workers.
CREATE TABLE grad_run_inputs (
    job_id text PRIMARY KEY REFERENCES grad_jobs(id) ON DELETE CASCADE,
    launch jsonb NOT NULL CHECK (octet_length(launch::text) <= 1048576)
);
