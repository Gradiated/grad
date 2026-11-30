-- Move purely ephemeral state and cross-replica wake-ups out of Postgres into
-- Redis/Valkey (with in-memory fallback when REDIS_URL is unset):
-- - `grad_workers` (60 s worker sightings) -> `WorkerPresence` (ZSET + Hash)
-- - `grad_job_events` / `grad_jobs` / `grad_trainer_ops` / `grad_trainers`
--   `LISTEN`/`NOTIFY` triggers -> `NotifyBus` (per-topic Redis Pub/Sub)

DROP TABLE IF EXISTS grad_workers; -- contract: ephemeral worker presence moved to Redis/memory WorkerPresence

DROP TRIGGER IF EXISTS grad_job_events_notify ON grad_job_events;
DROP TRIGGER IF EXISTS grad_jobs_notify ON grad_jobs;
DROP FUNCTION IF EXISTS grad_notify_job_event();
DROP FUNCTION IF EXISTS grad_notify_job_state();

DROP TRIGGER IF EXISTS grad_trainer_ops_notify ON grad_trainer_ops;
DROP TRIGGER IF EXISTS grad_trainers_notify ON grad_trainers;
DROP FUNCTION IF EXISTS grad_notify_trainer_op();
DROP FUNCTION IF EXISTS grad_notify_trainer();
