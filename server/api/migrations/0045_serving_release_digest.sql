-- online-index: grad_artifacts_live_release_digest grad_artifacts
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_artifacts_live_release_digest ON grad_artifacts
    (sha256) WHERE kind = 'release' AND expired_at IS NULL;
