-- online-index: grad_trainer_media_refs grad_trainer_ops
CREATE INDEX CONCURRENTLY IF NOT EXISTS grad_trainer_media_refs ON grad_trainer_ops
    USING gin(media_ids) WHERE media_ids IS NOT NULL AND cardinality(media_ids)>0;
