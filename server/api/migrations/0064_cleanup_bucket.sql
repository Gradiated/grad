-- Older installs may have recorded 0060 before orphan_before existed.
-- An existing orphan cutoff without a bucket requires reconciliation.
ALTER TABLE grad_content_cleanup ADD COLUMN IF NOT EXISTS orphan_before bigint;
ALTER TABLE grad_content_cleanup ADD COLUMN purge_bucket text;
