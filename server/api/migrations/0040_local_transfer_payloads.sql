-- Only retire tables created by the two superseded preview migrations.
-- Qualify them so a later schema on the search path is never touched.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM grad_schema_migrations
               WHERE version='0038' AND name='0038_local_transfer_key.sql') THEN
        EXECUTE format('DROP TABLE IF EXISTS %I.grad_local_transfer_key', current_schema());
    ELSIF EXISTS (SELECT 1 FROM grad_schema_migrations
                  WHERE version='0038' AND name='0038_local_transfers.sql') THEN
        EXECUTE format('DROP TABLE IF EXISTS %I.grad_local_transfers', current_schema());
    END IF;
END $$;

-- Existing signers issued signed plaintext. Only new signers encrypt grants.
-- This key provides confidentiality only. Signing keys never leave API memory.
ALTER TABLE grad_local_transfer_signers
    ADD COLUMN payload_key bytea CHECK (octet_length(payload_key) = 32);
