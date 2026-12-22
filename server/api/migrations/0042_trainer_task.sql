-- The previous public server only creates language sessions. Keep that
-- default for its writes during a rolling upgrade. Preserve preview sessions.
ALTER TABLE grad_trainers ADD COLUMN task text NOT NULL DEFAULT 'language';
UPDATE grad_trainers SET task = 'embedding' WHERE adapter->>'kind' = 'encoder_full';
