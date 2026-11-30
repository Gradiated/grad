-- Sample-only trainer sessions (`mode = 'sample'`) and prompt/sampled token
-- breakdown on trainer ops and usage records.

ALTER TABLE grad_trainers
  ADD COLUMN IF NOT EXISTS mode TEXT NOT NULL DEFAULT 'train'
    CHECK (mode IN ('train', 'sample')),
  ADD COLUMN IF NOT EXISTS prompt_tokens BIGINT NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS sampled_tokens BIGINT NOT NULL DEFAULT 0;

ALTER TABLE grad_trainer_ops
  ADD COLUMN IF NOT EXISTS prompt_tokens BIGINT NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS sampled_tokens BIGINT NOT NULL DEFAULT 0;

ALTER TABLE grad_usage
  ADD COLUMN IF NOT EXISTS prompt_tokens BIGINT NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS sampled_tokens BIGINT NOT NULL DEFAULT 0;
