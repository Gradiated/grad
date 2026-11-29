-- Partial index so unreferencedKeys protects stored env-eval trajectories in O(1).
CREATE INDEX IF NOT EXISTS grad_eval_outputs_trajectory_key_idx
  ON grad_eval_outputs (trajectory_key) WHERE trajectory_key IS NOT NULL;
