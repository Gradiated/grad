-- Index so GET /v1/trainers/{id}/ops lists both train and sample lanes newest-first in O(log N).
CREATE INDEX IF NOT EXISTS grad_trainer_ops_trainer_order_idx
  ON grad_trainer_ops (trainer_id, queue_order DESC);
