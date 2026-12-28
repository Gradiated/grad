-- Only primary local stores register a volume. The row survives server restarts.
CREATE TABLE grad_local_cleanup_volume (
  singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
  id uuid NOT NULL DEFAULT gen_random_uuid()
);
