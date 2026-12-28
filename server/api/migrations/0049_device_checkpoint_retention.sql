-- Only the newest verified device checkpoint needs an automatic pin.
-- Remember its original expiry so a later repair can replace the pin
-- without shortening an explicit user pin or restarting the TTL.
ALTER TABLE grad_artifacts ADD COLUMN device_pin_expires_at TIMESTAMPTZ;
