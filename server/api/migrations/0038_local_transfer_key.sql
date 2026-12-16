-- Local replicas share a capability key without exposing it on the worker volume.
CREATE TABLE grad_local_transfer_key (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    material bytea NOT NULL CHECK (octet_length(material) = 32)
);
INSERT INTO grad_local_transfer_key (material)
VALUES (uuid_send(gen_random_uuid()) || uuid_send(gen_random_uuid()));
