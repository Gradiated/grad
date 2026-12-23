-- Only the latest digest suppresses a duplicate push. Earlier content
-- can be restored by pushing it again after an intervening edit.
ALTER TABLE versions RENAME TO versions_v1;
CREATE TABLE versions(
    dataset TEXT NOT NULL REFERENCES datasets(name) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    digest TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY(dataset,version)
) STRICT;
INSERT INTO versions(dataset,version,digest,body)
    SELECT dataset,version,digest,body FROM versions_v1;
DROP TABLE versions_v1;
PRAGMA user_version=2;
