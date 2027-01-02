CREATE TABLE projects(id TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL) STRICT;
CREATE TABLE datasets(name TEXT PRIMARY KEY, body TEXT NOT NULL) STRICT;
CREATE TABLE records(dataset TEXT NOT NULL REFERENCES datasets(name) ON DELETE CASCADE,
    version INTEGER NOT NULL, body TEXT NOT NULL) STRICT;
CREATE INDEX record_versions ON records(dataset,version);
CREATE TABLE imports(id TEXT PRIMARY KEY, body TEXT NOT NULL) STRICT;
CREATE TABLE runs(id TEXT PRIMARY KEY, body TEXT NOT NULL) STRICT;
CREATE TABLE events(seq INTEGER PRIMARY KEY, run TEXT NOT NULL REFERENCES runs(id), body TEXT NOT NULL) STRICT;
CREATE INDEX run_events ON events(run,seq);
CREATE TABLE artifacts(id TEXT PRIMARY KEY, run TEXT UNIQUE NOT NULL REFERENCES runs(id), body TEXT NOT NULL) STRICT;
CREATE TABLE requests(key TEXT PRIMARY KEY, digest TEXT NOT NULL, response TEXT NOT NULL) STRICT;
CREATE TABLE versions(
    dataset TEXT NOT NULL REFERENCES datasets(name) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    digest TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY(dataset,version),
    UNIQUE(dataset,digest)
) STRICT;
CREATE INDEX run_status ON runs(body->>'status');
PRAGMA user_version=1;
