-- Integrations replace public workspace secrets. An integration is a
-- workspace's connection to a provider (Langfuse, Hugging Face, W&B, ...):
-- its host, and its credentials sealed in grad_secrets under secret_name
-- (internal; users never see it). Sources, imports and loggers reference an
-- integration by id. On Gradiated Cloud the main API owns integrations
-- (GRAD_CLOUD_INTEGRATIONS); these rows then only exist until grad moves
-- them there at boot.
CREATE TABLE grad_integrations (
  id TEXT PRIMARY KEY,
  workspace_id TEXT NOT NULL,
  name TEXT NOT NULL,
  provider TEXT NOT NULL,
  host TEXT NOT NULL,
  secret_name TEXT,
  status TEXT NOT NULL DEFAULT 'untested'
    CHECK (status IN ('ok', 'failing', 'untested')),
  last_error TEXT,
  last_checked_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL,
  updated_at TIMESTAMPTZ NOT NULL,
  UNIQUE (workspace_id, name)
);

CREATE INDEX grad_integrations_workspace_idx
  ON grad_integrations (workspace_id, created_at DESC, id COLLATE "C" DESC);

-- A source reads through one integration: its id, and its name (names never
-- change) for display.
ALTER TABLE grad_sources ADD COLUMN integration_id TEXT;
ALTER TABLE grad_sources ADD COLUMN integration_name TEXT;

-- Every secret reference (sources, HF dataset and artifact imports, run
-- loggers) becomes an integration: one per (workspace, secret, provider,
-- host), named after the secret. Host-only references (a Phoenix source, an
-- MLflow logger of a run that has not finished) get one without credentials.
CREATE TEMP TABLE integration_refs (
  workspace_id TEXT NOT NULL,
  secret_name TEXT,
  provider TEXT NOT NULL,
  host TEXT NOT NULL,
  integration_id TEXT,
  integration_name TEXT
) ON COMMIT DROP;

CREATE FUNCTION pg_temp.default_host(provider TEXT) RETURNS TEXT
  LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE provider
      WHEN 'langfuse' THEN 'https://cloud.langfuse.com'
      WHEN 'langsmith' THEN 'https://api.smith.langchain.com'
      WHEN 'braintrust' THEN 'https://api.braintrust.dev'
      WHEN 'posthog' THEN 'https://us.posthog.com'
      WHEN 'huggingface' THEN 'https://huggingface.co'
      WHEN 'wandb' THEN 'https://api.wandb.ai'
    END
  $$;

-- `host[:port]` of an http(s) URL, lowercased, without the scheme's default
-- port: the form a secret's allowed_hosts holds (secret-hosts.ts, hostOf).
CREATE FUNCTION pg_temp.host_of(url TEXT) RETURNS TEXT
  LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE
      WHEN lower(url) LIKE 'https://%' THEN regexp_replace(h, ':443$', '')
      WHEN lower(url) LIKE 'http://%' THEN regexp_replace(h, ':80$', '')
      ELSE h END
      FROM (SELECT lower(substring(url FROM '^[A-Za-z][A-Za-z0-9+.-]*://([^/?#]*)')) AS h) x
  $$;

INSERT INTO integration_refs (workspace_id, secret_name, provider, host)
SELECT DISTINCT workspace_id, secret_name, provider, host FROM (
  SELECT workspace_id, secret_name, provider,
         rtrim(COALESCE(host, pg_temp.default_host(provider)), '/') AS host
    FROM grad_sources
   WHERE provider <> 'gradiated' AND (secret_name IS NOT NULL OR host IS NOT NULL)
  UNION
  SELECT workspace_id, payload->'source'->>'secret', 'huggingface',
         'https://huggingface.co'
    FROM grad_jobs
   WHERE kind = 'import' AND payload->'source'->>'kind' = 'hf'
     AND payload->'source'->>'secret' IS NOT NULL
  UNION
  SELECT workspace_id, payload->'artifact'->'source'->>'secret', 'huggingface',
         'https://huggingface.co'
    FROM grad_jobs
   WHERE kind = 'import' AND payload->'artifact'->'source'->>'secret' IS NOT NULL
  UNION
  SELECT j.workspace_id, l->>'secret', l->>'kind',
         rtrim(CASE l->>'kind'
           WHEN 'wandb' THEN COALESCE(l->>'host', 'https://api.wandb.ai')
           ELSE l->>'tracking_uri' END, '/')
    FROM grad_runs r
    JOIN grad_jobs j ON j.id = r.id
    CROSS JOIN LATERAL jsonb_array_elements(
      CASE jsonb_typeof(r.resolved_config->'loggers')
        WHEN 'array' THEN r.resolved_config->'loggers' ELSE '[]'::jsonb END) l
   WHERE l->>'kind' IN ('wandb', 'mlflow')
     AND (l->>'secret' IS NOT NULL
          OR (l->>'kind' = 'mlflow' AND l->>'tracking_uri' IS NOT NULL
              AND j.status IN ('queued', 'running', 'awaiting_scores')))
) refs
WHERE host IS NOT NULL;

DO $$
DECLARE
  ref RECORD;
  base TEXT;
  candidate TEXT;
  n INTEGER;
  found_secret BOOLEAN;
  allowed BOOLEAN;
BEGIN
  FOR ref IN
    SELECT * FROM integration_refs
     ORDER BY workspace_id, secret_name NULLS LAST, provider, host
  LOOP
    base := left(COALESCE(ref.secret_name, ref.provider), 52);
    candidate := base;
    n := 1;
    WHILE EXISTS (SELECT 1 FROM grad_integrations
                   WHERE workspace_id = ref.workspace_id AND name = candidate) LOOP
      n := n + 1;
      -- A secret used for two providers: 'shared', 'shared-langsmith'.
      candidate := CASE WHEN n = 2 AND ref.secret_name IS NOT NULL
                          AND position(ref.provider IN base) = 0
                        THEN base || '-' || ref.provider
                        ELSE base || '-' || n END;
    END LOOP;
    found_secret := ref.secret_name IS NULL OR EXISTS (
      SELECT 1 FROM grad_secrets
       WHERE workspace_id = ref.workspace_id AND name = ref.secret_name);
    -- A secret only ever went to its allowed_hosts. A reference to any other
    -- host failed before; its integration gets no credentials, so migrating
    -- never sends a secret somewhere it was not allowed to go.
    allowed := ref.secret_name IS NULL OR EXISTS (
      SELECT 1 FROM grad_secrets
       WHERE workspace_id = ref.workspace_id AND name = ref.secret_name
         AND pg_temp.host_of(ref.host) = ANY (allowed_hosts));
    UPDATE integration_refs
       SET integration_id = 'int_' || substr(md5(random()::text || clock_timestamp()::text), 1, 24),
           integration_name = candidate
     WHERE workspace_id = ref.workspace_id
       AND secret_name IS NOT DISTINCT FROM ref.secret_name
       AND provider = ref.provider AND host = ref.host;
    INSERT INTO grad_integrations
      (id, workspace_id, name, provider, host, secret_name, status, last_error,
       created_at, updated_at)
    SELECT integration_id, workspace_id, integration_name, provider, host,
           CASE WHEN found_secret AND allowed THEN secret_name END,
           CASE WHEN found_secret AND allowed THEN 'untested' ELSE 'failing' END,
           CASE WHEN NOT found_secret THEN
             'Its credentials were missing when workspace secrets became integrations; set them with ''grad integrations update ' || integration_name || '''.'
             WHEN NOT allowed THEN
             'Its secret was not allowed to be sent to ' || host || ', so it has no credentials; set them with ''grad integrations update ' || integration_name || '''.'
           END,
           now(), now()
      FROM integration_refs
     WHERE workspace_id = ref.workspace_id
       AND secret_name IS NOT DISTINCT FROM ref.secret_name
       AND provider = ref.provider AND host = ref.host;
  END LOOP;
END $$;

-- Rewrite the references to the new integrations.
UPDATE grad_sources s
   SET integration_id = r.integration_id, integration_name = r.integration_name
  FROM integration_refs r
 WHERE r.workspace_id = s.workspace_id
   AND r.secret_name IS NOT DISTINCT FROM s.secret_name
   AND r.provider = s.provider
   AND r.host = rtrim(COALESCE(s.host, pg_temp.default_host(s.provider)), '/');

UPDATE grad_jobs j
   SET payload = jsonb_set(
         jsonb_set(j.payload #- '{source,secret}', '{source,integration}',
                   to_jsonb(r.integration_name)),
         '{source,integration_id}', to_jsonb(r.integration_id))
  FROM integration_refs r
 WHERE j.kind = 'import' AND j.payload->'source'->>'kind' = 'hf'
   AND r.workspace_id = j.workspace_id AND r.provider = 'huggingface'
   AND r.secret_name = j.payload->'source'->>'secret';

UPDATE grad_jobs j
   SET payload = jsonb_set(
         jsonb_set(j.payload #- '{artifact,source,secret}',
                   '{artifact,source,integration}', to_jsonb(r.integration_name)),
         '{artifact,source,integration_id}', to_jsonb(r.integration_id))
  FROM integration_refs r
 WHERE j.kind = 'import'
   AND r.workspace_id = j.workspace_id AND r.provider = 'huggingface'
   AND r.secret_name = j.payload->'artifact'->'source'->>'secret';

-- Public HF artifact imports: `secret: null` becomes `integration: null`.
UPDATE grad_jobs
   SET payload = jsonb_set(payload #- '{artifact,source,secret}',
                           '{artifact,source,integration}', 'null'::jsonb)
 WHERE kind = 'import' AND payload->'artifact'->'source' ? 'secret';

UPDATE grad_runs r
   SET resolved_config = jsonb_set(r.resolved_config, '{loggers}', (
     SELECT COALESCE(jsonb_agg(
       CASE WHEN ir.integration_id IS NULL THEN l - 'secret'
            ELSE (l - 'secret' - 'host' - 'tracking_uri')
                 || jsonb_build_object('integration', ir.integration_name,
                                       'integration_id', ir.integration_id)
       END ORDER BY ord), '[]'::jsonb)
       FROM jsonb_array_elements(r.resolved_config->'loggers') WITH ORDINALITY AS e(l, ord)
       JOIN grad_jobs j ON j.id = r.id
       LEFT JOIN integration_refs ir
         ON ir.workspace_id = j.workspace_id
        AND ir.provider = l->>'kind'
        AND ir.secret_name IS NOT DISTINCT FROM l->>'secret'
        AND ir.host = rtrim(CASE l->>'kind'
              WHEN 'wandb' THEN COALESCE(l->>'host', 'https://api.wandb.ai')
              ELSE l->>'tracking_uri' END, '/')))
 WHERE jsonb_typeof(r.resolved_config->'loggers') = 'array'
   AND jsonb_array_length(r.resolved_config->'loggers') > 0;

-- Secrets nothing referenced have no provider to guess: they stay sealed,
-- unused, and are reported here (names only).
DO $$
DECLARE
  s RECORD;
BEGIN
  FOR s IN
    SELECT workspace_id, string_agg(name, ', ' ORDER BY name) AS names
      FROM grad_secrets g
     WHERE NOT EXISTS (SELECT 1 FROM grad_integrations i
                        WHERE i.workspace_id = g.workspace_id
                          AND i.secret_name = g.name)
     GROUP BY workspace_id
  LOOP
    RAISE NOTICE 'integrations migration: workspace % has unreferenced secrets (not migrated): %',
      s.workspace_id, s.names;
  END LOOP;
END $$;

-- grad_sources.host and secret_name are no longer read; the release still
-- serving during the upgrade does, so a later release drops them.

CREATE INDEX grad_sources_integration_idx
  ON grad_sources (workspace_id, integration_id) WHERE integration_id IS NOT NULL;

-- Workspace-secret scopes are integration scopes now.
UPDATE grad_api_keys
   SET scopes = (
     SELECT COALESCE(jsonb_agg(DISTINCT CASE s
              WHEN 'secrets:read' THEN 'integrations:read'
              WHEN 'secrets:write' THEN 'integrations:write'
              ELSE s END), '[]'::jsonb)
       FROM jsonb_array_elements_text(scopes) s)
 WHERE scopes ?| ARRAY['secrets:read', 'secrets:write'];
