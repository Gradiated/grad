import { useEffect, useRef, useState } from "react";

import type { Integration, IntegrationCredentials, IntegrationProvider, IntegrationUsage } from "@sdk/generated/models.js";

import { IconKey, IconLogout, IconPlus, IconTrash } from "../components/icons.js";
import { Badge, Banner, Card, Confirm, Empty, ErrorBanner, LoadMore, Segmented, SkeletonRows, useToast } from "../components/ui.js";
import { APIError, useApi, type Api } from "../lib/api.js";
import { maskKey } from "../lib/auth.js";
import { ago, dateTime, int } from "../lib/format.js";
import { useNow, usePagedList, useResource } from "../lib/hooks.js";
import { useLocation } from "../lib/router.js";
import { setTheme, useTheme, type Theme } from "../lib/theme.js";
import { HealthSection } from "./health.js";

export interface WhoamiInfo {
  workspaceId?: string | undefined;
  workspaceName?: string | undefined;
  deploymentMode?: string | undefined;
  authKind?: string | undefined;
  capabilities: string[];
}

const str = (v: unknown): string | undefined => (typeof v === "string" && v.trim() !== "" ? v.trim() : undefined);

const parseCapabilities = (raw: unknown): string[] => {
  if (Array.isArray(raw)) {
    return raw.filter((x): x is string => typeof x === "string" && x.trim() !== "");
  }

  if (raw && typeof raw === "object") {
    const out: string[] = [];
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (v === true) out.push(k);
      else if (typeof v === "string" && v.trim() !== "") out.push(`${k}: ${v.trim()}`);
      else if (typeof v === "number") out.push(`${k}: ${v}`);
    }
    return out;
  }

  return [];
};

/** Parses the optional `GET /v1/whoami` payload; returns null if empty or invalid. */
export const parseWhoami = (raw: unknown): WhoamiInfo | null => {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const obj = raw as Record<string, unknown>;
  const workspaceId = str(obj.workspace_id ?? obj.workspaceId);
  const workspaceName = str(obj.workspace_name ?? obj.workspaceName);
  const deploymentMode = str(obj.deployment_mode ?? obj.deploymentMode);
  const authKind = str(obj.auth_kind ?? obj.authKind);
  const capabilities = parseCapabilities(obj.capabilities);

  if (!workspaceId && !workspaceName && !deploymentMode && !authKind && capabilities.length === 0) {
    return null;
  }

  return { workspaceId, workspaceName, deploymentMode, authKind, capabilities };
};

/** Gracefully probes `GET /v1/whoami` with current session headers; returns null on 404 or older servers. */
export const fetchWhoami = async (api: Pick<Api, "baseURL" | "apiKey" | "fetch">, signal: AbortSignal): Promise<WhoamiInfo | null> => {
  const url = `${api.baseURL.replace(/\/+$/, "")}/v1/whoami`;
  const headers: Record<string, string> = { accept: "application/json" };
  if (api.apiKey) headers.authorization = `Bearer ${api.apiKey}`;

  try {
    const res = await api.fetch(url, { method: "GET", headers, signal });
    if (!res.ok) return null;
    const body: unknown = await res.json().catch(() => null);
    return parseWhoami(body);
  } catch (e) {
    if (signal.aborted) throw e;
    return null;
  }
};

export const INTEGRATION_NAME_RE = /^[a-z0-9][a-z0-9._-]{0,63}$/;

type CredentialKey = keyof IntegrationCredentials;

interface CredentialField {
  key: CredentialKey;
  label: string;
  placeholder: string;
  optional?: boolean;
}

export interface ProviderSpec {
  label: string;
  /** The provider's public host; null when the host must be given. */
  defaultHost: string | null;
  /** Hugging Face always talks to huggingface.co. */
  fixedHost?: boolean;
  hostLabel?: string;
  fields: CredentialField[];
}

/** Each provider's credential fields and host (spec/openapi.yaml IntegrationCredentials). */
export const PROVIDERS: Record<IntegrationProvider, ProviderSpec> = {
  langfuse: {
    label: "Langfuse",
    defaultHost: "https://cloud.langfuse.com",
    fields: [
      { key: "publicKey", label: "Public key", placeholder: "pk-lf-..." },
      { key: "secretKey", label: "Secret key", placeholder: "sk-lf-..." },
    ],
  },
  langsmith: { label: "LangSmith", defaultHost: "https://api.smith.langchain.com", fields: [{ key: "apiKey", label: "API key", placeholder: "lsv2_..." }] },
  braintrust: { label: "Braintrust", defaultHost: "https://api.braintrust.dev", fields: [{ key: "apiKey", label: "API key", placeholder: "sk-..." }] },
  posthog: { label: "PostHog", defaultHost: "https://us.posthog.com", fields: [{ key: "personalApiKey", label: "Personal API key", placeholder: "phx_..." }] },
  huggingface: { label: "Hugging Face", defaultHost: "https://huggingface.co", fixedHost: true, fields: [{ key: "token", label: "Access token", placeholder: "hf_..." }] },
  wandb: { label: "Weights & Biases", defaultHost: "https://api.wandb.ai", fields: [{ key: "apiKey", label: "API key", placeholder: "W&B API key" }] },
  mlflow: {
    label: "MLflow",
    defaultHost: null,
    hostLabel: "Tracking URI",
    fields: [{ key: "token", label: "Bearer token", placeholder: "Tracking-server token", optional: true }],
  },
};

const plural = (n: number, one: string) => `${int(n)} ${one}${n === 1 ? "" : "s"}`;

/** "2 sources (support-prod, chat) · 1 run" — what still uses an integration. */
export const describeUsage = (usage: IntegrationUsage): string => {
  const parts: string[] = [];
  if (usage.sources.length > 0) {
    const datasets = [...new Set(usage.sources.map((s) => s.dataset))];
    parts.push(`${plural(usage.sources.length, "source")} (${datasets.join(", ")})`);
  }
  if (usage.imports.length > 0) parts.push(plural(usage.imports.length, "import"));
  if (usage.runs.length > 0) parts.push(`${plural(usage.runs.length, "run")} (${usage.runs.map((r) => r.name).join(", ")})`);
  if (parts.length === 0 && usage.count > 0) parts.push(plural(usage.count, "use"));
  return parts.join(" · ");
};

export interface SettingsPageProps {
  apiKey?: string | undefined;
  onSignOut?: (() => void) | undefined;
}

export const SettingsPage = ({ apiKey, onSignOut }: SettingsPageProps) => {
  const { query } = useLocation();
  const section = query.get("section");
  const healthRef = useRef<HTMLElement>(null);

  useEffect(() => {
    if (section === "health") {
      healthRef.current?.scrollIntoView?.({ behavior: "smooth", block: "start" });
    }
  }, [section]);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Settings</h1>
          <div className="page-sub">Connection, appearance, integrations, and system health.</div>
        </div>
      </div>

      <ConnectionSection apiKey={apiKey} onSignOut={onSignOut} />
      <IntegrationsSection />

      <section id="settings-health" ref={healthRef} className="stack" aria-labelledby="settings-health-heading">
        <div className="section-head">
          <h2 id="settings-health-heading" className="section-title">
            System Health &amp; Worker Pools
          </h2>
          <span className="small muted">Server readiness, worker pools and the job queue. Refreshes every 5 seconds.</span>
        </div>
        <HealthSection />
      </section>
    </div>
  );
};

const ConnectionSection = ({ apiKey, onSignOut }: SettingsPageProps) => {
  const api = useApi();
  const theme = useTheme();
  const whoami = useResource((signal) => fetchWhoami(api, signal), [api.baseURL, api.apiKey], { cacheKey: "whoami" });
  const info = whoami.data;

  return (
    <Card title="Connection & Appearance" tight>
      <div className="settings-row">
        <div className="settings-row-label">
          <span className="settings-row-title">Appearance</span>
          <span className="small muted">Choose the console color theme for this browser.</span>
        </div>
        <div className="settings-row-control">
          <Segmented<Theme>
            label="Theme"
            value={theme}
            onChange={setTheme}
            options={[
              { value: "light", label: "Light" },
              { value: "dark", label: "Dark" },
            ]}
          />
        </div>
      </div>

      <div className="settings-row">
        <div className="settings-row-label">
          <span className="settings-row-title">Server</span>
          <span className="small muted">Connected grad-server endpoint.</span>
        </div>
        <div className="settings-row-control">
          <span className="mono">{api.baseURL}</span>
          {info?.deploymentMode && <span className="chip">{info.deploymentMode}</span>}
        </div>
      </div>

      <div className="settings-row">
        <div className="settings-row-label">
          <span className="settings-row-title">Authentication</span>
          <span className="small muted">Session API key stored for this browser tab only.</span>
        </div>
        <div className="settings-row-control">
          <span className="mono">{apiKey ? maskKey(apiKey) : "No auth (local)"}</span>
          {info?.authKind && <span className="chip">{info.authKind}</span>}
          {apiKey && onSignOut && (
            <button type="button" className="btn sm" onClick={onSignOut}>
              <IconLogout /> Sign out
            </button>
          )}
        </div>
      </div>

      {(info?.workspaceName || info?.workspaceId) && (
        <div className="settings-row">
          <div className="settings-row-label">
            <span className="settings-row-title">Workspace</span>
            <span className="small muted">Active workspace resolved by the server.</span>
          </div>
          <div className="settings-row-control">
            {info.workspaceName && <span>{info.workspaceName}</span>}
            {info.workspaceId && <span className="chip mono">{info.workspaceId}</span>}
          </div>
        </div>
      )}

      {info && info.capabilities.length > 0 && (
        <div className="settings-row">
          <div className="settings-row-label">
            <span className="settings-row-title">Capabilities</span>
            <span className="small muted">Features advertised by this server.</span>
          </div>
          <div className="settings-row-control">
            <div className="chips">
              {info.capabilities.map((cap) => (
                <span key={cap} className="chip mono">
                  {cap}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}
    </Card>
  );
};

const STATUS_TONE: Record<Integration["status"], "green" | "red" | ""> = { active: "green", failing: "red", pending: "" };

const IntegrationsSection = () => {
  const { client } = useApi();
  const toast = useToast();
  const now = useNow();
  const list = usePagedList(
    async (cursor, signal) => {
      const page = await client.listIntegrations({ limit: 100, cursor }, { signal });
      return { data: page.data, nextCursor: page.nextCursor };
    },
    [],
    { cacheKey: "integrations" },
  );
  const [editing, setEditing] = useState<{ mode: "add" } | { mode: "rotate"; integration: Integration } | null>(null);
  const [deleting, setDeleting] = useState<Integration | null>(null);
  const [testing, setTesting] = useState<string | null>(null);

  const err = list.error;
  const isUnavailable = err instanceof APIError && err.status === 501;
  const isForbidden = err instanceof APIError && err.status === 403;
  const isNotFound = err instanceof APIError && err.status === 404;
  const showTable = !isUnavailable && !isForbidden && !isNotFound;

  const test = async (integration: Integration) => {
    setTesting(integration.name);
    try {
      const tested = await client.testIntegration(integration.name);
      toast(tested.status === "active" ? `${tested.name}: connection works` : `${tested.name}: connection failed`);
    } catch (e) {
      toast(`${integration.name}: ${e instanceof Error ? e.message : "test failed"}`);
    } finally {
      setTesting(null);
      list.reload();
    }
  };

  return (
    <>
      <Card
        title="Integrations"
        count={showTable && list.items.length > 0 ? int(list.items.length) : undefined}
        actions={
          !isUnavailable && !isNotFound ? (
            <button type="button" className="btn sm primary" onClick={() => setEditing({ mode: "add" })}>
              <IconPlus /> Add integration
            </button>
          ) : undefined
        }
        tight
      >
        {isUnavailable && (
          <div className="card-body">
            <Banner tone="info">
              Integrations are unavailable on this server. Configure <code>GRAD_SECRETS_KEY</code> on the server so it can store credentials encrypted.
            </Banner>
          </div>
        )}
        {isForbidden && (
          <div className="card-body">
            <Banner tone="info">
              This key lacks <code>integrations:read</code>, so integrations cannot be listed.
            </Banner>
          </div>
        )}
        {isNotFound && (
          <div className="card-body">
            <Banner tone="info">This server does not expose the integrations API.</Banner>
          </div>
        )}
        {showTable && err ? (
          <div className="card-body">
            <ErrorBanner error={err} onRetry={list.reload} stale={list.items.length > 0} />
          </div>
        ) : null}

        {showTable && (list.loading || list.items.length > 0) && (
          <div className="table-wrap" tabIndex={0}>
            <table className="table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Status</th>
                  <th>Used by</th>
                  <th className="right">Updated</th>
                  <th className="right">
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody aria-busy={list.loading}>
                {list.loading && <SkeletonRows rows={3} cols={5} />}
                {list.items.map((i) => {
                  const usage = describeUsage(i.usedBy);
                  return (
                    <tr key={i.id}>
                      <td>
                        <div className="cell-main">
                          <span className="title mono">{i.name}</span>
                          <span className="sub">
                            {PROVIDERS[i.provider]?.label ?? i.provider} · <span className="mono">{i.host}</span>
                          </span>
                        </div>
                      </td>
                      <td>
                        <div className="cell-main">
                          <Badge tone={STATUS_TONE[i.status]} status={i.status}>
                            {i.status}
                          </Badge>
                          {i.lastError && <span className="sub error-text">{i.lastError}</span>}
                          {i.lastCheckedAt && <span className="sub">checked {ago(i.lastCheckedAt, now)}</span>}
                        </div>
                      </td>
                      <td className="small">{usage || <span className="faint">unused</span>}</td>
                      <td className="right muted" title={`Updated ${dateTime(i.updatedAt)} · Created ${dateTime(i.createdAt)}`}>
                        {ago(i.updatedAt, now)}
                      </td>
                      <td className="right">
                        <div className="actions actions-nowrap" style={{ justifyContent: "flex-end" }}>
                          <button type="button" className="btn sm" disabled={testing === i.name} onClick={() => void test(i)}>
                            {testing === i.name && <span className="spinner" />}
                            Test
                          </button>
                          {/* A provider grad dropped (a stored Arize Phoenix one) can only be deleted. */}
                          {i.provider in PROVIDERS && (
                            <button type="button" className="btn sm" onClick={() => setEditing({ mode: "rotate", integration: i })}>
                              Rotate
                            </button>
                          )}
                          <button
                            type="button"
                            className="btn sm danger ghost"
                            aria-label={`Delete integration ${i.name}`}
                            disabled={i.usedBy.count > 0}
                            title={i.usedBy.count > 0 ? `In use by ${usage}; remove those first.` : undefined}
                            onClick={() => setDeleting(i)}
                          >
                            <IconTrash /> Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {showTable && !list.loading && !err && list.items.length === 0 && (
          <Empty title="No integrations" icon={<IconKey />}>
            Connect Langfuse, LangSmith, Braintrust, PostHog, Hugging Face, W&amp;B or MLflow to use it for trace sources, Hugging Face imports and training loggers.
          </Empty>
        )}

        {showTable && <LoadMore list={list} label="Load more integrations" />}
      </Card>

      {editing && (
        <IntegrationDialog
          existing={editing.mode === "rotate" ? editing.integration : null}
          onSaved={(saved) => {
            toast(editing.mode === "rotate" ? `Updated ${saved.name}` : `Connected ${saved.name}: ${saved.status === "active" ? "connection works" : saved.status}`);
            list.reload();
          }}
          onClose={() => setEditing(null)}
        />
      )}

      {deleting && (
        <Confirm
          danger
          title={`Delete integration ${deleting.name}?`}
          body={<p>Its credentials are removed. Nothing uses it right now.</p>}
          confirm="Delete integration"
          onConfirm={async () => {
            await client.deleteIntegration(deleting.name);
            toast(`Deleted integration ${deleting.name}`);
            list.reload();
          }}
          onClose={() => setDeleting(null)}
        />
      )}
    </>
  );
};

const IntegrationDialog = ({ existing, onSaved, onClose }: { existing: Integration | null; onSaved: (saved: Integration) => void; onClose: () => void }) => {
  const { client } = useApi();
  const [provider, setProvider] = useState<IntegrationProvider>(existing?.provider ?? "langfuse");
  const [name, setName] = useState("");
  const [host, setHost] = useState(existing?.host ?? "");
  const [values, setValues] = useState<Partial<Record<CredentialKey, string>>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    dialogRef.current?.querySelector<HTMLElement>("select:not(:disabled), input:not(:disabled)")?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeRef.current();
    };
    addEventListener("keydown", onKey);
    return () => {
      removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
  }, []);

  const spec = PROVIDERS[provider];
  const trimmedName = name.trim();
  const trimmedHost = host.trim();
  const nameValid = existing !== null || trimmedName === "" || INTEGRATION_NAME_RE.test(trimmedName);
  const credentials: IntegrationCredentials = {};
  for (const field of spec.fields) {
    const v = values[field.key];
    if (v) credentials[field.key] = v;
  }
  const hostChanged = existing !== null && trimmedHost !== existing.host;
  const missingRequired = spec.fields.some((f) => !f.optional && !values[f.key]);
  const hostMissing = spec.defaultHost === null && trimmedHost === "";
  const canSave = existing
    ? !busy && !hostMissing && (Object.keys(credentials).length > 0 || hostChanged)
    : !busy && nameValid && !hostMissing && !missingRequired;

  const submit = async () => {
    if (!canSave) return;
    setBusy(true);
    setError(null);
    try {
      let saved: Integration;
      if (existing) {
        saved = await client.updateIntegration(existing.name, {
          ...(hostChanged ? { host: trimmedHost } : {}),
          ...(Object.keys(credentials).length > 0 ? { credentials } : {}),
        });
      } else {
        saved = await client.createIntegration({
          provider,
          ...(trimmedName ? { name: trimmedName } : {}),
          ...(trimmedHost && !spec.fixedHost ? { host: trimmedHost } : {}),
          ...(Object.keys(credentials).length > 0 ? { credentials } : {}),
        });
      }
      // A new connection is tested at once, so its status is known.
      saved = await client.testIntegration(saved.name).catch(() => saved);
      onSaved(saved);
      onClose();
    } catch (e) {
      setError(e);
      setBusy(false);
    }
  };

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={dialogRef} className="dialog dialog-wide" role="dialog" aria-modal="true" aria-labelledby="integration-dialog-title">
        <h2 id="integration-dialog-title">{existing ? `Rotate ${existing.name}` : "Add integration"}</h2>
        <div className="small muted">
          Credentials are encrypted at rest, sent only to the integration&apos;s host, and never shown again.
          {existing && " Leave a field blank to keep its current value."}
        </div>

        <div className="form">
          <label className="field">
            <span>Provider</span>
            <select
              className="input"
              value={provider}
              disabled={existing !== null}
              onChange={(e) => {
                setProvider(e.target.value as IntegrationProvider);
                setValues({});
              }}
            >
              {(Object.keys(PROVIDERS) as IntegrationProvider[]).map((p) => (
                <option key={p} value={p}>
                  {PROVIDERS[p].label}
                </option>
              ))}
            </select>
          </label>

          {!existing && (
            <label className="field">
              <span>Name (optional)</span>
              <input
                className="input mono"
                type="text"
                placeholder={provider}
                value={name}
                onChange={(e) => setName(e.target.value)}
                autoComplete="off"
                spellCheck={false}
              />
              {!nameValid && <span className="small error-text">Use lowercase letters, digits, &apos;.&apos;, &apos;_&apos; and &apos;-&apos; only.</span>}
            </label>
          )}

          {!spec.fixedHost && (
            <label className="field">
              <span>{spec.hostLabel ?? `Host${spec.defaultHost ? " (optional)" : ""}`}</span>
              <input
                className="input mono"
                type="url"
                placeholder={spec.defaultHost ?? "https://"}
                value={host}
                onChange={(e) => setHost(e.target.value)}
                autoComplete="off"
                spellCheck={false}
              />
              {hostChanged && <span className="small muted">Changing the host needs every credential again.</span>}
            </label>
          )}

          {spec.fields.map((field) => (
            <label key={field.key} className="field">
              <span>
                {field.label}
                {field.optional ? " (optional)" : ""}
              </span>
              <input
                className="input mono"
                type="password"
                aria-label={field.label}
                placeholder={field.placeholder}
                value={values[field.key] ?? ""}
                onChange={(e) => setValues((prev) => ({ ...prev, [field.key]: e.target.value }))}
                autoComplete="new-password"
                spellCheck={false}
              />
            </label>
          ))}
        </div>

        <ErrorBanner error={error} />

        <div className="actions">
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="button" className="btn primary" onClick={() => void submit()} disabled={!canSave}>
            {busy && <span className="spinner" />}
            {existing ? "Save and test" : "Connect and test"}
          </button>
        </div>
      </div>
    </div>
  );
};
