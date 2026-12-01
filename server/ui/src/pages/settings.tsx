import { useEffect, useMemo, useRef, useState } from "react";

import type { Secret } from "@sdk/generated/models.js";

import { IconKey, IconLogout, IconPlus, IconTrash } from "../components/icons.js";
import { Banner, Card, Confirm, Empty, ErrorBanner, LoadMore, Segmented, SkeletonRows, useToast } from "../components/ui.js";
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

export const SECRET_NAME_RE = /^[a-z0-9._-]+$/;

/** Splits comma- or newline-separated host entries and removes duplicates. */
export const parseAllowedHosts = (raw: string): string[] => {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of raw.split(/[\s,]+/)) {
    const trimmed = part.trim();
    if (trimmed && !seen.has(trimmed)) {
      seen.add(trimmed);
      out.push(trimmed);
    }
  }
  return out;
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
          <div className="page-sub">Connection, appearance, workspace secrets, and system health.</div>
        </div>
      </div>

      <ConnectionSection apiKey={apiKey} onSignOut={onSignOut} />
      <SecretsSection />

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
  const whoami = useResource((signal) => fetchWhoami(api, signal), [api.baseURL, api.apiKey]);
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

const SecretsSection = () => {
  const { client } = useApi();
  const toast = useToast();
  const now = useNow();
  const secrets = usePagedList(
    async (cursor, signal) => {
      const page = await client.listSecrets({ limit: 100, cursor }, { signal });
      return { data: page.data.map((s) => ({ ...s, id: s.name })), nextCursor: page.nextCursor };
    },
    [],
  );
  const [editing, setEditing] = useState<{ mode: "add" } | { mode: "edit"; secret: Secret } | null>(null);
  const [deleting, setDeleting] = useState<Secret | null>(null);

  const err = secrets.error;
  const isUnavailable = err instanceof APIError && (err.status === 501 || err.code === "secrets_unavailable");
  const isForbidden = err instanceof APIError && err.status === 403;
  const isNotFound = err instanceof APIError && err.status === 404;
  const showTable = !isUnavailable && !isForbidden && !isNotFound;

  return (
    <>
      <Card
        title="Workspace secrets"
        count={showTable && secrets.items.length > 0 ? int(secrets.items.length) : undefined}
        actions={
          !isUnavailable && !isNotFound ? (
            <button type="button" className="btn sm primary" onClick={() => setEditing({ mode: "add" })}>
              <IconPlus /> Add secret
            </button>
          ) : undefined
        }
        tight
      >
        {isUnavailable && (
          <div className="card-body">
            <Banner tone="info">
              Workspace secrets are unavailable on this server. Configure <code>GRAD_SECRETS_KEY</code> on the server to enable encrypted secret storage.
            </Banner>
          </div>
        )}
        {isForbidden && (
          <div className="card-body">
            <Banner tone="info">
              This key lacks <code>secrets:read</code>, so workspace secrets cannot be listed.
            </Banner>
          </div>
        )}
        {isNotFound && (
          <div className="card-body">
            <Banner tone="info">This server does not expose the workspace secrets API.</Banner>
          </div>
        )}
        {showTable && err ? (
          <div className="card-body">
            <ErrorBanner error={err} onRetry={secrets.reload} stale={secrets.items.length > 0} />
          </div>
        ) : null}

        {showTable && (secrets.loading || secrets.items.length > 0) && (
          <div className="table-wrap" tabIndex={0}>
            <table className="table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Allowed hosts</th>
                  <th className="right">Updated</th>
                  <th className="right">
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody aria-busy={secrets.loading}>
                {secrets.loading && <SkeletonRows rows={3} cols={4} />}
                {secrets.items.map((s) => {
                  const shown = s.allowedHosts.slice(0, 4);
                  const extra = s.allowedHosts.length - shown.length;
                  return (
                    <tr key={s.name}>
                      <td>
                        <div className="cell-main">
                          <span className="title mono">{s.name}</span>
                          <span className="sub">write-only · value hidden</span>
                        </div>
                      </td>
                      <td>
                        {s.allowedHosts.length > 0 ? (
                          <div className="chips" title={s.allowedHosts.join(", ")}>
                            {shown.map((host) => (
                              <span key={host} className="chip mono">
                                {host}
                              </span>
                            ))}
                            {extra > 0 && <span className="chip">+{int(extra)} more</span>}
                          </div>
                        ) : (
                          <span className="faint small">none</span>
                        )}
                      </td>
                      <td className="right muted" title={`Updated ${dateTime(s.updatedAt)} · Created ${dateTime(s.createdAt)}`}>
                        {ago(s.updatedAt, now)}
                      </td>
                      <td className="right">
                        <div className="actions actions-nowrap" style={{ justifyContent: "flex-end" }}>
                          <button type="button" className="btn sm" onClick={() => setEditing({ mode: "edit", secret: s })}>
                            Update
                          </button>
                          <button type="button" className="btn sm danger ghost" aria-label={`Delete secret ${s.name}`} onClick={() => setDeleting(s)}>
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

        {showTable && !secrets.loading && !err && secrets.items.length === 0 && (
          <Empty title="No secrets stored" icon={<IconKey />}>
            Add a write-only secret for trace sources, Hugging Face imports, or external loggers.
          </Empty>
        )}

        {showTable && <LoadMore list={secrets} label="Load older secrets" />}
      </Card>

      {editing && (
        <SecretDialog
          existing={editing.mode === "edit" ? editing.secret : null}
          onSaved={(saved) => {
            toast(`${editing.mode === "edit" ? "Updated" : "Saved"} secret ${saved.name}`);
            secrets.reload();
          }}
          onClose={() => setEditing(null)}
        />
      )}

      {deleting && (
        <Confirm
          danger
          title={`Delete secret ${deleting.name}?`}
          body={
            <p>
              Sources, imports, or loggers referencing <code>{deleting.name}</code> will fail until a secret with the same name is added again.
            </p>
          }
          confirm="Delete secret"
          onConfirm={async () => {
            await client.deleteSecret(deleting.name);
            toast(`Deleted secret ${deleting.name}`);
            secrets.reload();
          }}
          onClose={() => setDeleting(null)}
        />
      )}
    </>
  );
};

const SecretDialog = ({ existing, onSaved, onClose }: { existing: Secret | null; onSaved: (secret: Secret) => void; onClose: () => void }) => {
  const { client } = useApi();
  const [name, setName] = useState(existing?.name ?? "");
  const [value, setValue] = useState("");
  const [hostsText, setHostsText] = useState(existing ? existing.allowedHosts.join("\n") : "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    dialogRef.current?.querySelector<HTMLElement>("input:not(:disabled)")?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeRef.current();
    };
    addEventListener("keydown", onKey);
    return () => {
      removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
  }, []);

  const trimmedName = name.trim();
  const nameValid = existing !== null || SECRET_NAME_RE.test(trimmedName);
  const hosts = useMemo(() => parseAllowedHosts(hostsText), [hostsText]);
  const canSave = !busy && trimmedName.length > 0 && nameValid && value.length > 0;

  const submit = async () => {
    if (!canSave) return;
    setBusy(true);
    setError(null);
    try {
      const saved = await client.setSecret({
        name: trimmedName,
        value,
        ...(hosts.length > 0 ? { allowedHosts: hosts } : {}),
      });
      onSaved(saved);
      onClose();
    } catch (e) {
      setError(e);
      setBusy(false);
    }
  };

  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={dialogRef} className="dialog dialog-wide" role="dialog" aria-modal="true" aria-labelledby="secret-dialog-title">
        <h2 id="secret-dialog-title">{existing ? `Update secret ${existing.name}` : "Add workspace secret"}</h2>
        <div className="small muted">
          Secret values are encrypted at rest and never returned by any API endpoint.
        </div>

        <div className="form">
          <label className="field">
            <span>Name</span>
            <input
              className="input mono"
              type="text"
              placeholder="e.g. hf_token or langfuse_key"
              value={name}
              disabled={existing !== null}
              onChange={(e) => setName(e.target.value)}
              autoComplete="off"
              spellCheck={false}
            />
            {!existing && trimmedName.length > 0 && !nameValid && (
              <span className="small error-text">Use lowercase letters, digits, '.', '_' and '-' only.</span>
            )}
          </label>

          <label className="field">
            <span>Value</span>
            <input
              className="input mono"
              type="password"
              placeholder="Write-only secret value"
              value={value}
              onChange={(e) => setValue(e.target.value)}
              autoComplete="new-password"
              spellCheck={false}
            />
          </label>

          <label className="field">
            <span>Allowed hosts (optional)</span>
            <textarea
              className="input textarea mono"
              rows={3}
              placeholder="huggingface.co&#10;api.wandb.ai"
              value={hostsText}
              onChange={(e) => setHostsText(e.target.value)}
              spellCheck={false}
            />
            <span className="small muted">
              One host per line or comma-separated. Leave blank to use the server&apos;s default public provider hosts.
            </span>
          </label>
        </div>

        <ErrorBanner error={error} />

        <div className="actions">
          <button type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button type="button" className="btn primary" onClick={() => void submit()} disabled={!canSave}>
            {busy && <span className="spinner" />}
            {existing ? "Update secret" : "Save secret"}
          </button>
        </div>
      </div>
    </div>
  );
};
