import { useState } from "react";

import type { Environment } from "@sdk/generated/models.js";

import { IconChevron, IconDownload, IconEnvironments, IconSearch } from "../components/icons.js";
import { Card, Command, CopyButton, DetailSkeleton, Empty, ErrorBanner, Kv, LoadMore, RowTitle, rowLink, SearchBox, SkeletonRows } from "../components/ui.js";
import { useApi } from "../lib/api.js";
import { ago, bytes, dateTime } from "../lib/format.js";
import { useDebounced, useNow, usePagedList, useResource } from "../lib/hooks.js";
import { Link, setQuery, useLocation } from "../lib/router.js";
import { openUrl } from "./artifacts.js";

const hrefOf = (env: Pick<Environment, "id">) => `/environments/${encodeURIComponent(env.id)}`;

const formatLabel = (format: Environment["format"]) => (format === "harbor" ? "Harbor" : "Sandbox");

const formatTimeout = (seconds: number): string => {
  if (seconds >= 3600 && seconds % 3600 === 0) return `${seconds / 3600}h`;
  if (seconds >= 60 && seconds % 60 === 0) return `${seconds / 60}m`;
  return `${seconds}s`;
};

const formatMemory = (mb: number): string => (mb >= 1024 && mb % 1024 === 0 ? `${mb / 1024} GiB` : `${mb} MiB`);

export const EnvironmentsPage = () => {
  const { client } = useApi();
  const { query } = useLocation();
  const q = query.get("q") ?? "";
  const now = useNow();
  const search = useDebounced(q.trim());
  const list = usePagedList((cursor, signal) => client.listEnvironments({ limit: 50, cursor, q: search || undefined }, { signal }), [search]);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Environments</h1>
          <div className="page-sub">Versioned Harbor benchmarks and sandbox bundles shared via the registry and run locally with Docker.</div>
        </div>
      </div>
      <div className="toolbar">
        <div className="grow" />
        <SearchBox value={q} onChange={(v) => setQuery({ q: v }, { replace: true })} placeholder="Filter by name" label="Filter environments" />
      </div>
      <ErrorBanner error={list.error} onRetry={list.reload} stale={list.items.length > 0} />
      <div className="card">
        <div className="table-wrap" tabIndex={0}>
          <table className="table">
            <thead>
              <tr>
                <th>Environment</th>
                <th>Format</th>
                <th className="right">Tasks</th>
                <th className="right">Bundle</th>
                <th className="right">Created</th>
              </tr>
            </thead>
            <tbody aria-busy={list.loading}>
              {list.loading && <SkeletonRows cols={5} />}
              {list.items.map((env) => {
                const linkProps = rowLink(hrefOf(env));
                return (
                  <tr key={env.id} {...linkProps}>
                    <td>
                      <div className="cell-main">
                        <RowTitle href={hrefOf(env)} mono>{`${env.name}@${env.version}`}</RowTitle>
                        <span className="sub mono">{env.id}</span>
                      </div>
                    </td>
                    <td>
                      <span className="group">
                        <span className="chip">{formatLabel(env.format)}</span>
                        {env.requiresCompose && <span className="chip">Compose</span>}
                      </span>
                    </td>
                    <td className="right num">{env.taskCount}</td>
                    <td className="right num">{bytes(env.bundleBytes)}</td>
                    <td className="right muted" title={dateTime(env.createdAt)}>
                      {ago(env.createdAt, now)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {!list.loading && !list.error && list.items.length === 0 &&
          (search ? (
            <Empty title="No environments match" icon={<IconSearch />} />
          ) : (
            <Empty title="No environments yet" icon={<IconEnvironments />}>
              <div className="stack">
                <span>Scaffold and push a Harbor task or sandbox workspace to share and run locally via Docker.</span>
                <Command cmd="grad envs init my-task && grad envs push ./my-task --name my-task" />
              </div>
            </Empty>
          ))}
        <LoadMore list={list} />
      </div>
    </div>
  );
};

export const EnvironmentDetailPage = ({ id }: { id: string }) => {
  const { client } = useApi();
  const now = useNow();
  const res = useResource((signal) => client.getEnvironment(id, undefined, { signal }), [id]);
  const [busy, setBusy] = useState(false);
  const [downloadError, setDownloadError] = useState<unknown>(null);
  const env = res.data;

  const download = async () => {
    setBusy(true);
    setDownloadError(null);
    try {
      const fresh = await client.getEnvironment(id, { includeBundleUrl: true });
      if (fresh.bundleUrl) openUrl(fresh.bundleUrl);
    } catch (e) {
      setDownloadError(e);
    } finally {
      setBusy(false);
    }
  };

  const ref = env ? `${env.name}@${env.version}` : id;
  const pullCommand = `grad envs pull ${ref} && grad envs verify ./${env?.name ?? "env"} --oracle`;
  const loadSnippet = `env = client.environments.load("${ref}")`;
  const hasDefaultSpec = Boolean(env && Object.keys(env.defaultSpec).length > 0);

  return (
    <div className="page">
      <div className="crumbs">
        <Link href="/environments">Environments</Link>
        <IconChevron width={12} height={12} />
        <span>{ref}</span>
      </div>
      <div className="page-header">
        <div>
          <h1 className="page-title mono">{ref}</h1>
          {env && (
            <div className="page-sub">
              <span>{formatLabel(env.format)}</span>
              {env.requiresCompose && (
                <>
                  <span className="sep" />
                  <span>Docker Compose</span>
                </>
              )}
              <span className="sep" />
              <span>{`${env.taskCount} ${env.taskCount === 1 ? "task" : "tasks"}`}</span>
              <span className="sep" />
              <span>created {ago(env.createdAt, now)}</span>
            </div>
          )}
        </div>
        {env && (
          <div className="actions">
            <button type="button" className="btn" onClick={() => void download()} disabled={busy}>
              {busy ? <span className="spinner" /> : <IconDownload />}
              Download bundle {bytes(env.bundleBytes)}
            </button>
          </div>
        )}
      </div>
      <ErrorBanner error={res.error ?? downloadError} {...(res.error ? { onRetry: res.reload } : {})} />
      {env && (
        <div className="split">
          <div className="stack">
            <Card title="Run locally with Docker">
              <div className="stack">
                <span className="muted">Pull and verify this environment locally with Docker, or load it in Python with DockerProvider:</span>
                <Command cmd={pullCommand} />
                <Command cmd={loadSnippet} />
              </div>
            </Card>
            <Card title={`Tasks (${env.tasksMeta.length})`}>
              {env.tasksMeta.length === 0 ? (
                <Empty title="No tasks parsed" icon={<IconEnvironments />} />
              ) : (
                <div className="table-wrap" tabIndex={0}>
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Task</th>
                        <th>Instruction</th>
                        <th className="right">Timeout</th>
                        <th className="right">Resources</th>
                      </tr>
                    </thead>
                    <tbody>
                      {env.tasksMeta.map((task) => (
                        <tr key={task.name}>
                          <td>
                            <div className="cell-main">
                              <span className="mono">{task.name}</span>
                              {task.requiresCompose && <span className="sub">compose</span>}
                            </div>
                          </td>
                          <td className="muted">{task.instructionSummary || "—"}</td>
                          <td className="right num">{formatTimeout(task.timeoutS)}</td>
                          <td className="right num mono">{`${task.cpus} CPU · ${formatMemory(task.memoryMb)}`}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>
            {hasDefaultSpec && (
              <details className="card disclosure">
                <summary className="card-header">
                  <h2 className="card-title">
                    <IconChevron className="chev" />
                    Default sandbox spec
                  </h2>
                </summary>
                <div className="code-wrap">
                  <pre className="code" tabIndex={0}>
                    {JSON.stringify(env.defaultSpec, null, 2)}
                  </pre>
                  <CopyButton text={JSON.stringify(env.defaultSpec, null, 2)} label="Copy default spec JSON" />
                </div>
              </details>
            )}
          </div>
          <div className="stack">
            <Card title="Details">
              <dl className="kv">
                <Kv
                  label="ID"
                  value={
                    <span className="group">
                      <span className="mono">{env.id}</span>
                      <CopyButton text={env.id} label="Copy environment id" />
                    </span>
                  }
                />
                <Kv label="Reference" value={<span className="mono">{ref}</span>} />
                <Kv label="Format" value={<span className="chip">{formatLabel(env.format)}</span>} />
                <Kv label="Compose" value={env.requiresCompose ? "Required" : "No"} />
                <Kv label="Tasks" value={String(env.taskCount)} />
                <Kv label="Bundle size" value={bytes(env.bundleBytes)} />
                <Kv label="SHA-256" value={<span className="mono faint">{env.bundleSha256}</span>} />
                <Kv label="Created" value={dateTime(env.createdAt)} />
              </dl>
            </Card>
          </div>
        </div>
      )}
      {!env && !res.error && <DetailSkeleton label="Loading environment" />}
    </div>
  );
};
