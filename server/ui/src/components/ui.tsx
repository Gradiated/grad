import { createContext, useCallback, useContext, useEffect, useRef, useState, type MouseEvent as ReactMouseEvent, type ReactNode } from "react";

import { APIError, errorMessage } from "../lib/api.js";
import { humanize } from "../lib/format.js";
import type { PagedList } from "../lib/hooks.js";
import { Link, navigate, safeUrl } from "../lib/router.js";
import { IconAlert, IconCheck, IconCopy, IconInbox, IconInfo, IconLink, IconRefresh, IconSearch } from "./icons.js";

// ------------------------------------------------------------ status

export type Tone = "green" | "red" | "amber" | "blue" | "accent" | "";

const STATUS_TONE: Record<string, Tone> = {
  queued: "amber",
  pending: "amber",
  parked: "amber",
  stopped_balance: "amber",
  running: "blue",
  loading: "blue",
  ready: "blue",
  live: "green",
  done: "green",
  awaiting_outputs: "accent",
  awaiting_scores: "accent",
  completed: "green",
  failed: "red",
  cancelled: "",
  released: "",
  stopped_budget: "amber",
};

const STATUS_LABEL: Record<string, string> = {
  parked: "Paused",
  stopped_budget: "stopped at cap",
  stopped_balance: "out of balance",
  awaiting_outputs: "awaiting outputs",
  awaiting_scores: "awaiting scores",
};

const STATUS_TITLE: Record<string, string> = {
  parked: "Idle — state saved, no GPU held; resumes automatically on next step",
};

export const Badge = ({ tone = "", live, status, title, children }: { tone?: Tone; live?: boolean; status?: string; title?: string | undefined; children: ReactNode }) => (
  <span className={`badge${tone ? ` ${tone}` : ""}${live ? " live" : ""}`} data-status={status} title={title}>
    <span className="dot" aria-hidden="true" />
    {children}
  </span>
);

export const StatusBadge = ({ status }: { status: string }) => (
  <Badge tone={STATUS_TONE[status] ?? ""} live={status === "running" || status === "ready"} status={status} title={STATUS_TITLE[status]}>
    {STATUS_LABEL[status] ?? humanize(status)}
  </Badge>
);

// ------------------------------------------------------------ surfaces

export const Card = ({ title, count, actions, children, tight, className }: { title?: ReactNode; count?: ReactNode; actions?: ReactNode; children: ReactNode; tight?: boolean; className?: string }) => (
  <section className={`card${className ? ` ${className}` : ""}`}>
    {title !== undefined && (
      <header className="card-header">
        <h2 className="card-title">
          {title}
          {count !== undefined && <span className="count">{count}</span>}
        </h2>
        {actions && <div className="actions">{actions}</div>}
      </header>
    )}
    <div className={`card-body${tight ? " tight" : ""}`}>{children}</div>
  </section>
);

export const Stat = ({ label, value, hint, small }: { label: ReactNode; value: ReactNode; hint?: ReactNode; small?: boolean }) => (
  <div className="stat">
    <div className="stat-label">{label}</div>
    <div className={`stat-value${small ? " stat-value-sm" : ""}`} title={typeof value === "string" ? value : undefined}>
      {value}
    </div>
    {hint !== undefined && <div className="stat-hint">{hint}</div>}
  </div>
);

export const Kv = ({ label, value }: { label: string; value: ReactNode }) => (
  <>
    <dt>{label}</dt>
    <dd>{value}</dd>
  </>
);

export const Empty = ({ title, icon, children }: { title: ReactNode; icon?: ReactNode; children?: ReactNode }) => (
  <div className="empty">
    <span className="empty-icon" aria-hidden="true">
      {icon ?? <IconInbox />}
    </span>
    <div className="title">{title}</div>
    {children && <div className="hint">{children}</div>}
  </div>
);

export const Banner = ({ tone = "error", action, children }: { tone?: "error" | "warn" | "info" | "success"; action?: ReactNode; children: ReactNode }) => (
  <div className={`banner ${tone}`} role={tone === "error" ? "alert" : "status"}>
    {tone === "info" ? <IconInfo /> : tone === "success" ? <IconCheck /> : <IconAlert />}
    <div className="body">{children}</div>
    {action}
  </div>
);

/** Whether trying again can help: network errors, 5xx, 408 and 429, not a refusal such as 403 or 404. */
const retryable = (error: unknown): boolean => !(error instanceof APIError) || error.status >= 500 || error.status === 408 || error.status === 429;

/** An API error, with Retry when retrying can help; `stale` says the page still shows what it loaded before. */
export const ErrorBanner = ({ error, onRetry, stale }: { error: unknown; onRetry?: () => void; stale?: boolean }) =>
  error ? (
    <Banner
      tone={stale ? "warn" : "error"}
      action={
        onRetry &&
        retryable(error) && (
          <button type="button" className="btn sm" onClick={onRetry}>
            <IconRefresh /> Retry
          </button>
        )
      }
    >
      {stale ? `Couldn't refresh: ${errorMessage(error)}. Showing what was loaded; retrying.` : errorMessage(error)}
      {error instanceof APIError && error.status === 403 && " Sign in with a key that has it to see this page."}
    </Banner>
  ) : null;

const useDelayedShow = (delayMs = 150): boolean => {
  const [show, setShow] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setShow(true), delayMs);
    return () => clearTimeout(t);
  }, [delayMs]);
  return show;
};

export const SkeletonRows = ({ rows = 5, cols = 5 }: { rows?: number; cols?: number }) => {
  const show = useDelayedShow();
  if (!show) return null;
  return (
    <>
      {Array.from({ length: rows }, (_, r) => (
        <tr key={r} aria-hidden="true">
          {Array.from({ length: cols }, (_, c) => (
            <td key={c}>
              <div className="skeleton" style={{ width: `${40 + ((r * 7 + c * 13) % 45)}%` }} />
            </td>
          ))}
        </tr>
      ))}
    </>
  );
};

export const DetailSkeleton = ({ label }: { label: string }) => {
  const show = useDelayedShow();
  if (!show) return <div className="stack" role="status" aria-label={label} />;
  return (
    <div className="stack" role="status" aria-label={label}>
      <div className="skeleton title" />
      <div className="stats" aria-hidden="true">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="stat">
            <div className="skeleton" style={{ width: "55%" }} />
            <div className="skeleton" style={{ width: "75%", height: 22, marginTop: 8 }} />
          </div>
        ))}
      </div>
      <div className="card skeleton-block" aria-hidden="true">
        <div className="skeleton" style={{ width: "35%" }} />
        <div className="skeleton" style={{ width: "92%" }} />
        <div className="skeleton" style={{ width: "78%" }} />
      </div>
    </div>
  );
};

/** A bar of `value` against `max`, amber from 85% and red when full. */
export const Meter = ({ value, max, label }: { value: number; max: number | null; label: string }) => {
  const frac = max && max > 0 ? Math.min(1, value / max) : 0;
  const tone = frac >= 1 ? " red" : frac >= 0.85 ? " amber" : "";
  return (
    <div className={`progress slim meter${tone}`} role="progressbar" aria-label={label} aria-valuenow={Math.round(frac * 100)} aria-valuemin={0} aria-valuemax={100}>
      <span style={{ width: `${(frac * 100).toFixed(1)}%` }} />
    </div>
  );
};

export const Segmented = <T extends string>({ value, options, onChange, label }: { value: T; options: { value: T; label: ReactNode; count?: number | undefined }[]; onChange: (v: T) => void; label: string }) => (
  <div className="segmented" role="group" aria-label={label}>
    {options.map((o) => (
      <button key={o.value} type="button" aria-pressed={o.value === value} className={o.value === value ? "on" : ""} onClick={() => onChange(o.value)}>
        {o.label}
        {o.count !== undefined && <span className="n">{o.count.toLocaleString("en-US")}</span>}
      </button>
    ))}
  </div>
);

/** The footer of a paged list: "Load more" while the server has older items. */
export const LoadMore = ({ list, label = "Load more", note }: { list: Pick<PagedList<unknown>, "hasMore" | "loadMore" | "loadingMore" | "moreError">; label?: string; note?: ReactNode }) =>
  list.hasMore ? (
    <div className="table-foot">
      <button type="button" className="btn sm" onClick={list.loadMore} disabled={list.loadingMore}>
        {list.loadingMore && <span className="spinner" />}
        {label}
      </button>
      {list.moreError ? <span role="alert">{errorMessage(list.moreError)}</span> : note ? <span>{note}</span> : null}
    </div>
  ) : null;

/** A filter box bound to `?q=`; "/" focuses it from anywhere on the page. */
export const SearchBox = ({ value, onChange, placeholder, label }: { value: string; onChange: (v: string) => void; placeholder: string; label: string }) => {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey || t?.closest("input, textarea, select, [contenteditable=true]")) return;
      e.preventDefault();
      ref.current?.focus();
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, []);
  return (
    <label className="search">
      <IconSearch />
      <input
        ref={ref}
        className="input"
        type="search"
        placeholder={placeholder}
        aria-label={label}
        aria-keyshortcuts="/"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => e.key === "Escape" && (onChange(""), e.currentTarget.blur())}
      />
      <kbd className="search-key" aria-hidden="true">
        /
      </kbd>
    </label>
  );
};

/**
 * Makes a table row open `href`: a click anywhere on it navigates, Cmd/Ctrl- or
 * middle-click opens a new tab, and selecting text doesn't navigate. The row's
 * title is a real link (`RowTitle`), so keyboards and screen readers get one.
 */
export const rowLink = (href: string) => {
  const safe = safeUrl(href);
  const away = (e: ReactMouseEvent<HTMLTableRowElement>) => (e.target as HTMLElement).closest("a, button, input, label") !== null || (globalThis.getSelection?.()?.toString() ?? "") !== "";
  return {
    className: "clickable",
    onClick: (e: ReactMouseEvent<HTMLTableRowElement>) => {
      if (!safe || away(e)) return;
      if (e.metaKey || e.ctrlKey) open(safe, "_blank", "noopener");
      else navigate(safe);
    },
    onAuxClick: (e: ReactMouseEvent<HTMLTableRowElement>) => {
      if (safe && e.button === 1 && !away(e)) open(safe, "_blank", "noopener");
    },
  };
};

export const RowTitle = ({ href, mono, children }: { href: string; mono?: boolean; children: ReactNode }) => (
  <Link href={href} className={`title row-title${mono ? " mono" : ""}`} title={typeof children === "string" ? children : undefined}>
    {children}
  </Link>
);

// ------------------------------------------------------------ copy

export const CopyButton = ({ text, label = "Copy" }: { text: string; label?: string }) => {
  const [done, setDone] = useState(false);
  const toast = useToast();
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setDone(true);
      setTimeout(() => setDone(false), 1200);
    } catch {
      toast("Copy failed: select the text and copy it manually");
    }
  };
  return (
    <button type="button" className="btn ghost sm icon" onClick={() => void copy()} aria-label={label} title={label}>
      {done ? <IconCheck /> : <IconCopy />}
    </button>
  );
};

/** Subtle button for copying a resource's `console_url` deep-link when configured. */
export const CopyLinkButton = ({ url, label = "Copy link" }: { url: string | null | undefined; label?: string }) => {
  const [done, setDone] = useState(false);
  const toast = useToast();
  const safe = safeUrl(url);
  if (!safe) return null;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(safe);
      setDone(true);
      setTimeout(() => setDone(false), 1200);
    } catch {
      toast("Copy failed: select the URL and copy it manually");
    }
  };
  return (
    <button type="button" className="btn ghost sm" onClick={() => void copy()} aria-label={label} title={safe}>
      {done ? <IconCheck /> : <IconLink />}
      {done ? "Copied" : label}
    </button>
  );
};

export const Command = ({ cmd }: { cmd: string }) => (
  <div className="cmd">
    <code tabIndex={0}>{cmd}</code>
    <CopyButton text={cmd} label="Copy command" />
  </div>
);

// ------------------------------------------------------------ confirm + toast

export const Confirm = ({ title, body, confirm, danger, onConfirm, onClose }: { title: string; body: ReactNode; confirm: string; danger?: boolean; onConfirm: () => Promise<void> | void; onClose: () => void }) => {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const ref = useRef<HTMLButtonElement>(null);
  const dialog = useRef<HTMLDivElement>(null);
  const cancel = useRef<HTMLButtonElement>(null);
  const close = useRef(onClose);
  close.current = onClose;
  // Mount only: callers pass a new onClose every render, and re-running this would
  // pull focus back to the button on each keystroke in the dialog's fields.
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    // A field first; otherwise Cancel for a destructive action (Enter mustn't delete), else the action.
    (dialog.current?.querySelector<HTMLElement>("input, select, textarea") ?? (danger ? cancel.current : ref.current))?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close.current();
      if (e.key !== "Tab" || !dialog.current) return;
      // Keep Tab inside the dialog (aria-modal): wrap from the last control to the first.
      const all = [...dialog.current.querySelectorAll<HTMLElement>("button:not(:disabled), input, select, textarea, a[href]")];
      const first = all[0];
      const last = all[all.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last?.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first?.focus();
      }
    };
    addEventListener("keydown", onKey);
    return () => {
      removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const go = async () => {
    setBusy(true);
    setError(null);
    try {
      await onConfirm();
      onClose();
    } catch (e) {
      setError(e);
      setBusy(false);
    }
  };
  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div ref={dialog} className="dialog" role="dialog" aria-modal="true" aria-labelledby="dialog-title">
        <h2 id="dialog-title">{title}</h2>
        <div>{body}</div>
        <ErrorBanner error={error} />
        <div className="actions">
          <button ref={cancel} type="button" className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button ref={ref} type="button" className={`btn ${danger ? "danger solid" : "primary"}`} onClick={() => void go()} disabled={busy}>
            {busy && <span className="spinner" />}
            {confirm}
          </button>
        </div>
      </div>
    </div>
  );
};

const ToastContext = createContext<(msg: string) => void>(() => undefined);

export const ToastProvider = ({ children }: { children: ReactNode }) => {
  const [msg, setMsg] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const show = useCallback((m: string) => {
    setMsg(m);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setMsg(null), 2600);
  }, []);
  useEffect(() => () => clearTimeout(timer.current), []);
  return (
    <ToastContext.Provider value={show}>
      {children}
      {msg && (
        <div className="toast" role="status">
          {msg}
        </div>
      )}
    </ToastContext.Provider>
  );
};

export const useToast = () => useContext(ToastContext);
