import { createContext, useContext, useEffect, useState, type AnchorHTMLAttributes, type MouseEvent, type ReactNode } from "react";

// A tiny History API router: the UI is served at `/`, the API lives at `/v1`.

export interface Location {
  path: string;
  query: URLSearchParams;
}

const current = (): Location => ({ path: location.pathname.replace(/\/+$/, "") || "/", query: new URLSearchParams(location.search) });

const RouterContext = createContext<Location>({ path: "/", query: new URLSearchParams() });

/** Returns a safe relative (`/…`) or `http(s):` URL; rejects `javascript:`, `vbscript:`, `data:`, protocol-relative `//`, and control characters. */
export const safeUrl = (url: string | null | undefined): string | null => {
  if (typeof url !== "string") return null;
  const trimmed = url.trim();
  if (!trimmed || /[\u0000-\u001f\u007f]/.test(trimmed)) return null;
  if (trimmed.startsWith("/")) return /^\/[/\\]/.test(trimmed) ? null : trimmed;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? trimmed : null;
  } catch {
    return null;
  }
};

export const navigate = (to: string, opts: { replace?: boolean } = {}): void => {
  const safe = safeUrl(to);
  if (!safe) return;
  if (opts.replace) history.replaceState(null, "", safe);
  else history.pushState(null, "", safe);
  dispatchEvent(new PopStateEvent("popstate"));
};

export const RouterProvider = ({ children }: { children: ReactNode }) => {
  const [loc, setLoc] = useState(current);
  useEffect(() => {
    let path = current().path;
    const on = () => {
      const next = current();
      // A new page starts at the top; a query change (a tab, a search) keeps the scroll.
      if (next.path !== path) window.scrollTo?.(0, 0);
      path = next.path;
      setLoc(next);
    };
    addEventListener("popstate", on);
    // Sync if a child effect (such as a route redirect) navigated before this listener attached.
    setLoc((prev) => {
      const next = current();
      return prev.path === next.path && prev.query.toString() === next.query.toString() ? prev : next;
    });
    return () => removeEventListener("popstate", on);
  }, []);
  return <RouterContext.Provider value={loc}>{children}</RouterContext.Provider>;
};

export const useLocation = (): Location => useContext(RouterContext);

/** Matches `/runs/:id` style patterns; returns decoded params or null. */
export const match = (pattern: string, path: string): Record<string, string> | null => {
  const p = pattern.split("/").filter(Boolean);
  const s = path.split("/").filter(Boolean);
  if (p.length !== s.length) return null;
  const params: Record<string, string> = {};
  for (let i = 0; i < p.length; i++) {
    const part = p[i] as string;
    const seg = s[i] as string;
    if (part.startsWith(":")) {
      try {
        params[part.slice(1)] = decodeURIComponent(seg);
      } catch {
        return null;
      }
    } else if (part !== seg) return null;
  }
  return params;
};

/**
 * Sets query parameters in the current URL as a new history entry, so Back
 * undoes a tab or select change; `replace` (a search box, per keystroke) doesn't add one.
 */
export const setQuery = (updates: Record<string, string | undefined>, opts: { replace?: boolean } = {}): void => {
  const q = new URLSearchParams(location.search);
  for (const [k, v] of Object.entries(updates)) {
    if (v === undefined || v === "") q.delete(k);
    else q.set(k, v);
  }
  const s = q.toString();
  const to = `${location.pathname}${s ? `?${s}` : ""}`;
  if (to !== `${location.pathname}${location.search}`) navigate(to, opts);
};

export const Link = ({ href, children, ...rest }: AnchorHTMLAttributes<HTMLAnchorElement> & { href: string }) => {
  const safe = safeUrl(href);
  const onClick = (e: MouseEvent<HTMLAnchorElement>) => {
    rest.onClick?.(e);
    if (!safe) {
      e.preventDefault();
      return;
    }
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    navigate(safe);
  };
  return (
    <a {...rest} href={safe ?? "#"} onClick={onClick}>
      {children}
    </a>
  );
};
