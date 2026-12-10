import { useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";

import { APIError, ApiContext, type Api } from "./api.js";

const caches = new WeakMap<Api, Map<string, unknown>>();
const cacheFor = (api: Api | null): Map<string, unknown> | null => {
  if (!api) return null;
  let m = caches.get(api);
  if (!m) {
    m = new Map();
    caches.set(api, m);
  }
  return m;
};

export interface Resource<T> {
  data: T | undefined;
  error: unknown;
  loading: boolean;
  /** True while `data` is from a previous `deps` key and the active query has not resolved yet. */
  stale: boolean;
  reload: () => void;
}

export interface ResourceOptions<T> {
  /** Re-fetch this often while the tab is visible; a function decides from the latest data. */
  pollMs?: number | ((data: T | undefined) => number | undefined) | undefined;
  /** Optional key for instant stale-while-revalidate rendering across page navigations. */
  cacheKey?: string | undefined;
  /** Keep the previous key's data on a cache miss until the new query resolves (marked `stale: true`). */
  keepPreviousData?: boolean | undefined;
}

const MISSING_OR_FORBIDDEN = new Set([401, 403, 404, 410]);

/** Fetches on mount and when `deps` change; reads same-key cache synchronously and drops stale cache on 401/403/404/410. */
export const useResource = <T>(fetcher: (signal: AbortSignal) => Promise<T>, deps: unknown[], options: ResourceOptions<T> = {}): Resource<T> => {
  const api = useContext(ApiContext);
  const depsKey = JSON.stringify(deps);
  const fullKey = options.cacheKey ? `${options.cacheKey}:${depsKey}` : undefined;
  const activeKey = fullKey ?? depsKey;
  const store = cacheFor(api);
  const cached = fullKey && store && store.has(fullKey) ? (store.get(fullKey) as T) : undefined;

  const [state, setState] = useState<{ key: string; value: T } | undefined>(() =>
    cached !== undefined ? { key: activeKey, value: cached } : undefined,
  );
  const [errState, setErrState] = useState<{ key: string; value: unknown } | null>(null);
  const [settledKey, setSettledKey] = useState<string | null>(() => (cached !== undefined ? activeKey : null));
  const [tick, setTick] = useState(0);
  const fetchRef = useRef(fetcher);
  fetchRef.current = fetcher;
  const pollRef = useRef(options.pollMs);
  pollRef.current = options.pollMs;

  // Error belongs only to the active query key (never carry an old query's error onto a new selection).
  const error = errState?.key === activeKey ? errState.value : null;
  const keyMatches = state?.key === activeKey;
  const cacheHit = cached !== undefined;
  // Same-key live state or cache hit renders immediately; cross-key fallback is opt-in via `keepPreviousData`.
  const stale = !keyMatches && !cacheHit && Boolean(options.keepPreviousData) && state !== undefined && !error;
  const data = keyMatches ? state.value : cacheHit ? cached : stale ? state!.value : undefined;
  const currentForKey = keyMatches ? state.value : cacheHit ? cached : undefined;
  const currentRef = useRef<T | undefined>(currentForKey);
  currentRef.current = currentForKey;

  useEffect(() => {
    const ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let latest: T | undefined = currentRef.current;
    const run = async () => {
      let stopPolling = false;
      try {
        latest = await fetchRef.current(ctrl.signal);
        if (ctrl.signal.aborted) return;
        if (fullKey && store) store.set(fullKey, latest);
        setState({ key: activeKey, value: latest });
        setErrState((prev) => (prev?.key === activeKey ? null : prev));
      } catch (e) {
        if (ctrl.signal.aborted) return;
        if (e instanceof APIError && MISSING_OR_FORBIDDEN.has(e.status)) {
          stopPolling = true;
          if (fullKey && store) store.delete(fullKey);
          latest = undefined;
          setState((prev) => (prev?.key === activeKey ? undefined : prev));
        }
        setErrState({ key: activeKey, value: e });
      } finally {
        if (!ctrl.signal.aborted) setSettledKey(activeKey);
      }
      if (!stopPolling) schedule();
    };
    const schedule = () => {
      const p = pollRef.current;
      const ms = typeof p === "function" ? p(latest) : p;
      if (!ms || ctrl.signal.aborted) return;
      timer = setTimeout(() => {
        if (document.visibilityState === "hidden") schedule();
        else void run();
      }, ms);
    };
    void run();
    return () => {
      ctrl.abort();
      if (timer) clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, activeKey, tick]);

  const reload = useCallback(() => {
    setErrState((prev) => (prev?.key === activeKey ? null : prev));
    setSettledKey((prev) => (prev === activeKey ? null : prev));
    setTick((t) => t + 1);
  }, [activeKey]);
  const loading = settledKey !== activeKey && data === undefined && !error;
  return { data, error, loading, stale, reload };
};

export interface Paged<T> {
  data: T[];
  nextCursor: string | null;
}

export interface PagedList<T> {
  items: T[];
  /** The first page is loading for the first time. */
  loading: boolean;
  /** True while showing previous query's items during a query switch; pagination is disabled until fresh data lands. */
  stale: boolean;
  error: unknown;
  reload: () => void;
  hasMore: boolean;
  loadMore: () => void;
  loadingMore: boolean;
  moreError: unknown;
}

/**
 * A cursor-paginated list: the first page is fetched (and polled) like
 * `useResource`; `loadMore` appends older pages, which reset when `deps` change.
 * Items are de-duplicated by `id` so a poll that shifts the first page never
 * shows one twice.
 */
export const usePagedList = <T extends { id?: string | null | undefined }>(
  page: (cursor: string | undefined, signal: AbortSignal | undefined) => Promise<Paged<T>>,
  deps: unknown[],
  options: ResourceOptions<Paged<T>> = {},
): PagedList<T> => {
  const first = useResource((signal) => page(undefined, signal), deps, options);
  const key = JSON.stringify(deps);
  const [older, setOlder] = useState<{ key: string; items: T[]; cursor: string | null } | null>(null);
  const [more, setMore] = useState<{ key: string; busy: boolean; error: unknown }>({ key, busy: false, error: null });
  const extra = older?.key === key ? older : null;
  // Never reuse a previous query's cursor while `first.stale` is true.
  const cursor = first.stale ? null : extra ? extra.cursor : (first.data?.nextCursor ?? null);
  const pageRef = useRef(page);
  pageRef.current = page;
  const moreCtrlRef = useRef<AbortController | null>(null);
  useEffect(
    () => () => {
      if (moreCtrlRef.current) {
        moreCtrlRef.current.abort();
        moreCtrlRef.current = null;
        setMore((m) => (m.busy ? { ...m, busy: false } : m));
      }
    },
    [key],
  );

  const items = useMemo(() => {
    const head = first.data?.data ?? [];
    if (!extra) return head;
    const seen = new Set(head.map((t) => t.id).filter(Boolean));
    return [...head, ...extra.items.filter((t) => !t.id || !seen.has(t.id))];
  }, [first.data, extra]);

  const busy = more.key === key && more.busy;
  const moreError = more.key === key ? more.error : null;

  const loadMore = useCallback(() => {
    if (!cursor || busy || first.stale) return;
    const active = key;
    moreCtrlRef.current?.abort();
    const ctrl = new AbortController();
    moreCtrlRef.current = ctrl;
    setMore({ key: active, busy: true, error: null });
    pageRef.current(cursor, ctrl.signal).then(
      (p) => {
        if (ctrl.signal.aborted) return;
        setOlder((o) => ({ key: active, items: [...(o?.key === active ? o.items : []), ...p.data], cursor: p.nextCursor }));
        setMore((m) => (m.key === active ? { key: active, busy: false, error: null } : m));
      },
      (error: unknown) => {
        if (ctrl.signal.aborted) return;
        setMore((m) => (m.key === active ? { key: active, busy: false, error } : m));
      },
    );
  }, [cursor, busy, first.stale, key]);

  return {
    items,
    loading: first.loading && !first.data,
    stale: first.stale,
    error: first.error,
    reload: first.reload,
    hasMore: cursor !== null,
    loadMore,
    loadingMore: busy,
    moreError,
  };
};

/** `value`, once it has stopped changing for `ms` (typing in a search box). */
export const useDebounced = <T>(value: T, ms = 250): T => {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setSettled(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return settled;
};

/** Re-renders every `ms` so relative times stay fresh. */
export const useNow = (ms = 15_000): number => {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), ms);
    return () => clearInterval(t);
  }, [ms]);
  return now;
};

/** Names the tab after what the page shows once it has loaded ("support-sft · grad"). */
export const useTitle = (title: string | undefined): void => {
  useEffect(() => {
    if (title) document.title = `${title} · grad`;
  }, [title]);
};
