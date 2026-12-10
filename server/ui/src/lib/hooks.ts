import { useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";

import { ApiContext, type Api } from "./api.js";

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
  reload: () => void;
}

export interface ResourceOptions<T> {
  /** Re-fetch this often while the tab is visible; a function decides from the latest data. */
  pollMs?: number | ((data: T | undefined) => number | undefined) | undefined;
  /** Optional key for instant stale-while-revalidate rendering across page navigations. */
  cacheKey?: string | undefined;
}

/** Fetches on mount and when `deps` change; reads cache synchronously and keeps previous data while refreshing. */
export const useResource = <T>(fetcher: (signal: AbortSignal) => Promise<T>, deps: unknown[], options: ResourceOptions<T> = {}): Resource<T> => {
  const api = useContext(ApiContext);
  const depsKey = JSON.stringify(deps);
  const fullKey = options.cacheKey ? `${options.cacheKey}:${depsKey}` : undefined;
  const store = cacheFor(api);
  const cached = fullKey && store && store.has(fullKey) ? (store.get(fullKey) as T) : undefined;

  const [state, setState] = useState<{ key: string; value: T } | undefined>(() =>
    cached !== undefined ? { key: fullKey ?? depsKey, value: cached } : undefined,
  );
  const [error, setError] = useState<unknown>(null);
  const [fetching, setFetching] = useState(() => cached === undefined);
  const [tick, setTick] = useState(0);
  const fetchRef = useRef(fetcher);
  fetchRef.current = fetcher;
  const pollRef = useRef(options.pollMs);
  pollRef.current = options.pollMs;

  // Synchronous cache hit wins immediately (0ms on nav/tab switches); otherwise keep previous data while refetching.
  const data = cached !== undefined ? cached : state?.value;
  const dataRef = useRef<T | undefined>(data);
  dataRef.current = data;

  useEffect(() => {
    const ctrl = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let latest: T | undefined = dataRef.current;
    const run = async (initial: boolean) => {
      if (initial && latest === undefined) setFetching(true);
      try {
        latest = await fetchRef.current(ctrl.signal);
        if (ctrl.signal.aborted) return;
        if (fullKey && store) store.set(fullKey, latest);
        setState({ key: fullKey ?? depsKey, value: latest });
        setError(null);
      } catch (e) {
        if (ctrl.signal.aborted) return;
        setError(e);
      } finally {
        if (!ctrl.signal.aborted) setFetching(false);
      }
      schedule();
    };
    const schedule = () => {
      const p = pollRef.current;
      const ms = typeof p === "function" ? p(latest) : p;
      if (!ms || ctrl.signal.aborted) return;
      timer = setTimeout(() => {
        if (document.visibilityState === "hidden") schedule();
        else void run(false);
      }, ms);
    };
    void run(true);
    return () => {
      ctrl.abort();
      if (timer) clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, depsKey, fullKey, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, loading: fetching && data === undefined, reload };
};

export interface Paged<T> {
  data: T[];
  nextCursor: string | null;
}

export interface PagedList<T> {
  items: T[];
  /** The first page is loading for the first time. */
  loading: boolean;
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
  const [more, setMore] = useState<{ busy: boolean; error: unknown }>({ busy: false, error: null });
  const extra = older?.key === key ? older : null;
  const cursor = extra ? extra.cursor : (first.data?.nextCursor ?? null);
  const pageRef = useRef(page);
  pageRef.current = page;

  const items = useMemo(() => {
    const head = first.data?.data ?? [];
    if (!extra) return head;
    const seen = new Set(head.map((t) => t.id).filter(Boolean));
    return [...head, ...extra.items.filter((t) => !t.id || !seen.has(t.id))];
  }, [first.data, extra]);

  const loadMore = useCallback(() => {
    if (!cursor || more.busy) return;
    setMore({ busy: true, error: null });
    pageRef.current(cursor, undefined).then(
      (p) => {
        setOlder((o) => ({ key, items: [...(o?.key === key ? o.items : []), ...p.data], cursor: p.nextCursor }));
        setMore({ busy: false, error: null });
      },
      (error: unknown) => setMore({ busy: false, error }),
    );
  }, [cursor, key, more.busy]);

  return {
    items,
    loading: first.loading && !first.data,
    error: first.error,
    reload: first.reload,
    hasMore: cursor !== null,
    loadMore,
    loadingMore: more.busy,
    moreError: more.error,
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
