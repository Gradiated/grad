import { useEffect, useRef, useState } from "react";

import { App } from "../src/app.js";
import type { KeyStore } from "../src/lib/auth.js";
import { fakeFetch, type Routes } from "./fake.js";

const memoryStore = (key: string | undefined): KeyStore => {
  let value = key;
  return { get: () => value, set: (k) => (value = k), clear: () => (value = undefined) };
};

export interface ConsoleStoryProps {
  path: string;
  routes: Routes;
  signedIn?: boolean;
  /** Optional button text to click once the page renders (for modal/dialog stories). */
  openButton?: string;
}

/**
 * The whole console at `path` against a fake grad-server. The story iframe's
 * URL and `fetch` are swapped while it is mounted (the router reads
 * `location`, the health page probes `/health/ready` directly) and restored after.
 */
export const Console = ({ path, routes, signedIn = true, openButton }: ConsoleStoryProps) => {
  const hostRef = useRef<HTMLDivElement>(null);
  const [setup] = useState(() => {
    const original = { url: location.href, fetch: globalThis.fetch };
    const fake = fakeFetch(routes);
    history.replaceState(null, "", path);
    globalThis.fetch = fake;
    return { original, fake, store: memoryStore(signedIn ? "grad_demo_9f2c41d7e8a3b6" : undefined) };
  });
  useEffect(
    () => () => {
      globalThis.fetch = setup.original.fetch;
      history.replaceState(null, "", setup.original.url);
    },
    [setup],
  );
  useEffect(() => {
    if (!openButton || !hostRef.current) return;
    const root = hostRef.current;
    let clicked = false;
    const tryClick = () => {
      if (clicked) return;
      const btn = [...root.querySelectorAll<HTMLButtonElement>("button:not(:disabled)")].find(
        (b) => b.textContent?.trim() === openButton,
      );
      if (btn) {
        clicked = true;
        btn.click();
      }
    };
    const obs = new MutationObserver(tryClick);
    obs.observe(root, { childList: true, subtree: true });
    tryClick();
    return () => obs.disconnect();
  }, [openButton]);

  return (
    <div ref={hostRef}>
      <App baseURL={location.origin} fetch={setup.fake} store={setup.store} />
    </div>
  );
};
