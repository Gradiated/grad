import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "../src/app.js";
import { navigate } from "../src/lib/router.js";
import { byText, click, fakeServer, json, mount, problem, type, waitFor, type Mounted } from "./helpers.js";

const ENV_HARBOR = {
  id: "env_0123456789abcdef01234567",
  workspace_id: "ws_test",
  name: "terminal-bench",
  version: "v2",
  format: "harbor",
  bundle_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  bundle_bytes: 184_320,
  task_count: 2,
  tasks_meta: [
    {
      name: "fix-sqlite-lock",
      instruction_summary: "Fix the race condition causing SQLITE_BUSY under concurrent writes.",
      timeout_s: 600,
      cpus: 2,
      memory_mb: 2048,
      requires_compose: false,
    },
    {
      name: "patch-nginx-proxy",
      instruction_summary: "Enable WebSocket upgrades on the nginx reverse proxy.",
      timeout_s: 900,
      cpus: 4,
      memory_mb: 4096,
      requires_compose: true,
    },
  ],
  default_spec: { network: "none", cpus: 2 },
  requires_compose: true,
  created_at: "2026-11-28T12:00:00Z",
};

const ENV_SANDBOX = {
  id: "env_abcdef0123456789abcdef01",
  workspace_id: "ws_test",
  name: "python-sandbox",
  version: "v1",
  format: "sandbox",
  bundle_sha256: "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
  bundle_bytes: 4096,
  task_count: 1,
  tasks_meta: [
    {
      name: "default",
      instruction_summary: "Python 3.12 sandbox",
      timeout_s: 300,
      cpus: 1,
      memory_mb: 1024,
      requires_compose: false,
    },
  ],
  default_spec: {},
  requires_compose: false,
  created_at: "2026-11-27T12:00:00Z",
};

let mounted: Mounted | null = null;

beforeEach(() => {
  sessionStorage.clear();
  history.replaceState(null, "", "/environments");
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => (String(input).endsWith("/health/ready") ? json({ status: "ready" }) : problem(404, "route_not_found")));
});

afterEach(() => {
  mounted?.unmount();
  mounted = null;
  vi.unstubAllGlobals();
});

describe("Environments UI", () => {
  it("lists environments, filters by search query, and opens detail view with tasks and CLI command", async () => {
    const envs = [ENV_HARBOR, ENV_SANDBOX];
    const srv = fakeServer({
      "GET /v1/runs": { data: [], next_cursor: null },
      "GET /v1/environments": ({ url }: { url: URL }) => {
        const q = url.searchParams.get("q")?.toLowerCase();
        const data = q ? envs.filter((e) => e.name.toLowerCase().includes(q)) : envs;
        return json({ data, next_cursor: null });
      },
      [`GET /v1/environments/${ENV_HARBOR.id}`]: ({ url }: { url: URL }) =>
        json(
          url.searchParams.get("include_bundle_url") === "true"
            ? { ...ENV_HARBOR, bundle_url: "https://storage.example/bundle.tar.gz" }
            : ENV_HARBOR,
        ),
    });

    mounted = await mount(<App baseURL="http://grad.test" fetch={srv.fetch} />);
    await waitFor(() => expect(mounted?.container.textContent).toContain("terminal-bench@v2"));
    expect(mounted.container.textContent).toContain("python-sandbox@v1");
    expect(mounted.container.textContent).toContain("Harbor");
    expect(mounted.container.textContent).toContain("Compose");
    expect(mounted.container.textContent).toContain("Sandbox");

    const search = mounted.container.querySelector<HTMLInputElement>('input[aria-label="Filter environments"]');
    await type(search, "terminal");
    await waitFor(() => expect(mounted?.container.textContent).not.toContain("python-sandbox@v1"));
    expect(mounted.container.textContent).toContain("terminal-bench@v2");

    await click(byText(mounted.container, "a", "terminal-bench@v2"));
    await waitFor(() => expect(mounted?.container.textContent).toContain("fix-sqlite-lock"));
    expect(mounted.container.textContent).toContain("patch-nginx-proxy");
    expect(mounted.container.textContent).toContain(
      "grad envs pull terminal-bench@v2 && grad envs verify ./terminal-bench --oracle",
    );
    expect(mounted.container.textContent).toContain('env = client.environments.load("terminal-bench@v2")');
    expect(mounted.container.textContent).toContain("2 CPU · 2 GiB");
    expect(mounted.container.textContent).toContain("4 CPU · 4 GiB");
    expect(mounted.container.textContent).toContain("Default sandbox spec");
  });

  it("shows empty quickstart command when no environments exist", async () => {
    const srv = fakeServer({
      "GET /v1/runs": { data: [], next_cursor: null },
      "GET /v1/environments": { data: [], next_cursor: null },
    });

    mounted = await mount(<App baseURL="http://grad.test" fetch={srv.fetch} />);
    await waitFor(() => expect(mounted?.container.textContent).toContain("No environments yet"));
    expect(mounted.container.textContent).toContain("grad envs init my-task && grad envs push ./my-task --name my-task");

    // Verify nav item exists and navigates cleanly
    navigate("/runs");
    await waitFor(() => expect(byText(mounted!.container, "a.nav-item", "Environments")).toBeTruthy());
  });
});
