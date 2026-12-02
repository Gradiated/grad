import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "../src/app.js";
import { describeUsage, parseWhoami } from "../src/pages/settings.js";
import { INTEGRATIONS, RUNS, TRAINERS, WHOAMI, fakeFetch, workspace, type Routes } from "../stories/fake.js";
import { byText, click, fakeServer, json, mount, problem, type, waitFor, type Mounted } from "./helpers.js";

vi.mock("uplot", () => ({
  default: class {
    setData() {}
    setSize() {}
    destroy() {}
  },
}));

let app: Mounted | undefined;

const stubReady = (res: () => Response = () => json({ status: "ready" })) => {
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => (String(input).endsWith("/health/ready") ? res() : problem(404, "route_not_found")));
};

beforeEach(() => {
  sessionStorage.clear();
  localStorage.clear();
  history.replaceState(null, "", "/");
  stubReady();
});

afterEach(() => {
  app?.unmount();
  app = undefined;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const bootWorkspace = async (path: string, over: Routes = {}, key?: string) => {
  history.replaceState(null, "", path);
  if (key) sessionStorage.setItem("grad.api_key", key);
  app = await mount(<App baseURL="http://grad.test" fetch={fakeFetch(workspace(over))} />);
  return { container: app.container };
};

describe("workflow navigation, redirects, unified runs, and Paused copy", () => {
  it("renders workflow-ordered sidebar nav with divider before Usage & Settings and highlights Runs on /trainers/:id", async () => {
    const { container } = await bootWorkspace("/runs");
    await waitFor(() => expect(container.querySelectorAll("a.nav-item").length).toBe(8));

    const labels = [...container.querySelectorAll("a.nav-item")].map((a) => a.textContent?.trim());
    expect(labels).toEqual(["Datasets", "Environments", "Runs", "Evals", "Artifacts", "Playground", "Usage", "Settings"]);
    expect(container.querySelector(".nav-divider")).toBeTruthy();
    expect(container.querySelector(".nav-dot")).toBeNull();
    expect(byText(container, ".nav-item.active", "Runs")).toBeTruthy();

    app?.unmount();
    const detail = await bootWorkspace(`/trainers/${String(TRAINERS.parked.id)}`);
    await waitFor(() => expect(detail.container.textContent).toContain("dpo-support-custom-loss"));
    expect(byText(detail.container, ".nav-item.active", "Runs")).toBeTruthy();
  });

  it("shows the status dot on Settings ONLY when /health/ready reports non-2xx", async () => {
    stubReady(() => problem(503, "not_ready", "database unreachable"));
    const { container } = await bootWorkspace("/runs");

    await waitFor(() => expect(container.querySelector(".nav-item .nav-dot")).toBeTruthy());
    const dot = container.querySelector(".nav-item .nav-dot") as HTMLElement;
    expect(dot.getAttribute("aria-label")).toBe("Server not ready");
    expect(dot.getAttribute("title")).toContain("database unreachable");
  });

  it("redirects /trainers (preserving query) to /runs?kind=interactive and /health to /settings", async () => {
    const { container } = await bootWorkspace("/trainers?q=grpo");
    await waitFor(() => expect(location.pathname).toBe("/runs"));
    const params = new URLSearchParams(location.search);
    expect(params.get("kind")).toBe("interactive");
    expect(params.get("q")).toBe("grpo");
    await waitFor(() => expect(container.textContent).toContain("grpo-math-qwen3-8b"));

    app?.unmount();
    const health = await bootWorkspace("/health");
    await waitFor(() => expect(location.pathname).toBe("/settings"));
    expect(location.search).toBe("?section=health");
    await waitFor(() => expect(health.container.querySelector("h1")?.textContent).toBe("Settings"));
    expect(byText(health.container, ".nav-item.active", "Settings")).toBeTruthy();
  });

  it("filters Runs by All, Managed, and Interactive synced with ?kind= and badges recipe kinds", async () => {
    const { container } = await bootWorkspace("/runs");
    await waitFor(() => expect(container.textContent).toContain(String(RUNS.finished.name)));
    expect(container.textContent).toContain("Managed recipe runs and interactive training sessions in this workspace, newest first.");
    expect(container.textContent).toContain("grpo-math-qwen3-8b");

    // Managed rows carry a recipe kind badge (e.g. sft).
    const managedRow = byText(container, "tbody tr", String(RUNS.finished.name));
    expect(managedRow?.textContent).toContain("sft");

    // Switch to Managed only.
    await click(byText(container, '[aria-label="Kind"] button', "Managed"));
    await waitFor(() => expect(location.search).toBe("?kind=managed"));
    expect(container.textContent).toContain(String(RUNS.finished.name));
    expect(container.textContent).not.toContain("grpo-math-qwen3-8b");

    // Switch to Interactive only.
    await click(byText(container, '[aria-label="Kind"] button', "Interactive"));
    await waitFor(() => expect(location.search).toBe("?kind=interactive"));
    expect(container.textContent).toContain("grpo-math-qwen3-8b");
    expect(container.textContent).not.toContain(String(RUNS.finished.name));

    // Switch back to All.
    await click(byText(container, '[aria-label="Kind"] button', "All"));
    await waitFor(() => expect(location.search).toBe(""));
    expect(container.textContent).toContain(String(RUNS.finished.name));
    expect(container.textContent).toContain("grpo-math-qwen3-8b");
  });

  it("renders Paused ($0/hr) and Paused copy with tooltip for parked trainers in Runs and detail views", async () => {
    const { container } = await bootWorkspace("/runs?kind=interactive");
    await waitFor(() => expect(container.textContent).toContain("dpo-support-custom-loss"));

    const row = byText(container, "tbody tr", "dpo-support-custom-loss") as HTMLElement;
    const badge = row.querySelector('[data-status="parked"]') as HTMLElement;
    expect(badge).toBeTruthy();
    expect(badge.textContent?.trim()).toBe("Paused");
    expect(badge.getAttribute("title")).toBe("Idle — state saved, no GPU held; resumes automatically on next step");
    expect(row.textContent).toContain("Paused ($0/hr)");
    expect(row.textContent).not.toContain("Parked");

    // Open the parked trainer detail view and check banner + phase bar.
    await click(row.querySelector("a"));
    await waitFor(() => expect(container.textContent).toContain("Paused ($0/hr) after"));
    expect(container.textContent).toContain("Idle — state saved, no GPU held; resumes automatically on next step");
    expect(container.textContent).not.toContain("Parked");
  });
});

describe("Settings page", () => {
  it("renders Connection & Appearance (masked key, sign out, theme, whoami) and System Health", async () => {
    const { container } = await bootWorkspace("/settings", {}, "grad_live_1234567890abcdef");
    await waitFor(() => expect(container.textContent).toContain("Demo Workspace"));

    expect(container.textContent).toContain("ws_demo");
    expect(container.textContent).toContain("self-hosted");
    expect(container.textContent).toContain("api_key");
    expect(container.textContent).toContain("integrations");
    expect(container.textContent).toContain("grad_live…cdef");
    expect(container.textContent).toContain("System Health & Worker Pools");
    expect(container.textContent).toContain("Worker pools");

    // Switch theme via Settings segmented control.
    await click(byText(container, '[aria-label="Theme"] button', "Light"));
    expect(document.documentElement.dataset.theme).toBe("light");
    expect(localStorage.getItem("grad-theme")).toBe("light");
    await click(byText(container, '[aria-label="Theme"] button', "Dark"));
    expect(document.documentElement.dataset.theme).toBe("dark");

    // Sign out from Settings.
    const signOutBtn = byText(container, ".card button", "Sign out");
    expect(signOutBtn).toBeTruthy();
    await click(signOutBtn);
    await waitFor(() => expect(container.textContent).toContain("Sign in to grad"));
  });

  it("silently omits extra whoami fields when GET /v1/whoami returns 404 on an older server", async () => {
    const { container } = await bootWorkspace("/settings", {
      "GET /v1/whoami": () => problem(404, "route_not_found"),
    });
    await waitFor(() => expect(container.textContent).toContain("Connection & Appearance"));
    await waitFor(() => expect(container.textContent).toContain("posthog"));
    expect(container.textContent).toContain("No auth (local)");
    expect(container.textContent).not.toContain("Demo Workspace");
    expect(container.textContent).not.toContain("Capabilities");
  });

  it("lists, connects, tests, rotates and deletes integrations without showing credentials", async () => {
    const store = INTEGRATIONS.map((i) => ({ ...i }) as Record<string, unknown>);
    const byName = (url: URL, at = -1) => decodeURIComponent(url.pathname.split("/").at(at) ?? "");
    const srv = fakeServer({
      "GET /health/ready": { status: "ready" },
      "GET /v1/runs": { data: [], next_cursor: null },
      "GET /v1/imports": { data: [], next_cursor: null },
      "GET /v1/evals": { data: [], next_cursor: null },
      "GET /v1/whoami": WHOAMI,
      "GET /v1/integrations": () => json({ data: store, next_cursor: null }),
      "POST /v1/integrations": ({ body }: { body: string | undefined }) => {
        const parsed = JSON.parse(body ?? "{}") as { provider: string; name?: string };
        const nowIso = new Date().toISOString();
        const item = {
          id: "int_9f8e7d6c5b4a39281706f5e4",
          workspace_id: "ws_demo",
          name: parsed.name ?? parsed.provider,
          provider: parsed.provider,
          host: "https://cloud.langfuse.com",
          status: "pending",
          last_error: null,
          last_checked_at: null,
          used_by: { count: 0, sources: [], imports: [], runs: [] },
          created_at: nowIso,
          updated_at: nowIso,
        };
        store.unshift(item);
        return json(item, 201);
      },
      "POST /v1/integrations/:name/test": ({ url }: { url: URL }) => {
        const item = store.find((i) => i.name === byName(url, -2)) as Record<string, unknown>;
        Object.assign(item, { status: "active", last_error: null, last_checked_at: new Date().toISOString() });
        return json(item);
      },
      "PATCH /v1/integrations/:name": ({ url }: { url: URL }) => {
        const item = store.find((i) => i.name === byName(url)) as Record<string, unknown>;
        Object.assign(item, { status: "pending" });
        return json(item);
      },
      "DELETE /v1/integrations/:name": ({ url }: { url: URL }) => {
        const idx = store.findIndex((i) => i.name === byName(url));
        if (idx >= 0) store.splice(idx, 1);
        return new Response(null, { status: 204 });
      },
    });

    history.replaceState(null, "", "/settings");
    app = await mount(<App baseURL="http://grad.test" fetch={srv.fetch} />);
    const { container } = app;
    await waitFor(() => expect(container.textContent).toContain("posthog"));
    expect(container.textContent).toContain("401 from PostHog: the personal API key was revoked.");
    expect(container.textContent).toContain("1 source (support-prod)");
    expect(container.textContent).not.toMatch(/allowed hosts/i);

    // In use: delete is disabled and says what uses it.
    const inUse = container.querySelector<HTMLButtonElement>('button[aria-label="Delete integration langfuse"]');
    expect(inUse?.disabled).toBe(true);
    expect(inUse?.title).toContain("1 source (support-prod)");

    // Connect Langfuse: typed fields, then an automatic test.
    await click(byText(container, "button", "Add integration"));
    await waitFor(() => expect(container.querySelector(".dialog")).toBeTruthy());
    await type(container.querySelector<HTMLInputElement>('.dialog input[type="text"]'), "langfuse-prod");
    await type(container.querySelector<HTMLInputElement>('.dialog input[aria-label="Public key"]'), "pk-lf-demo-0123");
    await type(container.querySelector<HTMLInputElement>('.dialog input[aria-label="Secret key"]'), "sk-lf-demo-4567");
    await click(byText(container, ".dialog button", "Connect and test"));
    await waitFor(() => expect(container.querySelector(".dialog")).toBeNull());
    await waitFor(() => expect(container.textContent).toContain("langfuse-prod"));
    const created = srv.calls.find((c) => c.method === "POST" && c.path === "/v1/integrations");
    expect(JSON.parse(created?.body ?? "{}")).toEqual({
      provider: "langfuse",
      name: "langfuse-prod",
      credentials: { public_key: "pk-lf-demo-0123", secret_key: "sk-lf-demo-4567" },
    });
    expect(srv.calls.some((c) => c.method === "POST" && c.path === "/v1/integrations/langfuse-prod/test")).toBe(true);
    expect(container.textContent).not.toContain("pk-lf-demo-0123");
    expect(container.textContent).not.toContain("sk-lf-demo-4567");

    // Rotate only the PostHog key.
    const row = byText(container, "tbody tr", "posthog") as HTMLElement;
    await click(byText(row, "button", "Rotate"));
    await waitFor(() => expect(container.querySelector(".dialog")?.textContent).toContain("Rotate posthog"));
    await type(container.querySelector<HTMLInputElement>('.dialog input[aria-label="Personal API key"]'), "phx_demo_rotated");
    await click(byText(container, ".dialog button", "Save and test"));
    await waitFor(() => expect(container.querySelector(".dialog")).toBeNull());
    const patched = srv.calls.find((c) => c.method === "PATCH");
    expect(patched?.path).toBe("/v1/integrations/posthog");
    expect(JSON.parse(patched?.body ?? "{}")).toEqual({ credentials: { personal_api_key: "phx_demo_rotated" } });
    expect(container.textContent).not.toContain("phx_demo_rotated");

    // Test from the row.
    const hfRow = byText(container, "tbody tr", "Hugging Face") as HTMLElement;
    await click(byText(hfRow, "button", "Test"));
    await waitFor(() => expect(container.querySelector(".toast")?.textContent).toBe("hf: connection works"));

    // Delete an unused integration.
    await click(container.querySelector('button[aria-label="Delete integration hf"]'));
    await waitFor(() => expect(container.querySelector(".dialog")?.textContent).toContain("Delete integration hf?"));
    await click(byText(container, ".dialog button", "Delete integration"));
    await waitFor(() => expect(container.querySelector(".dialog")).toBeNull());
    await waitFor(() => expect(container.querySelector(".toast")?.textContent).toBe("Deleted integration hf"));
  });

  it("requires a host for MLflow and hides it for Hugging Face", async () => {
    const { container } = await bootWorkspace("/settings", { "GET /v1/integrations": { data: [], next_cursor: null } });
    await waitFor(() => expect(container.textContent).toContain("No integrations"));
    await click(byText(container, "button", "Add integration"));
    const select = container.querySelector<HTMLSelectElement>(".dialog select") as HTMLSelectElement;
    select.value = "mlflow";
    select.dispatchEvent(new Event("change", { bubbles: true }));
    await waitFor(() => expect(container.querySelector(".dialog")?.textContent).toContain("Tracking URI"));
    expect(byText(container, ".dialog button", "Connect and test")?.hasAttribute("disabled")).toBe(true);
    select.value = "huggingface";
    select.dispatchEvent(new Event("change", { bubbles: true }));
    await waitFor(() => expect(container.querySelector('.dialog input[type="url"]')).toBeNull());
  });

  it("lists a stored integration of a dropped provider (Arize Phoenix) as deletable only", async () => {
    const removed = "Arize Phoenix support was removed from grad. Remove this integration with 'grad integrations rm phoenix'.";
    const { container } = await bootWorkspace("/settings", {
      "GET /v1/integrations": {
        data: [{ ...INTEGRATIONS[0], name: "phoenix", provider: "phoenix", status: "failing", last_error: removed, used_by: { count: 0, sources: [], imports: [], runs: [] } }],
        next_cursor: null,
      },
    });
    await waitFor(() => expect(container.textContent).toContain(removed));
    const row = byText(container, "tbody tr", "phoenix") as HTMLElement;
    expect(byText(row, "button", "Rotate")).toBeUndefined();
    expect(row.querySelector<HTMLButtonElement>('button[aria-label="Delete integration phoenix"]')?.disabled).toBe(false);
  });

  it("handles 501 and 403 on integrations gracefully with info banners", async () => {
    const unavailable = await bootWorkspace("/settings", {
      "GET /v1/integrations": () => problem(501, "not_implemented", "GRAD_SECRETS_KEY is not configured."),
    });
    await waitFor(() => expect(unavailable.container.textContent).toContain("Integrations are unavailable on this server"));
    expect(unavailable.container.textContent).toContain("GRAD_SECRETS_KEY");
    expect(byText(unavailable.container, "button", "Add integration")).toBeUndefined();

    app?.unmount();
    const forbidden = await bootWorkspace("/settings", {
      "GET /v1/integrations": () => problem(403, "forbidden", "Requires integrations:read."),
    });
    await waitFor(() => expect(forbidden.container.textContent).toContain("This key lacks integrations:read"));
  });

  it("surfaces write errors inside the integration dialog", async () => {
    const { container } = await bootWorkspace("/settings", {
      "GET /v1/integrations": { data: [], next_cursor: null },
      "POST /v1/integrations": () => problem(403, "forbidden", "Requires integrations:write."),
    });
    await waitFor(() => expect(container.textContent).toContain("No integrations"));
    await click(byText(container, "button", "Add integration"));
    await type(container.querySelector<HTMLInputElement>('.dialog input[aria-label="Public key"]'), "pk-lf-x");
    await type(container.querySelector<HTMLInputElement>('.dialog input[aria-label="Secret key"]'), "sk-lf-x");
    await click(byText(container, ".dialog button", "Connect and test"));
    await waitFor(() => expect(container.querySelector(".dialog")?.textContent).toContain("Requires integrations:write."));
    await click(byText(container, ".dialog button", "Cancel"));
    await waitFor(() => expect(container.querySelector(".dialog")).toBeNull());
  });

  it("parses whoami payloads (array & map capabilities) and describes integration usage", () => {
    expect(parseWhoami(null)).toBeNull();
    expect(parseWhoami({})).toBeNull();
    expect(
      parseWhoami({
        workspace_id: "ws_1",
        workspace_name: "Prod",
        deployment_mode: "cloud",
        auth_kind: "oauth",
        capabilities: { secrets: true, inference: false, max_gpus: 8, region: "us-east" },
      }),
    ).toEqual({
      workspaceId: "ws_1",
      workspaceName: "Prod",
      deploymentMode: "cloud",
      authKind: "oauth",
      capabilities: ["secrets", "max_gpus: 8", "region: us-east"],
    });
    expect(describeUsage({ count: 0, sources: [], imports: [], runs: [] })).toBe("");
    expect(
      describeUsage({
        count: 4,
        sources: [
          { id: "src_1", dataset: "a" },
          { id: "src_2", dataset: "a" },
        ],
        imports: [{ id: "imp_1" }],
        runs: [{ id: "run_1", name: "sft-1" }],
      }),
    ).toBe("2 sources (a) · 1 import · 1 run (sft-1)");
  });
});
