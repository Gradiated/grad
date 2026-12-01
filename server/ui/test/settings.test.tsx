import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "../src/app.js";
import { parseAllowedHosts, parseWhoami } from "../src/pages/settings.js";
import { RUNS, SECRETS, TRAINERS, WHOAMI, fakeFetch, workspace, type Routes } from "../stories/fake.js";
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
    expect(container.textContent).toContain("secrets");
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
    await waitFor(() => expect(container.textContent).toContain("hf_token"));
    expect(container.textContent).toContain("No auth (local)");
    expect(container.textContent).not.toContain("Demo Workspace");
    expect(container.textContent).not.toContain("Capabilities");
  });

  it("lists, adds, updates, and deletes workspace secrets with confirmation", async () => {
    const store = SECRETS.map((s) => ({ ...s }));
    const srv = fakeServer({
      "GET /v1/runs": { data: [], next_cursor: null },
      "GET /v1/imports": { data: [], next_cursor: null },
      "GET /v1/evals": { data: [], next_cursor: null },
      "GET /v1/whoami": WHOAMI,
      "GET /v1/secrets": () => json({ data: store, next_cursor: null }),
      "POST /v1/secrets": ({ body }: { body: string | undefined }) => {
        const parsed = JSON.parse(body ?? "{}") as { name: string; value: string; allowed_hosts?: string[] };
        const nowIso = new Date().toISOString();
        const item = {
          name: parsed.name,
          workspace_id: "ws_demo",
          allowed_hosts: parsed.allowed_hosts ?? ["huggingface.co", "api.wandb.ai", "cloud.langfuse.com", "api.smith.langchain.com", "api.braintrust.dev"],
          created_at: nowIso,
          updated_at: nowIso,
        };
        const idx = store.findIndex((s) => s.name === parsed.name);
        if (idx >= 0) store[idx] = item;
        else store.unshift(item);
        return json(item, 201);
      },
      "DELETE /v1/secrets/:name": ({ url }: { url: URL }) => {
        const name = decodeURIComponent(url.pathname.split("/").pop() ?? "");
        const idx = store.findIndex((s) => s.name === name);
        if (idx >= 0) store.splice(idx, 1);
        return new Response(null, { status: 204 });
      },
    });

    history.replaceState(null, "", "/settings");
    app = await mount(<App baseURL="http://grad.test" fetch={srv.fetch} />);
    const { container } = app;
    await waitFor(() => expect(container.textContent).toContain("hf_token"));
    expect(container.textContent).toContain("huggingface.co");
    expect(container.textContent).toContain("write-only · value hidden");

    // Add a new secret.
    await click(byText(container, "button", "Add secret"));
    await waitFor(() => expect(container.querySelector(".dialog")).toBeTruthy());
    const nameInput = container.querySelector<HTMLInputElement>('.dialog input[type="text"]');
    const valueInput = container.querySelector<HTMLInputElement>('.dialog input[type="password"]');
    // Invalid name shows validation message.
    await type(nameInput, "BAD NAME!");
    expect(container.textContent).toContain("Use lowercase letters");
    await type(nameInput, "demo_provider_key");
    await type(valueInput, "demo-secret-0123456789");
    await click(byText(container, ".dialog button", "Save secret"));
    await waitFor(() => expect(container.querySelector(".dialog")).toBeNull());
    await waitFor(() => expect(container.textContent).toContain("demo_provider_key"));
    // Secret value must never be displayed anywhere in the page.
    expect(container.textContent).not.toContain("demo-secret-0123456789");
    // Overflow chip when > 4 allowed hosts.
    expect(container.textContent).toContain("+1 more");

    // Update an existing secret.
    const row = byText(container, "tbody tr", "hf_token") as HTMLElement;
    await click(byText(row, "button", "Update"));
    await waitFor(() => expect(container.querySelector(".dialog")?.textContent).toContain("Update secret hf_token"));
    await type(container.querySelector<HTMLInputElement>('.dialog input[type="password"]'), "demo-rotated-0123456789");
    await click(byText(container, ".dialog button", "Update secret"));
    await waitFor(() => expect(container.querySelector(".dialog")).toBeNull());
    expect(container.textContent).not.toContain("demo-rotated-0123456789");

    // Delete a secret via confirmation modal.
    const delBtn = container.querySelector('button[aria-label="Delete secret wandb_key"]');
    await click(delBtn);
    await waitFor(() => expect(container.querySelector(".dialog")?.textContent).toContain("Delete secret wandb_key?"));
    await click(byText(container, ".dialog button", "Delete secret"));
    await waitFor(() => expect(container.querySelector(".dialog")).toBeNull());
    await waitFor(() => expect(container.querySelector("table")?.textContent).not.toContain("wandb_key"));
    expect(container.querySelector(".toast")?.textContent).toBe("Deleted secret wandb_key");
  });

  it("handles 501 secrets_unavailable and 403 forbidden gracefully with info banners", async () => {
    const unavailable = await bootWorkspace("/settings", {
      "GET /v1/secrets": () => problem(501, "secrets_unavailable", "GRAD_SECRETS_KEY is not configured."),
    });
    await waitFor(() => expect(unavailable.container.textContent).toContain("Workspace secrets are unavailable on this server"));
    expect(unavailable.container.textContent).toContain("GRAD_SECRETS_KEY");
    expect(byText(unavailable.container, "button", "Add secret")).toBeUndefined();

    app?.unmount();
    const forbidden = await bootWorkspace("/settings", {
      "GET /v1/secrets": () => problem(403, "forbidden", "Requires secrets:read."),
    });
    await waitFor(() => expect(forbidden.container.textContent).toContain("This key lacks secrets:read"));
  });

  it("shows empty secrets state when none are stored and surfaces write errors inside the dialog", async () => {
    const { container } = await bootWorkspace("/settings", {
      "GET /v1/secrets": { data: [], next_cursor: null },
      "POST /v1/secrets": () => problem(403, "forbidden", "Requires secrets:write."),
    });
    await waitFor(() => expect(container.textContent).toContain("No secrets stored"));
    await click(byText(container, "button", "Add secret"));
    await type(container.querySelector<HTMLInputElement>('.dialog input[type="text"]'), "my_secret");
    await type(container.querySelector<HTMLInputElement>('.dialog input[type="password"]'), "val");
    await click(byText(container, ".dialog button", "Save secret"));
    await waitFor(() => expect(container.querySelector(".dialog")?.textContent).toContain("Requires secrets:write."));
    await click(byText(container, ".dialog button", "Cancel"));
    await waitFor(() => expect(container.querySelector(".dialog")).toBeNull());
  });

  it("parses whoami payloads (array & map capabilities) and allowed host lists", () => {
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
    expect(parseAllowedHosts("huggingface.co, api.wandb.ai\nhuggingface.co  cloud.langfuse.com")).toEqual([
      "huggingface.co",
      "api.wandb.ai",
      "cloud.langfuse.com",
    ]);
  });
});
