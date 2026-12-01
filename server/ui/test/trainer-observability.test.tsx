import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "../src/app.js";
import { buildTrainerMetricCharts, trainerActivitySummary } from "../src/pages/trainers.js";
import { TRAINERS, fakeFetch, workspace } from "../stories/fake.js";
import { byText, click, json, mount, problem, waitFor, type Mounted } from "./helpers.js";

vi.mock("uplot", () => ({
  default: class {
    setData() {}
    setSize() {}
    destroy() {}
  },
}));

let app: Mounted | undefined;

beforeEach(() => {
  sessionStorage.clear();
  history.replaceState(null, "", "/");
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) =>
    String(input).endsWith("/health/ready") ? json({ status: "ready" }) : problem(404, "route_not_found"),
  );
});

afterEach(() => {
  app?.unmount();
  app = undefined;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const boot = async (path: string) => {
  history.replaceState(null, "", path);
  app = await mount(<App fetch={fakeFetch(workspace())} />);
  return { container: app.container };
};

describe("trainer observability & unified runs console", () => {
  it("shows mode=train trainers in /runs with an Interactive badge and hides mode=sample until toggled", async () => {
    const { container } = await boot("/runs");

    await waitFor(() => expect(container.textContent).toContain("grpo-math-qwen3-8b"));
    expect(container.textContent).toContain("Interactive");
    // Ephemeral playground mode="sample" session is hidden by default.
    expect(container.textContent).not.toContain("playground-qwen3-8b");

    const toggle = container.querySelector<HTMLInputElement>("input[type='checkbox']");
    expect(toggle).toBeTruthy();
    await click(toggle);
    await waitFor(() => expect(container.textContent).toContain("playground-qwen3-8b"));
  });

  it("renders live activity phase bar, built-in + client-logged RL metric charts, and Recent Samples tab on /trainers/{id}", async () => {
    const { container } = await boot(`/trainers/${String(TRAINERS.ready.id)}`);

    await waitFor(() => expect(container.textContent).toContain("Sampling · 4 running, 8 queued"));
    expect(container.textContent).toContain("42 / 100");
    // Auto-charted client-logged RL metrics and built-in op metrics.
    expect(container.textContent).toContain("Mean Reward");
    expect(container.textContent).toContain("Mean Turns");
    expect(container.textContent).toContain("Loss");
    expect(container.textContent).toContain("Entropy");

    // Switch to Recent Samples tab and verify inline completions + reasoning render.
    const samplesBtn = byText(container, "button", "Recent Samples");
    expect(samplesBtn).toBeTruthy();
    await click(samplesBtn);
    await waitFor(() => expect(container.textContent).toContain("\\boxed{"));
    expect(container.textContent).toContain("gen tokens");
  });

  it("computes clean activity phases and chart specs", () => {
    const parked = trainerActivitySummary({
      status: "parked",
      step: 12,
      totalSteps: 50,
      pendingOps: 0,
      sampleQueue: { queued: 0, running: 0 },
      closing: false,
      queueMessage: null,
      error: null,
      model: "qwen/qwen3-8b",
      idleTimeoutS: 300,
    });
    expect(parked.label).toBe("Paused ($0/hr)");
    expect(parked.short).toBe("Paused ($0/hr) · step 12 / 50");
    expect(parked.detail).toBe("Idle — state saved, no GPU held; resumes automatically on next step");

    const training = trainerActivitySummary({
      status: "ready",
      step: 12,
      totalSteps: 50,
      pendingOps: 1,
      sampleQueue: { queued: 0, running: 0 },
      closing: false,
      queueMessage: null,
      error: null,
      model: "qwen/qwen3-8b",
      idleTimeoutS: 300,
    });
    expect(training.label).toBe("Training (step 12 / 50)");

    const charts = buildTrainerMetricCharts(
      {
        loggedMetrics: [
          { step: 1, metrics: { mean_reward: 0.2, custom_acc: 0.5 }, timestamp: "2026-11-30T00:00:00Z" },
          { step: 2, metrics: { mean_reward: 0.6, custom_acc: 0.8 }, timestamp: "2026-11-30T00:01:00Z" },
        ],
      },
      [],
    );
    expect(charts.logged.map((c) => c.title)).toEqual(["Mean Reward", "Custom Acc"]);
  });
});
