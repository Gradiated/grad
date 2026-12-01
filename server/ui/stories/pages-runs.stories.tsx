import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { json, never, problem, RUNS, workspace } from "./fake.js";

const meta = {
  title: "Pages/Runs",
  component: Console,
  args: { path: "/runs", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const Wide: Story = {};

export const ManagedOnly: Story = {
  name: "Kind / Managed",
  args: { path: "/runs?kind=managed" },
};

export const InteractiveOnly: Story = {
  name: "Kind / Interactive",
  args: { path: "/runs?kind=interactive" },
};

export const WithSampleSessions: Story = {
  name: "Unified With Sample Sessions",
  args: { path: "/runs?samples=1" },
};

export const Filtered: Story = {
  args: { path: "/runs?status=active&q=support" },
};

export const Empty: Story = {
  args: {
    routes: workspace({
      "GET /v1/runs": { data: [], next_cursor: null },
      "GET /v1/trainers": { data: [], next_cursor: null },
      "GET /v1/runs/counts": { total: 0, by_status: { queued: 0, running: 0, completed: 0, failed: 0, cancelled: 0, stopped_budget: 0, stopped_balance: 0 } },
    }),
  },
};

export const Loading: Story = {
  args: { routes: workspace({ "GET /v1/runs": (url) => (url.searchParams.get("limit") === "1" ? json({ data: [], next_cursor: null }) : never()) }) },
};

export const ErrorForbidden: Story = {
  name: "Error (403)",
  args: {
    routes: workspace({
      "GET /v1/runs": (url) => (url.searchParams.get("limit") === "1" ? json({ data: [], next_cursor: null }) : problem(403, "forbidden", "This key may not list runs in workspace ws_demo.")),
    }),
  },
};

export const Pagination: Story = {
  args: {
    routes: workspace({
      "GET /v1/runs": (url) => {
        if (url.searchParams.get("limit") === "1") return json({ data: [RUNS.finished], next_cursor: null });
        if (url.searchParams.get("cursor") === "page_2") return json({ data: [RUNS.cancelled, RUNS.outOfBalance], next_cursor: null });
        return json({ data: [RUNS.finished, RUNS.training, RUNS.waiting, RUNS.interrupted, RUNS.failed], next_cursor: "page_2" });
      },
    }),
  },
};
