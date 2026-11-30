import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { problem, RUNS, workspace } from "./fake.js";

const idOf = (r: Record<string, unknown>) => String(r.id);

const meta = {
  title: "Pages/Compare",
  component: Console,
  args: {
    path: `/runs/compare?ids=${[RUNS.finished, RUNS.interrupted, RUNS.capped].map(idOf).join(",")}`,
    routes: workspace(),
  },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const ThreeRuns: Story = {
  name: "Three Runs Overlaid",
};

export const PartialLoadError: Story = {
  name: "Mismatched / Missing Run",
  args: {
    path: `/runs/compare?ids=${idOf(RUNS.finished)},${idOf(RUNS.interrupted)},run_deleted_99`,
    routes: workspace({
      "GET /v1/runs/run_deleted_99": () => problem(404, "run_not_found", "Run 'run_deleted_99' not found."),
    }),
  },
};

export const EmptySelection: Story = {
  name: "Empty (< 2 Runs)",
  args: { path: "/runs/compare" },
};
