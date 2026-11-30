import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { UNPRICED_USAGE_ROWS, UNPRICED_USAGE_SUMMARY, workspace } from "./fake.js";

const meta = {
  title: "Pages/Usage",
  component: Console,
  args: { path: "/usage", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const ActivePriced: Story = {
  name: "Active (Priced)",
};

export const SelfHostedUnpriced: Story = {
  name: "Self-Hosted / Unpriced ($0)",
  args: {
    path: "/usage?from=2026-11-01&to=2026-11-30",
    routes: workspace({
      "GET /v1/usage": UNPRICED_USAGE_ROWS,
      "GET /v1/usage/summary": UNPRICED_USAGE_SUMMARY,
    }),
  },
};

export const EmptyPeriod: Story = {
  name: "Empty Period",
  args: {
    path: "/usage?from=2026-01-01&to=2026-01-31",
    routes: workspace({
      "GET /v1/usage": { data: [], next_cursor: null },
      "GET /v1/usage/summary": {
        from: "2026-01-01T00:00:00Z",
        to: "2026-02-01T00:00:00Z",
        cost_usd: 0,
        tokens: 0,
        sampled_tokens: 0,
        records: 0,
        by_kind: [],
        groups: [],
        top_runs: [],
        top_evals: [],
        group_by: "day",
      },
    }),
  },
};
