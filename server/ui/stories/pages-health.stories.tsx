import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { problem, workspace } from "./fake.js";

const meta = {
  title: "Pages/Health",
  component: Console,
  args: { path: "/health", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const HealthyReady: Story = {
  name: "Healthy / Ready",
};

export const DegradedNotReady: Story = {
  name: "Degraded / Not Ready",
  args: {
    routes: workspace({
      "GET /health/ready": () => problem(503, "not_ready", "database unreachable: connect ECONNREFUSED 10.0.3.7:5432"),
    }),
  },
};

export const PartialScopes: Story = {
  name: "Partial Key Scopes (403)",
  args: {
    routes: workspace({
      "GET /v1/imports": () => problem(403, "forbidden", "This endpoint requires the 'datasets:read' scope."),
    }),
  },
};
