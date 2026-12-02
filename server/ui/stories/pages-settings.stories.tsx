import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { problem, workspace } from "./fake.js";

const meta = {
  title: "Pages/Settings",
  component: Console,
  args: { path: "/settings", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const Default: Story = {
  name: "Healthy / Integrations & Whoami",
};

export const DegradedNotReady: Story = {
  name: "Degraded / Not Ready",
  args: {
    routes: workspace({
      "GET /health/ready": () => problem(503, "not_ready", "database unreachable: connect ECONNREFUSED 10.0.3.7:5432"),
    }),
  },
};

export const IntegrationsUnavailable: Story = {
  name: "Integrations Unavailable (501)",
  args: {
    routes: workspace({
      "GET /v1/integrations": () => problem(501, "not_implemented", "GRAD_SECRETS_KEY is not configured."),
    }),
  },
};

export const IntegrationsForbidden: Story = {
  name: "Integrations Forbidden (403)",
  args: {
    routes: workspace({
      "GET /v1/integrations": () => problem(403, "forbidden", "This endpoint requires the 'integrations:read' scope."),
    }),
  },
};

export const LegacyServerNoWhoami: Story = {
  name: "Older Server (No Whoami)",
  args: {
    routes: workspace({
      "GET /v1/whoami": () => problem(404, "route_not_found", "Route not found."),
    }),
  },
};

export const AddIntegrationModalOpen: Story = {
  name: "Add Integration Modal",
  args: {
    openButton: "Add integration",
  },
};
