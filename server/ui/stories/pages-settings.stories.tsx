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
  name: "Healthy / Secrets & Whoami",
};

export const DegradedNotReady: Story = {
  name: "Degraded / Not Ready",
  args: {
    routes: workspace({
      "GET /health/ready": () => problem(503, "not_ready", "database unreachable: connect ECONNREFUSED 10.0.3.7:5432"),
    }),
  },
};

export const SecretsUnavailable: Story = {
  name: "Secrets Unavailable (501)",
  args: {
    routes: workspace({
      "GET /v1/secrets": () => problem(501, "secrets_unavailable", "GRAD_SECRETS_KEY is not configured."),
    }),
  },
};

export const SecretsForbidden: Story = {
  name: "Secrets Forbidden (403)",
  args: {
    routes: workspace({
      "GET /v1/secrets": () => problem(403, "forbidden", "This endpoint requires the 'secrets:read' scope."),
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

export const AddSecretModalOpen: Story = {
  name: "Add Secret Modal",
  args: {
    openButton: "Add secret",
  },
};
