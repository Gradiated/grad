import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { problem, workspace } from "./fake.js";

const meta = {
  title: "Pages/Auth & System",
  component: Console,
  args: { path: "/runs", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const LoginSignedOut: Story = {
  name: "Login / Signed Out",
  args: {
    path: "/runs",
    signedIn: false,
    routes: workspace({ "GET /v1/runs": () => problem(401, "unauthorized", "Missing API key.") }),
  },
};

export const LoginError: Story = {
  name: "Login / Server Unreachable",
  args: {
    path: "/runs",
    signedIn: false,
    routes: workspace({ "GET /v1/runs": () => problem(503, "unavailable", "grad-server is starting up; try again in a moment.") }),
  },
};

export const LoginCliHandoff: Story = {
  name: "Login / CLI Handoff Confirmation",
  args: {
    path: "/runs#key=grad_cli_handoff_8f2a9c41",
    signedIn: false,
    routes: workspace({ "GET /v1/runs": () => problem(401, "unauthorized", "Missing API key.") }),
  },
};

export const NotFound: Story = {
  name: "Not Found (404)",
  args: { path: "/nope" },
};
