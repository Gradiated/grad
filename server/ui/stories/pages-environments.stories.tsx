import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { ENVIRONMENTS, never, problem, workspace } from "./fake.js";

const envPath = (i: number) => `/environments/${encodeURIComponent(String(ENVIRONMENTS[i]?.id))}`;

const meta = {
  title: "Pages/Environments",
  component: Console,
  args: { path: "/environments", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const List: Story = {};

export const Empty: Story = {
  args: { routes: workspace({ "GET /v1/environments": { data: [], next_cursor: null } }) },
};

export const Loading: Story = {
  args: { routes: workspace({ "GET /v1/environments": () => never() }) },
};

export const ErrorForbidden: Story = {
  name: "Error (403)",
  args: {
    routes: workspace({
      "GET /v1/environments": () => problem(403, "forbidden", "This key may not read environments in workspace ws_demo."),
    }),
  },
};

export const DetailHarbor: Story = {
  name: "Detail / Harbor Suite",
  args: { path: envPath(0) },
};

export const DetailSandbox: Story = {
  name: "Detail / Sandbox",
  args: { path: envPath(1) },
};

export const DetailNotFound: Story = {
  name: "Detail / Not Found",
  args: {
    path: "/environments/missing%40v1",
    routes: workspace({ "GET /v1/environments/:id": () => problem(404, "environment_not_found", "Environment 'missing@v1' not found.") }),
  },
};
