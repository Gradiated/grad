import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { ARTIFACTS, never, problem, workspace } from "./fake.js";

const artifactPath = (i: number) => `/artifacts/${encodeURIComponent(String(ARTIFACTS[i]?.id))}`;

const meta = {
  title: "Pages/Artifacts",
  component: Console,
  args: { path: "/artifacts", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const List: Story = {};

export const CheckpointHighlight: Story = {
  name: "List / Checkpoint Highlight",
  args: { path: "/artifacts?checkpoint=ckpt_400" },
};

export const Empty: Story = {
  args: { routes: workspace({ "GET /v1/artifacts": { data: [], next_cursor: null } }) },
};

export const Loading: Story = {
  args: { routes: workspace({ "GET /v1/artifacts": () => never() }) },
};

export const ErrorForbidden: Story = {
  name: "Error (403)",
  args: {
    routes: workspace({
      "GET /v1/artifacts": () => problem(403, "forbidden", "This key may not read artifacts in workspace ws_demo."),
    }),
  },
};

export const DetailUploaded: Story = {
  name: "Detail / Uploaded",
  args: { path: artifactPath(0) },
};

export const DetailFromRun: Story = {
  name: "Detail / Trained by a Run",
  args: { path: artifactPath(1) },
};

export const DetailImported: Story = {
  name: "Detail / Imported from Hub",
  args: { path: artifactPath(2) },
};

export const DetailNotFound: Story = {
  name: "Detail / Not Found",
  args: {
    path: "/artifacts/missing%401",
    routes: workspace({ "GET /v1/artifacts/:id": () => problem(404, "artifact_not_found", "Artifact 'missing@1' not found.") }),
  },
};
