import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { workspace } from "./fake.js";

const meta = {
  title: "Pages/Playground",
  component: Console,
  args: { path: "/playground", routes: workspace() },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const DefaultModel: Story = {
  name: "Default (Base Model)",
};

export const CheckpointTarget: Story = {
  name: "Checkpoint Target",
  args: { path: "/playground?checkpoint=ckpt_400" },
};

export const CompareAB: Story = {
  name: "Compare A/B Mode",
  args: { path: "/playground?checkpoint=ckpt_400&compare=1" },
};

export const MultipleProjects: Story = {
  args: {
    routes: workspace({
      "GET /v1/projects": { projects: [{ id: "p1", name: "Research" }, { id: "p2", name: "Evaluation" }] },
    }),
  },
};
